import re
from typing import List, Optional, Any, Dict

import polars as pl
from pydantic import BaseModel, Field

# --- Pydantic Models for Output Schema ---

class LeakageFinding(BaseModel):
    feature: str
    leakage_type: str
    risk: str  # Low, Moderate, High, Critical
    reason: str
    score: float = Field(..., description="0-100 severity score for this specific finding")

class DataSplitRecommendation(BaseModel):
    recommended_validation_strategy: str
    reason: str

class LeakageReport(BaseModel):
    risk_score: int = Field(..., description="0-100 overall leakage risk score")
    risk_level: str = Field(..., description="Low, Moderate, High, Critical")
    findings: List[LeakageFinding]
    split_recommendation: DataSplitRecommendation

# --- Detection Utilities ---

def calculate_overall_risk(findings: List[LeakageFinding]) -> tuple[int, str]:
    if not findings:
        return 0, "Low"
    
    # Take the maximum score of any finding as the overall risk score
    max_score = max(f.score for f in findings)
    overall_score = int(max_score)
    
    if overall_score <= 20:
        level = "Low"
    elif overall_score <= 50:
        level = "Moderate"
    elif overall_score <= 80:
        level = "High"
    else:
        level = "Critical"
        
    return overall_score, level

def detect_direct_leakage(df: pl.DataFrame, target_col: str) -> List[LeakageFinding]:
    """Detects columns that appear to directly reveal the target by naming conventions."""
    findings = []
    target_lower = target_col.lower()
    
    suspicious_patterns = [
        f"{target_lower}_copy",
        f"future_{target_lower}",
        f"predicted_{target_lower}",
        f"actual_{target_lower}",
        f"{target_lower}_label",
        "label_copy",
        "actual_result",
        "ground_truth"
    ]
    
    for col in df.columns:
        if col == target_col:
            continue
        
        col_lower = col.lower()
        if col_lower in suspicious_patterns or (target_lower in col_lower and "copy" in col_lower):
            findings.append(LeakageFinding(
                feature=col,
                leakage_type="Direct Leakage",
                risk="Critical",
                reason=f"Column name '{col}' strongly implies it is a copy or future version of the target.",
                score=100.0
            ))
            
    return findings

def detect_correlation_leakage(df: pl.DataFrame, target_col: str) -> List[LeakageFinding]:
    """Detects extremely high correlations indicating potential leakage."""
    findings = []
    
    # Only compute for numeric columns
    numeric_cols = [col for col, dtype in df.schema.items() if dtype in pl.NUMERIC_DTYPES]
    if target_col not in numeric_cols:
        return findings # Target must be numeric for simple correlation, otherwise need ANOVA/Chi-Square
        
    for col in numeric_cols:
        if col == target_col:
            continue
            
        # Pearson correlation
        try:
            # We use drop_nulls to avoid null computation errors
            valid_df = df.select([pl.col(col), pl.col(target_col)]).drop_nulls()
            if valid_df.height < 10:
                continue
                
            corr = valid_df.select(pl.corr(col, target_col)).item()
            if corr is not None:
                abs_corr = abs(corr)
                if abs_corr > 0.95:
                    findings.append(LeakageFinding(
                        feature=col,
                        leakage_type="Correlation Leakage",
                        risk="Critical",
                        reason=f"Extremely high Pearson correlation ({corr:.2f}) with target.",
                        score=95.0
                    ))
                elif abs_corr > 0.85:
                    findings.append(LeakageFinding(
                        feature=col,
                        leakage_type="Correlation Leakage",
                        risk="High",
                        reason=f"Suspiciously high Pearson correlation ({corr:.2f}) with target.",
                        score=75.0
                    ))
        except Exception:
            pass # Ignore correlation errors (e.g. constant column)
            
    return findings

def detect_temporal_leakage(df: pl.DataFrame, target_col: str) -> List[LeakageFinding]:
    """Detects date/timestamp columns that might contain future information."""
    findings = []
    
    # Identify temporal columns by datatype or name
    temporal_cols = [col for col, dtype in df.schema.items() if dtype in pl.TEMPORAL_DTYPES]
    
    # Also check string columns with typical temporal names
    suspicious_names = ["future", "completion", "renewal", "closed", "resolved", "end_date"]
    
    for col in df.columns:
        if col == target_col:
            continue
            
        col_lower = col.lower()
        is_suspicious_name = any(name in col_lower for name in suspicious_names)
        is_temporal_type = col in temporal_cols
        
        if is_suspicious_name:
            findings.append(LeakageFinding(
                feature=col,
                leakage_type="Temporal Leakage",
                risk="High",
                reason=f"Column name '{col}' implies a future event or completion timestamp which may not be available at prediction time.",
                score=80.0
            ))
            
    return findings

def detect_target_derived_features(df: pl.DataFrame, target_col: str) -> List[LeakageFinding]:
    """Detects features generated using target values (e.g., target encoding without proper splitting)."""
    findings = []
    
    # For categorical targets, check if numeric features have zero variance when grouped by target
    if df.schema[target_col] == pl.String or df.schema[target_col] == pl.Categorical or df[target_col].n_unique() < 20:
        numeric_cols = [col for col, dtype in df.schema.items() if dtype in pl.NUMERIC_DTYPES and col != target_col]
        
        for col in numeric_cols:
            try:
                # Group by target and calculate variance of the feature
                # If a feature is perfectly derived from the target (like mean target encoding), 
                # its variance within each target group will be 0.
                grouped_var = df.group_by(target_col).agg(pl.col(col).var().alias("var")).drop_nulls()
                
                if grouped_var.height > 0:
                    max_var = grouped_var["var"].max()
                    if max_var == 0.0:
                        # Ensure the column overall actually has variance (not just a constant column)
                        overall_var = df[col].var()
                        if overall_var is not None and overall_var > 0:
                            findings.append(LeakageFinding(
                                feature=col,
                                leakage_type="Target Derived Features",
                                risk="Critical",
                                reason=f"Feature '{col}' has zero variance within target groups but varies overall. It is perfectly determined by the target.",
                                score=90.0
                            ))
            except Exception:
                pass
                
    return findings

def analyze_data_split(df: pl.DataFrame) -> DataSplitRecommendation:
    """Recommends a validation strategy based on data characteristics."""
    # Check for potential grouping IDs
    id_cols = [col for col in df.columns if col.lower().endswith("id") and col.lower() != "id"]
    
    # Check for temporal columns
    temporal_cols = [col for col, dtype in df.schema.items() if dtype in pl.TEMPORAL_DTYPES or "date" in col.lower() or "time" in col.lower()]
    
    if temporal_cols:
        return DataSplitRecommendation(
            recommended_validation_strategy="time split",
            reason=f"Temporal columns detected ({temporal_cols[0]}). Future data should be used for validation to prevent temporal leakage."
        )
    elif id_cols:
        return DataSplitRecommendation(
            recommended_validation_strategy="group split",
            reason=f"Entity ID columns detected ({id_cols[0]}). Group splitting prevents data from the same entity appearing in both train and validation sets."
        )
    else:
        return DataSplitRecommendation(
            recommended_validation_strategy="stratified split",
            reason="No temporal or grouping structures detected. Use stratified splitting to maintain class distributions."
        )

# --- Main Engine ---

def detect_leakage(file_path: str, target_col: str) -> Dict[str, Any]:
    """
    Main entry point for the leakage detection engine.
    Reads dataset, runs all detection categories, and returns the JSON report.
    """
    try:
        if file_path.endswith('.csv'):
            df = pl.read_csv(file_path, infer_schema_length=10000, ignore_errors=True)
        elif file_path.endswith('.parquet'):
            df = pl.read_parquet(file_path)
        else:
            raise ValueError("Unsupported file format. Use CSV or Parquet.")
            
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found in dataset.")
            
        all_findings = []
        
        all_findings.extend(detect_direct_leakage(df, target_col))
        all_findings.extend(detect_correlation_leakage(df, target_col))
        all_findings.extend(detect_temporal_leakage(df, target_col))
        all_findings.extend(detect_target_derived_features(df, target_col))
        
        split_rec = analyze_data_split(df)
        
        risk_score, risk_level = calculate_overall_risk(all_findings)
        
        report = LeakageReport(
            risk_score=risk_score,
            risk_level=risk_level,
            findings=all_findings,
            split_recommendation=split_rec
        )
        
        return report.model_dump()
        
    except Exception as e:
        print(f"Error detecting leakage: {e}")
        return {"error": str(e)}
