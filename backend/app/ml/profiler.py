import json
import polars as pl
import duckdb

def calculate_outliers_iqr(series: pl.Series) -> int:
    """Calculates number of outliers using 1.5 IQR rule."""
    if series.null_count() == len(series):
        return 0
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    if q1 is None or q3 is None:
        return 0
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    return series.filter((series < lower_bound) | (series > upper_bound)).len()

def profile_dataset(file_path: str, target_column: str = None) -> dict:
    """
    Data Quality Engine: Profiles a dataset, calculates deep statistics, 
    and generates practical human-readable explanations.
    """
    try:
        if file_path.endswith('.csv'):
            df = pl.read_csv(file_path, infer_schema_length=10000, ignore_errors=True)
        elif file_path.endswith('.parquet'):
            df = pl.read_parquet(file_path)
        else:
            raise ValueError("Unsupported file format. Use CSV or Parquet.")
            
        row_count = df.height
        column_count = df.width
        
        # Calculate duplicate rows
        # Polars is_duplicated() marks all duplicates. We want the count of rows to drop.
        # N unique rows = df.unique().height
        duplicate_rows = row_count - df.unique().height
        
        explanations = []
        fairness_warnings = []
        if duplicate_rows > 0:
            dup_pct = round((duplicate_rows / row_count) * 100, 2)
            explanations.append(f"Dataset contains {duplicate_rows} exact duplicate rows ({dup_pct}%). They should be removed to prevent data leakage between train/validation splits.")

        schema_stats = []
        
        for col_name, dtype in df.schema.items():
            col_data = df[col_name]
            null_count = col_data.null_count()
            null_percent = round((null_count / row_count) * 100, 2) if row_count > 0 else 0
            
            stats = {
                "name": col_name,
                "type": str(dtype),
                "null_count": null_count,
                "null_percent": null_percent,
            }
            
            unique_count = col_data.n_unique()
            stats["unique_count"] = unique_count
            
            is_numeric = dtype in [pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.Float32, pl.Float64]
            is_string = dtype in [pl.String, pl.Categorical]
            
            # Numeric stats
            if is_numeric:
                stats["min"] = float(col_data.min()) if col_data.min() is not None else None
                stats["max"] = float(col_data.max()) if col_data.max() is not None else None
                stats["mean"] = float(col_data.mean()) if col_data.mean() is not None else None
                outliers = calculate_outliers_iqr(col_data.drop_nulls())
                stats["outliers"] = outliers
                if outliers > 0:
                    outlier_pct = round((outliers / row_count) * 100, 2)
                    explanations.append(f"{col_name}: contains {outliers} potential outliers ({outlier_pct}%). Extreme values may skew linear models; consider capping (winsorization) or using robust tree models.")
            
            elif is_string:
                stats["cardinality_ratio"] = round(unique_count / row_count, 4) if row_count > 0 else 0
                
            schema_stats.append(stats)
            
            # Quality Checks & Practical Explanations
            if col_name == target_column:
                continue # Skip basic explanations for target column to avoid confusion
                
            if unique_count <= 1:
                explanations.append(f"{col_name}: constant column (only {unique_count} unique value). It provides no predictive power and should be dropped.")
            elif null_percent > 40:
                explanations.append(f"{col_name}: {null_percent}% missing. Direct encoding or imputation may introduce excessive noise. Consider dropping or creating a binary missingness indicator.")
            elif null_percent > 0:
                ratio_str = f"1 in {int(100/null_percent)}" if null_percent >= 1 else "a tiny fraction of"
                explanations.append(f"{col_name}: {null_count} missing values ({null_percent}%). Dropping these rows would remove approximately {ratio_str} records. Consider robust imputation.")
            
            if is_string:
                import pandas as pd
                # Date detection
                sample = col_data.drop_nulls().head(100).to_pandas()
                if len(sample) > 0:
                    parsed = pd.to_datetime(sample, errors='coerce')
                    if parsed.notna().sum() / len(sample) > 0.5:
                        pd_col = col_data.to_pandas()
                        parsed_all = pd.to_datetime(pd_col, errors='coerce')
                        valid_count = pd_col.notna().sum()
                        if valid_count > 0:
                            malformed_pct = (parsed_all.isna() & pd_col.notna()).sum() / valid_count
                            if malformed_pct > 0.10:
                                explanations.append(f"{col_name}: identified as datetime but contains {malformed_pct*100:.1f}% malformed/unparseable values. These will be coerced to missing during preprocessing.")
                            else:
                                explanations.append(f"{col_name}: identified as a valid datetime column. Time-based features will be automatically extracted.")
                
                # High cardinality check
                if unique_count > 50 and stats.get("cardinality_ratio", 0) > 0.5:
                    explanations.append(f"{col_name}: extremely high cardinality ({unique_count} unique strings). Acts as a row identifier and may cause severe overfitting if explicitly encoded.")
                
                # Whitespace / Case normalization check
                if unique_count > 0:
                    pd_col = col_data.to_pandas()
                    normalized = pd_col.astype(str).str.strip().str.lower()
                    if normalized.nunique() < unique_count:
                        explanations.append(f"{col_name}: contains inconsistent casing or whitespace (e.g., 'Yes' vs 'yes '). Preprocessor will normalize these before encoding.")

            # BIAS / FAIRNESS CHECK (#13)
            import re
            col_name_norm = re.sub(r'[^a-z0-9]', ' ', col_name.lower())
            col_name_norm = re.sub(r'([a-z])([A-Z])', r'\1 \2', col_name_norm).lower() # camelCase split
            words = set(col_name_norm.split())
            protected_words = {"race", "gender", "sex", "ethnicity", "religion", "nationality", "disability", "age", "dob"}
            is_protected = False
            if protected_words.intersection(words):
                is_protected = True
            elif "marital status" in col_name_norm or "sexual orientation" in col_name_norm or "date of birth" in col_name_norm:
                is_protected = True
                
            if is_protected:
                warning_msg = f"FAIRNESS WARNING: Column '{col_name}' appears to contain protected or sensitive attributes. Proceed with caution to avoid introducing bias into the model."
                explanations.append(warning_msg)
                fairness_warnings.append(col_name)


        # Target Column Analysis (Class Imbalance)
        if target_column and target_column in df.columns:
            target_series = df[target_column].drop_nulls()
            target_unique = target_series.n_unique()
            
            # Simple heuristic: if unique values < 20, assume classification task
            if target_unique < 20:
                counts = target_series.value_counts(sort=True)
                if len(counts) >= 2:
                    # Polars value_counts returns a dataframe with columns [target_col, "count"] or ["count"] in newer versions.
                    # Handle both versions safely:
                    count_col = "count" if "count" in counts.columns else "counts"
                    total_valid = target_series.len()
                    min_class_count = counts[count_col][-1]
                    min_class_ratio = round((min_class_count / total_valid) * 100, 2)
                    
                    if min_class_ratio < 20:
                        explanations.append(f"{target_column}: class imbalance detected (minority class is {min_class_ratio}% of valid targets). Accuracy alone may be misleading. Consider SMOTE, class weights, or evaluating with F1/ROC-AUC metrics.")
        
        return {
            "row_count": row_count,
            "column_count": column_count,
            "duplicate_rows": duplicate_rows,
            "columns": schema_stats,
            "quality_explanations": explanations,
            "fairness_warnings": fairness_warnings
        }
        
    except Exception as e:
        print(f"Error profiling dataset: {e}")
        return {"error": str(e)}
