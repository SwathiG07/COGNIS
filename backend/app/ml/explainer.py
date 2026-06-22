import shap
import pandas as pd
import numpy as np
import polars as pl
from typing import Dict, Any, List
from pydantic import BaseModel

class FeatureImportance(BaseModel):
    feature: str
    importance: float

class SampleExplanation(BaseModel):
    sample_index: int
    actual_value: float
    predicted_value: float
    top_pushing_up: List[FeatureImportance]
    top_pushing_down: List[FeatureImportance]

class ExplainabilityReport(BaseModel):
    global_importance: List[FeatureImportance]
    top_positive_drivers: List[FeatureImportance]
    top_negative_drivers: List[FeatureImportance]
    sample_explanations: List[SampleExplanation]

class Explainer:
    @staticmethod
    def generate_explanation(model: Any, df: pl.DataFrame, target_col: str, task_type: str) -> Dict[str, Any]:
        """
        Generates SHAP explanations for tree-based models.
        """
        try:
            # Prepare data
            # Use same simple preprocessing as TrainerService for MVP
            df_clean = df.filter(pl.col(target_col).is_not_null())
            numeric_cols = [col for col, dtype in df_clean.schema.items() if dtype in pl.NUMERIC_DTYPES and col != target_col]
            
            X = df_clean.select(numeric_cols).to_pandas()
            y = df_clean[target_col].to_pandas()
            X = X.fillna(X.mean())
            
            # Use a sample for SHAP if dataset is large
            if len(X) > 1000:
                X_sample = X.sample(n=1000, random_state=42)
                y_sample = y.loc[X_sample.index]
            else:
                X_sample = X
                y_sample = y
                
            # Create Explainer
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_sample)
            
            # Handle different SHAP output formats (binary vs multi-class vs regression)
            if isinstance(shap_values, list):
                # Multi-class or some binary classifier implementations: list of arrays, one for each class.
                # Explain class 1 for binary, or average across classes for multi-class importance
                if len(shap_values) == 2:
                    sv = shap_values[1] # Class 1
                else:
                    sv = np.abs(np.array(shap_values)).mean(axis=0) # Average over classes
            else:
                # Regression or standard binary
                sv = shap_values
                
            # Global Importance (Mean absolute SHAP value)
            mean_abs_shap = np.abs(sv).mean(axis=0)
            importance_df = pd.DataFrame({"feature": numeric_cols, "importance": mean_abs_shap})
            importance_df = importance_df.sort_values(by="importance", ascending=False)
            
            global_importance = [
                FeatureImportance(feature=row["feature"], importance=float(row["importance"]))
                for _, row in importance_df.head(15).iterrows()
            ]
            
            # Identify Positive / Negative drivers
            # Positive driver: high feature value -> high SHAP value (positive correlation)
            pos_drivers = []
            neg_drivers = []
            
            for i, col in enumerate(numeric_cols):
                # Correlation between feature value and its SHAP value
                corr = np.corrcoef(X_sample[col], sv[:, i])[0, 1]
                if not np.isnan(corr):
                    if corr > 0.3:
                        pos_drivers.append({"feature": col, "importance": float(corr)})
                    elif corr < -0.3:
                        neg_drivers.append({"feature": col, "importance": float(corr)})
                        
            # Sort drivers
            pos_drivers = sorted(pos_drivers, key=lambda x: x["importance"], reverse=True)
            neg_drivers = sorted(neg_drivers, key=lambda x: x["importance"]) # most negative first
            
            # Sample Explanations (pick 3 random samples)
            sample_explanations = []
            
            # Ensure model has predict method (it should)
            predictions = model.predict(X_sample.head(3))
            
            for i in range(min(3, len(X_sample))):
                idx = i
                actual = float(y_sample.iloc[idx])
                pred = float(predictions[idx])
                
                # Get SHAP values for this instance
                sv_instance = sv[idx, :]
                
                # Top pushing up (positive SHAP)
                push_up_idx = np.argsort(sv_instance)[-3:][::-1] # highest positive
                # Top pushing down (negative SHAP)
                push_down_idx = np.argsort(sv_instance)[:3] # most negative
                
                top_up = []
                for j in push_up_idx:
                    if sv_instance[j] > 0:
                        top_up.append(FeatureImportance(feature=numeric_cols[j], importance=float(sv_instance[j])))
                        
                top_down = []
                for j in push_down_idx:
                    if sv_instance[j] < 0:
                        top_down.append(FeatureImportance(feature=numeric_cols[j], importance=float(sv_instance[j])))
                        
                sample_explanations.append(SampleExplanation(
                    sample_index=int(X_sample.index[idx]),
                    actual_value=actual,
                    predicted_value=pred,
                    top_pushing_up=top_up,
                    top_pushing_down=top_down
                ))
            
            report = ExplainabilityReport(
                global_importance=global_importance,
                top_positive_drivers=[FeatureImportance(**d) for d in pos_drivers[:5]],
                top_negative_drivers=[FeatureImportance(**d) for d in neg_drivers[:5]],
                sample_explanations=sample_explanations
            )
            
            return report.model_dump()
            
        except Exception as e:
            return {"error": str(e)}
