import pandas as pl
import pandas as pd
import numpy as np
from typing import Tuple, List, Dict, Any
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, RobustScaler

class CognisPreprocessor(BaseEstimator, TransformerMixin):
    def __init__(self, target_col: str):
        self.target_col = target_col
        self.pipeline = None
        self.feature_names = []
        self.audit_log = []
        self.numeric_features = []
        self.categorical_features = []
        self.dropped_features = []
        
    def fit(self, X: pd.DataFrame, y=None):
        """Builds the reproducible sklearn pipeline based on data diagnosis."""
        X = X.copy()
        
        # 1. Determine base column types
        # We assume X does not contain the target_col
        if self.target_col in X.columns:
            X = X.drop(columns=[self.target_col])
            
        all_cols = X.columns.tolist()
        num_cols = X.select_dtypes(include=['int64', 'float64', 'int32', 'float32']).columns.tolist()
        cat_cols = X.select_dtypes(include=['object', 'category', 'string']).columns.tolist()
        
        self.datetime_features = []
        malformed_threshold = 0.10
        
        for col in cat_cols[:]:
            sample = X[col].dropna().head(100)
            if len(sample) > 0:
                parsed_sample = pd.to_datetime(sample, errors='coerce')
                if parsed_sample.notna().sum() / len(sample) > 0.5:
                    cat_cols.remove(col)
                    self.datetime_features.append(col)
                    
                    parsed_col = pd.to_datetime(X[col], errors='coerce')
                    valid_orig = X[col].notna().sum()
                    if valid_orig > 0:
                        malformed_count = (parsed_col.isna() & X[col].notna()).sum()
                        malformed_pct = malformed_count / valid_orig
                        
                        msg = "Identified as datetime."
                        if malformed_pct > malformed_threshold:
                            msg += f" Flagged: {malformed_pct*100:.1f}% malformed dates coerced to NaT."
                        
                        self.audit_log.append({
                            "column": col,
                            "type": "datetime",
                            "missing_count": int(X[col].isna().sum()),
                            "missing_pct": round(X[col].isna().sum() / len(X) * 100, 2),
                            "action": "parsed to datetime",
                            "reason": msg
                        })

        for col in cat_cols:
            orig_sample = X[col].dropna().unique()[:3]
            X[col] = X[col].apply(lambda x: str(x).strip().lower() if pd.notnull(x) else x)
            new_sample = X[col].dropna().unique()[:3]
            if list(orig_sample) != list(new_sample):
                self.audit_log.append({
                    "column": col,
                    "type": "categorical",
                    "missing_count": int(X[col].isna().sum()),
                    "missing_pct": round(X[col].isna().sum() / len(X) * 100, 2),
                    "action": "normalized strings",
                    "reason": f"Stripped whitespace and lowercased. Example: '{orig_sample[0]}' -> '{new_sample[0]}'"
                })
        
        # 2. Rule-based diagnoses & feature selection
        final_num_cols = []
        final_cat_cols = []
        
        row_count = len(X)
        
        for col in all_cols:
            if col in self.datetime_features:
                continue
                
            null_count = int(X[col].isnull().sum())
            null_pct = null_count / row_count
            unique_cnt = X[col].nunique()
            col_type = "categorical" if col in cat_cols else "numeric"
            
            # Rule A: Constant columns
            if unique_cnt <= 1:
                self.dropped_features.append(col)
                self.audit_log.append({
                    "column": col,
                    "type": col_type,
                    "missing_count": null_count,
                    "missing_pct": round(null_pct * 100, 2),
                    "action": "dropped",
                    "reason": "Constant column (no predictive power)"
                })
                continue
                
            # Rule B: Extreme Missingness
            if null_pct > 0.60:
                self.dropped_features.append(col)
                self.audit_log.append({
                    "column": col,
                    "type": col_type,
                    "missing_count": null_count,
                    "missing_pct": round(null_pct * 100, 2),
                    "action": "dropped",
                    "reason": f"Extreme missingness ({null_pct*100:.1f}%)"
                })
                continue
                
            if col in cat_cols:
                # Rule C: High Cardinality Strings (Identifiers)
                if unique_cnt > 50 and (unique_cnt / row_count) > 0.5:
                    self.dropped_features.append(col)
                    self.audit_log.append({
                        "column": col,
                        "type": "categorical",
                        "missing_count": null_count,
                        "missing_pct": round(null_pct * 100, 2),
                        "action": "dropped",
                        "reason": f"High cardinality identifier ({unique_cnt} uniques)"
                    })
                    continue
                final_cat_cols.append(col)
                
                action_str = "one-hot encoded"
                if null_count > 0:
                    action_str = "imputed with 'missing_value', one-hot encoded"
                    
                self.audit_log.append({
                    "column": col,
                    "type": "categorical",
                    "missing_count": null_count,
                    "missing_pct": round(null_pct * 100, 2),
                    "action": action_str,
                    "reason": "Standard categorical processing"
                })
                
            elif col in num_cols:
                final_num_cols.append(col)
                action_str = "robust scaled"
                if null_count > 0:
                    action_str = "median imputation, robust scaled"
                    
                self.audit_log.append({
                    "column": col,
                    "type": "numeric",
                    "missing_count": null_count,
                    "missing_pct": round(null_pct * 100, 2),
                    "action": action_str,
                    "reason": "Standard numerical processing"
                })
        
        self.numeric_features = final_num_cols
        self.categorical_features = final_cat_cols
        
        # 3. Construct Sklearn Pipelines
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', RobustScaler()) # Robust to outliers
        ])

        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing_value')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])

        self.pipeline = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, self.numeric_features),
                ('cat', categorical_transformer, self.categorical_features)
            ],
            remainder='drop' # Anything not explicitly included is dropped
        )
        
        self.pipeline.fit(X)
        
        # Extract feature names after OneHotEncoding
        # Sklearn 1.2+ supports get_feature_names_out directly on ColumnTransformer
        self.feature_names = self.pipeline.get_feature_names_out()
        
        # Clean up feature names (remove prefix 'num__' and 'cat__')
        clean_names = []
        for name in self.feature_names:
            if name.startswith('num__'):
                clean_names.append(name[5:])
            elif name.startswith('cat__'):
                clean_names.append(name[5:])
            else:
                clean_names.append(name)
        self.feature_names = clean_names
        
        return self
        
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Applies the pipeline and returns a pandas DataFrame with feature names."""
        if self.pipeline is None:
            raise RuntimeError("Preprocessor has not been fitted yet.")
            
        X = X.copy()
        for col in self.categorical_features:
            if col in X.columns:
                X[col] = X[col].apply(lambda x: str(x).strip().lower() if pd.notnull(x) else x)
                
        X_trans = self.pipeline.transform(X)
        df_out = pd.DataFrame(X_trans, columns=self.feature_names, index=X.index)
        
        if hasattr(self, 'datetime_features'):
            for col in self.datetime_features:
                if col in X.columns:
                    # Convert to datetime, then to unix timestamp (int64)
                    dt_series = pd.to_datetime(X[col], errors='coerce')
                    seconds = dt_series.fillna(pd.Timestamp(0)).astype('int64') // 10**9
                    # Scale down to avoid dominating SMOTE KNN and append explicit suffix
                    df_out[f"{col}_dt_encoded"] = seconds / 1e9
                    
        return df_out
        
    def fit_transform(self, X: pd.DataFrame, y=None, **fit_params) -> pd.DataFrame:
        return self.fit(X, y).transform(X)
