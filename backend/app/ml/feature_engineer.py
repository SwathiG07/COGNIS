import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

class CognisFeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self, target_col: str = None, max_features: int = 5):
        self.target_col = target_col
        self.max_features = max_features
        self.operations = []
        self.audit_log = []
        
    def fit(self, X: pd.DataFrame, y=None):
        X = X.copy()
        
        # We need y to find good features, if not provided we just pick the first few numeric cols
        if y is None and self.target_col in X.columns:
            y = X[self.target_col]
            X = X.drop(columns=[self.target_col])
            
        # Extract Datetime Features
        dt_cols = []
        for col in list(X.columns):
            if col.endswith('_dt_encoded'):
                orig_name = col.replace('_dt_encoded', '')
                seconds = (X[col] * 1e9).round().astype('int64')
                X[orig_name] = pd.to_datetime(seconds, unit='s')
                X = X.drop(columns=[col])
                dt_cols.append(orig_name)
        
        for col in dt_cols:
            ref_date = X[col].min()
            self.operations.append({"name": f"{col}_year", "type": "dt_year", "col": col})
            self.operations.append({"name": f"{col}_month", "type": "dt_month", "col": col})
            self.operations.append({"name": f"{col}_dayofweek", "type": "dt_dayofweek", "col": col})
            self.operations.append({"name": f"{col}_hour", "type": "dt_hour", "col": col})
            self.operations.append({"name": f"{col}_is_weekend", "type": "dt_is_weekend", "col": col})
            self.operations.append({"name": f"{col}_days_since", "type": "dt_days_since", "col": col, "ref_date": ref_date})
            
            self.audit_log.append({
                "name": f"{col}_datetime_features",
                "source_columns": [col],
                "transformation": "Datetime Extraction",
                "reason": "Extracted year, month, dayofweek, hour, is_weekend, and days_since_reference"
            })
            
        num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        
        if len(num_cols) < 2:
            pass # We still proceed to calculate collinearity later and apply datetimes
        else:
            # Select top features based on correlation with target
            if y is not None and pd.api.types.is_numeric_dtype(y):
                corrs = X[num_cols].apply(lambda col: col.corr(y)).abs()
                top_cols = corrs.sort_values(ascending=False).index.tolist()[:3]
            else:
                top_cols = num_cols[:3]
                
            # Generate safe interactions
            # We will stop once we hit max_features
            count = 0
            for i in range(len(top_cols)):
                for j in range(i+1, len(top_cols)):
                    if count >= self.max_features:
                        break
                        
                    col_a = top_cols[i]
                    col_b = top_cols[j]
                    
                    # Multiplication
                    name_mul = f"{col_a}_mul_{col_b}"
                    self.operations.append({
                        "name": name_mul,
                        "type": "multiplication",
                        "col_a": col_a,
                        "col_b": col_b
                    })
                    self.audit_log.append({
                        "name": name_mul,
                        "source_columns": [col_a, col_b],
                        "transformation": "Multiplication",
                        "reason": f"Interaction between highly correlated features {col_a} and {col_b}"
                    })
                    count += 1
                    
                    if count >= self.max_features:
                        break
                    
                    # Ratio
                    name_div = f"{col_a}_div_{col_b}"
                    self.operations.append({
                        "name": name_div,
                        "type": "ratio",
                        "col_a": col_a,
                        "col_b": col_b
                    })
                    self.audit_log.append({
                        "name": name_div,
                        "source_columns": [col_a, col_b],
                        "transformation": "Ratio (safe division)",
                        "reason": f"Ratio interaction between highly correlated features {col_a} and {col_b}"
                    })
                    count += 1
                
        # Calculate multicollinearity drop
        self.features_to_drop = []
        X_eng = self.transform(X, bypass_drop=True)
        eng_num_cols = X_eng.select_dtypes(include=[np.number]).columns.tolist()
        
        if y is not None and pd.api.types.is_numeric_dtype(y):
            target_corrs = X_eng[eng_num_cols].apply(lambda c: c.corr(y)).abs()
        else:
            target_corrs = pd.Series(0, index=eng_num_cols)
            
        corr_matrix = X_eng[eng_num_cols].corr().abs()
        upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        
        dropped = set()
        original_cols = set(X.columns)
        
        for col_idx in range(len(upper_tri.columns)):
            for row_idx in range(col_idx):
                val = upper_tri.iloc[row_idx, col_idx]
                col_name = upper_tri.columns[col_idx]
                row_name = upper_tri.index[row_idx]
                
                if val > 0.95:
                    if col_name in dropped or row_name in dropped:
                        continue
                    
                    corr_col = target_corrs.get(col_name, 0)
                    corr_row = target_corrs.get(row_name, 0)
                    
                    if corr_col > corr_row + 1e-5:
                        drop = row_name
                        keep = col_name
                    elif corr_row > corr_col + 1e-5:
                        drop = col_name
                        keep = row_name
                    else:
                        if row_name in original_cols and col_name not in original_cols:
                            drop = col_name
                            keep = row_name
                        elif col_name in original_cols and row_name not in original_cols:
                            drop = row_name
                            keep = col_name
                        else:
                            drop = col_name
                            keep = row_name
                            
                    dropped.add(drop)
                    self.features_to_drop.append(drop)
                    self.audit_log.append({
                        "name": "Multicollinearity Drop",
                        "source_columns": [row_name, col_name],
                        "transformation": "Drop Highly Correlated",
                        "reason": f"Dropped {drop} (kept {keep}) due to {val:.3f} correlation"
                    })

        return self
        
    def transform(self, X: pd.DataFrame, bypass_drop: bool = False) -> pd.DataFrame:
        X_out = X.copy()
        
        for op in self.operations:
            if op["type"] in ["dt_year", "dt_month", "dt_dayofweek", "dt_hour", "dt_is_weekend", "dt_days_since"]:
                col = op["col"]
                if col not in X_out.columns: continue
                dt_series = X_out[col].dt
                if op["type"] == "dt_year":
                    X_out[op["name"]] = dt_series.year
                elif op["type"] == "dt_month":
                    X_out[op["name"]] = dt_series.month
                elif op["type"] == "dt_dayofweek":
                    X_out[op["name"]] = dt_series.dayofweek
                elif op["type"] == "dt_hour":
                    X_out[op["name"]] = dt_series.hour
                elif op["type"] == "dt_is_weekend":
                    X_out[op["name"]] = dt_series.dayofweek.isin([5, 6]).astype(int)
                elif op["type"] == "dt_days_since":
                    ref_date = op["ref_date"]
                    if pd.isna(ref_date):
                        X_out[op["name"]] = 0
                    else:
                        X_out[op["name"]] = (X_out[col] - ref_date).dt.days
            else:
                a = X_out[op["col_a"]]
                b = X_out[op["col_b"]]
                
                if op["type"] == "multiplication":
                    X_out[op["name"]] = a * b
                elif op["type"] == "ratio":
                    # Safe division: where b == 0, result is 0
                    X_out[op["name"]] = np.where(b == 0, 0, a / b)
                    
        if not bypass_drop:
            if hasattr(self, 'features_to_drop') and self.features_to_drop:
                drop_cols = [c for c in self.features_to_drop if c in X_out.columns]
                X_out = X_out.drop(columns=drop_cols)
                
            dt_cols = X_out.select_dtypes(include=['datetime64', 'datetime64[ns]']).columns.tolist()
            if dt_cols:
                X_out = X_out.drop(columns=dt_cols)
                
        return X_out
        
    def fit_transform(self, X: pd.DataFrame, y=None, **fit_params) -> pd.DataFrame:
        return self.fit(X, y).transform(X)
