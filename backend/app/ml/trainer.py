import time
import pandas as pd
import polars as pl
from typing import Dict, List, Tuple
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import lightgbm as lgb
import xgboost as xgb

from app.ml.schemas import TaskDetectionResult, ModelResult
from app.ml.evaluator import Evaluator

class TaskDetector:
    @staticmethod
    def detect_task(df: pl.DataFrame, target_col: str) -> TaskDetectionResult:
        target_series = df[target_col].drop_nulls()
        dtype = df.schema[target_col]
        unique_count = target_series.n_unique()
        
        # If it's a string/categorical, it's classification
        if dtype == pl.String or dtype == pl.Categorical:
            if unique_count == 2:
                return TaskDetectionResult(task_type="binary_classification", reason="String target with 2 unique values.")
            else:
                return TaskDetectionResult(task_type="multi_class_classification", reason=f"String target with {unique_count} unique values.")
                
        # If it's numeric
        if dtype in pl.NUMERIC_DTYPES:
            if unique_count == 2:
                return TaskDetectionResult(task_type="binary_classification", reason="Numeric target with exactly 2 unique values.")
            elif unique_count < 20 and dtype in pl.INTEGER_DTYPES:
                return TaskDetectionResult(task_type="multi_class_classification", reason="Integer target with few unique values.")
            else:
                return TaskDetectionResult(task_type="regression", reason="Numeric target with many unique values.")
                
        return TaskDetectionResult(task_type="regression", reason="Fallback to regression for unknown type.")

class TrainerService:
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        
    def prepare_data(self, df: pl.DataFrame, target_col: str, task_type: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, LabelEncoder]:
        """Prepares data for sklearn/LGBM/XGB."""
        # For MVP, drop nulls and non-numeric columns to keep it lean. 
        # In a full system we'd use OneHotEncoder/Imputer or native categorical support.
        
        # Drop rows where target is null
        df = df.filter(pl.col(target_col).is_not_null())
        
        # Select numeric features
        numeric_cols = [col for col, dtype in df.schema.items() if dtype in pl.NUMERIC_DTYPES and col != target_col]
        
        if not numeric_cols:
            raise ValueError("No numeric features available for training in MVP.")
            
        X = df.select(numeric_cols).to_pandas()
        y = df[target_col].to_pandas()
        
        # Handle missing values simply for MVP (fill with mean)
        X = X.fillna(X.mean())
        
        le = None
        if "classification" in task_type:
            le = LabelEncoder()
            y = pd.Series(le.fit_transform(y))
            
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=self.random_state, 
            stratify=y if "classification" in task_type else None
        )
        
        return X_train, X_test, y_train, y_test, le

    def train_and_evaluate(self, df: pl.DataFrame, target_col: str, task_type: str) -> List[ModelResult]:
        X_train, X_test, y_train, y_test, le = self.prepare_data(df, target_col, task_type)
        
        results = []
        is_binary = task_type == "binary_classification"
        
        # --- LightGBM ---
        start_time = time.time()
        try:
            if "classification" in task_type:
                model_lgb = lgb.LGBMClassifier(random_state=self.random_state, n_jobs=-1)
            else:
                model_lgb = lgb.LGBMRegressor(random_state=self.random_state, n_jobs=-1)
                
            model_lgb.fit(X_train, y_train)
            y_pred = model_lgb.predict(X_test)
            
            if "classification" in task_type:
                y_prob = model_lgb.predict_proba(X_test)[:, 1] if is_binary else model_lgb.predict_proba(X_test)
                metrics = Evaluator.evaluate_classification(y_test, y_pred, y_prob, is_binary)
            else:
                metrics = Evaluator.evaluate_regression(y_test, y_pred)
                
            results.append(ModelResult(
                model_name="LightGBM",
                metrics=metrics,
                training_time_seconds=time.time() - start_time
            ))
            # Attach actual model object for registry (not part of Pydantic model)
            results[-1]._model_artifact = model_lgb
            
        except Exception as e:
            results.append(ModelResult(model_name="LightGBM", metrics=None, training_time_seconds=time.time()-start_time, status="failed", error_message=str(e)))

        # --- XGBoost ---
        start_time = time.time()
        try:
            if "classification" in task_type:
                objective = "binary:logistic" if is_binary else "multi:softprob"
                model_xgb = xgb.XGBClassifier(random_state=self.random_state, n_jobs=-1, objective=objective)
            else:
                model_xgb = xgb.XGBRegressor(random_state=self.random_state, n_jobs=-1)
                
            model_xgb.fit(X_train, y_train)
            y_pred = model_xgb.predict(X_test)
            
            if "classification" in task_type:
                y_prob = model_xgb.predict_proba(X_test)[:, 1] if is_binary else model_xgb.predict_proba(X_test)
                metrics = Evaluator.evaluate_classification(y_test, y_pred, y_prob, is_binary)
            else:
                metrics = Evaluator.evaluate_regression(y_test, y_pred)
                
            results.append(ModelResult(
                model_name="XGBoost",
                metrics=metrics,
                training_time_seconds=time.time() - start_time
            ))
            results[-1]._model_artifact = model_xgb
            
        except Exception as e:
            results.append(ModelResult(model_name="XGBoost", metrics=None, training_time_seconds=time.time()-start_time, status="failed", error_message=str(e)))

        return results
