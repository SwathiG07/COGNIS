import time
import pandas as pd
import polars as pl
from typing import Dict, List, Tuple
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import lightgbm as lgb
import xgboost as xgb

from app.ml.schemas import TaskDetectionResult, ModelResult, ModelMetrics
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
        self.audit_log = []

    def _apply_resampling(self, X_train: pd.DataFrame, y_train: pd.Series, task_type: str) -> Tuple[pd.DataFrame, pd.Series]:
        if "classification" not in task_type:
            return X_train, y_train
            
        from app.ml.evaluator import Evaluator
        is_imbalanced, ratio = Evaluator.check_class_imbalance(y_train)
        if is_imbalanced:
            try:
                orig_rows = len(X_train)
                if orig_rows > 50000:
                    from imblearn.under_sampling import RandomUnderSampler
                    resampler = RandomUnderSampler(random_state=self.random_state)
                    method = "RandomUnderSampler"
                else:
                    from imblearn.over_sampling import SMOTE
                    resampler = SMOTE(random_state=self.random_state)
                    method = "SMOTE"
                    
                X_train_res, y_train_res = resampler.fit_resample(X_train, y_train)
                
                return X_train_res, y_train_res
            except ImportError:
                print("Imbalanced-learn not installed, skipping resampling.")
        return X_train, y_train

    def _tune_threshold(self, model, X_val: pd.DataFrame, y_val: pd.Series, is_binary: bool) -> Tuple[float, float, float]:
        if not is_binary:
            return 0.5, 0.0, 0.0
        from sklearn.metrics import precision_recall_curve
        y_prob = model.predict_proba(X_val)[:, 1]
        
        precisions, recalls, thresholds = precision_recall_curve(y_val, y_prob)
        
        best_f1 = 0.0
        best_thresh = 0.5
        f1_at_05 = 0.0
        for p, r, t in zip(precisions, recalls, thresholds):
            if p + r == 0: continue
            f1 = 2 * (p * r) / (p + r)
            if abs(t - 0.5) < 0.01 and f1_at_05 == 0.0:
                f1_at_05 = f1
            if f1 > best_f1:
                best_f1 = f1
                best_thresh = t
                
        return best_thresh, f1_at_05, best_f1

    def _evaluate_model_cv(self, model_class, params, X_train, y_train, task_type, split_strategy, is_binary) -> Tuple[dict, list]:
        from sklearn.model_selection import StratifiedKFold, KFold
        import numpy as np
        from app.ml.evaluator import Evaluator
        
        f1_scores = []
        acc_scores = []
        rmse_scores = []
        fold_metrics = []
        
        if split_strategy == "time split":
            split_idx = int(len(X_train) * 0.8)
            X_fold_train, X_fold_val = X_train.iloc[:split_idx], X_train.iloc[split_idx:]
            y_fold_train, y_fold_val = y_train.iloc[:split_idx], y_train.iloc[split_idx:]
            
            X_fold_train_res, y_fold_train_res = self._apply_resampling(X_fold_train, y_fold_train, task_type)
            
            model = model_class(**params)
            model.fit(X_fold_train_res, y_fold_train_res)
            y_pred = model.predict(X_fold_val)
            
            if "classification" in task_type:
                y_prob = model.predict_proba(X_fold_val)[:, 1] if is_binary else model.predict_proba(X_fold_val)
                m = Evaluator.evaluate_classification(y_fold_val, y_pred, y_prob, is_binary)
                f1_scores.append(m.f1 or 0.0)
                acc_scores.append(m.accuracy or 0.0)
                fold_metrics.append({"f1": m.f1 or 0.0, "accuracy": m.accuracy or 0.0})
            else:
                m = Evaluator.evaluate_regression(y_fold_val, y_pred)
                rmse_scores.append(m.rmse or float('inf'))
                fold_metrics.append({"rmse": m.rmse or float('inf')})
        else:
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state) if "classification" in task_type else KFold(n_splits=5, shuffle=True, random_state=self.random_state)
            
            for fold, (train_idx, val_idx) in enumerate(cv.split(X_train, y_train)):
                X_fold_train, X_fold_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
                y_fold_train, y_fold_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
                
                X_fold_train_res, y_fold_train_res = self._apply_resampling(X_fold_train, y_fold_train, task_type)
                
                model = model_class(**params)
                model.fit(X_fold_train_res, y_fold_train_res)
                y_pred = model.predict(X_fold_val)
                
                if "classification" in task_type:
                    y_prob = model.predict_proba(X_fold_val)[:, 1] if is_binary else model.predict_proba(X_fold_val)
                    m = Evaluator.evaluate_classification(y_fold_val, y_pred, y_prob, is_binary)
                    f1_scores.append(m.f1 or 0.0)
                    acc_scores.append(m.accuracy or 0.0)
                    fold_metrics.append({"f1": m.f1 or 0.0, "accuracy": m.accuracy or 0.0})
                else:
                    m = Evaluator.evaluate_regression(y_fold_val, y_pred)
                    rmse_scores.append(m.rmse or float('inf'))
                    fold_metrics.append({"rmse": m.rmse or float('inf')})
                    
        if "classification" in task_type:
            mean_metrics = {
                "f1": float(np.mean(f1_scores)),
                "accuracy": float(np.mean(acc_scores))
            }
            return mean_metrics, fold_metrics
        else:
            mean_metrics = {
                "rmse": float(np.mean(rmse_scores))
            }
            return mean_metrics, fold_metrics

    def prepare_data(self, df: pl.DataFrame, target_col: str, task_type: str, leakage_report: dict = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, LabelEncoder, str]:
        df = df.filter(pl.col(target_col).is_not_null())
        df_pd = df.to_pandas()
        X = df_pd.drop(columns=[target_col])
        y = df_pd[target_col]
        
        le = None
        if "classification" in task_type:
            le = LabelEncoder()
            y = pd.Series(le.fit_transform(y))
            
        split_strategy = "stratified split"
        if leakage_report:
            split_strategy = leakage_report.get("split_recommendation", {}).get("recommended_validation_strategy", "stratified split")
            
        if split_strategy == "time split":
            import re
            reason = leakage_report.get("split_recommendation", {}).get("reason", "")
            match = re.search(r'\((.*?)\)', reason)
            temporal_col = match.group(1) if match else None
            if temporal_col and temporal_col in X.columns:
                df_pd = df_pd.sort_values(by=temporal_col)
                X = df_pd.drop(columns=[target_col])
                y = df_pd[target_col]
                if "classification" in task_type:
                    y = pd.Series(le.transform(y))
                # 80% train, 10% thresh, 10% test
                s1 = int(len(X) * 0.8)
                s2 = int(len(X) * 0.9)
                X_train, X_val_thresh, X_test = X.iloc[:s1], X.iloc[s1:s2], X.iloc[s2:]
                y_train, y_val_thresh, y_test = y.iloc[:s1], y.iloc[s1:s2], y.iloc[s2:]
            else:
                X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.1, random_state=self.random_state, stratify=y if "classification" in task_type else None)
                X_train, X_val_thresh, y_train, y_val_thresh = train_test_split(X_temp, y_temp, test_size=0.1111, random_state=self.random_state, stratify=y_temp if "classification" in task_type else None)
        else:
            X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.1, random_state=self.random_state, stratify=y if "classification" in task_type else None)
            X_train, X_val_thresh, y_train, y_val_thresh = train_test_split(X_temp, y_temp, test_size=0.1111, random_state=self.random_state, stratify=y_temp if "classification" in task_type else None)
            
        return X_train, X_val_thresh, X_test, y_train, y_val_thresh, y_test, le, split_strategy

    def train_and_evaluate(self, df: pl.DataFrame, target_col: str, task_type: str, leakage_report: dict = None) -> List[ModelResult]:
        X_train, X_val_thresh, X_test, y_train, y_val_thresh, y_test, le, split_strategy = self.prepare_data(df, target_col, task_type, leakage_report)
        
        results = []
        is_binary = task_type == "binary_classification"
        from app.ml.evaluator import Evaluator
        
        # --- LightGBM ---
        start_time = time.time()
        try:
            params = {"random_state": self.random_state, "n_jobs": -1}
            model_class = lgb.LGBMClassifier if "classification" in task_type else lgb.LGBMRegressor
            
            mean_metrics, folds_history = self._evaluate_model_cv(model_class, params, X_train, y_train, task_type, split_strategy, is_binary)
            
            X_train_res, y_train_res = self._apply_resampling(X_train, y_train, task_type)
            
            model_lgb = model_class(**params)
            model_lgb.fit(X_train_res, y_train_res)
            
            best_thresh, f1_at_05, best_f1 = self._tune_threshold(model_lgb, X_val_thresh, y_val_thresh, is_binary)
            
            y_prob = model_lgb.predict_proba(X_test)[:, 1] if is_binary else None
            if is_binary:
                y_pred = (y_prob >= best_thresh).astype(int)
            else:
                y_pred = model_lgb.predict(X_test)
                
            if "classification" in task_type:
                final_metrics = Evaluator.evaluate_classification(y_test, y_pred, y_prob, is_binary)
                final_metrics.f1 = mean_metrics.get("f1")
                final_metrics.accuracy = mean_metrics.get("accuracy")
            else:
                final_metrics = Evaluator.evaluate_regression(y_test, y_pred)
                final_metrics.rmse = mean_metrics.get("rmse")
                
            res = ModelResult(
                model_name="LightGBM",
                metrics=final_metrics,
                training_time_seconds=time.time() - start_time,
                best_threshold=best_thresh,
                f1_at_default=f1_at_05 if is_binary else None,
                f1_at_best_threshold=best_f1 if is_binary else None,
                fold_metrics=folds_history,
                hyperparameters=params
            )
            res._model_artifact = model_lgb
            results.append(res)
            
        except Exception as e:
            results.append(ModelResult(model_name="LightGBM", metrics=ModelMetrics(), training_time_seconds=time.time()-start_time, status="failed", error_message=str(e)))

        # --- XGBoost ---
        start_time = time.time()
        try:
            params = {"random_state": self.random_state, "n_jobs": -1}
            if "classification" in task_type:
                params["objective"] = "binary:logistic" if is_binary else "multi:softprob"
            model_class = xgb.XGBClassifier if "classification" in task_type else xgb.XGBRegressor
            
            mean_metrics, folds_history = self._evaluate_model_cv(model_class, params, X_train, y_train, task_type, split_strategy, is_binary)
            
            X_train_res, y_train_res = self._apply_resampling(X_train, y_train, task_type)
            
            model_xgb = model_class(**params)
            model_xgb.fit(X_train_res, y_train_res)
            
            best_thresh, f1_at_05, best_f1 = self._tune_threshold(model_xgb, X_val_thresh, y_val_thresh, is_binary)
            
            y_prob = model_xgb.predict_proba(X_test)[:, 1] if is_binary else None
            if is_binary:
                y_pred = (y_prob >= best_thresh).astype(int)
            else:
                y_pred = model_xgb.predict(X_test)
                
            if "classification" in task_type:
                final_metrics = Evaluator.evaluate_classification(y_test, y_pred, y_prob, is_binary)
                final_metrics.f1 = mean_metrics.get("f1")
                final_metrics.accuracy = mean_metrics.get("accuracy")
            else:
                final_metrics = Evaluator.evaluate_regression(y_test, y_pred)
                final_metrics.rmse = mean_metrics.get("rmse")
                
            res = ModelResult(
                model_name="XGBoost",
                metrics=final_metrics,
                training_time_seconds=time.time() - start_time,
                best_threshold=best_thresh,
                f1_at_default=f1_at_05 if is_binary else None,
                f1_at_best_threshold=best_f1 if is_binary else None,
                fold_metrics=folds_history,
                hyperparameters=params
            )
            res._model_artifact = model_xgb
            results.append(res)
            
        except Exception as e:
            results.append(ModelResult(model_name="XGBoost", metrics=ModelMetrics(), training_time_seconds=time.time()-start_time, status="failed", error_message=str(e)))

        return results

    def train_optimized(self, df: pl.DataFrame, target_col: str, task_type: str, n_trials: int = 10, leakage_report: dict = None) -> List[ModelResult]:
        import optuna
        X_train, X_val_thresh, X_test, y_train, y_val_thresh, y_test, le, split_strategy = self.prepare_data(df, target_col, task_type, leakage_report)
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        
        results = []
        is_binary = task_type == "binary_classification"
        from app.ml.evaluator import Evaluator
        is_imbalanced = False
        if "classification" in task_type:
            is_imbalanced, _ = Evaluator.check_class_imbalance(y_train)
            
        # --- LightGBM Optimized ---
        start_time = time.time()
        try:
            def lgb_objective(trial):
                params = {
                    "num_leaves": trial.suggest_int("num_leaves", 20, 100),
                    "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.1, log=True),
                    "max_depth": trial.suggest_int("max_depth", 3, 10),
                    "n_estimators": trial.suggest_int("n_estimators", 50, 300),
                    "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
                    "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                    "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                    "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
                    "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
                    "random_state": self.random_state,
                    "n_jobs": -1
                }
                if is_imbalanced and is_binary:
                    params["scale_pos_weight"] = trial.suggest_float("scale_pos_weight", 1.0, 50.0)
                    
                model_class = lgb.LGBMClassifier if "classification" in task_type else lgb.LGBMRegressor
                mean_metrics, _ = self._evaluate_model_cv(model_class, params, X_train, y_train, task_type, split_strategy, is_binary)
                
                if "classification" in task_type:
                    return mean_metrics["f1"]
                else:
                    return -mean_metrics["rmse"]

            study_lgb = optuna.create_study(direction="maximize")
            study_lgb.optimize(lgb_objective, n_trials=n_trials)
            
            best_params_lgb = study_lgb.best_params
            best_params_lgb["random_state"] = self.random_state
            best_params_lgb["n_jobs"] = -1
            
            X_train_res, y_train_res = self._apply_resampling(X_train, y_train, task_type)
            
            model_class = lgb.LGBMClassifier if "classification" in task_type else lgb.LGBMRegressor
            # Re-evaluate with best params to get folds_history
            _, folds_history = self._evaluate_model_cv(model_class, best_params_lgb, X_train, y_train, task_type, split_strategy, is_binary)
            
            model_lgb = model_class(**best_params_lgb)
            model_lgb.fit(X_train_res, y_train_res)
            
            best_thresh, f1_at_05, best_f1 = self._tune_threshold(model_lgb, X_val_thresh, y_val_thresh, is_binary)
            
            y_prob = model_lgb.predict_proba(X_test)[:, 1] if is_binary else None
            if is_binary:
                y_pred = (y_prob >= best_thresh).astype(int)
            else:
                y_pred = model_lgb.predict(X_test)
                
            if "classification" in task_type:
                final_metrics = Evaluator.evaluate_classification(y_test, y_pred, y_prob, is_binary)
                final_metrics.f1 = study_lgb.best_value
            else:
                final_metrics = Evaluator.evaluate_regression(y_test, y_pred)
                final_metrics.rmse = -study_lgb.best_value
                
            if is_binary:
                self.audit_log.append({
                    "column": "TARGET_COLUMN",
                    "type": "threshold_tuning",
                    "action": f"Threshold tuned to {best_thresh:.4f} (LightGBM Opt)",
                    "reason": "Maximized F1 score on distinct validation slice (X_val_thresh)."
                })
                
            res = ModelResult(
                model_name="LightGBM_Optimized",
                metrics=final_metrics,
                training_time_seconds=time.time() - start_time,
                best_threshold=best_thresh,
                f1_at_default=f1_at_05 if is_binary else None,
                f1_at_best_threshold=best_f1 if is_binary else None,
                fold_metrics=folds_history,
                hyperparameters=best_params_lgb
            )
            res._model_artifact = model_lgb
            results.append(res)
            
        except Exception as e:
            results.append(ModelResult(model_name="LightGBM_Optimized", metrics=ModelMetrics(), training_time_seconds=time.time()-start_time, status="failed", error_message=str(e)))

        # --- XGBoost Optimized ---
        start_time = time.time()
        try:
            def xgb_objective(trial):
                params = {
                    "max_depth": trial.suggest_int("max_depth", 3, 10),
                    "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.1, log=True),
                    "n_estimators": trial.suggest_int("n_estimators", 50, 300),
                    "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
                    "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                    "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                    "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
                    "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
                    "random_state": self.random_state,
                    "n_jobs": -1
                }
                if is_imbalanced and is_binary:
                    params["scale_pos_weight"] = trial.suggest_float("scale_pos_weight", 1.0, 50.0)
                    
                if "classification" in task_type:
                    params["objective"] = "binary:logistic" if is_binary else "multi:softprob"
                    
                model_class = xgb.XGBClassifier if "classification" in task_type else xgb.XGBRegressor
                mean_metrics, _ = self._evaluate_model_cv(model_class, params, X_train, y_train, task_type, split_strategy, is_binary)
                
                if "classification" in task_type:
                    return mean_metrics["f1"]
                else:
                    return -mean_metrics["rmse"]

            study_xgb = optuna.create_study(direction="maximize")
            study_xgb.optimize(xgb_objective, n_trials=n_trials)
            
            best_params_xgb = study_xgb.best_params
            best_params_xgb["random_state"] = self.random_state
            best_params_xgb["n_jobs"] = -1
            if "classification" in task_type:
                best_params_xgb["objective"] = "binary:logistic" if is_binary else "multi:softprob"
            
            print("\n--- XGBoost Optimized Final Fit ---")
            X_train_res, y_train_res = self._apply_resampling(X_train, y_train, task_type)
            
            model_class = xgb.XGBClassifier if "classification" in task_type else xgb.XGBRegressor
            # Re-evaluate with best params to get folds_history
            _, folds_history = self._evaluate_model_cv(model_class, best_params_xgb, X_train, y_train, task_type, split_strategy, is_binary)
            
            model_xgb = model_class(**best_params_xgb)
            model_xgb.fit(X_train_res, y_train_res)
            
            best_thresh, f1_at_05, best_f1 = self._tune_threshold(model_xgb, X_val_thresh, y_val_thresh, is_binary)
            
            y_prob = model_xgb.predict_proba(X_test)[:, 1] if is_binary else None
            if is_binary:
                y_pred = (y_prob >= best_thresh).astype(int)
            else:
                y_pred = model_xgb.predict(X_test)
                
            if "classification" in task_type:
                final_metrics = Evaluator.evaluate_classification(y_test, y_pred, y_prob, is_binary)
                final_metrics.f1 = study_xgb.best_value
            else:
                final_metrics = Evaluator.evaluate_regression(y_test, y_pred)
                final_metrics.rmse = -study_xgb.best_value
                
            if is_binary:
                self.audit_log.append({
                    "column": "TARGET_COLUMN",
                    "type": "threshold_tuning",
                    "action": f"Threshold tuned to {best_thresh:.4f} (XGBoost Opt)",
                    "reason": "Maximized F1 score on distinct validation slice (X_val_thresh)."
                })
                
            res = ModelResult(
                model_name="XGBoost_Optimized",
                metrics=final_metrics,
                training_time_seconds=time.time() - start_time,
                best_threshold=best_thresh,
                f1_at_default=f1_at_05 if is_binary else None,
                f1_at_best_threshold=best_f1 if is_binary else None,
                fold_metrics=folds_history,
                hyperparameters=best_params_xgb
            )
            res._model_artifact = model_xgb
            results.append(res)
            
        except Exception as e:
            results.append(ModelResult(model_name="XGBoost_Optimized", metrics=ModelMetrics(), training_time_seconds=time.time()-start_time, status="failed", error_message=str(e)))

        return results
