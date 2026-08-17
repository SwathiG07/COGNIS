import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    mean_absolute_error, mean_squared_error, r2_score
)
from app.ml.schemas import ModelMetrics

class Evaluator:
    @staticmethod
    def check_class_imbalance(y, threshold: float = 0.6) -> tuple[bool, float]:
        """Returns (is_imbalanced, ratio) for classification targets."""
        import pandas as pd
        if not isinstance(y, pd.Series):
            y = pd.Series(y)
            
        counts = y.value_counts()
        if len(counts) == 0:
            return False, 1.0
            
        min_count = counts.min()
        max_count = counts.max()
        ratio = min_count / max_count if max_count > 0 else 1.0
        return (ratio < threshold), ratio

    @staticmethod
    def evaluate_classification(y_true, y_pred, y_prob=None, is_binary=True) -> ModelMetrics:
        metrics = ModelMetrics()
        metrics.accuracy = accuracy_score(y_true, y_pred)
        
        avg_method = "binary" if is_binary else "macro"
        
        metrics.precision = precision_score(y_true, y_pred, average=avg_method, zero_division=0)
        metrics.recall = recall_score(y_true, y_pred, average=avg_method, zero_division=0)
        metrics.f1 = f1_score(y_true, y_pred, average=avg_method, zero_division=0)
        
        if y_prob is not None:
            try:
                if is_binary:
                    metrics.roc_auc = roc_auc_score(y_true, y_prob)
                else:
                    metrics.roc_auc = roc_auc_score(y_true, y_prob, multi_class="ovr")
            except Exception:
                pass # E.g., only one class present in y_true
                
        return metrics

    @staticmethod
    def evaluate_regression(y_true, y_pred) -> ModelMetrics:
        metrics = ModelMetrics()
        metrics.mae = mean_absolute_error(y_true, y_pred)
        metrics.rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        metrics.r2 = r2_score(y_true, y_pred)
        return metrics
