import pytest
import numpy as np
from app.ml.evaluator import Evaluator

def test_evaluate_binary_classification():
    y_true = [0, 1, 0, 1]
    y_pred = [0, 1, 0, 0]
    y_prob = [0.1, 0.9, 0.2, 0.4]
    
    metrics = Evaluator.evaluate_classification(y_true, y_pred, y_prob, is_binary=True)
    assert metrics.accuracy == 0.75
    assert metrics.roc_auc is not None

def test_evaluate_regression():
    y_true = [10, 20, 30]
    y_pred = [10, 22, 28]
    
    metrics = Evaluator.evaluate_regression(y_true, y_pred)
    assert metrics.mae == (0 + 2 + 2) / 3
    assert metrics.rmse > 0
    assert metrics.r2 is not None
