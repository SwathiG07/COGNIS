import pytest
import polars as pl
from app.ml.trainer import TaskDetector, TrainerService

def test_task_detection_binary():
    df = pl.DataFrame({
        "feature": [1, 2, 3, 4],
        "target": ["Yes", "No", "Yes", "No"]
    })
    res = TaskDetector.detect_task(df, "target")
    assert res.task_type == "binary_classification"

def test_task_detection_regression():
    df = pl.DataFrame({
        "feature": [1, 2, 3, 4],
        "target": [10.5, 20.1, 15.3, 18.2]
    })
    res = TaskDetector.detect_task(df, "target")
    assert res.task_type == "regression"

def test_trainer_service_regression():
    df = pl.DataFrame({
        "f1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
        "target": [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    })
    trainer = TrainerService()
    results = trainer.train_and_evaluate(df, "target", "regression")
    
    assert len(results) == 2
    for r in results:
        assert r.status == "success"
        assert r.metrics.rmse is not None
        assert r._model_artifact is not None
