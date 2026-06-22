import os
import pytest
import polars as pl
from app.ml.leakage import (
    detect_direct_leakage,
    detect_correlation_leakage,
    detect_temporal_leakage,
    detect_target_derived_features,
    analyze_data_split,
    detect_leakage
)

@pytest.fixture
def clean_data():
    return pl.DataFrame({
        "age": [25, 30, 35, 40, 45],
        "income": [50000, 60000, 70000, 80000, 90000],
        "churn": [0, 1, 0, 1, 0]
    })

@pytest.fixture
def direct_leakage_data():
    return pl.DataFrame({
        "feature1": [1, 2, 3, 4],
        "churn_copy": [0, 1, 0, 1], # Direct leakage
        "churn": [0, 1, 0, 1]
    })

@pytest.fixture
def correlation_leakage_data():
    return pl.DataFrame({
        "feature1": [1.0, 2.0, 3.0, 4.0],
        "highly_corr": [0.0, 0.99, 0.0, 1.01], # Nearly perfect correlation
        "churn": [0.0, 1.0, 0.0, 1.0]
    })

@pytest.fixture
def temporal_leakage_data():
    return pl.DataFrame({
        "age": [25, 30],
        "renewal_date": ["2026-01-01", "2026-02-01"], # Temporal leakage
        "churn": [0, 1]
    })

def test_detect_direct_leakage(direct_leakage_data):
    findings = detect_direct_leakage(direct_leakage_data, "churn")
    assert len(findings) == 1
    assert findings[0].feature == "churn_copy"
    assert findings[0].risk == "Critical"

def test_detect_correlation_leakage(correlation_leakage_data):
    findings = detect_correlation_leakage(correlation_leakage_data, "churn")
    assert len(findings) == 1
    assert findings[0].feature == "highly_corr"
    assert findings[0].risk == "Critical"

def test_detect_temporal_leakage(temporal_leakage_data):
    findings = detect_temporal_leakage(temporal_leakage_data, "churn")
    assert len(findings) == 1
    assert findings[0].feature == "renewal_date"

def test_detect_target_derived_features():
    # 0 variance within group
    df = pl.DataFrame({
        "target_encoded_feature": [10, 20, 10, 20],
        "churn": ["A", "B", "A", "B"]
    })
    findings = detect_target_derived_features(df, "churn")
    assert len(findings) == 1
    assert findings[0].feature == "target_encoded_feature"

def test_analyze_data_split():
    df = pl.DataFrame({"user_id": [1, 1, 2, 2], "val": [10, 20, 30, 40]})
    rec = analyze_data_split(df)
    assert rec.recommended_validation_strategy == "group split"

def test_detect_leakage_end_to_end(tmp_path):
    # Create temporary CSV
    df = pl.DataFrame({
        "age": [25, 30, 35, 40],
        "churn_copy": [0, 1, 0, 1], # Leakage
        "churn": [0, 1, 0, 1]
    })
    
    file_path = str(tmp_path / "test_data.csv")
    df.write_csv(file_path)
    
    report = detect_leakage(file_path, "churn")
    
    assert "risk_score" in report
    assert report["risk_level"] == "Critical"
    assert len(report["findings"]) == 2 # Direct + Correlation because they are identical
    
    finding_features = [f["feature"] for f in report["findings"]]
    assert "churn_copy" in finding_features
