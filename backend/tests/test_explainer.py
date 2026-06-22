import pytest
from app.ml.explainer import ExplainabilityReport

def test_explainability_report_schema():
    # Test that the pydantic model initializes correctly.
    report = ExplainabilityReport(
        global_importance=[{"feature": "f1", "importance": 0.5}],
        top_positive_drivers=[{"feature": "f1", "importance": 0.5}],
        top_negative_drivers=[{"feature": "f2", "importance": -0.3}],
        sample_explanations=[{
            "sample_index": 0,
            "actual_value": 1.0,
            "predicted_value": 0.9,
            "top_pushing_up": [{"feature": "f1", "importance": 0.4}],
            "top_pushing_down": [{"feature": "f2", "importance": -0.1}]
        }]
    )
    assert report.global_importance[0].feature == "f1"
    assert len(report.sample_explanations) == 1
