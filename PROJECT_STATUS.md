# COGNIS: Project Status (v1)

This document summarizes the state of the Cognis Autonomous Data Science OS as of v1 delivery, following a comprehensive full-stack architecture and ML stability audit.

## 1. Verified and Implemented Features

The following architectural, data leakage, and feature engineering gaps have been fully resolved and verified end-to-end:

*   **Check #1 (Data Leakage - Profiler/Target):** Fixed. The target column is explicitly excluded from standard profiling; the leakage check runs in complete isolation using a dedicated `detect_leakage` function.
*   **Check #2 (Data Leakage - SMOTE/Resampling):** Fixed. Resampling with `imblearn.SMOTE` was removed from the global preprocessor and is now securely deferred until *after* the cross-validation splits in `trainer.py`'s `_evaluate_model_cv`.
*   **Check #3 (Data Leakage - Global Scaler):** Fixed. Feature scaling (`RobustScaler`) is now embedded in `sklearn.pipeline.Pipeline` objects to ensure it strictly fits on training folds only.
*   **Check #4 (Data Quality - Malformed Strings/Dates):** Fixed. `CognisPreprocessor` and `profiler.py` now explicitly strip whitespace and normalize casing for categorical columns, and coerce malformed date strings safely to missing values.
*   **Check #5 (Feature Engineering - Date Extraction):** Fixed. `feature_engineer.py` actively extracts day, month, hour, and `is_weekend` flags from valid datetime columns.
*   **Check #6 (Feature Engineering - Multicollinearity):** Fixed. `feature_engineer.py` drops highly correlated numerical features (threshold > 0.95) to prevent instability in linear/distance-based operations.
*   **Check #7 (ML Stability - Scaling Epochs for SMOTE):** Fixed. Epoch timestamps (in the billions) are aggressively scaled down (divided by 1e9) before SMOTE executes, preventing distance-based resampling calculations from being severely skewed by the raw timestamp scale.
*   **Check #8 (ML Stability - Threshold Tuning):** Fixed. Model thresholds are now tuned using a precision-recall curve scan directly on out-of-fold validation probabilities, heavily improving F1 scores under severe class imbalance.
*   **Check #9 (ML Selection - F1 Optimization):** Fixed. The `evaluator.py` node selects the winning model based on threshold-adjusted F1 scores rather than raw accuracy.
*   **Check #10 (LLM Implementation - AI Consultation/Summary):** Fixed. Removed mocked placeholder classes; actual LLM orchestration runs live via LangGraph and Google Gemini.
*   **Check #12 (Reproducibility):** Fixed. A lightweight reproducibility manifest was implemented on top of `ModelRegistryMetadata` and SQLite. Every pipeline run tracks the `dataset_hash` of the uploaded file, a fixed `random_seed`, tuned hyperparameters, and paths to serialized joblib model objects. This data is retrievable instantly via a `run-manifest` API endpoint. We also verified that identical file uploads produce identical hashes, and different file uploads produce distinct hashes.
*   **Check #13 (Compliance - Bias/Fairness Flagging):** Fixed. A case-insensitive scanner successfully flags protected attributes (e.g. race, gender, age) early in the pipeline and visually surfaces warnings in the Executive Summary dashboard.
*   **Check #14 (Pipeline Error Masking):** Fixed. A critical bug in downstream nodes (Explainer, Executive Summary) previously masked failures by overriding `state["pipeline_status"] = "failed"` or blindly setting it to `completed`. These nodes now gracefully downgrade to a `partial_success` status, ensuring core model training is preserved while accurately reporting which reporting features are unavailable.

## 2. Completed Application Capabilities

*   **CSV Dataset Upload API & UI**: Users can upload `.csv` and `.parquet` datasets through a streamlined drag-and-drop landing page, which automatically dispatches the LangGraph pipeline via FastAPI `BackgroundTasks`.
*   **Live Dashboard Polling**: The frontend safely coordinates Live SSE Streaming (for real-time pipeline visualization) and transitions seamlessly into React Query-driven polling logic.
*   **Network-Optimized UI**: Results-dependent endpoints (`useBestModel`, `useFeatureImportance`, etc.) are heavily gated and do not poll the server while the pipeline is in a `running` or `failed` state, preventing 404 noise and backend strain. 
*   **Error Handling**: If a background pipeline errors, the UI correctly catches the `failed` status and provides clear visual feedback instead of hanging indefinitely.

## 3. Automated Test Suite (Regression Defense)

To ensure the bug fixes for data leakage, SMOTE timing, epoch scaling, and bias flagging do not regress in future updates, the pipeline is safeguarded by an automated pytest suite.

*   **Location:** `backend/tests/test_pipeline_regression.py`
*   **Coverage:** Dynamically generates a synthetic 3,000-row dataset at runtime with edge-case injections (multicollinearity, class imbalance, malformed dates, protected attributes) and runs a full end-to-end integration test against the FastAPI endpoints.
*   **Execution:** Run locally on-demand via `uv run pytest tests/` or integrate into CI/CD pipelines.

## 4. Deliberately Deferred (Scoped Out of v1)

*   **Check #11 (Drift Monitoring):** Integration with tools like Evidently AI to detect model decay in production was scoped out of the initial V1 release. This should be treated as a v2 feature.

## 5. Known Constraints

*   **LLM Tier Limitation:** The current Google Cloud Gemini API key tier is configured to use the `gemini-flash-lite-latest` model. In future iterations (or with a premium tier API key), this can be upgraded to a more capable reasoning model (e.g. `gemini-pro`) to further enrich the generated Executive Summary and Consultation outputs.
*   **Database Schema Migrations:** There is currently no migration framework (like Alembic) implemented for SQLite schema changes. Altering DB models requires manual SQL intervention or dropping the test databases entirely. This gap must be addressed before running the backend against production data.
