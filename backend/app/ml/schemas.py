from typing import Dict, Any, Optional
from pydantic import BaseModel

class TaskDetectionResult(BaseModel):
    task_type: str  # "binary_classification", "multi_class_classification", "regression"
    reason: str

class ModelMetrics(BaseModel):
    # Classification
    accuracy: Optional[float] = None
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1: Optional[float] = None
    roc_auc: Optional[float] = None
    
    # Regression
    mae: Optional[float] = None
    rmse: Optional[float] = None
    r2: Optional[float] = None

class ModelResult(BaseModel):
    model_name: str
    metrics: ModelMetrics
    training_time_seconds: float
    rank: Optional[int] = None
    best_threshold: Optional[float] = 0.5
    f1_at_default: Optional[float] = None
    f1_at_best_threshold: Optional[float] = None
    fold_metrics: Optional[list[Dict[str, float]]] = None
    hyperparameters: Optional[Dict[str, Any]] = None
    status: str = "success"  # success, failed
    error_message: Optional[str] = None
    registry_path: Optional[str] = None

class ModelRegistryMetadata(BaseModel):
    project_id: str
    dataset_id: str
    run_id: str
    model_name: str
    task_type: str
    target_column: str
    metrics: Dict[str, float]
    version: str
    timestamp: str
    best_threshold: Optional[float] = 0.5
    training_schema: Optional[Dict[str, str]] = None
    dataset_hash: Optional[str] = None
    random_seed: int = 42
    hyperparameters: Optional[Dict[str, Any]] = None
    fold_metrics: Optional[list[Dict[str, float]]] = None
    f1_at_default: Optional[float] = None
    f1_at_best_threshold: Optional[float] = None
    model_artifact_path: Optional[str] = None
    preprocessor_artifact_path: Optional[str] = None
