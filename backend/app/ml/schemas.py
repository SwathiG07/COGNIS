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
