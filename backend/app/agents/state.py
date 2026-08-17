import operator
from typing import Annotated, Dict, Any, List, Optional
from typing_extensions import TypedDict
from datetime import datetime

class CognisState(TypedDict):
    # Core Identity
    project_id: str
    dataset_id: str
    dataset_path: str
    dataset_hash: Optional[str]
    target_column: str
    
    # Reports
    profile_report: Optional[Dict[str, Any]]
    leakage_report: Optional[Dict[str, Any]]
    consultation_report: Optional[Dict[str, Any]]
    evaluation_report: Optional[Dict[str, Any]]
    explainability_report: Optional[Dict[str, Any]]
    executive_summary: Optional[Dict[str, Any]]
    
    # Preprocessing
    training_ready_path: Optional[str]
    preprocessing_audit: Optional[Dict[str, Any]]
    preprocessor_obj: Optional[Any]
    optimized_ready_path: Optional[str]
    feature_engineering_audit: Optional[List[Dict[str, Any]]]
    
    # ML State
    task_type: Optional[str]
    baseline_results: Optional[Dict[str, Any]]
    optimized_results: Optional[Dict[str, Any]]
    model_results: Optional[Dict[str, Any]]
    leaderboard: Optional[List[Dict[str, Any]]]
    best_model: Optional[Dict[str, Any]]
    
    # Execution State
    events: Annotated[List[Dict[str, Any]], operator.add]
    errors: Annotated[List[str], operator.add]
    pipeline_status: str # "running", "completed", "failed"
    
    # Timestamps
    created_at: datetime
    updated_at: datetime

def create_initial_state(project_id: str, dataset_id: str, dataset_path: str, dataset_hash: Optional[str], target_column: str) -> CognisState:
    now = datetime.utcnow()
    return {
        "project_id": project_id,
        "dataset_id": dataset_id,
        "dataset_path": dataset_path,
        "dataset_hash": dataset_hash,
        "target_column": target_column,
        "profile_report": None,
        "leakage_report": None,
        "consultation_report": None,
        "evaluation_report": None,
        "explainability_report": None,
        "executive_summary": None,
        "training_ready_path": None,
        "preprocessing_audit": None,
        "preprocessor_obj": None,
        "task_type": None,
        "model_results": None,
        "leaderboard": None,
        "best_model": None,
        "events": [],
        "errors": [],
        "pipeline_status": "running",
        "created_at": now,
        "updated_at": now
    }
