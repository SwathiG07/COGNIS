import operator
from typing import Annotated, Dict, Any, List, Optional
from typing_extensions import TypedDict
from datetime import datetime

class CognisState(TypedDict):
    # Core Identity
    project_id: str
    dataset_id: str
    dataset_path: str
    target_column: str
    
    # Reports
    profile_report: Optional[Dict[str, Any]]
    leakage_report: Optional[Dict[str, Any]]
    consultation_report: Optional[Dict[str, Any]]
    evaluation_report: Optional[Dict[str, Any]]
    explainability_report: Optional[Dict[str, Any]]
    executive_summary: Optional[Dict[str, Any]]
    
    # ML State
    task_type: Optional[str]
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

def create_initial_state(project_id: str, dataset_id: str, dataset_path: str, target_column: str) -> CognisState:
    now = datetime.utcnow()
    return {
        "project_id": project_id,
        "dataset_id": dataset_id,
        "dataset_path": dataset_path,
        "target_column": target_column,
        "profile_report": None,
        "leakage_report": None,
        "consultation_report": None,
        "evaluation_report": None,
        "explainability_report": None,
        "executive_summary": None,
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
