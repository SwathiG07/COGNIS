import polars as pl
from app.agents.state import CognisState
from app.ml.trainer import TaskDetector, TrainerService

from starlette.concurrency import run_in_threadpool

def _sync_read_and_train(dataset_path: str, target_column: str) -> tuple[str, dict, list]:
    if dataset_path.endswith('.csv'):
        df = pl.read_csv(dataset_path, infer_schema_length=10000, ignore_errors=True)
    else:
        df = pl.read_parquet(dataset_path)
        
    task_detection = TaskDetector.detect_task(df, target_column)
    trainer = TrainerService()
    results = trainer.train_and_evaluate(df, target_column, task_detection.task_type)
    
    return task_detection.task_type, task_detection.model_dump(), results

async def training_node(state: CognisState) -> CognisState:
    """
    Executes the training step.
    Determines task type and trains candidate models.
    """
    print(f"--- TRAINING NODE: Training models for {state['dataset_path']} ---")
    
    if state["pipeline_status"] == "failed":
        return state
        
    try:
        task_type, _, results = await run_in_threadpool(
            _sync_read_and_train, 
            state["dataset_path"], 
            state["target_column"]
        )
        
        state["task_type"] = task_type
        
        state["events"].append({
            "type": "TRAINING_STARTED",
            "payload": {"task_type": task_type}
        })
        
        state["model_results"] = {r.model_name: r for r in results}
        
    except Exception as e:
        state["errors"].append(str(e))
        state["pipeline_status"] = "failed"
        
    return state
