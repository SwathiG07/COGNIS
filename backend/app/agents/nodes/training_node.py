import polars as pl
from app.agents.state import CognisState
from app.ml.trainer import TaskDetector, TrainerService

from starlette.concurrency import run_in_threadpool

def _sync_read_and_train(dataset_path: str, target_column: str, leakage_report: dict) -> tuple[str, dict, list, list]:
    if dataset_path.endswith('.csv'):
        df = pl.read_csv(dataset_path, infer_schema_length=10000, ignore_errors=True)
    else:
        df = pl.read_parquet(dataset_path)
        
    task_detection = TaskDetector.detect_task(df, target_column)
    trainer = TrainerService()
    results = trainer.train_and_evaluate(df, target_column, task_detection.task_type, leakage_report)
    
    return task_detection.task_type, task_detection.model_dump(), results, trainer.audit_log

async def training_node(state: CognisState) -> CognisState:
    """
    Executes the baseline training step.
    Determines task type and trains candidate models on the preprocessed baseline.
    """
    print(f"--- TRAINING NODE: Baseline Training for {state['training_ready_path']} ---")
    
    if state["pipeline_status"] == "failed":
        return state
        
    try:
        task_type, _, results, audit_log = await run_in_threadpool(
            _sync_read_and_train, 
            state["training_ready_path"], 
            state["target_column"],
            state.get("leakage_report")
        )
        
        state["task_type"] = task_type
        
        state["events"].append({
            "type": "BASELINE_TRAINING_COMPLETED",
            "payload": {"task_type": task_type, "audit_log": audit_log}
        })
        
        state["baseline_results"] = {r.model_name: r for r in results}
        
    except Exception as e:
        state["errors"].append(str(e))
        state["pipeline_status"] = "failed"
        
    return state
