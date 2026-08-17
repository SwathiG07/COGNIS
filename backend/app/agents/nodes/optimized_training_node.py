import polars as pl
from app.agents.state import CognisState
from app.ml.trainer import TaskDetector, TrainerService
from starlette.concurrency import run_in_threadpool

def _sync_read_and_optimize(dataset_path: str, target_column: str, task_type: str, leakage_report: dict) -> tuple[list, list]:
    if dataset_path.endswith('.csv'):
        df = pl.read_csv(dataset_path, infer_schema_length=10000, ignore_errors=True)
    else:
        df = pl.read_parquet(dataset_path)
        
    trainer = TrainerService()
    results = trainer.train_optimized(df, target_column, task_type, n_trials=10, leakage_report=leakage_report) 
    
    return results, trainer.audit_log

async def optimized_training_node(state: CognisState) -> CognisState:
    """
    Executes the Optimized Training step via Optuna.
    Runs on the feature-engineered dataset.
    """
    if state.get("pipeline_status") == "failed":
        return state
        
    print(f"--- OPTIMIZED TRAINING NODE: Tuning models for {state.get('optimized_ready_path')} ---")
        
    try:
        results, audit_log = await run_in_threadpool(
            _sync_read_and_optimize, 
            state["optimized_ready_path"], 
            state["target_column"],
            state["task_type"],
            state.get("leakage_report")
        )
        
        state["events"].append({
            "type": "OPTIMIZED_TRAINING_COMPLETED",
            "payload": {"task_type": state["task_type"], "audit_log": audit_log}
        })
        
        state["optimized_results"] = {r.model_name: r for r in results}
        
    except Exception as e:
        state["errors"].append(str(e))
        state["pipeline_status"] = "failed"
        
    return state
