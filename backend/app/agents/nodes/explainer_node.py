import polars as pl
from app.agents.state import CognisState
from app.ml.explainer import Explainer
from app.ml.model_registry import ModelRegistry

from starlette.concurrency import run_in_threadpool

def _sync_read_and_explain(dataset_path: str, model, target_column: str, task_type: str) -> dict:
    if dataset_path.endswith('.csv'):
        df = pl.read_csv(dataset_path, infer_schema_length=10000, ignore_errors=True)
    else:
        df = pl.read_parquet(dataset_path)
        
    return Explainer.generate_explanation(
        model=model,
        df=df,
        target_col=target_column,
        task_type=task_type
    )

async def explainer_node(state: CognisState) -> CognisState:
    """
    Executes the explainability step.
    Loads the best model and generates SHAP values.
    """
    print(f"--- EXPLAINER NODE: Generating SHAP values ---")
    
    if state["pipeline_status"] == "failed" or not state.get("best_model"):
        return state
        
    try:
        best_model_meta = state["best_model"]
        registry_path = best_model_meta.get("registry_path")
        
        if not registry_path:
            raise ValueError("Best model has no registry path.")
            
        # load_model uses disk IO, better in threadpool too but it's small.
        model, _ = await run_in_threadpool(ModelRegistry.load_model, registry_path)
        
        # Route the correct dataset to the explainer
        is_optimized = "Optimized" in best_model_meta["model_name"]
        dataset_path = state["optimized_ready_path"] if is_optimized else state["training_ready_path"]
        
        report = await run_in_threadpool(
            _sync_read_and_explain,
            dataset_path,
            model,
            state["target_column"],
            state["task_type"]
        )
        
        if "error" in report:
            state["errors"].append(report["error"])
            # Explainer failure shouldn't fail the whole pipeline, just log it.
        else:
            state["explainability_report"] = report
            state["events"].append({
                "type": "EXPLAINABILITY_COMPLETED",
                "payload": {"top_feature": report["global_importance"][0]["feature"] if report.get("global_importance") else None}
            })
            
    except Exception as e:
        state["errors"].append(f"Explainer error: {str(e)}")
        # Non-fatal error, downgrade status to partial_success if it was completed
        if state.get("pipeline_status") == "completed":
            state["pipeline_status"] = "partial_success"
        
    return state
