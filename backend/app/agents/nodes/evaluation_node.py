from datetime import datetime, UTC
from app.agents.state import CognisState
from app.ml.model_registry import ModelRegistry
from app.ml.schemas import ModelRegistryMetadata

async def evaluation_node(state: CognisState) -> CognisState:
    """
    Executes the evaluation step.
    Compares models, ranks them, selects the best, and registers it.
    """
    print(f"--- EVALUATION NODE: Ranking models ---")
    
    if state["pipeline_status"] == "failed" or not state.get("model_results"):
        return state
        
    try:
        results = list(state["model_results"].values())
        successful_results = [r for r in results if r.status == "success"]
        
        if not successful_results:
            raise ValueError("All models failed to train.")
            
        # Sort to determine rank
        is_classification = "classification" in state["task_type"]
        if is_classification:
            # Sort by ROC AUC if available, else accuracy (descending)
            successful_results.sort(key=lambda r: r.metrics.roc_auc or r.metrics.accuracy or 0.0, reverse=True)
            primary_metric = "roc_auc"
        else:
            # Sort by RMSE (ascending)
            successful_results.sort(key=lambda r: r.metrics.rmse or float('inf'))
            primary_metric = "rmse"
            
        # Assign ranks
        leaderboard = []
        best_model_obj = None
        best_model_result = None
        
        for i, result in enumerate(successful_results):
            result.rank = i + 1
            if i == 0:
                best_model_obj = result._model_artifact
                best_model_result = result
            
            # Serialize for state/db
            leaderboard.append(result.model_dump(exclude={"_model_artifact"}))
            
        # Add failed models to bottom of leaderboard
        failed_results = [r for r in results if r.status == "failed"]
        for r in failed_results:
            leaderboard.append(r.model_dump())
            
        # Register best model
        version = ModelRegistry.get_next_version(state["project_id"], best_model_result.model_name)
        
        metrics_dict = best_model_result.metrics.model_dump(exclude_none=True)
        
        metadata = ModelRegistryMetadata(
            project_id=state["project_id"],
            dataset_id=state["dataset_id"],
            run_id=state.get("run_id", "unknown"), # Pipeline run ID
            model_name=best_model_result.model_name,
            task_type=state["task_type"],
            target_column=state["target_column"],
            metrics=metrics_dict,
            version=version,
            timestamp=datetime.now(UTC).isoformat()
        )
        
        registry_path = ModelRegistry.save_model(best_model_obj, metadata)
        best_model_result.registry_path = registry_path
        
        # Update State
        state["leaderboard"] = leaderboard
        
        best_model_dict = best_model_result.model_dump(exclude={"_model_artifact"})
        best_model_dict["registry_path"] = registry_path
        state["best_model"] = best_model_dict
        
        state["events"].append({
            "type": "EVALUATION_COMPLETED",
            "payload": {
                "best_model": best_model_result.model_name,
                "primary_metric": primary_metric,
                "metric_value": metrics_dict.get(primary_metric)
            }
        })
        state["pipeline_status"] = "completed"
        
    except Exception as e:
        state["errors"].append(str(e))
        state["pipeline_status"] = "failed"
        
    return state
