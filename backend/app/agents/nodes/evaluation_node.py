import polars as pl
from datetime import datetime, UTC
from app.agents.state import CognisState
from app.ml.model_registry import ModelRegistry
from app.ml.schemas import ModelRegistryMetadata

async def evaluation_node(state: CognisState) -> CognisState:
    """
    Executes the evaluation step.
    Compares baseline and optimized models, ranks them, selects the best, and registers it.
    """
    print(f"--- EVALUATION NODE: Ranking models ---")
    
    if state["pipeline_status"] == "failed":
        return state
        
    try:
        baseline_results = list(state.get("baseline_results", {}).values())
        optimized_results = list(state.get("optimized_results", {}).values())
        all_results = baseline_results + optimized_results
        
        successful_results = [r for r in all_results if r.status == "success"]
        
        if not successful_results:
            raise ValueError("All models failed to train.")
            
        is_classification = "classification" in state["task_type"]
        primary_metric = "rmse"
        
        if is_classification:
            # Check for imbalance to decide between F1 and Accuracy
            from app.ml.evaluator import Evaluator
            import pandas as pd
            
            df_pd = pd.read_csv(state["training_ready_path"], usecols=[state["target_column"]])
            is_imbalanced, _ = Evaluator.check_class_imbalance(df_pd[state["target_column"]])
            
            if is_imbalanced:
                primary_metric = "f1"
                successful_results.sort(key=lambda r: r.metrics.f1 or 0.0, reverse=True)
            else:
                primary_metric = "accuracy"
                successful_results.sort(key=lambda r: r.metrics.accuracy or 0.0, reverse=True)
        else:
            primary_metric = "rmse"
            successful_results.sort(key=lambda r: r.metrics.rmse or float('inf'))
            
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
        failed_results = [r for r in all_results if r.status == "failed"]
        for r in failed_results:
            leaderboard.append(r.model_dump())
            
        # Register best model
        version = ModelRegistry.get_next_version(state["project_id"], best_model_result.model_name)
        metrics_dict = best_model_result.metrics.model_dump(exclude_none=True)
        
        # Build training schema from original dataset
        import pandas as pd
        df_orig = pd.read_csv(state["dataset_path"], nrows=10) # just need dtypes
        training_schema = {}
        for col, dtype in df_orig.dtypes.items():
            if col != state["target_column"]:
                training_schema[col] = str(dtype)
        
        metadata = ModelRegistryMetadata(
            project_id=state["project_id"],
            dataset_id=state.get("dataset_id", "local_test"),
            run_id=state.get("run_id", "unknown"),
            model_name=best_model_result.model_name,
            task_type=state["task_type"],
            target_column=state["target_column"],
            metrics=metrics_dict,
            version=version,
            timestamp=datetime.now(UTC).isoformat(),
            best_threshold=best_model_result.best_threshold,
            training_schema=training_schema,
            dataset_hash=state.get("dataset_hash"),
            random_seed=42,
            hyperparameters=best_model_result.hyperparameters,
            fold_metrics=best_model_result.fold_metrics,
            f1_at_default=best_model_result.f1_at_default,
            f1_at_best_threshold=best_model_result.f1_at_best_threshold
        )
        
        registry_path = ModelRegistry.save_model(best_model_obj, metadata, state.get("preprocessor_obj"))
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
        # INVARIANT: pipeline_status = "completed" is ONLY set here if evaluation strictly succeeds.
        # If evaluation fails, it drops to the except block and sets "failed", blocking "partial_success".
        state["pipeline_status"] = "completed"
        
    except Exception as e:
        state["errors"].append(str(e))
        state["pipeline_status"] = "failed"
        
    return state
