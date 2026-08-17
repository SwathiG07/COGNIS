from app.agents.state import CognisState
from app.agents.manager import ManagerService

async def executive_summary_node(state: CognisState) -> CognisState:
    """
    Executes the Executive Summary step.
    Synthesizes all reports into a business-level summary.
    """
    print(f"--- EXECUTIVE SUMMARY NODE: Synthesizing results ---")
    
    if state["pipeline_status"] == "failed":
        return state
        
    manager = ManagerService()
    
    try:
        optimized_metrics = state["best_model"].get("metrics", {}) if state.get("best_model") else {}
        
        # Extract the baseline model corresponding to the winning model's architecture
        # e.g., if XGBoost_Optimized won, extract XGBoost baseline
        winning_arch = state["best_model"].get("model_name", "").replace("_Optimized", "")
        
        baseline_metrics = {}
        if isinstance(state.get("baseline_results"), dict):
            b_res = state["baseline_results"].get(winning_arch)
            if not b_res:
                # Fallback to the first baseline if name mangling didn't work
                baseline_vals = list(state["baseline_results"].values())
                b_res = baseline_vals[0] if baseline_vals else None
            
            if b_res:
                if isinstance(b_res, dict):
                    baseline_metrics = b_res.get("metrics", {})
                else:
                    baseline_metrics = b_res.metrics.model_dump() if hasattr(b_res, "metrics") and b_res.metrics else {}
            
        preprocessing_audit = state.get("preprocessing_audit", {})
        if isinstance(preprocessing_audit, dict):
            preprocessing_audit = preprocessing_audit.copy()
            preprocessing_audit.pop("preprocessor_obj", None)
            
        summary = await manager.generate_executive_summary(
            data_quality_json=state.get("profile_report", {}).get("quality_explanations", []),
            preprocessing_json=preprocessing_audit,
            feature_engineering_json=state.get("feature_engineering_audit", []),
            baseline_metrics_json=baseline_metrics,
            optimized_metrics_json=optimized_metrics,
            shap_json=state.get("explainability_report", {}),
            task_type=state.get("task_type", "Unknown")
        )
        
        if "error" in summary:
            state["errors"].append(summary["error"])
        else:
            state["executive_summary"] = summary
            state["events"].append({
                "type": "EXECUTIVE_SUMMARY_COMPLETED",
                "payload": {"status": "success"}
            })
            
    except Exception as e:
        state["errors"].append(f"Executive Summary error: {str(e)}")
        if state.get("pipeline_status") == "completed":
            state["pipeline_status"] = "partial_success"
        
    return state
