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
        metrics = state["best_model"].get("metrics", {}) if state.get("best_model") else {}
        
        summary = await manager.generate_executive_summary(
            profile_json=state.get("profile_report", {}),
            leakage_json=state.get("leakage_report", {}),
            consultation_json=state.get("consultation_report", {}),
            metrics_json=metrics,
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
        state["errors"].append(str(e))
        
    state["pipeline_status"] = "completed"
    return state
