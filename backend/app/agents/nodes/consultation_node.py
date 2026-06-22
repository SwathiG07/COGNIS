from app.agents.state import CognisState
from app.agents.manager import ManagerService

async def consultation_node(state: CognisState) -> CognisState:
    """
    Executes the Dataset Consultation step using the AI Manager (Gemini).
    """
    print(f"--- CONSULTATION NODE: AI Manager reviewing dataset ---")
    
    if state["pipeline_status"] == "failed":
        return state
        
    manager = ManagerService()
    
    try:
        consultation = await manager.generate_dataset_consultation(
            profile_json=state.get("profile_report", {}),
            leakage_json=state.get("leakage_report", {}),
            target_column=state["target_column"]
        )
        
        if "error" in consultation:
            state["errors"].append(consultation["error"])
            state["pipeline_status"] = "failed"
        else:
            state["consultation_report"] = consultation
            state["events"].append({
                "type": "CONSULTATION_COMPLETED",
                "payload": {"health_score": consultation.get("health_score")}
            })
            state["pipeline_status"] = "completed" # For Phase 3, pipeline ends here
            
    except Exception as e:
        state["errors"].append(str(e))
        state["pipeline_status"] = "failed"
        
    return state
