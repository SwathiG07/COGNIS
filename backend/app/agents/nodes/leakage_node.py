from app.agents.state import CognisState
from app.ml.leakage import detect_leakage

from starlette.concurrency import run_in_threadpool

async def leakage_node(state: CognisState) -> CognisState:
    """
    Executes the leakage detection step.
    """
    print(f"--- LEAKAGE NODE: Analyzing {state['dataset_path']} for target '{state['target_column']}' ---")
    
    # Skip if failed previously
    if state["pipeline_status"] == "failed":
        return state
        
    try:
        leakage = await run_in_threadpool(detect_leakage, state["dataset_path"], state["target_column"])
        
        if "error" in leakage:
            state["errors"].append(leakage["error"])
            state["pipeline_status"] = "failed"
        else:
            state["leakage_report"] = leakage
            state["events"].append({
                "type": "LEAKAGE_COMPLETED",
                "payload": {"risk_level": leakage.get("risk_level")}
            })
            
    except Exception as e:
        state["errors"].append(str(e))
        state["pipeline_status"] = "failed"
        
    return state
