from app.agents.state import CognisState
from app.ml.profiler import profile_dataset

from starlette.concurrency import run_in_threadpool

async def profiler_node(state: CognisState) -> CognisState:
    """
    Executes the profiling step.
    Reads the dataset and generates the profile_report.
    """
    print(f"--- PROFILER NODE: Profiling {state['dataset_path']} ---")
    
    try:
        profile = await run_in_threadpool(profile_dataset, state["dataset_path"], state["target_column"])
        
        if "error" in profile:
            state["errors"].append(profile["error"])
            state["pipeline_status"] = "failed"
        else:
            state["profile_report"] = profile
            state["events"].append({
                "type": "PROFILE_COMPLETED",
                "payload": {"row_count": profile.get("row_count")}
            })
            
    except Exception as e:
        state["errors"].append(str(e))
        state["pipeline_status"] = "failed"
        
    return state
