import pandas as pd
from app.agents.state import CognisState
from app.ml.feature_engineer import CognisFeatureEngineer
from starlette.concurrency import run_in_threadpool

def _run_feature_engineering(dataset_path: str, target_column: str, output_path: str) -> dict:
    df = pd.read_csv(dataset_path)
    
    # Run the bounded Feature Engineer
    fe = CognisFeatureEngineer(target_col=target_column, max_features=5)
    df_optimized = fe.fit_transform(df)
    
    df_optimized.to_csv(output_path, index=False)
    
    return {
        "optimized_ready_path": output_path,
        "audit_log": fe.audit_log,
        "generated_features_count": len(fe.audit_log)
    }

async def feature_engineering_node(state: CognisState) -> CognisState:
    """
    Executes the Feature Engineering step.
    Produces the optimized dataset.
    """
    print(f"--- FEATURE ENGINEERING NODE: Processing {state['training_ready_path']} ---")
    
    if state["pipeline_status"] == "failed":
        return state
        
    try:
        output_path = state['training_ready_path'].replace("_ready.csv", "_optimized.csv")
        target_column = state['target_column']
        
        result = await run_in_threadpool(_run_feature_engineering, state["training_ready_path"], target_column, output_path)
        
        state["optimized_ready_path"] = result["optimized_ready_path"]
        state["feature_engineering_audit"] = result["audit_log"]
        
        # Update the preprocessing audit to reflect generated features
        if state.get("preprocessing_audit"):
            state["preprocessing_audit"]["generated_features"] = result["generated_features_count"]
            state["preprocessing_audit"]["processed_cols"] += result["generated_features_count"]
            
        state["events"].append({
            "type": "FEATURE_ENGINEERING_COMPLETED",
            "payload": {
                "generated_features": result["generated_features_count"]
            }
        })
        
    except Exception as e:
        state["errors"].append(f"Feature Engineering error: {str(e)}")
        state["pipeline_status"] = "failed"
        
    return state
