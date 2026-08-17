import pandas as pd
from app.agents.state import CognisState
from app.ml.preprocessor import CognisPreprocessor
from starlette.concurrency import run_in_threadpool

def _run_preprocessing(dataset_path: str, target_column: str, output_path: str) -> dict:
    df = pd.read_csv(dataset_path)
    original_rows, original_cols = df.shape
    original_missing = int(df.isnull().sum().sum())
    
    prep = CognisPreprocessor(target_column)
    
    # Ensure target column is preserved without resampling here
    if target_column in df.columns:
        y = df[target_column]
    else:
        y = None
        
    df_clean = prep.fit_transform(df)
    
    if y is not None:
        df_clean[target_column] = y.values
        
    prep.audit_log.append({
        "column": "TARGET_COLUMN",
        "type": "resampling",
        "missing_count": 0,
        "missing_pct": 0.0,
        "action": "Deferred",
        "reason": "Resampling deferred to training phase post-split to prevent data leakage. See training audit for details."
    })
    
    df_clean.to_csv(output_path, index=False)
    
    processed_rows, processed_cols = df_clean.shape
    processed_missing = int(df_clean.isnull().sum().sum())
    
    return {
        "training_ready_path": output_path,
        "original_rows": original_rows,
        "original_cols": original_cols,
        "processed_rows": processed_rows,
        "processed_cols": processed_cols - (1 if y is not None else 0),
        "original_missing_values": original_missing,
        "processed_missing_values": processed_missing,
        "generated_features": 0,
        "audit_log": prep.audit_log,
        "preprocessor_obj": prep
    }

async def preprocessing_node(state: CognisState) -> CognisState:
    """
    Executes the automated preprocessing step.
    Produces the training-ready dataset.
    """
    print(f"--- PREPROCESSING NODE: Processing {state['dataset_path']} ---")
    
    try:
        output_path = state['dataset_path'].replace(".csv", "_ready.csv").replace(".parquet", "_ready.csv")
        target_column = state['target_column']
        
        result = await run_in_threadpool(_run_preprocessing, state["dataset_path"], target_column, output_path)
        
        state["training_ready_path"] = result["training_ready_path"]
        state["preprocessing_audit"] = result
        state["preprocessor_obj"] = result["preprocessor_obj"]
        
        state["events"].append({
            "type": "PREPROCESSING_COMPLETED",
            "payload": {
                "original_cols": result["original_cols"],
                "processed_cols": result["processed_cols"]
            }
        })
        
    except Exception as e:
        state["errors"].append(f"Preprocessing error: {str(e)}")
        state["pipeline_status"] = "failed"
        
    return state
