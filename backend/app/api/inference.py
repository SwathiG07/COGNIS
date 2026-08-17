from fastapi import APIRouter, HTTPException
from typing import List, Dict, Any, Type
import json
from pathlib import Path
import pandas as pd
from pydantic import BaseModel, create_model

from app.ml.model_registry import ModelRegistry

router = APIRouter(tags=["Inference"])

def _get_registry_path(project_id: str, model_name: str, version: str) -> Path:
    from app.ml.model_registry import REGISTRY_DIR
    return REGISTRY_DIR / project_id / f"{model_name}_{version}"

def _load_metadata(registry_path: Path) -> dict:
    meta_path = registry_path / "metadata.json"
    if not meta_path.exists():
        raise HTTPException(status_code=404, detail="Model metadata not found.")
    with open(meta_path, "r") as f:
        return json.load(f)

def _get_pydantic_type(dtype_str: str) -> Type:
    dtype_str = dtype_str.lower()
    if "int" in dtype_str:
        return int
    elif "float" in dtype_str:
        return float
    elif "bool" in dtype_str:
        return bool
    else:
        return str

def _create_dynamic_model(training_schema: Dict[str, str]) -> Type[BaseModel]:
    fields = {}
    for col, dtype in training_schema.items():
        fields[col] = (_get_pydantic_type(dtype), ...)
    return create_model("DynamicInferenceModel", **fields)

@router.get("/{project_id}/{model_name}/{version}/schema")
async def get_model_schema(project_id: str, model_name: str, version: str):
    registry_path = _get_registry_path(project_id, model_name, version)
    metadata = _load_metadata(registry_path)
    if not metadata.get("training_schema"):
        raise HTTPException(status_code=400, detail="Training schema not available for this model.")
    return {"training_schema": metadata["training_schema"]}

@router.post("/{project_id}/{model_name}/{version}/predict")
async def predict_batch(project_id: str, model_name: str, version: str, payload: List[Dict[str, Any]]):
    registry_path = _get_registry_path(project_id, model_name, version)
    metadata = _load_metadata(registry_path)
    
    training_schema = metadata.get("training_schema")
    if not training_schema:
        raise HTTPException(status_code=400, detail="Model missing training schema metadata.")
        
    DynamicModel = _create_dynamic_model(training_schema)
    
    # 1. Pydantic validation (Audit Check #10)
    validated_records = []
    for i, record in enumerate(payload):
        try:
            validated_records.append(DynamicModel(**record).model_dump())
        except Exception as e:
            raise HTTPException(status_code=422, detail=f"Validation error in record {i}: {str(e)}")
            
    # 2. DataFrame conversion
    df = pd.DataFrame(validated_records)
    
    # 3. Preprocessing (Inference mode)
    try:
        model, preprocessor = ModelRegistry.load_model(str(registry_path))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load model artifacts: {str(e)}")
        
    if not preprocessor:
        raise HTTPException(status_code=500, detail="Fitted preprocessor artifact not found.")
        
    try:
        # Prevent fitting in inference mode!
        # preprocessor object from training has all standard imputers/scalers fitted
        preprocessor.inference_mode = True # Ensure strict mode if implemented
        df_processed = preprocessor.transform(df)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Preprocessing failed: {str(e)}")
        
    # 4. Model execution
    task_type = metadata.get("task_type", "")
    best_threshold = metadata.get("best_threshold", 0.5)
    
    results = []
    try:
        if "classification" in task_type:
            probs = model.predict_proba(df_processed)
            if task_type == "binary_classification":
                probs_pos = probs[:, 1]
                preds = (probs_pos >= best_threshold).astype(int)
                for p, prob in zip(preds, probs_pos):
                    results.append({
                        "prediction": int(p),
                        "probability": float(prob),
                        "threshold_used": best_threshold
                    })
            else:
                preds = model.predict(df_processed)
                for p, prob_arr in zip(preds, probs):
                    results.append({
                        "prediction": int(p),
                        "probabilities": prob_arr.tolist()
                    })
        else:
            preds = model.predict(df_processed)
            for p in preds:
                results.append({"prediction": float(p)})
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model prediction failed: {str(e)}")
        
    return {"predictions": results}
