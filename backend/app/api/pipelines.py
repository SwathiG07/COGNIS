import uuid
from datetime import datetime, UTC

from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from pydantic import BaseModel

from app.db.models import get_db, Project, Dataset, PipelineRun, RunEvent
from app.agents.state import create_initial_state
from app.agents.graph import create_cognis_graph

router = APIRouter(tags=["Pipelines"])

class ConsultRequest(BaseModel):
    dataset_id: str
    target_column: str

async def execute_consultation_pipeline(run_id: str, project_id: str, dataset_id: str, dataset_path: str, dataset_hash: str, target_column: str, db: AsyncSession):
    """
    Background task to run the LangGraph pipeline up to Consultation.
    """
    # 1. Create State
    initial_state = create_initial_state(project_id, dataset_id, dataset_path, dataset_hash, target_column)
    
    # 2. Add Run Event for Start
    db.add(RunEvent(run_id=run_id, event_type="PIPELINE_STARTED"))
    await db.commit()
    
    # 3. Execute Graph
    graph = create_cognis_graph()
    
    try:
        final_state = await graph.ainvoke(initial_state)
        
        # 4. Save results to DB
        # Fetch the Run and Dataset to update
        run = (await db.execute(select(PipelineRun).where(PipelineRun.id == run_id))).scalar_one()
        dataset = (await db.execute(select(Dataset).where(Dataset.id == dataset_id))).scalar_one()
        
        run.status = final_state["pipeline_status"]
        run.errors = final_state.get("errors", [])
        run.completed_at = datetime.now(UTC)
        run.results_json = {"consultation": final_state.get("consultation_report")}
        
        if final_state.get("profile_report"):
            dataset.profile_json = final_state["profile_report"]
        if final_state.get("preprocessing_audit"):
            prep_audit = final_state["preprocessing_audit"].copy()
            prep_audit.pop("preprocessor_obj", None)
            dataset.preprocessing_json = prep_audit
        if final_state.get("leakage_report"):
            dataset.leakage_json = final_state["leakage_report"]
        if final_state.get("consultation_report"):
            dataset.consultation_json = final_state["consultation_report"]
        if final_state.get("best_model"):
            dataset.best_model_json = final_state["best_model"]
        if final_state.get("leaderboard"):
            dataset.leaderboard_json = final_state["leaderboard"]
        if final_state.get("explainability_report"):
            dataset.explainability_json = final_state["explainability_report"]
        if final_state.get("executive_summary"):
            dataset.executive_summary_json = final_state["executive_summary"]
            
        # Add events to DB
        for event in final_state["events"]:
            db.add(RunEvent(run_id=run_id, event_type=event["type"], payload_json=event.get("payload")))
            
        if run.status == "failed":
            db.add(RunEvent(run_id=run_id, event_type="PIPELINE_FAILED", payload_json={"errors": final_state.get("errors", [])}))
        elif run.status == "partial_success":
            db.add(RunEvent(run_id=run_id, event_type="PIPELINE_PARTIAL_SUCCESS", payload_json={"errors": final_state.get("errors", [])}))
        else:
            db.add(RunEvent(run_id=run_id, event_type="PIPELINE_COMPLETED"))
            
        await db.commit()
        
    except Exception as e:
        # Emergency fail
        run = (await db.execute(select(PipelineRun).where(PipelineRun.id == run_id))).scalar_one()
        run.status = "failed"
        run.completed_at = datetime.now(UTC)
        db.add(RunEvent(run_id=run_id, event_type="PIPELINE_FAILED", payload_json={"errors": [str(e)]}))
        await db.commit()

@router.post("/{project_id}/consult")
async def start_consultation(project_id: str, req: ConsultRequest, background_tasks: BackgroundTasks, db: AsyncSession = Depends(get_db)):
    # 1. Verify Dataset and Project
    result = await db.execute(select(Dataset).where(Dataset.id == req.dataset_id, Dataset.project_id == project_id))
    dataset = result.scalar_one_or_none()
    
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found in project")
        
    # 2. Create Pipeline Run DB Record
    run_id = str(uuid.uuid4())
    run = PipelineRun(
        id=run_id,
        project_id=project_id,
        dataset_id=req.dataset_id,
        status="running",
        started_at=datetime.now(UTC),
        config_json={"target_column": req.target_column}
    )
    db.add(run)
    await db.commit()
    
    # 3. Trigger Graph in background
    background_tasks.add_task(
        execute_consultation_pipeline,
        run_id=run_id,
        project_id=project_id,
        dataset_id=req.dataset_id,
        dataset_path=dataset.file_path,
        dataset_hash=dataset.dataset_hash,
        target_column=req.target_column,
        db=db
    )
    
    return {"run_id": run_id, "status": "running"}

@router.post("/{project_id}/train")
async def start_ml_pipeline(project_id: str, req: ConsultRequest, background_tasks: BackgroundTasks, db: AsyncSession = Depends(get_db)):
    """Starts the full ML pipeline (same logic but conceptually different endpoint for UX)"""
    return await start_consultation(project_id, req, background_tasks, db)

@router.get("/{run_id}")
async def get_pipeline_status(run_id: str, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(PipelineRun).where(PipelineRun.id == run_id))
    run = result.scalar_one_or_none()
    
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
        
    return {"run_id": run.id, "status": run.status}

@router.get("/{run_id}/consultation")
async def get_consultation(run_id: str, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(PipelineRun).where(PipelineRun.id == run_id))
    run = result.scalar_one_or_none()
    
    if not run or not run.dataset_id:
        raise HTTPException(status_code=404, detail="Run not found")
        
    dataset = (await db.execute(select(Dataset).where(Dataset.id == run.dataset_id))).scalar_one()
    return dataset.consultation_json or {}

@router.get("/{run_id}/preprocessing-audit")
async def get_preprocessing_audit(run_id: str, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(PipelineRun).where(PipelineRun.id == run_id))
    run = result.scalar_one_or_none()
    
    if not run or not run.dataset_id:
        raise HTTPException(status_code=404, detail="Run not found")
        
    dataset = (await db.execute(select(Dataset).where(Dataset.id == run.dataset_id))).scalar_one()
    return dataset.preprocessing_json or {}

@router.get("/{run_id}/events")
async def get_run_events(run_id: str, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(PipelineRun).where(PipelineRun.id == run_id))
    run = result.scalar_one_or_none()
    
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
        
    events = await db.execute(select(RunEvent).where(RunEvent.run_id == run_id).order_by(RunEvent.timestamp.asc()))
    return [{"event_type": e.event_type, "payload": e.payload_json, "timestamp": e.timestamp.isoformat()} for e in events.scalars().all()]

@router.get("/{run_id}/leaderboard")
async def get_leaderboard(run_id: str, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(PipelineRun).where(PipelineRun.id == run_id))
    run = result.scalar_one_or_none()
    
    if not run or not run.dataset_id:
        raise HTTPException(status_code=404, detail="Run not found")
        
    dataset = (await db.execute(select(Dataset).where(Dataset.id == run.dataset_id))).scalar_one()
    return dataset.leaderboard_json or []

@router.get("/{run_id}/best-model")
async def get_best_model(run_id: str, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(PipelineRun).where(PipelineRun.id == run_id))
    run = result.scalar_one_or_none()
    
    if not run or not run.dataset_id:
        raise HTTPException(status_code=404, detail="Run not found")
        
    dataset = (await db.execute(select(Dataset).where(Dataset.id == run.dataset_id))).scalar_one()
    return dataset.best_model_json or {}

@router.get("/{run_id}/explanations")
async def get_explanations(run_id: str, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(PipelineRun).where(PipelineRun.id == run_id))
    run = result.scalar_one_or_none()
    
    if not run or not run.dataset_id:
        raise HTTPException(status_code=404, detail="Run not found")
        
    dataset = (await db.execute(select(Dataset).where(Dataset.id == run.dataset_id))).scalar_one()
    return dataset.explainability_json or {}

@router.get("/{run_id}/executive-summary")
async def get_executive_summary(run_id: str, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(PipelineRun).where(PipelineRun.id == run_id))
    run = result.scalar_one_or_none()
    
    if not run or not run.dataset_id:
        raise HTTPException(status_code=404, detail="Run not found")
        
    dataset = (await db.execute(select(Dataset).where(Dataset.id == run.dataset_id))).scalar_one()
    return dataset.executive_summary_json or {}

@router.get("/{run_id}/feature-importance")
async def get_feature_importance(run_id: str, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(PipelineRun).where(PipelineRun.id == run_id))
    run = result.scalar_one_or_none()
    
    if not run or not run.dataset_id:
        raise HTTPException(status_code=404, detail="Run not found")
        
    dataset = (await db.execute(select(Dataset).where(Dataset.id == run.dataset_id))).scalar_one()
    expl = dataset.explainability_json or {}
    return expl.get("global_importance", [])

@router.get("/{run_id}/run-manifest")
async def get_run_manifest(run_id: str, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(PipelineRun).where(PipelineRun.id == run_id))
    run = result.scalar_one_or_none()
    
    if not run or not run.dataset_id:
        raise HTTPException(status_code=404, detail="Run not found")
        
    dataset = (await db.execute(select(Dataset).where(Dataset.id == run.dataset_id))).scalar_one()
    
    best_model_json = dataset.best_model_json or {}
    
    return {
        "run_id": run.id,
        "project_id": run.project_id,
        "dataset_id": run.dataset_id,
        "dataset_hash": dataset.dataset_hash,
        "status": run.status,
        "started_at": run.started_at.isoformat() if run.started_at else None,
        "completed_at": run.completed_at.isoformat() if run.completed_at else None,
        "target_column": run.config_json.get("target_column") if run.config_json else None,
        "random_seed": 42,
        "best_model_name": best_model_json.get("model_name"),
        "best_threshold": best_model_json.get("best_threshold"),
        "f1_at_default": best_model_json.get("f1_at_default"),
        "f1_at_best_threshold": best_model_json.get("f1_at_best_threshold"),
        "fold_metrics": best_model_json.get("fold_metrics"),
        "hyperparameters": best_model_json.get("hyperparameters"),
        "model_artifact_path": best_model_json.get("registry_path"),
        "preprocessor_artifact_path": f"{best_model_json.get('registry_path')}/preprocessor.joblib" if best_model_json.get("registry_path") else None
    }
