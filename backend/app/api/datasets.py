import os
import uuid
import shutil
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import get_db, Project, Dataset
from app.ml.profiler import profile_dataset
from app.ml.leakage import detect_leakage

from pathlib import Path
import asyncio
from starlette.concurrency import run_in_threadpool

router = APIRouter(tags=["Datasets"])

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data" / "datasets"
DATA_DIR.mkdir(parents=True, exist_ok=True)

def save_upload_file(upload_file: UploadFile, destination: Path) -> None:
    with destination.open("wb") as buffer:
        shutil.copyfileobj(upload_file.file, buffer)

@router.post("/projects/{project_id}/datasets")
async def upload_dataset(
    project_id: str, 
    target_column: str = Form(...),
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db)
):
    # Verify project exists
    result = await db.execute(select(Project).where(Project.id == project_id))
    if not result.scalar_one_or_none():
        raise HTTPException(status_code=404, detail="Project not found")
        
    dataset_id = str(uuid.uuid4())
    filename = file.filename
    ext = os.path.splitext(filename)[1]
    
    if ext not in ['.csv', '.parquet']:
        raise HTTPException(status_code=400, detail="Only CSV and Parquet files are supported")
        
    file_path = DATA_DIR / f"{dataset_id}{ext}"
    
    # Save file without blocking event loop
    await run_in_threadpool(save_upload_file, file, file_path)
        
    # Profile dataset without blocking event loop
    profile = await run_in_threadpool(profile_dataset, str(file_path))
    
    if "error" in profile:
        file_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Failed to profile dataset: {profile['error']}")

    # Detect leakage without blocking event loop
    leakage = await run_in_threadpool(detect_leakage, str(file_path), target_column)
        
    # Save to database
    db_dataset = Dataset(
        id=dataset_id,
        project_id=project_id,
        filename=filename,
        file_path=str(file_path),
        row_count=profile.get("row_count"),
        column_count=profile.get("column_count"),
        profile_json=profile,
        leakage_json=leakage if "error" not in leakage else None
    )
    db.add(db_dataset)
    await db.commit()
    await db.refresh(db_dataset)
    
    return {
        "id": db_dataset.id,
        "filename": db_dataset.filename,
        "row_count": db_dataset.row_count,
        "column_count": db_dataset.column_count,
        "leakage_risk_level": leakage.get("risk_level") if "error" not in leakage else "Error"
    }

@router.get("/datasets/{dataset_id}")
async def get_dataset(dataset_id: str, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Dataset).where(Dataset.id == dataset_id))
    dataset = result.scalar_one_or_none()
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")
    
    return {
        "id": dataset.id,
        "filename": dataset.filename,
        "profile": dataset.profile_json
    }
