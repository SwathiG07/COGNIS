import os
from datetime import datetime, UTC
from typing import Any, Dict, Optional

from sqlalchemy import String, Integer, Float, DateTime, ForeignKey, JSON
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

# Setup the database path
DB_PATH = os.environ.get("DB_PATH", "sqlite+aiosqlite:///data/cognis.db")
engine = create_async_engine(DB_PATH, echo=False)
async_session_maker = async_sessionmaker(engine, expire_on_commit=False)

class Base(DeclarativeBase):
    pass

class Project(Base):
    __tablename__ = "projects"
    
    id: Mapped[str] = mapped_column(String, primary_key=True)
    name: Mapped[str] = mapped_column(String)
    description: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    status: Mapped[str] = mapped_column(String, default="created")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(UTC))
    
    datasets = relationship("Dataset", back_populates="project", cascade="all, delete-orphan")
    pipelines = relationship("PipelineRun", back_populates="project", cascade="all, delete-orphan")

class Dataset(Base):
    __tablename__ = "datasets"
    
    id: Mapped[str] = mapped_column(String, primary_key=True)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id"))
    filename: Mapped[str] = mapped_column(String)
    file_path: Mapped[str] = mapped_column(String)
    dataset_hash: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    row_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    column_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    profile_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    preprocessing_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    leakage_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    consultation_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    best_model_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    leaderboard_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    explainability_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    executive_summary_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    uploaded_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(UTC))
    
    project = relationship("Project", back_populates="datasets")
    pipelines = relationship("PipelineRun", back_populates="dataset", cascade="all, delete-orphan")

class PipelineRun(Base):
    __tablename__ = "pipeline_runs"
    
    id: Mapped[str] = mapped_column(String, primary_key=True)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id"))
    dataset_id: Mapped[str] = mapped_column(ForeignKey("datasets.id"))
    status: Mapped[str] = mapped_column(String, default="pending")  # pending, running, completed, failed
    current_agent: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    config_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    results_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    
    project = relationship("Project", back_populates="pipelines")
    dataset = relationship("Dataset", back_populates="pipelines")
    events = relationship("RunEvent", back_populates="pipeline", cascade="all, delete-orphan")

class RunEvent(Base):
    __tablename__ = "run_events"
    
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("pipeline_runs.id"))
    event_type: Mapped[str] = mapped_column(String) # PROFILE_STARTED, CONSULTATION_COMPLETED, etc.
    payload_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(UTC))
    
    pipeline = relationship("PipelineRun", back_populates="events")

from pathlib import Path
import urllib.parse

async def init_db():
    # Make sure the data directory exists safely
    if DB_PATH.startswith("sqlite+aiosqlite:///"):
        # Extract path safely
        path_str = DB_PATH.replace("sqlite+aiosqlite:///", "")
        if path_str:
            Path(path_str).parent.mkdir(parents=True, exist_ok=True)
            
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

async def get_db() -> AsyncSession:
    async with async_session_maker() as session:
        yield session
