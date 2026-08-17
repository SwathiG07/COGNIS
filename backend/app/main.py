import os
from dotenv import load_dotenv

# Load environment variables from .env file before anything else
load_dotenv()

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from app.db.models import init_db

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize the SQLite database on startup
    await init_db()
    yield
    # Cleanup on shutdown

app = FastAPI(
    title="Cognis API",
    description="Backend API for the Cognis Autonomous Data Science OS",
    version="0.1.0",
    lifespan=lifespan
)

# Configure CORS for Next.js frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def root():
    return {"message": "Welcome to Cognis API. Please visit /docs for Swagger UI documentation, or access the frontend UI at http://localhost:3000"}

@app.get("/health")
async def health_check():
    return {"status": "ok"}

# We will include routers here
from app.api import projects, datasets, pipelines, stream, inference
app.include_router(projects.router, prefix="/api/v1/projects")
app.include_router(datasets.router, prefix="/api/v1")
app.include_router(pipelines.router, prefix="/api/v1/pipelines")
app.include_router(stream.router, prefix="/api/v1/pipelines")
app.include_router(inference.router, prefix="/api/v1/inference")

