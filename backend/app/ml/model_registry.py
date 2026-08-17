from pathlib import Path
import json
import joblib
from datetime import datetime, UTC
from typing import Dict, Any

from app.ml.schemas import ModelRegistryMetadata

BASE_DIR = Path(__file__).resolve().parent.parent.parent
REGISTRY_DIR = BASE_DIR / "data" / "models"
REGISTRY_DIR.mkdir(parents=True, exist_ok=True)

class ModelRegistry:
    @staticmethod
    def _get_project_dir(project_id: str) -> Path:
        d = REGISTRY_DIR / project_id
        d.mkdir(parents=True, exist_ok=True)
        return d
        
    @staticmethod
    def get_next_version(project_id: str, model_name: str) -> str:
        """Determines the next version number for a model in a project."""
        project_dir = ModelRegistry._get_project_dir(project_id)
        existing_versions = []
        
        for item in project_dir.iterdir():
            if item.is_dir() and item.name.startswith(f"{model_name}_v"):
                try:
                    version_num = int(item.name.split("_v")[-1])
                    existing_versions.append(version_num)
                except ValueError:
                    pass
                    
        next_v = max(existing_versions) + 1 if existing_versions else 1
        return f"v{next_v}"

    @staticmethod
    def save_model(model: Any, metadata: ModelRegistryMetadata, preprocessor: Any = None) -> str:
        """Saves a model, metadata, and optional preprocessor to the local registry."""
        project_dir = ModelRegistry._get_project_dir(metadata.project_id)
        
        version_dir = project_dir / f"{metadata.model_name}_{metadata.version}"
        version_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model artifact
        model_path = version_dir / "model.joblib"
        joblib.dump(model, str(model_path))
        
        # Save preprocessor artifact
        if preprocessor is not None:
            prep_path = version_dir / "preprocessor.joblib"
            joblib.dump(preprocessor, str(prep_path))
        
        # Save metadata
        metadata_path = version_dir / "metadata.json"
        with metadata_path.open("w") as f:
            f.write(metadata.model_dump_json(indent=2))
            
        return str(version_dir)

    @staticmethod
    def load_model(registry_path: str) -> tuple[Any, Any]:
        """Loads a model and its preprocessor from a specific registry path."""
        model_path = Path(registry_path) / "model.joblib"
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found at {model_path}")
        model = joblib.load(str(model_path))
        
        prep_path = Path(registry_path) / "preprocessor.joblib"
        preprocessor = None
        if prep_path.exists():
            preprocessor = joblib.load(str(prep_path))
            
        return model, preprocessor
