"""
Model Manager for Palm Oil Fruit Grading System
Handles model discovery, validation, and selection
"""
import os
import json
from pathlib import Path
from typing import Dict, List, Optional

class ModelManager:
    """Manages available AI models for palm oil classification"""

    def __init__(self):
        self.base_path = Path(__file__).parent
        self.inference_path = self.base_path / "inference"
        self.config_path = self.inference_path / "config.json"
        self.models_info = self._load_config()

    def _load_config(self) -> Dict:
        """Load model configuration from config.json"""
        try:
            if self.config_path.exists():
                with open(self.config_path, 'r') as f:
                    return json.load(f)
            else:
                print(f"Warning: Model config not found at {self.config_path}")
                return {"models": {}, "default_model": None, "fallback_model": "yolov8n.pt"}
        except Exception as e:
            print(f"Error loading model config: {e}")
            return {"models": {}, "default_model": None, "fallback_model": "yolov8n.pt"}

    def get_available_models(self) -> List[Dict]:
        """Get list of available models with their metadata"""
        available_models = []

        if not self.inference_path.exists():
            print(f"Warning: Inference directory not found at {self.inference_path}")
            return available_models

        # Scan for .pt files in inference directory
        for model_file in self.inference_path.glob("*.pt"):
            model_name = model_file.name

            # Get model info from config or create default
            model_info = self.models_info.get("models", {}).get(model_name, {
                "name": model_name.replace(".pt", "").replace("_", " ").title(),
                "description": f"Model file: {model_name}",
                "accuracy": "Unknown",
                "speed": "Unknown",
                "size": "Unknown",
                "type": "unknown",
                "is_palm_specific": True,
                "recommended_for": "General use"
            })

            # Add file path and validation status
            model_info.update({
                "file_name": model_name,
                "file_path": str(model_file),
                "exists": True,
                "file_size": self._get_file_size_mb(model_file)
            })

            available_models.append(model_info)

        # Sort models: palm-specific first, then by name
        available_models.sort(key=lambda x: (not x.get("is_palm_specific", False), x.get("name", "")))

        return available_models

    def _get_file_size_mb(self, file_path: Path) -> str:
        """Get file size in MB"""
        try:
            size_bytes = file_path.stat().st_size
            size_mb = size_bytes / (1024 * 1024)
            return f"{size_mb:.1f} MB"
        except:
            return "Unknown"

    def get_model_path(self, model_name: str) -> Optional[str]:
        """Get full path for a model file"""
        if not model_name:
            return None

        model_path = self.inference_path / model_name

        if model_path.exists():
            return str(model_path)
        else:
            print(f"Warning: Model file not found: {model_path}")
            return None

    def get_default_model(self) -> Optional[str]:
        """Get the default model path"""
        default_model = self.models_info.get("default_model")

        if default_model:
            path = self.get_model_path(default_model)
            if path:
                return path

        # Fallback to first available palm-specific model
        models = self.get_available_models()
        for model in models:
            if model.get("is_palm_specific", False):
                return model.get("file_path")

        # Final fallback to any available model
        if models:
            return models[0].get("file_path")

        return None

    def validate_model(self, model_name: str) -> bool:
        """Validate that a model file exists and is accessible"""
        model_path = self.get_model_path(model_name)

        if not model_path:
            return False

        try:
            # Basic file validation
            path = Path(model_path)
            if not path.exists():
                return False

            if path.stat().st_size == 0:
                print(f"Warning: Model file is empty: {model_path}")
                return False

            return True

        except Exception as e:
            print(f"Error validating model {model_name}: {e}")
            return False

    def get_model_info(self, model_name: str) -> Optional[Dict]:
        """Get detailed information about a specific model"""
        models = self.get_available_models()

        for model in models:
            if model.get("file_name") == model_name:
                return model

        return None

    def get_legacy_model_path(self) -> str:
        """
        Get model path using legacy logic for backward compatibility
        This ensures existing functionality continues to work
        """
        # Try to use the current roboflow logic as fallback
        try:
            from .roboflow_integration import RoboflowIntegration
            roboflow = RoboflowIntegration()
            return roboflow.get_model_path()
        except Exception as e:
            print(f"Legacy model path fallback failed: {e}")
            return "yolov8n.pt"


# Global instance for easy access
model_manager = ModelManager()