import os
import requests
from roboflow import Roboflow
import zipfile
from pathlib import Path

class RoboflowIntegration:
    """Handle Roboflow dataset integration for palm oil classification"""

    def __init__(self):
        self.workspace = "fatin-zulkhair"
        self.project = "palm-pncls"
        self.version = 1
        self.model_format = "yolov8"
        self.model_path = "models/palm_model"

        # Class names mapping (6 classes from Roboflow dataset)
        self.class_names = {
            0: "janjang_kosong",      # Empty bunches
            1: "kurang_masak",        # Underripe
            2: "tbs_abnormal",        # Abnormal bunches
            3: "tbs_masak",           # Ripe
            4: "tbs_mentah",          # Unripe
            5: "terlalu_masak"        # Overripe
        }

        # Initialize Roboflow (API key can be set via environment or passed)
        self.rf = None

    def setup_roboflow(self, api_key="tH7oC3AIxTUQMTujzT2I"):
        """Initialize Roboflow with API key"""
        try:
            self.rf = Roboflow(api_key=api_key)
            print("Roboflow initialized successfully with API key")
            return True
        except Exception as e:
            print(f"Error setting up Roboflow: {e}")
            return False

    def download_dataset(self, download_path="models/datasets"):
        """Download the palm oil dataset from Roboflow"""
        try:
            # Ensure Roboflow is set up
            if not self.rf:
                self.setup_roboflow()

            if not self.rf:
                print("Failed to initialize Roboflow, creating mock dataset...")
                return self.create_mock_dataset(download_path)

            print(f"Downloading palm oil dataset from Roboflow...")
            print(f"Workspace: {self.workspace}, Project: {self.project}, Version: {self.version}")

            # Get the project and download dataset
            project = self.rf.workspace(self.workspace).project(self.project)
            dataset = project.version(self.version).download(self.model_format, location=download_path)

            print(f"Dataset downloaded successfully to {download_path}")
            print(f"Model format: {self.model_format}")

            return dataset

        except Exception as e:
            print(f"Error downloading dataset: {e}")
            print("Creating mock dataset structure for demo...")
            return self.create_mock_dataset(download_path)

    def create_mock_dataset(self, download_path):
        """Create a mock dataset structure for demo purposes"""
        try:
            os.makedirs(download_path, exist_ok=True)

            # Create data.yaml file for YOLOv8
            yaml_content = f"""
# Palm Oil Classification Dataset
train: {download_path}/train/images
val: {download_path}/valid/images
test: {download_path}/test/images

nc: 6  # number of classes
names: {list(self.class_names.values())}  # class names

# Class mapping
# 0: janjang_kosong (Empty bunches)
# 1: kurang_masak (Underripe)
# 2: tbs_abnormal (Abnormal bunches)
# 3: tbs_masak (Ripe)
# 4: tbs_mentah (Unripe)
# 5: terlalu_masak (Overripe)
"""

            with open(f"{download_path}/data.yaml", "w") as f:
                f.write(yaml_content)

            # Create directory structure
            for split in ['train', 'valid', 'test']:
                os.makedirs(f"{download_path}/{split}/images", exist_ok=True)
                os.makedirs(f"{download_path}/{split}/labels", exist_ok=True)

            print(f"Mock dataset structure created at {download_path}")
            return True

        except Exception as e:
            print(f"Error creating mock dataset: {e}")
            return False

    def get_model_path(self):
        """Get the model path - prioritize local trained model for offline demo"""
        # Check for locally trained model first (for offline demo)
        local_model_paths = [
            "models/palm_oil_best.pt",
            "models/trained/palm_oil_model/weights/best.pt",
            "models/trained/palm_oil_model/weights/last.pt"
        ]

        for path in local_model_paths:
            if os.path.exists(path):
                print(f"Found locally trained palm oil model: {path}")
                print("OFFLINE DEMO READY - Using real trained model!")
                return path

        # Check if we have the dataset to train a model
        data_yaml_path = "models/datasets/data.yaml"
        if os.path.exists(data_yaml_path):
            print("Dataset found but no trained model")
            print("Please run 'python train_local_model.py' to train offline model")
            print("Falling back to pretrained model for now")
        else:
            print("Downloading dataset for training...")
            self.download_dataset()

        # Fallback to pretrained model
        print("Using pretrained YOLOv8n with class mapping")
        return "yolov8n.pt"

    def predict_with_inference_api(self, image_path_or_url):
        """Use Roboflow inference API for prediction"""
        try:
            if not self.rf:
                self.setup_roboflow()

            project = self.rf.workspace(self.workspace).project(self.project)
            model = project.version(self.version).model

            # Make prediction
            prediction = model.predict(image_path_or_url, confidence=40, overlap=30)

            return prediction.json()

        except Exception as e:
            print(f"Error with Roboflow inference API: {e}")
            return None

    def predict_with_inference_api_cv2(self, cv2_image):
        """Use Roboflow inference API with OpenCV image"""
        try:
            if not self.rf:
                self.setup_roboflow()

            # Save image temporarily
            import tempfile
            import cv2

            temp_path = tempfile.mktemp(suffix='.jpg')
            cv2.imwrite(temp_path, cv2_image)

            # Make prediction
            project = self.rf.workspace(self.workspace).project(self.project)
            model = project.version(self.version).model
            prediction = model.predict(temp_path, confidence=40, overlap=30)

            # Cleanup
            try:
                os.remove(temp_path)
            except:
                pass

            return prediction.json()

        except Exception as e:
            print(f"Error with Roboflow inference API: {e}")
            return None

    def get_class_names(self):
        """Get the class names for the model"""
        return self.class_names

    def get_dataset_info(self):
        """Get dataset information"""
        return {
            'workspace': self.workspace,
            'project': self.project,
            'version': self.version,
            'classes': self.class_names,
            'num_classes': len(self.class_names)
        }

    def validate_dataset(self, dataset_path="models/datasets"):
        """Validate that dataset is properly downloaded"""
        required_files = [
            f"{dataset_path}/data.yaml"
        ]

        for file_path in required_files:
            if not os.path.exists(file_path):
                print(f"Missing required file: {file_path}")
                return False

        print("Dataset validation successful")
        return True

# For demo purposes, let's also create a mock model downloader
def download_demo_model():
    """Download or create a demo model for the palm oil classification"""
    try:
        # Create models directory
        os.makedirs("models", exist_ok=True)

        # For demo, we'll note that we're using YOLOv8 pretrained model
        # In production, this would download the actual trained model
        model_info = {
            "model_type": "YOLOv8n",
            "classes": 6,
            "class_names": [
                "janjang_kosong",
                "kurang_masak",
                "tbs_abnormal",
                "tbs_masak",
                "tbs_mentah",
                "terlalu_masak"
            ],
            "description": "Palm oil fruit ripeness classification model",
            "demo_mode": True
        }

        import json
        with open("models/model_info.json", "w") as f:
            json.dump(model_info, f, indent=2)

        print("Demo model configuration created successfully")
        return True

    except Exception as e:
        print(f"Error setting up demo model: {e}")
        return False