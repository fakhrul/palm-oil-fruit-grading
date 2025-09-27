#!/usr/bin/env python3
"""
Package dataset for Google Colab upload
Creates a zip file with the dataset in the correct structure
"""

import os
import zipfile
import shutil
from pathlib import Path

def create_colab_data_yaml():
    """Create a Colab-compatible data.yaml file"""
    colab_yaml_content = """names:
- Janjang kosong
- Kurang masak
- TBS abnormal
- TBS masak
- TBS mentah
- Terlalu masak
nc: 6

# Colab paths (will be /content/datasets/)
train: /content/datasets/train/images
val: /content/datasets/valid/images
test: /content/datasets/test/images

# Roboflow info
roboflow:
  license: CC BY 4.0
  project: palm-pncls
  url: https://universe.roboflow.com/fatin-zulkhair/palm-pncls/dataset/1
  version: 1
  workspace: fatin-zulkhair
"""
    return colab_yaml_content

def count_files_in_directory(directory):
    """Count image and label files in a directory"""
    if not os.path.exists(directory):
        return 0, 0

    images = 0
    labels = 0

    for file in os.listdir(directory):
        if file.lower().endswith(('.jpg', '.jpeg', '.png')):
            images += 1
        elif file.lower().endswith('.txt'):
            labels += 1

    return images, labels

def package_dataset():
    """Package the dataset for Colab upload"""

    # Check if dataset exists
    dataset_path = "models/datasets"
    if not os.path.exists(dataset_path):
        print("Dataset not found at models/datasets")
        return False

    print("Packaging dataset for Google Colab...")

    # Create temporary directory for packaging
    temp_dir = "temp_colab_package"
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)
    os.makedirs(temp_dir)

    # Create datasets subdirectory
    colab_dataset_dir = os.path.join(temp_dir, "datasets")
    os.makedirs(colab_dataset_dir)

    # Copy dataset structure
    splits = ['train', 'valid', 'test']
    total_images = 0
    total_labels = 0

    for split in splits:
        source_dir = os.path.join(dataset_path, split)
        target_dir = os.path.join(colab_dataset_dir, split)

        if os.path.exists(source_dir):
            print(f"Copying {split} data...")
            shutil.copytree(source_dir, target_dir)

            # Count files
            img_count, lbl_count = count_files_in_directory(os.path.join(target_dir, "images"))
            label_count, _ = count_files_in_directory(os.path.join(target_dir, "labels"))

            print(f"   {split}: {img_count} images, {label_count} labels")
            total_images += img_count
            total_labels += label_count
        else:
            print(f"WARNING: {split} directory not found, skipping...")

    # Create Colab-compatible data.yaml
    colab_yaml_path = os.path.join(colab_dataset_dir, "data.yaml")
    with open(colab_yaml_path, 'w') as f:
        f.write(create_colab_data_yaml())

    print(f"Created Colab data.yaml at {colab_yaml_path}")

    # Create zip file
    zip_filename = "palm_oil_dataset_colab.zip"
    print(f"Creating zip file: {zip_filename}")

    with zipfile.ZipFile(zip_filename, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for root, dirs, files in os.walk(temp_dir):
            for file in files:
                file_path = os.path.join(root, file)
                arc_name = os.path.relpath(file_path, temp_dir)
                zipf.write(file_path, arc_name)

    # Cleanup temp directory
    shutil.rmtree(temp_dir)

    # Get zip file size
    zip_size_mb = os.path.getsize(zip_filename) / (1024 * 1024)

    print("\n" + "="*50)
    print("DATASET PACKAGE READY FOR COLAB!")
    print("="*50)
    print(f"File: {zip_filename}")
    print(f"Size: {zip_size_mb:.1f} MB")
    print(f"Total: {total_images} images, {total_labels} labels")
    print("\nNext steps:")
    print(f"1. Upload {zip_filename} to Google Colab")
    print("2. Extract and run the training notebook")
    print("3. Compare results with your local training")

    return True

def create_colab_notebook_code():
    """Generate the Google Colab notebook code"""

    notebook_code = '''# Google Colab Notebook for Concurrent Palm Oil Training

## Cell 1: Setup and Check GPU
```python
# Check GPU availability
!nvidia-smi

# Install required packages
!pip install ultralytics
```

## Cell 2: Upload and Extract Dataset
```python
from google.colab import files
import zipfile
import os

# Upload the dataset zip file
print("📁 Please upload your palm_oil_dataset_colab.zip file:")
uploaded = files.upload()

# Extract the dataset
for filename in uploaded.keys():
    print(f"📦 Extracting {filename}...")
    with zipfile.ZipFile(filename, 'r') as zip_ref:
        zip_ref.extractall('/content/')
    print("✅ Dataset extracted successfully!")

# Verify dataset structure
!ls -la /content/datasets/
!ls -la /content/datasets/train/images/ | head -5
```

## Cell 3: Start Concurrent Training
```python
from ultralytics import YOLO
import torch

# Check GPU
print(f"🔥 GPU Available: {torch.cuda.is_available()}")
print(f"📱 Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

# Load different model size for comparison with local training
print("🤖 Loading YOLOv8s model (medium size)...")
model = YOLO('yolov8s.pt')

# Start training with GPU optimization
print("🚀 Starting concurrent training on Colab...")
results = model.train(
    data='/content/datasets/data.yaml',
    epochs=100,
    imgsz=640,
    batch=64,          # Large batch for GPU
    name='colab_concurrent_palm',
    device=0,          # Use GPU
    patience=20,
    save=True,
    save_period=10,
    verbose=True,
    workers=4,
    cache=True         # Cache images for faster training
)

print("✅ Training completed!")
```

## Cell 4: Download Trained Model
```python
# Download the best model
from google.colab import files

# Find the best model
model_path = '/content/runs/detect/colab_concurrent_palm/weights/best.pt'

if os.path.exists(model_path):
    print(f"📥 Downloading trained model...")
    files.download(model_path)
    print("✅ Download complete!")
else:
    print("❌ Model file not found")
    !ls -la /content/runs/detect/colab_concurrent_palm/weights/
```

## Cell 5: Test the Model
```python
# Quick test on validation set
model = YOLO(model_path)
results = model.val(data='/content/datasets/data.yaml')

print(f"📊 Validation Results:")
print(f"mAP50: {results.box.map50:.3f}")
print(f"mAP50-95: {results.box.map:.3f}")
```
'''

    return notebook_code

if __name__ == "__main__":
    success = package_dataset()

    if success:
        # Create notebook code file
        notebook_code = create_colab_notebook_code()
        with open("colab_training_notebook.md", 'w', encoding='utf-8') as f:
            f.write(notebook_code)

        print(f"\nColab notebook code saved to: colab_training_notebook.md")
        print("Copy and paste sections into Google Colab cells")