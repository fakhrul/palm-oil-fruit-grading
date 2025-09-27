# Google Colab Concurrent Training Guide

## Overview
This guide helps you set up concurrent training in Google Colab for faster model training while your local training continues. Colab provides free GPU access that can be 10-50x faster than local CPU training.

## Prerequisites
- Local dataset in `models/datasets/` directory
- Google account for Colab access
- Dataset structured with train/valid/test splits

## Step 1: Package Dataset for Colab

### Run the packaging script:
```bash
python package_for_colab.py
```

This creates:
- `palm_oil_dataset_colab.zip` - Your dataset packaged for Colab
- `colab_training_notebook.md` - Notebook code reference
- Colab-compatible `data.yaml` with correct paths

### What the script does:
- Copies your entire dataset structure
- Creates Colab-compatible paths (`/content/datasets/`)
- Packages everything into a single zip file
- Generates ready-to-use notebook code

## Step 2: Google Colab Setup

### 2.1 Open Google Colab
- Go to: https://colab.research.google.com
- Sign in with your Google account
- Create new notebook

### 2.2 Enable GPU
1. Click `Runtime` → `Change runtime type`
2. Set `Hardware accelerator` to `GPU`
3. Click `Save`

### 2.3 Check GPU availability
```python
# Cell 1: Verify GPU and install packages
!nvidia-smi
!pip install ultralytics
```

## Step 3: Upload and Extract Dataset

```python
# Cell 2: Upload dataset
from google.colab import files
import zipfile
import os

# Upload your dataset zip file
print("Please upload your dataset zip file:")
uploaded = files.upload()

# Extract the dataset
for filename in uploaded.keys():
    print(f"Extracting {filename}...")
    with zipfile.ZipFile(filename, 'r') as zip_ref:
        zip_ref.extractall('/content/')
    print("Dataset extracted successfully!")

# Verify structure
!ls -la /content/datasets/
!ls -la /content/datasets/train/images/ | head -5
```

## Step 4: Start Concurrent Training

```python
# Cell 3: Training configuration
from ultralytics import YOLO
import torch

# Check GPU
print(f"GPU Available: {torch.cuda.is_available()}")
print(f"Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

# Load model (use different size than local for comparison)
print("Loading YOLOv8s model...")
model = YOLO('yolov8s.pt')  # Medium size vs local nano

# Start training with GPU optimization
print("Starting concurrent training...")
results = model.train(
    data='/content/datasets/data.yaml',
    epochs=100,           # More epochs since GPU is faster
    imgsz=640,
    batch=64,             # Large batch for GPU (vs 16 local)
    name='colab_concurrent',
    device=0,             # Use GPU
    patience=20,
    save=True,
    save_period=10,       # Save checkpoint every 10 epochs
    verbose=True,
    workers=4,
    cache=True            # Cache images for faster training
)

print("Training completed!")
```

## Step 5: Download Trained Model

```python
# Cell 4: Download results
from google.colab import files

# Download the best model
model_path = '/content/runs/detect/colab_concurrent/weights/best.pt'

if os.path.exists(model_path):
    print("Downloading trained model...")
    files.download(model_path)
    print("Download complete!")
else:
    print("Model file not found")
    !ls -la /content/runs/detect/colab_concurrent/weights/
```

## Step 6: Quick Validation

```python
# Cell 5: Test the model
model = YOLO(model_path)
results = model.val(data='/content/datasets/data.yaml')

print(f"Validation Results:")
print(f"mAP50: {results.box.map50:.3f}")
print(f"mAP50-95: {results.box.map:.3f}")
```

## Performance Comparison

| Aspect | Local Training | Colab Training |
|--------|---------------|----------------|
| Hardware | CPU | GPU (T4/V100/A100) |
| Time per epoch | ~13 minutes | ~1-2 minutes |
| Batch size | 16 | 64 |
| Model size | YOLOv8n | YOLOv8s |
| Total time (100 epochs) | ~22 hours | ~2-3 hours |
| Cost | Free | Free (with limits) |

## Tips for Different Datasets

### For New Datasets:

1. **Update the packaging script** if class names change:
   ```python
   # In package_for_colab.py, modify:
   expected_classes = [
       'Your_Class_1',
       'Your_Class_2',
       # ... add your classes
   ]
   ```

2. **Adjust training parameters** based on dataset size:
   - Small dataset (<500 images): epochs=50, batch=32
   - Medium dataset (500-2000): epochs=100, batch=64
   - Large dataset (>2000): epochs=150, batch=64+

3. **Model size selection**:
   - YOLOv8n: Fastest, least accurate
   - YOLOv8s: Good balance (recommended)
   - YOLOv8m: Better accuracy, slower
   - YOLOv8l/x: Best accuracy, slowest

### For Different Project Structures:

If your dataset is in a different location, update `package_for_colab.py`:
```python
# Change this line:
dataset_path = "models/datasets"
# To your dataset path:
dataset_path = "path/to/your/dataset"
```

## Troubleshooting

### Common Issues:

1. **GPU not available**: Runtime → Factory reset runtime, then change runtime type
2. **Out of memory**: Reduce batch size (64 → 32 → 16)
3. **Upload fails**: Ensure zip file is <200MB
4. **Training fails**: Check data.yaml paths are correct

### Colab Limits:
- 12-hour session limit (training will stop)
- GPU time limits (varies by account type)
- Storage limits (~15GB)

### Best Practices:
- Save checkpoints frequently (`save_period=10`)
- Download models immediately after training
- Use Colab Pro for longer sessions if needed
- Monitor training progress regularly

## File Organization

After completion, you'll have:
```
project/
├── models/
│   ├── datasets/           # Original dataset
│   ├── palm_oil_best.pt   # Local trained model
│   └── colab_best.pt      # Downloaded Colab model
├── palm_oil_dataset_colab.zip  # Packaged dataset
├── package_for_colab.py        # Packaging script
├── colab_training_notebook.md  # Notebook reference
└── COLAB_TRAINING_GUIDE.md     # This guide
```

## Next Steps

1. Compare model performance (local vs Colab)
2. Use the best performing model for your application
3. Consider ensemble methods combining both models
4. Document results for future reference

---

**Note**: This guide is reusable for any new datasets. Just update the class names and dataset paths as needed.