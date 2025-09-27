#!/usr/bin/env python3
"""
Train a local YOLOv8 model using the downloaded Roboflow dataset
This creates an offline-capable palm oil classification model
"""

import os
import sys
from ultralytics import YOLO
import yaml
from pathlib import Path

def check_dataset():
    """Check if the dataset is properly downloaded"""
    data_yaml_path = "models/datasets/data.yaml"

    if not os.path.exists(data_yaml_path):
        print("❌ Dataset not found! Please run 'python test_roboflow.py' first to download the dataset.")
        return False

    # Check if image folders exist
    required_folders = [
        "models/datasets/train/images",
        "models/datasets/valid/images",
        "models/datasets/test/images"
    ]

    for folder in required_folders:
        if not os.path.exists(folder):
            print(f"❌ Required folder missing: {folder}")
            return False

    print("✅ Dataset structure verified")
    return True

def update_data_yaml():
    """Update the data.yaml file with absolute paths"""
    data_yaml_path = "models/datasets/data.yaml"

    # Read existing data.yaml
    with open(data_yaml_path, 'r') as f:
        data = yaml.safe_load(f)

    # Get absolute path to the dataset directory
    base_path = os.path.abspath("models/datasets")

    # Update paths to be absolute
    data['train'] = f"{base_path}/train/images"
    data['val'] = f"{base_path}/valid/images"
    data['test'] = f"{base_path}/test/images"

    # Ensure we have the correct class names
    expected_classes = [
        'Janjang kosong',
        'Kurang masak',
        'TBS abnormal',
        'TBS masak',
        'TBS mentah',
        'Terlalu masak'
    ]

    data['names'] = expected_classes
    data['nc'] = len(expected_classes)

    # Write updated data.yaml
    with open(data_yaml_path, 'w') as f:
        yaml.dump(data, f, default_flow_style=False)

    print(f"✅ Updated data.yaml with absolute paths")
    print(f"   Train: {data['train']}")
    print(f"   Val: {data['val']}")
    print(f"   Classes: {data['nc']} ({', '.join(data['names'])})")

    return data_yaml_path

def count_images():
    """Count images in each split"""
    splits = {
        'train': 'models/datasets/train/images',
        'valid': 'models/datasets/valid/images',
        'test': 'models/datasets/test/images'
    }

    counts = {}
    total = 0

    for split, path in splits.items():
        if os.path.exists(path):
            image_files = [f for f in os.listdir(path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            counts[split] = len(image_files)
            total += len(image_files)
        else:
            counts[split] = 0

    print(f"📊 Dataset Statistics:")
    print(f"   Train: {counts['train']} images")
    print(f"   Valid: {counts['valid']} images")
    print(f"   Test: {counts['test']} images")
    print(f"   Total: {total} images")

    return counts, total

def train_model(data_yaml_path, epochs=50):
    """Train the YOLOv8 model"""
    print("=" * 60)
    print("🚀 STARTING LOCAL MODEL TRAINING")
    print("=" * 60)

    try:
        # Initialize YOLOv8 model (start with pretrained weights)
        print("🔄 Loading YOLOv8n pretrained model...")
        model = YOLO('yolov8n.pt')  # Start with YOLOv8 nano for faster training

        # Create output directory
        output_dir = "models/trained"
        os.makedirs(output_dir, exist_ok=True)

        print(f"📁 Training output will be saved to: {output_dir}")
        print(f"⏱️ Training for {epochs} epochs...")
        print("🔥 This will take approximately 10-20 minutes depending on your hardware")
        print("")

        # Start training
        results = model.train(
            data=data_yaml_path,
            epochs=epochs,
            imgsz=640,
            batch=16,
            name='palm_oil_model',
            project=output_dir,
            save=True,
            save_period=10,  # Save checkpoint every 10 epochs
            patience=10,     # Early stopping patience
            verbose=True
        )

        print("\n" + "=" * 60)
        print("✅ TRAINING COMPLETED!")
        print("=" * 60)

        # Find the best model
        best_model_path = f"{output_dir}/palm_oil_model/weights/best.pt"

        if os.path.exists(best_model_path):
            print(f"🎯 Best model saved at: {best_model_path}")

            # Copy to easier location
            final_model_path = "models/palm_oil_best.pt"
            import shutil
            shutil.copy2(best_model_path, final_model_path)
            print(f"📋 Model copied to: {final_model_path}")

            return final_model_path
        else:
            print("❌ Best model not found at expected location")
            return None

    except Exception as e:
        print(f"❌ Error during training: {e}")
        return None

def validate_model(model_path):
    """Validate the trained model"""
    print("\n" + "=" * 60)
    print("🧪 VALIDATING TRAINED MODEL")
    print("=" * 60)

    try:
        # Load the trained model
        model = YOLO(model_path)

        # Run validation
        data_yaml_path = "models/datasets/data.yaml"
        results = model.val(data=data_yaml_path)

        print("✅ Model validation completed!")
        print(f"📊 mAP50: {results.box.map50:.3f}")
        print(f"📊 mAP50-95: {results.box.map:.3f}")

        return True

    except Exception as e:
        print(f"❌ Error during validation: {e}")
        return False

def test_inference(model_path):
    """Test inference on a sample image"""
    print("\n" + "=" * 60)
    print("🔍 TESTING INFERENCE")
    print("=" * 60)

    try:
        model = YOLO(model_path)

        # Find a test image
        test_images_dir = "models/datasets/test/images"
        if os.path.exists(test_images_dir):
            test_images = [f for f in os.listdir(test_images_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

            if test_images:
                test_image_path = os.path.join(test_images_dir, test_images[0])
                print(f"🖼️ Testing on: {test_image_path}")

                # Run inference
                results = model(test_image_path)

                # Print results
                for result in results:
                    boxes = result.boxes
                    if boxes is not None:
                        print(f"🎯 Found {len(boxes)} detections:")
                        for i, box in enumerate(boxes):
                            class_id = int(box.cls[0])
                            confidence = box.conf[0]
                            class_name = model.names[class_id]
                            print(f"   {i+1}. {class_name}: {confidence:.3f}")
                    else:
                        print("🔍 No detections found")

                return True
            else:
                print("❌ No test images found")
                return False
        else:
            print("❌ Test images directory not found")
            return False

    except Exception as e:
        print(f"❌ Error during inference test: {e}")
        return False

def main():
    """Main training function"""
    print("🌴 PALM OIL LOCAL MODEL TRAINING")
    print("=" * 60)
    print("This will create an offline-capable palm oil classification model")
    print("for your demo tomorrow.")
    print("")

    # Step 1: Check dataset
    if not check_dataset():
        return False

    # Step 2: Count images
    counts, total = count_images()
    if total < 10:
        print("❌ Not enough images for training. Need at least 10 total images.")
        return False

    # Step 3: Update data.yaml
    data_yaml_path = update_data_yaml()

    # Step 4: Train model
    print(f"\n🚀 Ready to train with {total} images")

    # Adjust epochs based on dataset size
    if total < 100:
        epochs = 30  # Fewer epochs for small dataset
    elif total < 500:
        epochs = 50
    else:
        epochs = 100

    print(f"⏱️ Will train for {epochs} epochs (adjusted for dataset size)")

    # Confirm training
    response = input("\n🔥 Start training? This will take 10-20 minutes. (y/n): ")
    if response.lower() != 'y':
        print("❌ Training cancelled")
        return False

    # Start training
    model_path = train_model(data_yaml_path, epochs)

    if model_path and os.path.exists(model_path):
        print(f"\n🎉 SUCCESS! Trained model ready at: {model_path}")

        # Validate model
        validate_model(model_path)

        # Test inference
        test_inference(model_path)

        print("\n" + "=" * 60)
        print("🎯 READY FOR OFFLINE DEMO!")
        print("=" * 60)
        print(f"✅ Your local palm oil model: {model_path}")
        print("✅ Works completely offline")
        print("✅ Trained on your actual dataset")
        print("✅ 6 palm oil fruit categories")
        print("\n🚀 Now run: python app.py")

        return True
    else:
        print("❌ Training failed")
        return False

if __name__ == "__main__":
    success = main()
    if not success:
        sys.exit(1)