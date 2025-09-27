#!/usr/bin/env python3
"""
Setup script for offline demo
Ensures everything is ready for tomorrow's demo without internet
"""

import os
import sys

def check_requirements():
    """Check if all requirements are met for offline demo"""
    print("🔍 CHECKING OFFLINE DEMO REQUIREMENTS")
    print("=" * 50)

    issues = []
    ready = True

    # Check 1: Dataset downloaded
    if os.path.exists("models/datasets/data.yaml"):
        print("✅ Dataset downloaded")
    else:
        print("❌ Dataset not downloaded")
        issues.append("Run 'python test_roboflow.py' to download dataset")
        ready = False

    # Check 2: Trained model exists
    model_paths = [
        "models/palm_oil_best.pt",
        "models/trained/palm_oil_model/weights/best.pt"
    ]

    model_found = False
    for path in model_paths:
        if os.path.exists(path):
            print(f"✅ Trained model found: {path}")
            model_found = True
            break

    if not model_found:
        print("❌ No trained model found")
        issues.append("Run 'python train_local_model.py' to train offline model")
        ready = False

    # Check 3: Dependencies
    try:
        import ultralytics
        import cv2
        import flask
        print("✅ All dependencies installed")
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        issues.append("Install dependencies with 'conda env create -f environment.yml'")
        ready = False

    # Check 4: Sample data
    if os.path.exists("palm_oil_grading.db"):
        print("✅ Database ready")
    else:
        print("⚠️ Database will be created on first run")

    print("\n" + "=" * 50)
    if ready:
        print("🎉 OFFLINE DEMO READY!")
        print("✅ All requirements met")
        print("🚀 Run 'python app.py' to start demo")
    else:
        print("❌ DEMO NOT READY")
        print("🔧 Issues to fix:")
        for issue in issues:
            print(f"   - {issue}")

    return ready

def main():
    """Main setup function"""
    print("🌴 PALM OIL OFFLINE DEMO SETUP")
    print("=" * 50)
    print("Checking if everything is ready for tomorrow's offline demo...")
    print("")

    ready = check_requirements()

    if ready:
        print("\n🎯 DEMO INSTRUCTIONS:")
        print("1. Disconnect from internet (optional but recommended)")
        print("2. Run: python app.py")
        print("3. Open: http://localhost:5000")
        print("4. Start session → Start camera → Show real-time AI detection")
        print("5. Your system will use the locally trained model!")
    else:
        print("\n🔧 SETUP STEPS:")
        print("1. conda activate palm-oil-grader")
        print("2. python test_roboflow.py  # Download dataset")
        print("3. python train_local_model.py  # Train offline model")
        print("4. python setup_offline_demo.py  # Verify setup")

if __name__ == "__main__":
    main()