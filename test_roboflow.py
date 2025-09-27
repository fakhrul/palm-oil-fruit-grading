#!/usr/bin/env python3
"""
Test script to verify Roboflow connection and model download
Run this before your demo to ensure everything works
"""

import sys
import os
sys.path.append('.')

from models.roboflow_integration import RoboflowIntegration
from models.palm_classifier import PalmClassifier

def test_roboflow_connection():
    """Test Roboflow API connection"""
    print("=" * 60)
    print("🔬 TESTING ROBOFLOW CONNECTION")
    print("=" * 60)

    rf = RoboflowIntegration()

    # Test API connection
    print("1️⃣ Testing API Key...")
    success = rf.setup_roboflow()

    if success:
        print("✅ Roboflow API connection successful!")
        print(f"   Workspace: {rf.workspace}")
        print(f"   Project: {rf.project}")
        print(f"   Version: {rf.version}")
    else:
        print("❌ Roboflow API connection failed!")
        return False

    # Test dataset download
    print("\n2️⃣ Testing dataset download...")
    try:
        dataset = rf.download_dataset()
        if dataset:
            print("✅ Dataset download successful!")

            # Check for model file
            model_path = rf.get_model_path()
            print(f"   Model path: {model_path}")

            if "best.pt" in model_path and os.path.exists(model_path):
                print("✅ Real palm oil model found!")
                return True
            else:
                print("⚠️ Using fallback model")
                return False
        else:
            print("❌ Dataset download failed!")
            return False

    except Exception as e:
        print(f"❌ Error during download: {e}")
        return False

def test_palm_classifier():
    """Test palm classifier initialization"""
    print("\n" + "=" * 60)
    print("🤖 TESTING PALM CLASSIFIER")
    print("=" * 60)

    try:
        classifier = PalmClassifier()

        # Print model info
        info = classifier.get_model_info()
        print("📊 Model Information:")
        for key, value in info.items():
            print(f"   {key}: {value}")

        # Test detection on a dummy frame
        print("\n3️⃣ Testing detection...")
        import numpy as np
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)

        detections = classifier.detect(dummy_frame)
        print(f"   Detections on dummy frame: {len(detections)}")

        if classifier.using_real_model:
            print("✅ Ready for REAL palm oil classification!")
        else:
            print("⚠️ Using fallback classification")

        return classifier.using_real_model

    except Exception as e:
        print(f"❌ Error testing classifier: {e}")
        return False

def main():
    """Main test function"""
    print("🎯 PALM OIL CLASSIFICATION SYSTEM TEST")
    print("Testing before demo...")
    print()

    # Test Roboflow
    roboflow_ok = test_roboflow_connection()

    # Test Classifier
    classifier_ok = test_palm_classifier()

    # Final status
    print("\n" + "=" * 60)
    print("📋 FINAL TEST RESULTS")
    print("=" * 60)

    if roboflow_ok and classifier_ok:
        print("🎉 ALL TESTS PASSED!")
        print("✅ Real palm oil model is ready for demo")
        print("🚀 Your system will use ACTUAL palm oil classification!")
    elif classifier_ok:
        print("⚠️ PARTIAL SUCCESS")
        print("✅ Classifier works but using fallback model")
        print("🔄 Demo will work but with mapped classifications")
    else:
        print("❌ TESTS FAILED")
        print("🔧 Please check your setup before demo")

    print("\n🎬 Demo readiness:")
    print(f"   Roboflow API: {'✅' if roboflow_ok else '❌'}")
    print(f"   Real Model: {'✅' if classifier_ok else '❌'}")
    print(f"   Demo Ready: {'✅' if classifier_ok else '⚠️'}")

if __name__ == "__main__":
    main()