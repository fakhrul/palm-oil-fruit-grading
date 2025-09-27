#!/usr/bin/env python3
"""
Test script to verify video processing and SocketIO events
"""
import cv2
import base64
import time
from models.palm_classifier import PalmClassifier
from utils.video_processor import VideoProcessor

def test_video_processing(video_path):
    """Test video processing without Flask/SocketIO"""
    print(f"=== TESTING VIDEO PROCESSING: {video_path} ===")

    # Initialize components
    palm_classifier = PalmClassifier()
    video_processor = VideoProcessor()

    # Detection statistics
    detection_stats = {
        'total_fruits': 0,
        'janjang_kosong': 0,
        'kurang_masak': 0,
        'tbs_abnormal': 0,
        'tbs_masak': 0,
        'tbs_mentah': 0,
        'terlalu_masak': 0
    }

    # Open video file
    video_cap = cv2.VideoCapture(video_path)

    if not video_cap.isOpened():
        print(f"Error: Could not open video file: {video_path}")
        return False

    # Get video properties
    fps = video_cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(video_cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0

    print(f"Video opened successfully")
    print(f"FPS: {fps}, Total frames: {total_frames}, Duration: {duration:.2f}s")

    frame_count = 0
    start_time = time.time()

    # Process first 10 frames to test
    while frame_count < 10:
        ret, frame = video_cap.read()
        if not ret:
            break

        frame_count += 1

        try:
            # Run detection
            detections = palm_classifier.detect(frame)

            print(f"Frame {frame_count}: Detected {len(detections)} objects")
            for i, detection in enumerate(detections[:3]):  # Show first 3 detections
                print(f"  Detection {i+1}: {detection['class']} - {detection['confidence']:.2f}")

            # Update statistics
            for detection in detections:
                class_name = detection['class']
                if class_name in detection_stats:
                    detection_stats[class_name] += 1
                    detection_stats['total_fruits'] += 1

            # Draw bounding boxes and labels
            annotated_frame = video_processor.draw_detections(frame, detections)

            # Resize frame for faster transmission (same as Flask app)
            height, width = annotated_frame.shape[:2]
            if width > 800:
                scale = 800 / width
                new_width = 800
                new_height = int(height * scale)
                annotated_frame = cv2.resize(annotated_frame, (new_width, new_height))

            # Convert frame to base64 (same as Flask app)
            _, buffer = cv2.imencode('.jpg', annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
            frame_data = base64.b64encode(buffer).decode('utf-8')

            print(f"Frame {frame_count}: Encoded to {len(frame_data)} characters")

            # Simulate what would be emitted via SocketIO
            video_frame_data = {
                'frame': frame_data,
                'detections': detections,
                'stats': detection_stats,
                'video_progress': {
                    'current_frame': frame_count,
                    'total_frames': total_frames,
                    'percentage': (frame_count / total_frames) * 100 if total_frames > 0 else 0
                },
                'timestamp': time.time()
            }

            print(f"Frame {frame_count}: Ready for SocketIO emission")
            print(f"   Data keys: {list(video_frame_data.keys())}")
            print(f"   Frame data length: {len(video_frame_data['frame'])}")
            print(f"   Detections count: {len(video_frame_data['detections'])}")
            print()

        except Exception as e:
            print(f"Error processing frame {frame_count}: {e}")
            return False

    # Cleanup
    video_cap.release()

    elapsed_time = time.time() - start_time
    print(f"Processing completed: {frame_count} frames in {elapsed_time:.2f}s")
    print(f"Final statistics: {detection_stats}")

    return True

if __name__ == "__main__":
    video_path = "C:\\Programming\\FgvOilPalmFruitGrading\\samples\\video1.mp4"
    success = test_video_processing(video_path)

    if success:
        print("\nVideo processing test PASSED")
        print("This confirms the backend processing is working correctly")
        print("The issue is likely in SocketIO event transmission or frontend reception")
    else:
        print("\nVideo processing test FAILED")
        print("There's an issue with the video processing pipeline")