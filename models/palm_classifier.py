import cv2
import numpy as np
from ultralytics import YOLO
import random
import json
import os
from .roboflow_integration import RoboflowIntegration
from .object_tracker import ObjectTracker

class PalmClassifier:
    """Palm oil fruit classification using YOLOv8"""

    def __init__(self, model_path=None, conf_threshold=0.5):
        self.conf_threshold = conf_threshold
        self.model = None
        self.roboflow = RoboflowIntegration()

        # Palm oil class names (from Roboflow dataset)
        self.palm_class_names = {
            0: "janjang_kosong",      # Empty bunches
            1: "kurang_masak",        # Underripe
            2: "tbs_abnormal",        # Abnormal bunches
            3: "tbs_masak",           # Ripe
            4: "tbs_mentah",          # Unripe
            5: "terlalu_masak"        # Overripe
        }

        # COCO class names for YOLOv8 generic model
        self.coco_class_names = {
            0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "airplane", 5: "bus",
            6: "train", 7: "truck", 8: "boat", 9: "traffic light", 10: "fire hydrant",
            11: "stop sign", 12: "parking meter", 13: "bench", 14: "bird", 15: "cat",
            16: "dog", 17: "horse", 18: "sheep", 19: "cow", 20: "elephant", 21: "bear",
            22: "zebra", 23: "giraffe", 24: "backpack", 25: "umbrella", 26: "handbag",
            27: "tie", 28: "suitcase", 29: "frisbee", 30: "skis", 31: "snowboard",
            32: "sports ball", 33: "kite", 34: "baseball bat", 35: "baseball glove",
            36: "skateboard", 37: "surfboard", 38: "tennis racket", 39: "bottle",
            40: "wine glass", 41: "cup", 42: "fork", 43: "knife", 44: "spoon", 45: "bowl",
            46: "banana", 47: "apple", 48: "sandwich", 49: "orange", 50: "broccoli",
            51: "carrot", 52: "hot dog", 53: "pizza", 54: "donut", 55: "cake",
            56: "chair", 57: "couch", 58: "potted plant", 59: "bed", 60: "dining table",
            61: "toilet", 62: "tv", 63: "laptop", 64: "mouse", 65: "remote", 66: "keyboard",
            67: "cell phone", 68: "microwave", 69: "oven", 70: "toaster", 71: "sink",
            72: "refrigerator", 73: "book", 74: "clock", 75: "vase", 76: "scissors",
            77: "teddy bear", 78: "hair drier", 79: "toothbrush"
        }

        # Model type and current class names (will be set in load_model)
        self.model_type = "unknown"
        self.class_names = self.palm_class_names  # Default to palm oil classes

        # Colors for each class (BGR format for OpenCV)
        self.class_colors = {
            0: (128, 128, 128),       # Gray for empty
            1: (0, 255, 255),         # Yellow for underripe
            2: (0, 0, 255),           # Red for abnormal
            3: (0, 255, 0),           # Green for ripe
            4: (255, 255, 0),         # Cyan for unripe
            5: (0, 128, 255)          # Orange for overripe
        }

        # Initialize Roboflow connection
        print("Initializing Roboflow connection...")
        self.roboflow.setup_roboflow()

        # Initialize object tracker
        self.tracker = ObjectTracker(iou_threshold=0.3, max_frames_to_keep=10)

        # Tracking visualization settings
        self.show_tracking_trails = True  # Set to False to disable trails

        # Initialize model
        self.load_model(model_path)

        # Model status
        self.using_real_model = False
        self.frame_count = 0

    def load_model(self, model_path=None):
        """Load YOLOv8 model or setup Roboflow inference"""
        try:
            if model_path is None:
                # Get model from Roboflow integration
                model_path = self.roboflow.get_model_path()

            print(f"Loading model from: {model_path}")

            # Load local YOLO model
            self.model = YOLO(model_path)

            # Detect model type and set appropriate class names
            if ("palm_oil" in str(model_path) and "best.pt" in str(model_path)) or \
               ("best.pt" in str(model_path) and ("trained" in str(model_path) or "datasets" in str(model_path))):
                print("Successfully loaded REAL local palm oil classification model!")
                print("Model trained on 6 palm oil fruit categories")
                print("OFFLINE DEMO READY!")
                self.using_real_model = True
                self.model_type = "palm_oil_trained"
                self.class_names = self.palm_class_names
            elif "yolov8n.pt" in str(model_path):
                print("Using pretrained YOLOv8 with COCO class names")
                print("Will show generic object detection results (person, car, cat, etc.)")
                self.using_real_model = False
                self.model_type = "yolov8_generic"
                self.class_names = self.coco_class_names
            else:
                print(f"Loaded custom model: {model_path}")
                print("Assuming palm oil trained model")
                self.using_real_model = True
                self.model_type = "custom_palm_oil"
                self.class_names = self.palm_class_names

            print(f"Confidence threshold: {self.conf_threshold}")
            print(f"Classes: {list(self.class_names.values())}")

        except Exception as e:
            print(f"Error loading model: {e}")
            print("Falling back to mock detection mode")
            self.using_real_model = False
            self.model = None

    def detect(self, frame):
        """Detect palm oil fruits in frame and track them"""
        if self.model is None:
            raw_detections = self.generate_mock_detections(frame)
        else:
            raw_detections = self._run_inference(frame)

        # Update tracker with new detections to get object IDs
        tracked_detections = self.tracker.update(raw_detections)

        return tracked_detections

    def _run_inference(self, frame):
        """Run actual model inference"""
        try:
            # Run inference
            results = self.model(frame, conf=self.conf_threshold)

            detections = []
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        # Extract box coordinates and confidence
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        confidence = box.conf[0].cpu().numpy()
                        class_id = int(box.cls[0].cpu().numpy())

                        # Use appropriate class names based on model type
                        if class_id in self.class_names:
                            actual_class_id = class_id
                            actual_class_name = self.class_names[class_id]
                        else:
                            # Skip unknown classes (common when using wrong model for environment)
                            continue

                        detection = {
                            'bbox': [int(x1), int(y1), int(x2), int(y2)],
                            'confidence': float(confidence),
                            'class_id': actual_class_id,
                            'class': actual_class_name
                        }
                        detections.append(detection)

            return detections

        except Exception as e:
            print(f"Error during detection: {e}")
            return []

    def map_to_palm_class(self, yolo_class_id, confidence):
        """Map YOLO class IDs to palm oil fruit classes"""
        # YOLO COCO classes that might be relevant:
        # 47: apple, 46: banana, 50: orange, 51: broccoli, 52: carrot
        # We'll map these to palm oil categories for demo

        if yolo_class_id in [47, 46, 50]:  # apple, banana, orange - treat as fruits
            if confidence > 0.8:
                return 3, "tbs_masak"      # High confidence = ripe
            elif confidence > 0.6:
                return 1, "kurang_masak"   # Medium confidence = underripe
            else:
                return 4, "tbs_mentah"     # Low confidence = unripe
        elif yolo_class_id in [51, 52]:   # broccoli, carrot - treat as abnormal
            return 2, "tbs_abnormal"
        elif yolo_class_id == 0:          # person - might block view
            return 0, "janjang_kosong"
        else:
            # For demo, randomly assign based on object characteristics
            import random
            random.seed(int(confidence * 1000))
            class_weights = [0.05, 0.15, 0.05, 0.60, 0.10, 0.05]
            selected_id = random.choices(range(6), weights=class_weights)[0]
            return selected_id, self.class_names[selected_id]

    def generate_mock_detections(self, frame):
        """Generate realistic mock detections for demo purposes"""
        self.frame_count += 1

        # Only generate detections every few frames to simulate realistic processing
        if self.frame_count % 10 != 0:
            return []

        height, width = frame.shape[:2]
        detections = []

        # Generate 2-5 random detections per frame
        num_detections = random.randint(0, 3)  # Sometimes no detections

        for _ in range(num_detections):
            # Random position and size
            x1 = random.randint(50, width - 200)
            y1 = random.randint(50, height - 150)
            w = random.randint(80, 150)
            h = random.randint(60, 120)
            x2 = min(x1 + w, width - 10)
            y2 = min(y1 + h, height - 10)

            # Weighted random class selection (more ripe fruits for realistic demo)
            class_weights = [0.05, 0.15, 0.05, 0.60, 0.10, 0.05]  # Favor ripe fruits
            class_id = random.choices(range(6), weights=class_weights)[0]

            # Random confidence between 0.6 and 0.95
            confidence = random.uniform(0.6, 0.95)

            detection = {
                'bbox': [x1, y1, x2, y2],
                'confidence': confidence,
                'class_id': class_id,
                'class': self.class_names[class_id]
            }
            detections.append(detection)

        return detections

    def _get_text_color(self, bg_color):
        """Get appropriate text color based on background brightness"""
        # Calculate brightness using luminance formula
        b, g, r = bg_color
        brightness = (0.299 * r + 0.587 * g + 0.114 * b)

        # Use black text on bright backgrounds, white text on dark backgrounds
        return (0, 0, 0) if brightness > 127 else (255, 255, 255)

    def draw_detections(self, frame, detections):
        """Draw bounding boxes and labels on frame with object IDs"""
        # First, draw tracking trails for all tracked objects (if enabled)
        if self.show_tracking_trails:
            self._draw_tracking_trails(frame)

        for detection in detections:
            bbox = detection['bbox']
            confidence = detection['confidence']
            class_id = detection['class_id']
            class_name = detection['class']
            object_id = detection.get('object_id', '?')

            x1, y1, x2, y2 = bbox
            color = self.class_colors.get(class_id, (255, 255, 255))

            # Draw bounding box with thicker line for tracked objects
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)

            # Prepare label with object ID
            label = f"ID:{object_id} {class_name}: {confidence:.2f}"

            # Get text size for background
            (text_width, text_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )

            # Draw label background with slight transparency effect
            cv2.rectangle(
                frame,
                (x1, y1 - text_height - baseline - 5),
                (x1 + text_width + 4, y1),
                color,
                -1
            )

            # Get appropriate text color based on background
            text_color = self._get_text_color(color)

            # Draw label text with adaptive color
            cv2.putText(
                frame,
                label,
                (x1 + 2, y1 - baseline - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                text_color,
                2
            )

            # Draw small object ID badge in corner for easy identification
            id_label = f"#{object_id}"
            (id_width, id_height), id_baseline = cv2.getTextSize(
                id_label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2
            )

            # Draw ID badge in top-right corner of bbox
            id_x = x2 - id_width - 5
            id_y = y1 + id_height + 5

            cv2.rectangle(
                frame,
                (id_x - 2, id_y - id_height - 2),
                (id_x + id_width + 2, id_y + 2),
                (0, 0, 0),  # Black background for ID
                -1
            )

            cv2.putText(
                frame,
                id_label,
                (id_x, id_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),  # White text for ID
                2
            )

        return frame

    def _draw_tracking_trails(self, frame):
        """Draw tracking trails showing object movement paths"""
        for track_id, track_obj in self.tracker.tracked_objects.items():
            if len(track_obj.position_history) < 2:
                continue  # Need at least 2 points to draw a trail

            # Get color for this object's class
            color = self.class_colors.get(track_obj.class_id, (255, 255, 255))

            # Make trail color slightly transparent by reducing intensity
            trail_color = tuple(int(c * 0.7) for c in color)

            # Draw lines connecting the position history
            points = track_obj.position_history
            for i in range(1, len(points)):
                # Draw line between consecutive points
                cv2.line(frame, points[i-1], points[i], trail_color, 2)

                # Draw small circle at each point (gets smaller for older points)
                alpha = (i / len(points))  # Newer points are more opaque
                radius = max(2, int(4 * alpha))
                cv2.circle(frame, points[i], radius, trail_color, -1)

            # Draw a larger circle at the current position
            if points:
                current_pos = points[-1]
                cv2.circle(frame, current_pos, 6, color, 2)  # Hollow circle for current position

    def get_class_statistics(self, detections):
        """Get statistics from detections"""
        stats = {class_name: 0 for class_name in self.class_names.values()}
        stats['total'] = len(detections)

        for detection in detections:
            class_name = detection['class']
            if class_name in stats:
                stats[class_name] += 1

        return stats

    def get_tracking_statistics(self):
        """Get comprehensive tracking statistics"""
        return self.tracker.get_tracking_statistics()

    def reset_tracking(self):
        """Reset tracker for new session"""
        self.tracker.reset()

    def predict_single_image(self, image_path):
        """Predict on a single image file"""
        try:
            frame = cv2.imread(image_path)
            if frame is None:
                raise ValueError(f"Could not load image: {image_path}")

            detections = self.detect(frame)
            annotated_frame = self.draw_detections(frame.copy(), detections)
            stats = self.get_class_statistics(detections)

            return {
                'detections': detections,
                'annotated_frame': annotated_frame,
                'statistics': stats
            }

        except Exception as e:
            print(f"Error predicting on image {image_path}: {e}")
            return None

    def save_detection_results(self, detections, output_path):
        """Save detection results to JSON file"""
        try:
            results = {
                'timestamp': str(np.datetime64('now')),
                'detections': detections,
                'statistics': self.get_class_statistics(detections)
            }

            with open(output_path, 'w') as f:
                json.dump(results, f, indent=2)

            print(f"Detection results saved to {output_path}")
            return True

        except Exception as e:
            print(f"Error saving results: {e}")
            return False

    def get_model_info(self):
        """Get model information"""
        # Check if we have a locally trained model
        offline_ready = False
        if self.using_real_model and hasattr(self.model, 'pt') and self.model is not None:
            model_path = str(self.model.model_path) if hasattr(self.model, 'model_path') else str(self.model)
            if "palm_oil" in model_path or ("best.pt" in model_path and "trained" in model_path):
                offline_ready = True

        # Determine display model type based on actual model type
        if self.model_type == "palm_oil_trained":
            display_type = 'Local Trained Palm Oil Model (OFFLINE)'
        elif self.model_type == "custom_palm_oil":
            display_type = 'Real Palm Oil Model'
        elif self.model_type == "yolov8_generic":
            display_type = 'YOLOv8 Generic (COCO Classes)'
        else:
            display_type = 'Unknown Model Type'

        return {
            'model_loaded': self.model is not None,
            'using_real_model': self.using_real_model,
            'offline_ready': offline_ready,
            'model_type': display_type,
            'internal_model_type': self.model_type,
            'confidence_threshold': self.conf_threshold,
            'classes': self.class_names,
            'num_classes': len(self.class_names),
            'roboflow_connected': self.roboflow.rf is not None
        }

    def check_real_model_available(self):
        """Check if real model can be downloaded"""
        try:
            return self.roboflow.setup_roboflow()
        except:
            return False