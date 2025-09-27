import cv2
import numpy as np
import threading
import time
from datetime import datetime
import base64
import os

class VideoProcessor:
    """Handle video processing for camera and file inputs"""

    def __init__(self):
        self.camera = None
        self.is_camera_active = False
        self.camera_thread = None
        self.frame_callback = None
        self.detection_callback = None

        # Video settings
        self.frame_width = 640
        self.frame_height = 480
        self.fps = 30

        # Processing settings
        self.process_every_n_frames = 3  # Process every 3rd frame for performance
        self.frame_count = 0

    def initialize_camera(self, camera_id=0):
        """Initialize camera capture"""
        try:
            self.camera = cv2.VideoCapture(camera_id)
            if not self.camera.isOpened():
                raise Exception(f"Could not open camera {camera_id}")

            # Set camera properties
            self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
            self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
            self.camera.set(cv2.CAP_PROP_FPS, self.fps)

            print(f"Camera {camera_id} initialized successfully")
            return True

        except Exception as e:
            print(f"Error initializing camera: {e}")
            return False

    def start_camera_capture(self, frame_callback=None, detection_callback=None):
        """Start camera capture in a separate thread"""
        if self.is_camera_active:
            print("Camera is already active")
            return False

        if not self.camera or not self.camera.isOpened():
            if not self.initialize_camera():
                return False

        self.frame_callback = frame_callback
        self.detection_callback = detection_callback
        self.is_camera_active = True

        # Start capture thread
        self.camera_thread = threading.Thread(target=self._camera_capture_loop, daemon=True)
        self.camera_thread.start()

        print("Camera capture started")
        return True

    def stop_camera_capture(self):
        """Stop camera capture"""
        self.is_camera_active = False

        if self.camera_thread and self.camera_thread.is_alive():
            self.camera_thread.join(timeout=2)

        if self.camera:
            self.camera.release()
            self.camera = None

        print("Camera capture stopped")

    def _camera_capture_loop(self):
        """Main camera capture loop"""
        while self.is_camera_active and self.camera and self.camera.isOpened():
            ret, frame = self.camera.read()
            if not ret:
                print("Failed to read frame from camera")
                break

            self.frame_count += 1

            # Process frame if callback is provided
            if self.frame_callback:
                try:
                    self.frame_callback(frame, self.frame_count)
                except Exception as e:
                    print(f"Error in frame callback: {e}")

            # Small delay to control frame rate
            time.sleep(1.0 / self.fps)

    def process_video_file(self, video_path, frame_callback=None, detection_callback=None, max_frames=None):
        """Process video file frame by frame"""
        if not os.path.exists(video_path):
            print(f"Video file not found: {video_path}")
            return False

        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                print(f"Could not open video file: {video_path}")
                return False

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)

            print(f"Processing video: {video_path}")
            print(f"Total frames: {total_frames}, FPS: {fps}")

            frame_count = 0
            processed_frames = 0

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_count += 1

                # Process every nth frame for performance
                if frame_count % self.process_every_n_frames == 0:
                    processed_frames += 1

                    if frame_callback:
                        try:
                            frame_callback(frame, frame_count)
                        except Exception as e:
                            print(f"Error in frame callback: {e}")

                    # Control playback speed for demo
                    time.sleep(0.03)  # ~30 FPS playback

                # Stop if max frames reached
                if max_frames and processed_frames >= max_frames:
                    break

            cap.release()
            print(f"Video processing completed. Processed {processed_frames} frames")
            return True

        except Exception as e:
            print(f"Error processing video file: {e}")
            return False

    def draw_detections(self, frame, detections):
        """Draw detection results on frame"""
        if not detections:
            return frame

        # Make a copy to avoid modifying original
        annotated_frame = frame.copy()

        for detection in detections:
            bbox = detection.get('bbox', [])
            confidence = detection.get('confidence', 0.0)
            class_name = detection.get('class', 'Unknown')
            class_id = detection.get('class_id', 0)

            if len(bbox) != 4:
                continue

            x1, y1, x2, y2 = map(int, bbox)

            # Color based on class
            colors = {
                0: (128, 128, 128),  # Gray for janjang_kosong
                1: (0, 255, 255),    # Yellow for kurang_masak
                2: (0, 0, 255),      # Red for tbs_abnormal
                3: (0, 255, 0),      # Green for tbs_masak
                4: (255, 255, 0),    # Cyan for tbs_mentah
                5: (0, 128, 255)     # Orange for terlalu_masak
            }
            color = colors.get(class_id, (255, 255, 255))

            # Draw bounding box
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)

            # Prepare label
            label = f"{class_name}: {confidence:.2f}"

            # Get text size for background
            (text_width, text_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )

            # Draw label background
            cv2.rectangle(
                annotated_frame,
                (x1, y1 - text_height - baseline - 5),
                (x1 + text_width, y1),
                color,
                -1
            )

            # Draw label text
            cv2.putText(
                annotated_frame,
                label,
                (x1, y1 - baseline - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

        return annotated_frame

    def frame_to_base64(self, frame, format='.jpg', quality=80):
        """Convert frame to base64 string for web streaming"""
        try:
            # Encode frame
            encode_params = [cv2.IMWRITE_JPEG_QUALITY, quality]
            _, buffer = cv2.imencode(format, frame, encode_params)

            # Convert to base64
            frame_data = base64.b64encode(buffer).decode('utf-8')
            return frame_data

        except Exception as e:
            print(f"Error converting frame to base64: {e}")
            return None

    def base64_to_frame(self, base64_string):
        """Convert base64 string back to frame"""
        try:
            # Decode base64
            img_data = base64.b64decode(base64_string)

            # Convert to numpy array
            nparr = np.frombuffer(img_data, np.uint8)

            # Decode image
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            return frame

        except Exception as e:
            print(f"Error converting base64 to frame: {e}")
            return None

    def resize_frame(self, frame, width=None, height=None, maintain_aspect=True):
        """Resize frame to specified dimensions"""
        if width is None and height is None:
            return frame

        h, w = frame.shape[:2]

        if maintain_aspect:
            if width and height:
                # Calculate aspect ratio
                aspect = w / h
                if width / height > aspect:
                    width = int(height * aspect)
                else:
                    height = int(width / aspect)
            elif width:
                aspect = w / h
                height = int(width / aspect)
            elif height:
                aspect = w / h
                width = int(height * aspect)

        return cv2.resize(frame, (width, height))

    def add_timestamp(self, frame, position='top-right'):
        """Add timestamp to frame"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Get text size
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7
        thickness = 2
        (text_width, text_height), baseline = cv2.getTextSize(timestamp, font, font_scale, thickness)

        h, w = frame.shape[:2]

        # Calculate position
        if position == 'top-right':
            x = w - text_width - 10
            y = text_height + 10
        elif position == 'top-left':
            x = 10
            y = text_height + 10
        elif position == 'bottom-right':
            x = w - text_width - 10
            y = h - 10
        elif position == 'bottom-left':
            x = 10
            y = h - 10
        else:
            x = 10
            y = text_height + 10

        # Draw background
        cv2.rectangle(frame, (x - 5, y - text_height - 5),
                     (x + text_width + 5, y + baseline + 5), (0, 0, 0), -1)

        # Draw text
        cv2.putText(frame, timestamp, (x, y), font, font_scale, (255, 255, 255), thickness)

        return frame

    def get_camera_properties(self):
        """Get current camera properties"""
        if not self.camera or not self.camera.isOpened():
            return None

        properties = {
            'width': int(self.camera.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(self.camera.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'fps': self.camera.get(cv2.CAP_PROP_FPS),
            'brightness': self.camera.get(cv2.CAP_PROP_BRIGHTNESS),
            'contrast': self.camera.get(cv2.CAP_PROP_CONTRAST),
            'exposure': self.camera.get(cv2.CAP_PROP_EXPOSURE)
        }

        return properties

    def list_available_cameras(self):
        """List available camera devices"""
        available_cameras = []

        for i in range(10):  # Check first 10 camera indices
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                available_cameras.append(i)
                cap.release()

        return available_cameras

    def save_frame(self, frame, filename, directory='static/images'):
        """Save frame to file"""
        try:
            os.makedirs(directory, exist_ok=True)
            filepath = os.path.join(directory, filename)

            success = cv2.imwrite(filepath, frame)
            if success:
                print(f"Frame saved to {filepath}")
                return filepath
            else:
                print(f"Failed to save frame to {filepath}")
                return None

        except Exception as e:
            print(f"Error saving frame: {e}")
            return None