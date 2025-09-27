from flask import Flask, render_template, jsonify, request, Response
from flask_socketio import SocketIO, emit
import cv2
import json
import sqlite3
from datetime import datetime, timedelta
import threading
import time
import os
import base64

from models.palm_classifier import PalmClassifier
from models.model_manager import model_manager
from database.db_manager import DatabaseManager
from utils.video_processor import VideoProcessor

# Global variable to store latest frame data for polling
latest_frame_data = None

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'
socketio = SocketIO(app, cors_allowed_origins="*",
                   max_http_buffer_size=100*1024*1024,  # 100MB
                   ping_timeout=60,
                   ping_interval=25)

# Initialize components
db_manager = DatabaseManager()
palm_classifier = None  # Lazy initialization - will be created when session starts
video_processor = VideoProcessor()

# Global variables for session management
current_session = None
camera_active = False

def ensure_palm_classifier():
    """Ensure palm_classifier is initialized (lazy loading)"""
    global palm_classifier
    if palm_classifier is None:
        print("[CLASSIFIER] Initializing palm classifier (lazy loading)...")
        palm_classifier = PalmClassifier()
        print("[CLASSIFIER] Palm classifier initialized successfully")
    return palm_classifier

# Video processing control variables
video_processing_active = False
video_processing_paused = False
video_cap = None
detection_stats = {
    'total_fruits': 0,
    'janjang_kosong': 0,
    'kurang_masak': 0,
    'tbs_abnormal': 0,
    'tbs_masak': 0,
    'tbs_mentah': 0,
    'terlalu_masak': 0
}

@app.route('/')
def dashboard():
    """Main dashboard route"""
    return render_template('dashboard.html')

@app.route('/records')
def records():
    """Records page route"""
    return render_template('records.html')

@app.route('/api/stats')
def get_stats():
    """Get current detection statistics"""
    # Calculate percentages
    total = detection_stats['total_fruits']
    if total > 0:
        stats = {
            'total_fruits': total,
            'empty_bunches': detection_stats['janjang_kosong'],
            'underripe': detection_stats['kurang_masak'],
            'abnormal_bunches': detection_stats['tbs_abnormal'],
            'ripe': detection_stats['tbs_masak'],
            'unripe': detection_stats['tbs_mentah'],
            'overripe': detection_stats['terlalu_masak'],
            'empty_bunches_percentage': round((detection_stats['janjang_kosong'] / total) * 100, 1),
            'underripe_percentage': round((detection_stats['kurang_masak'] / total) * 100, 1),
            'abnormal_bunches_percentage': round((detection_stats['tbs_abnormal'] / total) * 100, 1),
            'ripe_percentage': round((detection_stats['tbs_masak'] / total) * 100, 1),
            'unripe_percentage': round((detection_stats['tbs_mentah'] / total) * 100, 1),
            'overripe_percentage': round((detection_stats['terlalu_masak'] / total) * 100, 1)
        }
    else:
        stats = {
            'total_fruits': 0,
            'empty_bunches': 0,
            'underripe': 0,
            'abnormal_bunches': 0,
            'ripe': 0,
            'unripe': 0,
            'overripe': 0,
            'empty_bunches_percentage': 0,
            'underripe_percentage': 0,
            'abnormal_bunches_percentage': 0,
            'ripe_percentage': 0,
            'unripe_percentage': 0,
            'overripe_percentage': 0
        }

    return jsonify(stats)

@app.route('/api/recent_records')
def get_recent_records():
    """Get recent task records"""
    records = db_manager.get_recent_tasks(limit=5)
    return jsonify(records)

@app.route('/api/all_records')
def get_all_records():
    """Get all task records with filtering"""
    search = request.args.get('search', '')
    date_filter = request.args.get('date', '')
    records = db_manager.get_all_tasks(search=search, date_filter=date_filter)
    return jsonify(records)

@app.route('/api/delete_record/<int:record_id>', methods=['DELETE'])
def delete_record(record_id):
    """Delete a specific record"""
    try:
        success = db_manager.delete_task(record_id)
        if success:
            return jsonify({'status': 'success', 'message': 'Record deleted successfully'})
        else:
            return jsonify({'status': 'error', 'message': 'Record not found'}), 404
    except Exception as e:
        return jsonify({'status': 'error', 'message': f'Failed to delete record: {str(e)}'}), 500

@app.route('/api/start_session', methods=['POST'])
def start_session():
    """Start a new detection session with optional model selection"""
    global current_session, camera_active, palm_classifier

    # Get model selection from request (optional for backward compatibility)
    selected_model = None
    if request.is_json and request.get_json():
        data = request.get_json()
        selected_model = data.get('model')

    # Model initialization/selection
    model_info = {'model_name': 'default', 'model_path': 'legacy', 'status': 'success'}

    try:
        if selected_model:
            # User selected a specific model
            print(f"[MODEL] User selected model: {selected_model}")

            # Validate model first
            if not model_manager.validate_model(selected_model):
                return jsonify({
                    'status': 'error',
                    'message': f'Invalid model selected: {selected_model}'
                }), 400

            # Get model path and initialize new classifier
            model_path = model_manager.get_model_path(selected_model)
            print(f"[MODEL] Loading model from: {model_path}")

            # Reinitialize palm_classifier with selected model
            palm_classifier = PalmClassifier(model_path=model_path)

            # Log model information for debugging
            model_info_debug = palm_classifier.get_model_info()
            print(f"[MODEL] Loaded: {model_info_debug['model_type']}")
            print(f"[MODEL] Classes: {len(model_info_debug['classes'])} total")
            print(f"[MODEL] Real model: {model_info_debug['using_real_model']}")

            model_info = {
                'model_name': selected_model,
                'model_path': model_path,
                'status': 'loaded',
                'source': 'user_selected'
            }
            print(f"[MODEL] Successfully loaded selected model: {selected_model}")

        else:
            # No model selected - use existing palm_classifier (backward compatibility)
            print("[MODEL] No model selected - using existing classifier (backward compatible)")
            model_info = {
                'model_name': 'default',
                'model_path': 'legacy_roboflow',
                'status': 'existing',
                'source': 'legacy_default'
            }

    except Exception as e:
        print(f"[ERROR] Error loading selected model: {e}")
        # Fallback to existing classifier to maintain functionality
        model_info = {
            'model_name': 'fallback',
            'model_path': 'legacy_fallback',
            'status': 'fallback',
            'source': 'error_fallback',
            'error': str(e)
        }

    # Create new session in database with auto-generated name
    session_id = db_manager.create_task()
    session_name = db_manager.get_task_name(session_id)

    current_session = {
        'id': session_id,
        'name': session_name,
        'start_time': datetime.now(),
        'status': 'active',
        'model_info': model_info  # Store model info in session
    }

    # Reset statistics and tracking
    global detection_stats
    detection_stats = {
        'total_fruits': 0,
        'janjang_kosong': 0,
        'kurang_masak': 0,
        'tbs_abnormal': 0,
        'tbs_masak': 0,
        'tbs_mentah': 0,
        'terlalu_masak': 0
    }

    # Reset object tracking for new session
    if palm_classifier:
        palm_classifier.reset_tracking()

    return jsonify({
        'status': 'success',
        'session_id': session_id,
        'session_name': session_name,
        'model_info': model_info
    })

@app.route('/api/stop_session', methods=['POST'])
def stop_session():
    """Stop current detection session"""
    global current_session, camera_active

    if current_session:
        # Update session in database
        db_manager.complete_task(current_session['id'], detection_stats)
        current_session = None
        camera_active = False

    return jsonify({'status': 'success'})

@app.route('/api/camera/start', methods=['POST'])
def start_camera():
    """Start camera feed"""
    global camera_active
    camera_active = True

    # Start camera processing in background thread
    threading.Thread(target=process_camera_feed, daemon=True).start()

    return jsonify({'status': 'success'})

@app.route('/api/camera/stop', methods=['POST'])
def stop_camera():
    """Stop camera feed"""
    global camera_active, latest_frame_data
    camera_active = False

    # Clear frame data to prevent interference with image uploads
    latest_frame_data = None
    print("✅ Cleared latest_frame_data on camera stop")

    return jsonify({'status': 'success'})

@app.route('/api/video/pause', methods=['POST'])
def pause_video():
    """Pause video processing"""
    global video_processing_paused
    video_processing_paused = True
    return jsonify({'status': 'success', 'message': 'Video processing paused'})

@app.route('/api/video/resume', methods=['POST'])
def resume_video():
    """Resume video processing"""
    global video_processing_paused
    video_processing_paused = False
    return jsonify({'status': 'success', 'message': 'Video processing resumed'})

@app.route('/api/video/stop', methods=['POST'])
def stop_video():
    """Stop video processing"""
    global video_processing_active, video_processing_paused, video_cap, latest_frame_data
    video_processing_active = False
    video_processing_paused = False
    if video_cap:
        video_cap.release()
        video_cap = None

    # Clear frame data to prevent interference with image uploads
    latest_frame_data = None
    print("✅ Cleared latest_frame_data on video stop")

    return jsonify({'status': 'success', 'message': 'Video processing stopped'})

@app.route('/api/latest_frame', methods=['GET'])
def get_latest_frame():
    """Get the latest processed frame data"""
    global latest_frame_data
    if latest_frame_data:
        return jsonify(latest_frame_data)
    else:
        return jsonify({'error': 'No frame data available'}), 404

@app.route('/api/upload_video', methods=['POST'])
def upload_video():
    """Handle video file upload"""
    if 'video' not in request.files:
        return jsonify({'error': 'No video file provided'}), 400

    file = request.files['video']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    # Save uploaded file
    os.makedirs('static/videos', exist_ok=True)
    upload_path = os.path.join('static', 'videos', file.filename)
    file.save(upload_path)

    # Process video file
    threading.Thread(target=process_video_file, args=(upload_path,), daemon=True).start()

    return jsonify({'status': 'success', 'filename': file.filename})

@app.route('/api/upload_image', methods=['POST'])
def upload_image():
    """Handle image file upload and processing"""
    if 'image' not in request.files:
        return jsonify({'error': 'No image file provided'}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    try:
        # Save uploaded file
        os.makedirs('static/images', exist_ok=True)
        upload_path = os.path.join('static', 'images', file.filename)
        file.save(upload_path)

        # Process image
        result = process_single_image(upload_path)

        return jsonify({
            'status': 'success',
            'filename': file.filename,
            'detections': result['detections'],
            'statistics': result['statistics'],
            'processed_image': result['processed_image_path']
        })

    except Exception as e:
        return jsonify({'error': f'Failed to process image: {str(e)}'}), 500

def process_single_image(image_path):
    """Process single image and return results"""
    try:
        # Read image
        frame = cv2.imread(image_path)
        if frame is None:
            raise ValueError("Could not read image file")

        # Run detection
        detections = ensure_palm_classifier().detect(frame)

        # Update statistics if in active session
        if current_session:
            for detection in detections:
                class_name = detection['class']
                if class_name in detection_stats:
                    detection_stats[class_name] += 1
                    detection_stats['total_fruits'] += 1

        # Draw bounding boxes and labels
        annotated_frame = video_processor.draw_detections(frame, detections)

        # Save processed image
        filename = os.path.basename(image_path)
        name, ext = os.path.splitext(filename)
        processed_filename = f"{name}_processed{ext}"
        processed_path = os.path.join('static', 'images', processed_filename)
        cv2.imwrite(processed_path, annotated_frame)

        # Calculate statistics
        stats = ensure_palm_classifier().get_class_statistics(detections)

        return {
            'detections': detections,
            'statistics': stats,
            'processed_image_path': f"/static/images/{processed_filename}"
        }

    except Exception as e:
        print(f"Error processing image: {e}")
        raise

# ============================================================================
# MODEL MANAGEMENT API ENDPOINTS (NEW - Model Selection Feature)
# ============================================================================

@app.route('/api/models', methods=['GET'])
def get_available_models():
    """Get list of available AI models for selection"""
    try:
        models = model_manager.get_available_models()
        default_model = model_manager.models_info.get('default_model', 'palm_oil_best.pt')

        return jsonify({
            'status': 'success',
            'models': models,
            'default_model': default_model,
            'total_count': len(models)
        })
    except Exception as e:
        print(f"Error getting available models: {e}")
        return jsonify({
            'status': 'error',
            'message': f'Failed to load models: {str(e)}',
            'models': [],
            'default_model': 'yolov8n.pt',
            'total_count': 0
        }), 500

@app.route('/api/models/<model_name>/info', methods=['GET'])
def get_model_info(model_name):
    """Get detailed information about a specific model"""
    try:
        model_info = model_manager.get_model_info(model_name)

        if model_info:
            return jsonify({
                'status': 'success',
                'model': model_info
            })
        else:
            return jsonify({
                'status': 'error',
                'message': f'Model not found: {model_name}'
            }), 404

    except Exception as e:
        print(f"Error getting model info for {model_name}: {e}")
        return jsonify({
            'status': 'error',
            'message': f'Failed to get model info: {str(e)}'
        }), 500

@app.route('/api/models/<model_name>/validate', methods=['GET'])
def validate_model(model_name):
    """Validate that a model is available and ready to use"""
    try:
        is_valid = model_manager.validate_model(model_name)
        model_path = model_manager.get_model_path(model_name)

        return jsonify({
            'status': 'success',
            'model_name': model_name,
            'is_valid': is_valid,
            'model_path': model_path,
            'message': 'Model is ready' if is_valid else 'Model validation failed'
        })

    except Exception as e:
        print(f"Error validating model {model_name}: {e}")
        return jsonify({
            'status': 'error',
            'model_name': model_name,
            'is_valid': False,
            'message': f'Validation error: {str(e)}'
        }), 500

# ============================================================================

def process_camera_feed():
    """Process live camera feed"""
    global camera_active, detection_stats

    cap = cv2.VideoCapture(0)  # Use default camera

    if not cap.isOpened():
        print("Error: Could not open camera")
        socketio.emit('camera_error', {'message': 'Could not access camera'})
        return

    # Set camera properties
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    print("Camera feed started successfully")

    while camera_active:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read frame from camera")
            break

        try:
            # Run detection
            detections = ensure_palm_classifier().detect(frame)

            # Update statistics
            for detection in detections:
                class_name = detection['class']
                if class_name in detection_stats:
                    detection_stats[class_name] += 1
                    detection_stats['total_fruits'] += 1

            # Draw bounding boxes and labels
            annotated_frame = video_processor.draw_detections(frame, detections)

            # Convert frame to base64 for web streaming
            _, buffer = cv2.imencode('.jpg', annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            frame_data = base64.b64encode(buffer).decode('utf-8')

            # Store frame data globally for polling (same as video processing)
            global latest_frame_data
            latest_frame_data = {
                'frame': frame_data,
                'detections': detections,
                'stats': detection_stats,
                'timestamp': time.time(),
                'source': 'camera'  # Indicate this is from camera
            }

        except Exception as e:
            print(f"Error processing camera frame: {e}")

        time.sleep(0.033)  # ~30 FPS

    cap.release()
    print("Camera feed stopped")

def process_video_file(video_path):
    """Process uploaded video file with pause/resume/stop controls"""
    global detection_stats, video_processing_active, video_processing_paused, video_cap

    print(f"=== STARTING VIDEO PROCESSING: {video_path} ===")
    print(f"Function called successfully")

    video_cap = cv2.VideoCapture(video_path)

    if not video_cap.isOpened():
        print(f"Error: Could not open video file: {video_path}")
        socketio.emit('video_error', {'message': f'Could not open video file: {video_path}'})
        return

    # Get video properties first
    fps = video_cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(video_cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0

    # Set processing state
    video_processing_active = True
    video_processing_paused = False

    # Test socket communication
    socketio.emit('video_started', {
        'message': f'Video processing started: {video_path}',
        'total_frames': total_frames,
        'fps': fps
    })
    print(f"Emitted video_started event for {video_path}")

    print(f"Processing video: {video_path}")
    print(f"FPS: {fps}, Total frames: {total_frames}, Duration: {duration:.2f}s")

    frame_delay = 1.0 / fps if fps > 0 else 0.033  # Normal playback speed

    frame_count = 0
    while video_processing_active:
        # Handle pause state
        if video_processing_paused:
            socketio.emit('video_paused', {'message': 'Video processing paused'})
            time.sleep(0.1)  # Small delay to prevent busy waiting
            continue

        ret, frame = video_cap.read()
        if not ret:
            break

        frame_count += 1

        try:
            # Run detection
            detections = ensure_palm_classifier().detect(frame)

            # Debug detection results (reduced for production)
            if frame_count <= 3:
                print(f"Frame {frame_count}: Processing {len(detections)} detections")

            # Get comprehensive tracking statistics from the classifier (where tracking is implemented)
            tracking_stats = ensure_palm_classifier().get_tracking_statistics()

            # Update legacy detection stats for compatibility (using current frame counts)
            for detection in detections:
                class_name = detection['class']
                if class_name in detection_stats:
                    detection_stats[class_name] += 1
                    detection_stats['total_fruits'] += 1

            # Draw bounding boxes and labels
            annotated_frame = video_processor.draw_detections(frame, detections)

            # Resize frame for better quality while maintaining reasonable transmission speed
            height, width = annotated_frame.shape[:2]
            if width > 800:  # Improved quality size - 800px width max
                scale = 800 / width
                new_width = 800
                new_height = int(height * scale)
                annotated_frame = cv2.resize(annotated_frame, (new_width, new_height))

            # Convert frame to base64 with good quality
            _, buffer = cv2.imencode('.jpg', annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
            frame_data = base64.b64encode(buffer).decode('utf-8')

            # Skip frames if data is too large (safety check)
            if len(frame_data) > 100000:  # 100KB limit
                print(f"Frame {frame_count}: Skipping large frame ({len(frame_data)} bytes)")
                continue

            # Debug: Log frame processing
            if frame_count % 30 == 0:  # Log every 30 frames to avoid spam
                print(f"Processing frame {frame_count}/{total_frames}, detections: {len(detections)}, frame size: {len(frame_data)}")

            # Additional debug for first few frames
            if frame_count <= 3:
                print(f"*** About to emit video_frame for frame {frame_count} ***")

            # Test simple event emission first
            if frame_count <= 3:
                socketio.emit('test_event', {'message': f'Test frame {frame_count}', 'frame_count': frame_count})
                print(f"Emitted test_event for frame {frame_count}")


            # Throttle frame emission - only emit every 3rd frame to reduce load
            if frame_count % 3 == 0:  # Only emit every 3rd frame
                try:
                    # ALTERNATIVE: Store frame data globally and emit via API endpoint
                    global latest_frame_data
                    latest_frame_data = {
                        'frame': frame_data,
                        'frame_count': frame_count,
                        'detections': detections,
                        'stats': detection_stats,
                        'tracking_stats': tracking_stats,
                        'timestamp': time.time(),
                        'video_progress': {
                            'current_frame': frame_count,
                            'total_frames': total_frames,
                            'percentage': (frame_count / total_frames) * 100 if total_frames > 0 else 0
                        }
                    }
                    print(f"✅ Stored frame {frame_count} data for API polling ({len(frame_data)} bytes)")

                    # Skip socketio.emit from background thread - use polling instead
                    print(f"✅ Frame {frame_count} ready for polling")

                    # Then emit the full data (commented out for now)
                    # socketio.emit('video_frame', {
                    #     'frame': frame_data,
                    #     'detections': detections,
                    #     'stats': detection_stats,
                    #     'video_progress': {
                    #         'current_frame': frame_count,
                    #         'total_frames': total_frames,
                    #         'percentage': (frame_count / total_frames) * 100 if total_frames > 0 else 0
                    #     },
                    #     'timestamp': time.time()
                    # })

                    if frame_count <= 9:  # Debug first few emissions
                        print(f"✅ Simple test emission for frame {frame_count}")

                except Exception as e:
                    print(f"❌ Error emitting frame {frame_count}: {e}")

            # Wait for normal playback speed
            time.sleep(frame_delay)

        except Exception as e:
            print(f"Error processing video frame {frame_count}: {e}")

    if video_cap is not None:
        video_cap.release()
    video_cap = None

    if video_processing_active:  # Completed naturally
        print(f"Video processing completed: {frame_count} frames processed")
        socketio.emit('video_completed', {
            'message': 'Video processing completed',
            'frames_processed': frame_count,
            'final_stats': detection_stats
        })
    else:  # Stopped manually
        print(f"Video processing stopped at frame {frame_count}")
        socketio.emit('video_stopped', {
            'message': 'Video processing stopped',
            'frames_processed': frame_count,
            'final_stats': detection_stats
        })

    # Reset processing state
    video_processing_active = False
    video_processing_paused = False

@socketio.on('connect')
def handle_connect():
    """Handle client connection"""
    print('Client connected')
    emit('stats_update', detection_stats)
    # Test emit to verify socket is working
    emit('connection_test', {'message': 'Socket connection working', 'timestamp': time.time()})
    print('Emitted connection test event')

@socketio.on('disconnect')
def handle_disconnect():
    """Handle client disconnection"""
    print('Client disconnected')

if __name__ == '__main__':
    print("=" * 60)
    print("PALM OIL FRUIT GRADING SYSTEM")
    print("=" * 60)

    # Initialize database
    print("Initializing database...")
    db_manager.init_database()

    # Create sample data if database is empty
    if not db_manager.has_data():
        print("Creating sample data...")
        db_manager.create_sample_data()

    # Check AI model status (commented out to prevent startup hang)
    # print("Checking AI model status...")
    # model_info = ensure_palm_classifier().get_model_info()
    # print(f"   Model Type: {model_info['model_type']}")
    # print(f"   Real Model: {'YES' if model_info['using_real_model'] else 'NO'}")
    # print(f"   Roboflow: {'YES' if model_info['roboflow_connected'] else 'NO'}")
    # print(f"   Classes: {model_info['num_classes']}")
    print("AI model will be loaded when first session starts (lazy loading)")

    print("\nStarting application...")
    print("Dashboard: http://localhost:5003")
    print("=" * 60)

    # Run the application
    socketio.run(app, debug=False, host='0.0.0.0', port=5003)