#!/usr/bin/env python3
"""
Test WebSocket client to monitor video frame events
"""
import socketio
import time
import threading

# Create a socket.io client
sio = socketio.Client()

# Event counters
events_received = {
    'connect': 0,
    'connection_test': 0,
    'video_frame': 0,
    'stats_update': 0,
    'video_started': 0,
    'video_completed': 0,
    'test_event': 0
}

@sio.event
def connect():
    print('=== CONNECTED TO SERVER ===')
    events_received['connect'] += 1
    print(f'Connection successful at {time.strftime("%H:%M:%S")}')

@sio.event
def disconnect():
    print('=== DISCONNECTED FROM SERVER ===')
    print(f'Disconnected at {time.strftime("%H:%M:%S")}')

@sio.event
def connection_test(data):
    print(f'CONNECTION_TEST: {data}')
    events_received['connection_test'] += 1

@sio.event
def test_event(data):
    print(f'TEST_EVENT: {data}')
    events_received['test_event'] += 1

@sio.event
def video_frame(data):
    frame_size = len(data.get('frame', '')) if data.get('frame') else 0
    detections = len(data.get('detections', [])) if data.get('detections') else 0
    print(f'VIDEO_FRAME: Frame size: {frame_size}, Detections: {detections}')
    events_received['video_frame'] += 1

    # Print detailed info for first few frames
    if events_received['video_frame'] <= 3:
        print(f'   Frame data keys: {list(data.keys())}')
        if 'video_progress' in data:
            progress = data['video_progress']
            print(f'   Progress: {progress.get("percentage", 0):.1f}% ({progress.get("current_frame", 0)}/{progress.get("total_frames", 0)})')

@sio.event
def stats_update(data):
    print(f'STATS_UPDATE: {data}')
    events_received['stats_update'] += 1

@sio.event
def video_started(data):
    print(f'VIDEO_STARTED: {data}')
    events_received['video_started'] += 1

@sio.event
def video_completed(data):
    print(f'VIDEO_COMPLETED: {data}')
    events_received['video_completed'] += 1

def print_stats():
    """Print event statistics periodically"""
    while True:
        time.sleep(10)  # Print stats every 10 seconds
        print(f'\n--- EVENT STATS (as of {time.strftime("%H:%M:%S")}) ---')
        for event, count in events_received.items():
            print(f'   {event}: {count}')
        print('--- END STATS ---\n')

def main():
    try:
        print("Connecting to WebSocket server at http://localhost:5003...")

        # Start stats thread
        stats_thread = threading.Thread(target=print_stats, daemon=True)
        stats_thread.start()

        # Connect to the Flask-SocketIO server
        sio.connect('http://localhost:5003')

        print("Connected! Listening for events...")
        print("   Press Ctrl+C to exit")

        # Keep the client running
        sio.wait()

    except KeyboardInterrupt:
        print("\nDisconnecting...")
        sio.disconnect()
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()