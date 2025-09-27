"""
Object Tracking System for Palm Oil Fruit Classification
Prevents duplicate counting of the same physical objects across video frames
"""
import numpy as np
from typing import Dict, List, Tuple, Optional

class TrackedObject:
    """Represents a single tracked object with its history"""

    def __init__(self, object_id: int, bbox: List[int], class_id: int, class_name: str, confidence: float):
        self.id = object_id
        self.class_id = class_id
        self.class_name = class_name
        self.bbox = bbox  # [x1, y1, x2, y2]
        self.confidence = confidence
        self.frames_since_update = 0
        self.total_frames_seen = 1
        self.first_seen_frame = 0
        self.last_seen_frame = 0

        # Track position history for movement prediction
        self.position_history = [self._get_center(bbox)]
        self.bbox_history = [bbox]

    def _get_center(self, bbox: List[int]) -> Tuple[int, int]:
        """Get center point of bounding box"""
        x1, y1, x2, y2 = bbox
        return (int((x1 + x2) / 2), int((y1 + y2) / 2))

    def update(self, bbox: List[int], confidence: float, frame_number: int):
        """Update tracked object with new detection"""
        self.bbox = bbox
        self.confidence = confidence
        self.frames_since_update = 0
        self.total_frames_seen += 1
        self.last_seen_frame = frame_number

        # Update position history (keep last 5 positions for prediction)
        center = self._get_center(bbox)
        self.position_history.append(center)
        self.bbox_history.append(bbox)

        if len(self.position_history) > 5:
            self.position_history.pop(0)
            self.bbox_history.pop(0)

    def predict_next_bbox(self) -> List[int]:
        """Predict where object might be in next frame based on movement history"""
        if len(self.position_history) < 2:
            return self.bbox

        # Calculate average movement vector
        movements = []
        for i in range(1, len(self.position_history)):
            prev_x, prev_y = self.position_history[i-1]
            curr_x, curr_y = self.position_history[i]
            movements.append((curr_x - prev_x, curr_y - curr_y))

        # Average movement
        if movements:
            avg_dx = sum(dx for dx, dy in movements) / len(movements)
            avg_dy = sum(dy for dx, dy in movements) / len(movements)

            # Predict next center
            curr_x, curr_y = self.position_history[-1]
            pred_x = int(curr_x + avg_dx)
            pred_y = int(curr_y + avg_dy)

            # Estimate bbox around predicted center (use last known size)
            x1, y1, x2, y2 = self.bbox
            width = x2 - x1
            height = y2 - y1

            return [
                pred_x - width // 2,
                pred_y - height // 2,
                pred_x + width // 2,
                pred_y + height // 2
            ]

        return self.bbox

class ObjectTracker:
    """IoU-based object tracker for palm oil fruit detection"""

    def __init__(self, iou_threshold: float = 0.3, max_frames_to_keep: int = 10):
        self.iou_threshold = iou_threshold
        self.max_frames_to_keep = max_frames_to_keep
        self.next_id = 1
        self.tracked_objects: Dict[int, TrackedObject] = {}
        self.frame_number = 0

        # Statistics
        self.total_unique_objects = 0
        self.all_seen_objects = {}  # Track all objects ever seen {id: class_name}
        self.class_statistics = {}
        self.objects_in_current_frame = []

    def calculate_iou(self, bbox1: List[int], bbox2: List[int]) -> float:
        """Calculate Intersection over Union (IoU) between two bounding boxes"""
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2

        # Calculate intersection rectangle
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)

        # Check if there's no intersection
        if x2_i <= x1_i or y2_i <= y1_i:
            return 0.0

        # Calculate areas
        intersection_area = (x2_i - x1_i) * (y2_i - y1_i)
        bbox1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
        bbox2_area = (x2_2 - x1_2) * (y2_2 - y1_2)
        union_area = bbox1_area + bbox2_area - intersection_area

        # Avoid division by zero
        if union_area == 0:
            return 0.0

        return intersection_area / union_area

    def update(self, detections: List[Dict]) -> List[Dict]:
        """
        Update tracker with new detections and return tracked detections with IDs

        Args:
            detections: List of detection dictionaries with 'bbox', 'confidence', 'class_id', 'class'

        Returns:
            List of tracked detections with added 'object_id' field
        """
        self.frame_number += 1
        current_frame_objects = []

        # If no detections, just age existing tracks
        if not detections:
            self._age_tracks()
            self.objects_in_current_frame = []
            return []

        # For first frame or when no existing tracks, create new tracks for all detections
        if not self.tracked_objects:
            for detection in detections:
                obj_id = self._create_new_track(detection)
                detection['object_id'] = obj_id
                current_frame_objects.append(detection)
        else:
            # Match detections to existing tracks using IoU
            matched_pairs, unmatched_detections, unmatched_tracks = self._match_detections_to_tracks(detections)

            # Update matched tracks
            for detection_idx, track_id in matched_pairs:
                detection = detections[detection_idx]
                self.tracked_objects[track_id].update(
                    detection['bbox'],
                    detection['confidence'],
                    self.frame_number
                )
                detection['object_id'] = track_id
                current_frame_objects.append(detection)

            # Create new tracks for unmatched detections
            for detection_idx in unmatched_detections:
                detection = detections[detection_idx]
                obj_id = self._create_new_track(detection)
                detection['object_id'] = obj_id
                current_frame_objects.append(detection)

            # Age unmatched tracks
            for track_id in unmatched_tracks:
                self.tracked_objects[track_id].frames_since_update += 1

        # Remove old tracks that haven't been seen for too long
        self._cleanup_old_tracks()

        # Update statistics
        self.objects_in_current_frame = current_frame_objects
        self._update_statistics()

        return current_frame_objects

    def _match_detections_to_tracks(self, detections: List[Dict]) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """Match detections to existing tracks using IoU"""
        if not self.tracked_objects:
            return [], list(range(len(detections))), []

        # Calculate IoU matrix
        iou_matrix = np.zeros((len(detections), len(self.tracked_objects)))
        track_ids = list(self.tracked_objects.keys())

        for d_idx, detection in enumerate(detections):
            for t_idx, track_id in enumerate(track_ids):
                track = self.tracked_objects[track_id]

                # Use predicted bbox for better matching if object was moving
                predicted_bbox = track.predict_next_bbox()
                iou = self.calculate_iou(detection['bbox'], predicted_bbox)

                # Only consider if same class and above threshold
                if detection['class_id'] == track.class_id and iou > self.iou_threshold:
                    iou_matrix[d_idx, t_idx] = iou

        # Find best matches using simple greedy approach
        matched_pairs = []
        unmatched_detections = list(range(len(detections)))
        unmatched_tracks = list(range(len(track_ids)))

        # Greedy matching: find highest IoU matches first
        while True:
            max_iou = 0
            max_detection_idx = -1
            max_track_idx = -1

            for d_idx in unmatched_detections:
                for t_idx in unmatched_tracks:
                    if iou_matrix[d_idx, t_idx] > max_iou:
                        max_iou = iou_matrix[d_idx, t_idx]
                        max_detection_idx = d_idx
                        max_track_idx = t_idx

            if max_iou == 0:  # No more valid matches
                break

            # Add match
            matched_pairs.append((max_detection_idx, track_ids[max_track_idx]))
            unmatched_detections.remove(max_detection_idx)
            unmatched_tracks.remove(max_track_idx)

        # Convert unmatched track indices to track IDs
        unmatched_track_ids = [track_ids[idx] for idx in unmatched_tracks]

        return matched_pairs, unmatched_detections, unmatched_track_ids

    def _create_new_track(self, detection: Dict) -> int:
        """Create a new tracked object"""
        obj_id = self.next_id
        self.next_id += 1

        tracked_obj = TrackedObject(
            obj_id,
            detection['bbox'],
            detection['class_id'],
            detection['class'],
            detection['confidence']
        )
        tracked_obj.first_seen_frame = self.frame_number
        tracked_obj.last_seen_frame = self.frame_number

        self.tracked_objects[obj_id] = tracked_obj
        self.total_unique_objects += 1

        # Track this object permanently
        self.all_seen_objects[obj_id] = detection['class']

        return obj_id

    def _age_tracks(self):
        """Increment age for all tracks that weren't updated this frame"""
        for track in self.tracked_objects.values():
            track.frames_since_update += 1

    def _cleanup_old_tracks(self):
        """Remove tracks that haven't been seen for too long"""
        tracks_to_remove = []
        for track_id, track in self.tracked_objects.items():
            if track.frames_since_update > self.max_frames_to_keep:
                tracks_to_remove.append(track_id)

        for track_id in tracks_to_remove:
            del self.tracked_objects[track_id]

    def _update_statistics(self):
        """Update tracking statistics"""
        self.class_statistics = {}

        # Count currently active tracks by class
        for track in self.tracked_objects.values():
            class_name = track.class_name
            if class_name not in self.class_statistics:
                self.class_statistics[class_name] = {
                    'current': 0,
                    'total_seen': 0
                }

        # Count objects in current frame
        for obj in self.objects_in_current_frame:
            class_name = obj['class']
            if class_name not in self.class_statistics:
                self.class_statistics[class_name] = {
                    'current': 0,
                    'total_seen': 0
                }
            self.class_statistics[class_name]['current'] += 1

        # Count total unique objects seen per class (from all_seen_objects)
        class_totals = {}
        for obj_id, class_name in self.all_seen_objects.items():
            if class_name not in class_totals:
                class_totals[class_name] = 0
            class_totals[class_name] += 1

        # Update class statistics with total counts
        for class_name, total_count in class_totals.items():
            if class_name in self.class_statistics:
                self.class_statistics[class_name]['total_seen'] = total_count
            else:
                self.class_statistics[class_name] = {
                    'current': 0,
                    'total_seen': total_count
                }

    def get_tracking_statistics(self) -> Dict:
        """Get comprehensive tracking statistics"""
        active_tracks = len([t for t in self.tracked_objects.values() if t.frames_since_update == 0])

        stats = {
            'current_objects': len(self.objects_in_current_frame),
            'active_tracks': active_tracks,
            'total_unique_objects': self.total_unique_objects,
            'class_statistics': self.class_statistics,
            'frame_number': self.frame_number
        }

        # Debug tracking stats (disabled for production)
        # print(f"📊 TRACKING STATS: Current={stats['current_objects']}, Total={stats['total_unique_objects']}, Active={stats['active_tracks']}")

        return stats

    def reset(self):
        """Reset tracker for new session"""
        self.tracked_objects.clear()
        self.next_id = 1
        self.frame_number = 0
        self.total_unique_objects = 0
        self.all_seen_objects.clear()
        self.class_statistics.clear()
        self.objects_in_current_frame.clear()