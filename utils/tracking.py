import numpy as np
import cv2
from typing import List, Dict, Tuple, Optional
from collections import defaultdict, OrderedDict
import time

class BibTracker:
    """
    Tracker for BIB numbers across video frames.
    Uses a simple centroid tracking algorithm for consistent IDs.
    """
    
    def __init__(
        self, 
        max_disappeared: int = 30,
        min_confidence: float = 0.3,
        min_detections: int = 3,
        max_distance: float = 100.0
    ):
        """
        Initialize the BIB tracker.
        
        Args:
            max_disappeared: Maximum number of frames an object can be missing before deregistration
            min_confidence: Minimum confidence for a detection to be tracked
            min_detections: Minimum number of detections for a BIB to be considered valid
            max_distance: Maximum distance between centroids for association
        """
        # Initialize ID counter
        self.next_bib_id = 0
        
        # Dictionary to store tracked BIBs
        self.bibs = OrderedDict()  # Maps bib_id -> bib data
        
        # Dictionary to count consecutive frames where a BIB disappeared
        self.disappeared = OrderedDict()  # Maps bib_id -> disappeared count
        
        # Dictionary to store BIB statistics
        self.bib_stats = {}  # Maps bib_number -> stats
        
        # Set parameters
        self.max_disappeared = max_disappeared
        self.min_confidence = min_confidence
        self.min_detections = min_detections
        self.max_distance = max_distance
        
        print("BIB tracker initialized")
    
    def register(
        self, 
        bib_number: Optional[str],
        confidence: float,
        centroid: Tuple[int, int],
        box: Tuple[int, int, int, int]
    ) -> int:
        """
        Register a new BIB.
        
        Args:
            bib_number: BIB number as string
            confidence: Detection confidence
            centroid: Centroid coordinates (x, y)
            box: Bounding box coordinates (x1, y1, x2, y2)
            
        Returns:
            New BIB ID
        """
        # Generate a new ID
        bib_id = self.next_bib_id
        self.next_bib_id += 1
        
        # Register the BIB
        self.bibs[bib_id] = {
            'bib_number': bib_number,
            'centroid': centroid,
            'confidence': confidence,
            'first_seen': time.time(),
            'last_seen': time.time(),
            'detections': 1,
            'box': box
        }
        
        # Initialize disappeared counter
        self.disappeared[bib_id] = 0
        
        # Update BIB statistics
        if bib_number is not None:
            if bib_number in self.bib_stats:
                self.bib_stats[bib_number]['count'] += 1
                self.bib_stats[bib_number]['confidence'] = max(
                    self.bib_stats[bib_number]['confidence'],
                    confidence
                )
            else:
                self.bib_stats[bib_number] = {
                    'count': 1,
                    'confidence': confidence,
                    'first_seen': time.time()
                }
        
        return bib_id
    
    def deregister(self, bib_id: int) -> None:
        """
        Deregister a BIB.
        
        Args:
            bib_id: BIB ID to deregister
        """
        # Delete the BIB
        del self.bibs[bib_id]
        del self.disappeared[bib_id]
    
    def update(self, detections: List[Dict]) -> Dict[int, Dict]:
        """
        Update tracker with new detections.
        
        Args:
            detections: List of BIB detections
            
        Returns:
            Dictionary of tracked BIBs
        """
        # Check if we have no detections
        if len(detections) == 0:
            # Mark all existing objects as disappeared
            for bib_id in list(self.disappeared.keys()):
                self.disappeared[bib_id] += 1
                
                # Deregister if disappeared for too long
                if self.disappeared[bib_id] > self.max_disappeared:
                    self.deregister(bib_id)
            
            return self.bibs
        
        # Initialize centroids
        centroids = []
        bib_numbers = []
        confidences = []
        boxes = []
        
        # Process each detection
        for detection in detections:
            # Get bounding box
            x1, y1, x2, y2 = detection['box']
            
            # Calculate centroid
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            
            # Get BIB data
            confidence = detection['confidence']
            if confidence < self.min_confidence:
                continue
                
            bib_number = detection.get('number', None)
            
            centroids.append((cx, cy))
            bib_numbers.append(bib_number)
            confidences.append(confidence)
            boxes.append(detection['box'])
        
        # If no valid detections after filtering, handle existing BIBs
        if len(centroids) == 0:
            for bib_id in list(self.disappeared.keys()):
                self.disappeared[bib_id] += 1
                
                if self.disappeared[bib_id] > self.max_disappeared:
                    self.deregister(bib_id)
            
            return self.bibs
        
        # If we have no existing BIBs, register all
        if len(self.bibs) == 0:
            for i in range(len(centroids)):
                self.register(bib_numbers[i], confidences[i], centroids[i], boxes[i])
        else:
            # Get existing BIB IDs and centroids
            bib_ids = list(self.bibs.keys())
            bib_centroids = [self.bibs[bib_id]['centroid'] for bib_id in bib_ids]
            
            # Compute distances between existing centroids and new ones
            distances = np.zeros((len(bib_ids), len(centroids)))
            
            for i, bib_id in enumerate(bib_ids):
                for j, centroid in enumerate(centroids):
                    # Use Euclidean distance
                    distances[i, j] = np.sqrt(
                        (bib_centroids[i][0] - centroid[0]) ** 2 +
                        (bib_centroids[i][1] - centroid[1]) ** 2
                    )
            
            # Find minimum distance for each row (existing BIB)
            rows = distances.min(axis=1).argsort()
            
            # Find minimum distance for each column (new detection)
            cols = distances.argmin(axis=0)
            
            # Keep track of which rows and columns we've already examined
            used_rows = set()
            used_cols = set()
            
            # Loop over the rows (existing BIBs)
            for row in rows:
                # Skip if we've already used this row
                if row in used_rows:
                    continue
                    
                # Get the column with the smallest distance
                col = distances[row].argmin()
                
                # Skip if we've already used this column or the distance is too large
                if col in used_cols or distances[row, col] > self.max_distance:
                    continue
                    
                # Update the existing BIB
                bib_id = bib_ids[row]
                self.bibs[bib_id]['centroid'] = centroids[col]
                self.bibs[bib_id]['last_seen'] = time.time()
                self.bibs[bib_id]['detections'] += 1
                self.bibs[bib_id]['box'] = boxes[col]
                
                # Update BIB number if the new one is more confident
                if confidences[col] > self.bibs[bib_id]['confidence']:
                    old_number = self.bibs[bib_id]['bib_number']
                    new_number = bib_numbers[col]
                    
                    # Only update if the number is different
                    if old_number != new_number:
                        # Update BIB statistics
                        if old_number is not None and old_number in self.bib_stats:
                            self.bib_stats[old_number]['count'] -= 1
                            
                        if new_number is not None:
                            if new_number in self.bib_stats:
                                self.bib_stats[new_number]['count'] += 1
                                self.bib_stats[new_number]['confidence'] = max(
                                    self.bib_stats[new_number]['confidence'],
                                    confidences[col]
                                )
                            else:
                                self.bib_stats[new_number] = {
                                    'count': 1,
                                    'confidence': confidences[col],
                                    'first_seen': time.time()
                                }
                            
                        # Update BIB data
                        self.bibs[bib_id]['bib_number'] = new_number
                        self.bibs[bib_id]['confidence'] = confidences[col]
                
                # Reset disappeared counter
                self.disappeared[bib_id] = 0
                
                # Mark row and column as used
                used_rows.add(row)
                used_cols.add(col)
            
            # Register new detections (unused columns)
            for col in range(len(centroids)):
                if col not in used_cols:
                    self.register(
                        bib_numbers[col],
                        confidences[col],
                        centroids[col],
                        boxes[col]
                    )
            
            # Mark disappeared BIBs (unused rows)
            for row in range(len(bib_ids)):
                if row not in used_rows:
                    bib_id = bib_ids[row]
                    self.disappeared[bib_id] += 1
                    
                    # Deregister if disappeared for too long
                    if self.disappeared[bib_id] > self.max_disappeared:
                        self.deregister(bib_id)
        
        return self.bibs
    
    def get_bib_stats(self) -> Dict[str, Dict]:
        """
        Get BIB statistics.
        
        Returns:
            Dictionary of BIB statistics
        """
        # Filter out BIBs with insufficient detections
        valid_stats = {}
        
        for bib_number, stats in self.bib_stats.items():
            if stats['count'] >= self.min_detections:
                valid_stats[bib_number] = stats
                
        return valid_stats
    
    def get_active_bibs(self) -> List[Dict]:
        """
        Get list of currently active BIBs.
        
        Returns:
            List of BIB detections
        """
        active_bibs = []
        
        for bib_id, bib_data in self.bibs.items():
            # Skip BIBs that haven't been seen enough times
            if bib_data['detections'] < self.min_detections:
                continue
                
            # Add BIB to active list
            active_bibs.append({
                'track_id': bib_id,
                'box': bib_data['box'],
                'confidence': bib_data['confidence'],
                'number': bib_data['bib_number'],
                'centroid': bib_data['centroid'],
                'detections': bib_data['detections'],
                'time_visible': time.time() - bib_data['first_seen']
            })
        
        return active_bibs
    
    def get_all_bibs(self) -> List[Dict]:
        """
        Get list of all tracked BIBs, including those with insufficient detections.
        
        Returns:
            List of BIB detections
        """
        all_bibs = []
        
        for bib_id, bib_data in self.bibs.items():
            all_bibs.append({
                'track_id': bib_id,
                'box': bib_data['box'],
                'confidence': bib_data['confidence'],
                'number': bib_data['bib_number'],
                'centroid': bib_data['centroid'],
                'detections': bib_data['detections'],
                'time_visible': time.time() - bib_data['first_seen']
            })
        
        return all_bibs
    
    def reset(self) -> None:
        """
        Reset tracker state.
        """
        self.next_bib_id = 0
        self.bibs = OrderedDict()
        self.disappeared = OrderedDict()
        self.bib_stats = {}


class BYTETrackerAdapter:
    """
    Adapter for using BYTE Tracker (from Ultralytics) for BIB tracking.
    """
    
    def __init__(
        self,
        min_confidence: float = 0.3,
        min_detections: int = 3,
        track_buffer: int = 30,
        match_thresh: float = 0.8
    ):
        """
        Initialize the BYTE Tracker adapter.
        
        Args:
            min_confidence: Minimum confidence for a detection to be tracked
            min_detections: Minimum number of detections for a BIB to be considered valid
            track_buffer: Maximum frames a track can be inactive
            match_thresh: Matching threshold for IoU association
        """
        try:
            from ultralytics.trackers import BYTETracker
            self.tracker = BYTETracker(
                track_thresh=min_confidence,
                track_buffer=track_buffer,
                match_thresh=match_thresh
            )
            self.available = True
        except ImportError:
            print("Warning: BYTETracker not available. Falling back to basic tracker.")
            self.available = False
            self.tracker = None
        
        # Dictionary to store BIB numbers for each track
        self.track_bibs = {}  # Maps track_id -> bib data
        
        # Dictionary to count detections for each track
        self.track_detections = defaultdict(int)
        
        # Set parameters
        self.min_confidence = min_confidence
        self.min_detections = min_detections
        
    def is_available(self) -> bool:
        """
        Check if BYTE Tracker is available.
        
        Returns:
            True if BYTE Tracker is available, False otherwise
        """
        return self.available
    
    def update(self, detections: List[Dict], frame_id: int = 0) -> List[Dict]:
        """
        Update tracker with new detections.
        
        Args:
            detections: List of BIB detections
            frame_id: Frame ID
            
        Returns:
            List of tracked BIB detections
        """
        if not self.available or not detections:
            return []
        
        # Convert detections to format expected by BYTE Tracker
        det_boxes = np.array([det['box'] for det in detections if det['confidence'] >= self.min_confidence])
        
        if len(det_boxes) == 0:
            return []
            
        # Convert xyxy to xywh format
        det_boxes_xywh = np.zeros((det_boxes.shape[0], 4))
        det_boxes_xywh[:, 0] = det_boxes[:, 0]
        det_boxes_xywh[:, 1] = det_boxes[:, 1]
        det_boxes_xywh[:, 2] = det_boxes[:, 2] - det_boxes[:, 0]
        det_boxes_xywh[:, 3] = det_boxes[:, 3] - det_boxes[:, 1]
        
        det_scores = np.array([det['confidence'] for det in detections if det['confidence'] >= self.min_confidence])
        det_classes = np.zeros(len(det_scores))  # Only one class (BIB)
        
        # Update tracker
        tracks = self.tracker.update(
            det_boxes_xywh,
            det_scores,
            det_classes
        )
        
        results = []
        
        for track in tracks:
            track_id = int(track[4])
            tlwh = track[:4]
            
            # Convert to xyxy format
            x1, y1 = tlwh[0], tlwh[1]
            x2, y2 = x1 + tlwh[2], y1 + tlwh[3]
            
            # Find the corresponding detection
            best_iou = 0
            best_det = None
            
            for det in detections:
                if det['confidence'] < self.min_confidence:
                    continue
                    
                dx1, dy1, dx2, dy2 = det['box']
                
                # Calculate IoU
                inter_x1 = max(x1, dx1)
                inter_y1 = max(y1, dy1)
                inter_x2 = min(x2, dx2)
                inter_y2 = min(y2, dy2)
                
                if inter_x1 < inter_x2 and inter_y1 < inter_y2:
                    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
                    box1_area = tlwh[2] * tlwh[3]
                    box2_area = (dx2 - dx1) * (dy2 - dy1)
                    iou = inter_area / (box1_area + box2_area - inter_area)
                    
                    if iou > best_iou:
                        best_iou = iou
                        best_det = det
            
            # Update track data
            if best_det is not None:
                # Update detection count
                self.track_detections[track_id] += 1
                
                # Get BIB number from detection
                bib_number = best_det.get('number', None)
                
                # Update track BIB data
                if track_id in self.track_bibs:
                    # If we already have a number for this track, use it
                    # unless the new detection has a higher confidence
                    current_bib = self.track_bibs[track_id]
                    
                    if bib_number is not None:
                        if current_bib.get('number') is None or current_bib['confidence'] < best_det['confidence']:
                            self.track_bibs[track_id] = {
                                'number': bib_number,
                                'confidence': best_det['confidence']
                            }
                else:
                    # New track
                    self.track_bibs[track_id] = {
                        'number': bib_number,
                        'confidence': best_det['confidence']
                    }
                
                # Add to results if enough detections
                if self.track_detections[track_id] >= self.min_detections:
                    bib_number = self.track_bibs[track_id].get('number') if track_id in self.track_bibs else None
                    
                    results.append({
                        'track_id': track_id,
                        'box': (int(x1), int(y1), int(x2), int(y2)),
                        'confidence': best_det['confidence'],
                        'number': bib_number,
                        'detections': self.track_detections[track_id]
                    })
        
        return results
    
    def reset(self) -> None:
        """
        Reset tracker state.
        """
        if self.available:
            self.tracker = self.tracker.__class__(
                track_thresh=self.min_confidence,
                track_buffer=self.tracker.track_buffer,
                match_thresh=self.tracker.match_threshold
            )
        
        self.track_bibs = {}
        self.track_detections = defaultdict(int)


def calculate_iou(box1: Tuple[int, int, int, int], box2: Tuple[int, int, int, int]) -> float:
    """
    Calculate IoU (Intersection over Union) between two boxes.
    
    Args:
        box1: First box in format (x1, y1, x2, y2)
        box2: Second box in format (x1, y1, x2, y2)
        
    Returns:
        IoU value
    """
    # Get box coordinates
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2
    
    # Calculate intersection area
    inter_x1 = max(x1_1, x1_2)
    inter_y1 = max(y1_1, y1_2)
    inter_x2 = min(x2_1, x2_2)
    inter_y2 = min(y2_1, y2_2)
    
    if inter_x1 >= inter_x2 or inter_y1 >= inter_y2:
        return 0.0
    
    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    
    # Calculate union area
    box1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
    box2_area = (x2_2 - x1_2) * (y2_2 - y1_2)
    union_area = box1_area + box2_area - inter_area
    
    # Calculate IoU
    iou = inter_area / union_area
    
    return iou