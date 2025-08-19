import cv2
import numpy as np
import time
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union
import torch
import yaml
from ultralytics import YOLO

class TwoStageDetector:
    """
    Two-stage detector for marathon BIB detection using YOLOv11n models.
    First detects BIB regions, then detects digits within these regions.
    """
    
    def __init__(
        self,
        bib_model_path: str,
        digit_model_path: str,
        config_path: Optional[str] = None,
        device: Optional[str] = None
    ):
        """
        Initialize the two-stage detector.
        
        Args:
            bib_model_path: Path to the BIB detector model
            digit_model_path: Path to the digit detector model
            config_path: Path to the configuration file (optional)
            device: Device to run inference on ('cuda', 'cpu', or 'auto')
        """
        # Load configuration
        self.config = self._load_config(config_path)
        
        # Set device
        if device is None:
            device = self.config['system']['device']
        
        # Load models
        self.bib_detector = self._load_model(
            bib_model_path, 
            device,
            self.config['bib_detector']['conf_threshold'],
            self.config['bib_detector']['iou_threshold']
        )
        
        self.digit_detector = self._load_model(
            digit_model_path,
            device,
            self.config['digit_detector']['conf_threshold'],
            self.config['digit_detector']['iou_threshold']
        )
        
        # Set parameters
        self.min_bib_size = self.config['two_stage_detector']['min_bib_size']
        self.bib_padding = self.config['two_stage_detector']['bib_padding']
        
        # Initialize tracker if enabled
        self.tracker = None
        if self.config['two_stage_detector']['tracking']['enabled']:
            try:
                from ultralytics.trackers import BYTETracker
                self.tracker = BYTETracker(
                    track_thresh=self.config['two_stage_detector']['tracking']['track_thresh'],
                    track_buffer=self.config['two_stage_detector']['tracking']['track_buffer'],
                    match_thresh=self.config['two_stage_detector']['tracking']['match_thresh']
                )
                self.tracked_bibs = {}  # track_id -> bib_number
            except ImportError:
                print("Warning: BYTETracker not available. Tracking disabled.")
                
        print(f"Two-stage detector initialized with BIB model: {Path(bib_model_path).name} "
              f"and digit model: {Path(digit_model_path).name}")
              
    def _load_config(self, config_path: Optional[str] = None) -> Dict:
        """Load configuration from file or use defaults."""
        default_config_path = Path(__file__).parent.parent / 'config' / 'default.yaml'
        
        with open(default_config_path, 'r') as f:
            config = yaml.safe_load(f)
            
        if config_path is not None and Path(config_path).exists():
            with open(config_path, 'r') as f:
                user_config = yaml.safe_load(f)
                # Recursively update the default config with user config
                self._update_config(config, user_config)
                
        return config
    
    def _update_config(self, default_config: Dict, user_config: Dict) -> None:
        """Recursively update default config with user config."""
        for key, value in user_config.items():
            if isinstance(value, dict) and key in default_config:
                self._update_config(default_config[key], value)
            else:
                default_config[key] = value
                
    def _load_model(
        self, 
        model_path: str, 
        device: str,
        conf_threshold: float,
        iou_threshold: float
    ) -> YOLO:
        """Load a YOLO model with optimized settings."""
        model = YOLO(model_path)
        
        # Set model parameters
        model.overrides['conf'] = conf_threshold
        model.overrides['iou'] = iou_threshold
        model.overrides['device'] = device
        
        # Optimize for inference
        if device == 'cuda' or (device == 'auto' and torch.cuda.is_available()):
            # Use half precision for faster inference
            if self.config['system']['precision'] == 'fp16':
                model.model = model.model.half()
                
        return model
        
    def detect(
        self, 
        img: np.ndarray, 
        single: bool = False
    ) -> List[Dict]:
        """
        Detect BIBs and their numbers in an image.
        
        Args:
            img: Input image (BGR format from OpenCV)
            single: If True, return only the largest BIB
            
        Returns:
            List of BIB detections with numbers:
            [{'box': (x1, y1, x2, y2), 'confidence': float, 'number': str, 'area': int}]
        """
        # Ensure image is in BGR format (OpenCV default)
        if img is None or img.ndim != 3 or img.shape[2] != 3:
            raise ValueError("Input image must be valid BGR format with 3 channels")
            
        # Stage 1: Detect BIB regions
        bib_results = self.bib_detector(img, verbose=False)
        
        results = []
        
        # Process detected BIBs
        for bib_result in bib_results:
            if not len(bib_result.boxes):
                continue
                
            boxes = bib_result.boxes.xyxy.cpu().numpy()
            confs = bib_result.boxes.conf.cpu().numpy()
            
            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = map(int, box)
                confidence = float(confs[i])
                
                # Calculate area for sorting/filtering
                area = (x2 - x1) * (y2 - y1)
                
                # Skip if BIB is too small
                if area < self.min_bib_size:
                    continue
                    
                # Crop the BIB region with padding
                pad_x, pad_y = int((x2-x1)*self.bib_padding), int((y2-y1)*self.bib_padding)
                crop_x1, crop_y1 = max(0, x1-pad_x), max(0, y1-pad_y)
                crop_x2, crop_y2 = min(img.shape[1], x2+pad_x), min(img.shape[0], y2+pad_y)
                
                bib_roi = img[crop_y1:crop_y2, crop_x1:crop_x2].copy()
                
                if bib_roi.size == 0 or bib_roi.shape[0] <= 0 or bib_roi.shape[1] <= 0:
                    continue
                    
                # Stage 2: Detect digits in the BIB region
                digit_results = self.digit_detector(bib_roi, verbose=False)
                
                # Process digit detections
                digit_loc = []
                
                for digit_result in digit_results:
                    if not len(digit_result.boxes):
                        continue
                        
                    d_boxes = digit_result.boxes.xyxy.cpu().numpy()
                    d_classes = digit_result.boxes.cls.cpu().numpy()
                    d_confidences = digit_result.boxes.conf.cpu().numpy()
                    
                    for j, d_box in enumerate(d_boxes):
                        d_x = int(d_box[0])  # X-coordinate for sorting
                        digit = str(int(d_classes[j]))
                        digit_conf = float(d_confidences[j])
                        digit_loc.append((d_x, digit, digit_conf))
                
                # Sort digits from left to right and combine into number
                bib_number = None
                if digit_loc:
                    digit_loc.sort()  # Sort by x-coordinate
                    bib_number = ''.join([digit for _, digit, _ in digit_loc])
                
                # Add to results
                results.append({
                    'box': (x1, y1, x2, y2),
                    'confidence': confidence,
                    'number': bib_number,
                    'area': area
                })
        
        # Return only the largest BIB if requested
        if single and results:
            results.sort(key=lambda x: x['area'], reverse=True)
            return [results[0]]
        
        return results
        
    def track(
        self, 
        img: np.ndarray, 
        frame_id: int = 0
    ) -> List[Dict]:
        """
        Track BIBs across video frames.
        
        Args:
            img: Input image (BGR format from OpenCV)
            frame_id: Frame index in the video
            
        Returns:
            List of tracked BIB detections with numbers
        """
        if self.tracker is None:
            return self.detect(img)
            
        # Detect BIBs in current frame
        detections = self.detect(img)
        
        if not detections:
            return []
            
        # Convert detections to tracker format
        det_boxes = np.array([det['box'] for det in detections])
        det_scores = np.array([det['confidence'] for det in detections])
        
        # Convert xyxy to xywh format for tracker
        det_boxes_xywh = np.zeros((det_boxes.shape[0], 4))
        det_boxes_xywh[:, 0] = det_boxes[:, 0]
        det_boxes_xywh[:, 1] = det_boxes[:, 1]
        det_boxes_xywh[:, 2] = det_boxes[:, 2] - det_boxes[:, 0]
        det_boxes_xywh[:, 3] = det_boxes[:, 3] - det_boxes[:, 1]
        
        # Run tracker
        tracks = self.tracker.update(
            det_boxes_xywh,
            det_scores,
            [None] * len(det_scores)  # No class info needed
        )
        
        results = []
        
        # Process tracking results
        for track in tracks:
            track_id = int(track[4])
            x1, y1, w, h = track[:4]
            x2, y2 = x1 + w, y1 + h
            
            # Find corresponding detection
            best_iou = 0
            best_det = None
            
            for det in detections:
                dx1, dy1, dx2, dy2 = det['box']
                
                # Calculate IoU
                inter_x1 = max(x1, dx1)
                inter_y1 = max(y1, dy1)
                inter_x2 = min(x2, dx2)
                inter_y2 = min(y2, dy2)
                
                if inter_x1 < inter_x2 and inter_y1 < inter_y2:
                    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
                    box1_area = w * h
                    box2_area = (dx2 - dx1) * (dy2 - dy1)
                    iou = inter_area / (box1_area + box2_area - inter_area)
                    
                    if iou > best_iou:
                        best_iou = iou
                        best_det = det
            
            if best_det is not None:
                # Update tracked BIB number
                if track_id in self.tracked_bibs:
                    # If we already have a number for this track, use it
                    # unless the new detection has a higher confidence or detected a number we didn't have
                    if best_det['number'] is not None:
                        if (self.tracked_bibs[track_id]['number'] is None or 
                            self.tracked_bibs[track_id]['confidence'] < best_det['confidence']):
                            self.tracked_bibs[track_id] = {
                                'number': best_det['number'],
                                'confidence': best_det['confidence']
                            }
                else:
                    # New track
                    self.tracked_bibs[track_id] = {
                        'number': best_det['number'],
                        'confidence': best_det['confidence']
                    }
                
                # Use tracked number if available
                bib_number = self.tracked_bibs[track_id]['number'] if track_id in self.tracked_bibs else best_det['number']
                
                results.append({
                    'box': (int(x1), int(y1), int(x2), int(y2)),
                    'confidence': best_det['confidence'],
                    'number': bib_number,
                    'track_id': track_id,
                    'area': int(w * h)
                })
        
        return results
        
    def annotate_image(
        self, 
        img: np.ndarray, 
        detections: List[Dict], 
        color: Tuple[int, int, int] = (0, 255, 0), 
        thickness: int = 2
    ) -> np.ndarray:
        """
        Draw BIB detections on an image.
        
        Args:
            img: Input image
            detections: List of detections from detect() or track()
            color: BGR color tuple for annotations
            thickness: Line thickness
            
        Returns:
            Annotated image
        """
        annotated_img = img.copy()
        
        for det in detections:
            x1, y1, x2, y2 = det['box']
            number = det['number'] if det['number'] else "Unknown"
            
            # Track ID if available
            track_info = f" [ID: {det['track_id']}]" if 'track_id' in det else ""
            
            # Draw bounding box
            cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, thickness)
            
            # Draw BIB number
            text = f"{number}{track_info}"
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, thickness)[0]
            
            cv2.rectangle(
                annotated_img, 
                (x1, y1-text_size[1]-10), 
                (x1+text_size[0]+10, y1), 
                color, 
                -1
            )
            
            cv2.putText(
                annotated_img, 
                text, 
                (x1+5, y1-5), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.6, 
                (0, 0, 0), 
                thickness
            )
            
        return annotated_img
        
    def process_video(
        self, 
        input_path: str, 
        output_path: str, 
        show_fps: bool = True,
        use_tracking: bool = True,
        display: bool = False
    ) -> None:
        """
        Process a video file and save the annotated output.
        
        Args:
            input_path: Path to input video file
            output_path: Path to save output video
            show_fps: Whether to display FPS on output video
            use_tracking: Whether to use tracking for consistent BIB numbers
            display: Whether to display the video while processing
        """
        cap = cv2.VideoCapture(input_path)
        
        if not cap.isOpened():
            print(f"Error: Could not open video {input_path}")
            return
        
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Create output directory if it doesn't exist
        output_dir = str(Path(output_path).parent)
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        start_time = time.time()
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            processing_start = time.time()
            
            # Detect or track BIBs
            if use_tracking and self.tracker is not None:
                detections = self.track(frame, frame_count)
            else:
                detections = self.detect(frame)
            
            # Annotate frame
            annotated_frame = self.annotate_image(frame, detections)
            
            # Calculate and display FPS
            processing_time = time.time() - processing_start
            if show_fps:
                fps_text = f"FPS: {1/processing_time:.1f}"
                cv2.putText(
                    annotated_frame, 
                    fps_text, 
                    (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    1, 
                    (0, 0, 255), 
                    2
                )
            
            # Display progress
            if frame_count % 10 == 0:
                elapsed = time.time() - start_time
                eta = elapsed / frame_count * (total_frames - frame_count)
                print(f"Processing frame {frame_count}/{total_frames} "
                      f"({frame_count/total_frames*100:.1f}%) - "
                      f"ETA: {eta:.0f}s")
            
            # Write frame
            out.write(annotated_frame)
            
            # Display if requested
            if display:
                cv2.imshow('BIB Detection', annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        
        # Release resources
        cap.release()
        out.release()
        if display:
            cv2.destroyAllWindows()
        
        total_time = time.time() - start_time
        print(f"Processed {frame_count} frames in {total_time:.2f} seconds")
        print(f"Average FPS: {frame_count/total_time:.2f}")