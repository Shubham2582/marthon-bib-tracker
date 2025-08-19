import os
import sys
import time
import argparse
from pathlib import Path
import cv2
import numpy as np
import yaml
import torch
import onnxruntime as ort
from typing import List, Dict, Tuple, Optional, Union, Any

# Add parent directory to path to import from parent modules
sys.path.append(str(Path(__file__).parent.parent))
from models.two_stage_detector import TwoStageDetector
from utils.tracking import BibTracker, BYTETrackerAdapter
from utils.visualization import visualize_bib_detections, add_fps_counter


class BibDetectionInference:
    """
    Inference pipeline for BIB detection system.
    Handles loading models, running inference, and tracking.
    """
    
    def __init__(
        self,
        bib_model_path: str,
        digit_model_path: str,
        config_path: Optional[str] = None,
        device: Optional[str] = None,
        use_onnx: bool = False,
        use_tracking: bool = True
    ):
        """
        Initialize BIB detection inference.
        
        Args:
            bib_model_path: Path to BIB detector model
            digit_model_path: Path to digit detector model
            config_path: Path to configuration file (optional)
            device: Device to run inference on ('cuda', 'cpu', or None for auto)
            use_onnx: Whether to use ONNX Runtime for inference
            use_tracking: Whether to use tracking for video inference
        """
        # Load configuration
        self.config = self._load_config(config_path)
        
        # Determine device
        if device is None:
            device = self.config['system']['device']
        
        # Set ONNX flag
        self.use_onnx = use_onnx
        
        # Initialize detector
        if use_onnx:
            print(f"Using ONNX Runtime for inference")
            self.detector = self._load_onnx_detector(bib_model_path, digit_model_path)
        else:
            print(f"Using TwoStageDetector for inference")
            self.detector = TwoStageDetector(
                bib_model_path=bib_model_path,
                digit_model_path=digit_model_path,
                config_path=config_path,
                device=device
            )
        
        # Initialize tracker if needed
        self.use_tracking = use_tracking
        if use_tracking:
            # Try to use BYTE Tracker from Ultralytics if available
            print("Initializing tracker...")
            self.byte_tracker = BYTETrackerAdapter(
                min_confidence=self.config['bib_detector']['conf_threshold'],
                min_detections=self.config['two_stage_detector']['tracking']['track_buffer'] // 3,
                track_buffer=self.config['two_stage_detector']['tracking']['track_buffer'],
                match_thresh=self.config['two_stage_detector']['tracking']['match_thresh']
            )
            
            if self.byte_tracker.is_available():
                print("Using BYTE Tracker for tracking")
                self.tracker = self.byte_tracker
            else:
                print("Using basic BIB Tracker for tracking")
                self.tracker = BibTracker(
                    max_disappeared=self.config['two_stage_detector']['tracking']['track_buffer'],
                    min_confidence=self.config['bib_detector']['conf_threshold'],
                    min_detections=self.config['two_stage_detector']['tracking']['track_buffer'] // 3,
                    max_distance=100.0
                )
        else:
            self.tracker = None
        
        # Set parameters
        self.min_bib_size = self.config['two_stage_detector']['min_bib_size']
        self.bib_padding = self.config['two_stage_detector']['bib_padding']
        
        print(f"BIB Detection Inference initialized")
    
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
    
    def _load_onnx_detector(
        self,
        bib_model_path: str,
        digit_model_path: str
    ) -> Any:
        """
        Load ONNX models for BIB and digit detection.
        
        Args:
            bib_model_path: Path to BIB detector ONNX model
            digit_model_path: Path to digit detector ONNX model
            
        Returns:
            ONNX detector object (either TwoStageDetector or custom ONNX implementation)
        """
        try:
            # If the models are not in ONNX format, convert them
            if not bib_model_path.endswith('.onnx'):
                print(f"Converting BIB model to ONNX format...")
                from ultralytics import YOLO
                bib_model = YOLO(bib_model_path)
                bib_model_path = bib_model.export(
                    format='onnx',
                    dynamic=True,
                    simplify=True,
                    opset=12,
                    imgsz=self.config['bib_detector']['input_size']
                )
                print(f"Converted to {bib_model_path}")
            
            if not digit_model_path.endswith('.onnx'):
                print(f"Converting digit model to ONNX format...")
                from ultralytics import YOLO
                digit_model = YOLO(digit_model_path)
                digit_model_path = digit_model.export(
                    format='onnx',
                    dynamic=True,
                    simplify=True,
                    opset=12,
                    imgsz=self.config['digit_detector']['input_size']
                )
                print(f"Converted to {digit_model_path}")
            
            # For now, we'll still use TwoStageDetector as it handles ONNX models internally
            return TwoStageDetector(
                bib_model_path=bib_model_path,
                digit_model_path=digit_model_path,
                config_path=None,
                device='cpu'  # ONNX Runtime will handle device selection
            )
            
        except Exception as e:
            print(f"Error loading ONNX models: {e}")
            print("Falling back to regular models")
            return TwoStageDetector(
                bib_model_path=bib_model_path,
                digit_model_path=digit_model_path,
                config_path=None
            )
    
    def detect_image(
        self,
        image: Union[str, np.ndarray],
        single: bool = False
    ) -> Tuple[List[Dict], np.ndarray]:
        """
        Run BIB detection on an image.
        
        Args:
            image: Image path or numpy array
            single: Whether to return only the largest BIB
            
        Returns:
            Tuple of (detections, annotated image)
        """
        # Load image if path is provided
        if isinstance(image, str):
            img = cv2.imread(image)
            if img is None:
                raise ValueError(f"Could not load image from {image}")
        else:
            img = image
        
        # Run detection
        start_time = time.time()
        detections = self.detector.detect(img, single=single)
        inference_time = time.time() - start_time
        
        # Annotate image
        annotated_img = visualize_bib_detections(img, detections)
        
        # Add FPS counter
        fps = 1.0 / inference_time if inference_time > 0 else 0.0
        annotated_img = add_fps_counter(annotated_img, fps)
        
        return detections, annotated_img
    
    def process_video(
        self,
        input_path: str,
        output_path: Optional[str] = None,
        display: bool = False,
        use_tracking: Optional[bool] = None,
        show_fps: bool = True
    ) -> None:
        """
        Process a video file.
        
        Args:
            input_path: Path to input video file
            output_path: Path to save output video (optional)
            display: Whether to display the video while processing
            use_tracking: Whether to use tracking (overrides instance setting)
            show_fps: Whether to display FPS on output video
        """
        # Check if input path is valid
        if not Path(input_path).exists():
            raise FileNotFoundError(f"Input video not found: {input_path}")
        
        # If output_path is not specified, create default
        if output_path is None:
            input_path_obj = Path(input_path)
            output_path = str(input_path_obj.parent / f"{input_path_obj.stem}_annotated{input_path_obj.suffix}")
        
        # Create output directory if it doesn't exist
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Use specified tracking setting or instance default
        tracking_enabled = use_tracking if use_tracking is not None else self.use_tracking
        
        # Open video file
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {input_path}")
        
        # Get video properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # If tracker is enabled, reset it
        if tracking_enabled and self.tracker is not None:
            self.tracker.reset()
        
        # Process frames
        frame_idx = 0
        processing_times = []
        
        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Run detection
                start_time = time.time()
                
                # Detect or track BIBs
                if tracking_enabled and self.tracker is not None:
                    if isinstance(self.tracker, BYTETrackerAdapter):
                        # For BYTE Tracker, first run detection then update tracker
                        detections = self.detector.detect(frame)
                        tracked_dets = self.tracker.update(detections, frame_idx)
                    else:
                        # For basic tracker, run detection then update tracker
                        detections = self.detector.detect(frame)
                        self.tracker.update(detections)
                        tracked_dets = self.tracker.get_active_bibs()
                else:
                    # No tracking, just detection
                    tracked_dets = self.detector.detect(frame)
                
                processing_time = time.time() - start_time
                processing_times.append(processing_time)
                
                # Calculate FPS
                if len(processing_times) > 10:
                    processing_times.pop(0)  # Keep only last 10 frames for FPS calculation
                
                avg_time = sum(processing_times) / len(processing_times)
                current_fps = 1.0 / avg_time if avg_time > 0 else 0.0
                
                # Annotate frame
                annotated_frame = visualize_bib_detections(
                    frame, 
                    tracked_dets, 
                    show_track_id=tracking_enabled
                )
                
                # Add FPS counter
                if show_fps:
                    annotated_frame = add_fps_counter(annotated_frame, current_fps)
                
                # Write frame
                writer.write(annotated_frame)
                
                # Display progress
                if frame_idx % 10 == 0:
                    print(f"Processing frame {frame_idx}/{total_frames} ({frame_idx/total_frames*100:.1f}%) - "
                          f"FPS: {current_fps:.1f}")
                
                # Display frame if requested
                if display:
                    cv2.imshow('BIB Detection', annotated_frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                
                frame_idx += 1
                
        finally:
            # Release resources
            cap.release()
            writer.release()
            if display:
                cv2.destroyAllWindows()
        
        # Print final statistics
        if processing_times:
            avg_time = sum(processing_times) / len(processing_times)
            avg_fps = 1.0 / avg_time if avg_time > 0 else 0.0
            print(f"Video processing complete.")
            print(f"Processed {frame_idx} frames in {sum(processing_times):.2f} seconds")
            print(f"Average FPS: {avg_fps:.2f}")
            print(f"Output saved to: {output_path}")
    
    def process_camera(
        self,
        camera_id: int = 0,
        output_path: Optional[str] = None,
        show_fps: bool = True,
        use_tracking: Optional[bool] = None
    ) -> None:
        """
        Process video from camera.
        
        Args:
            camera_id: Camera ID (default: 0)
            output_path: Path to save output video (optional)
            show_fps: Whether to display FPS on output video
            use_tracking: Whether to use tracking (overrides instance setting)
        """
        # Open camera
        cap = cv2.VideoCapture(camera_id)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open camera with ID {camera_id}")
        
        # Get camera properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = 30  # Assume 30 FPS for camera
        
        # Create video writer if output path is specified
        writer = None
        if output_path is not None:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Use specified tracking setting or instance default
        tracking_enabled = use_tracking if use_tracking is not None else self.use_tracking
        
        # If tracker is enabled, reset it
        if tracking_enabled and self.tracker is not None:
            self.tracker.reset()
        
        # Process frames
        frame_idx = 0
        processing_times = []
        
        try:
            print("Press 'q' to quit")
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Run detection
                start_time = time.time()
                
                # Detect or track BIBs
                if tracking_enabled and self.tracker is not None:
                    if isinstance(self.tracker, BYTETrackerAdapter):
                        # For BYTE Tracker, first run detection then update tracker
                        detections = self.detector.detect(frame)
                        tracked_dets = self.tracker.update(detections, frame_idx)
                    else:
                        # For basic tracker, run detection then update tracker
                        detections = self.detector.detect(frame)
                        self.tracker.update(detections)
                        tracked_dets = self.tracker.get_active_bibs()
                else:
                    # No tracking, just detection
                    tracked_dets = self.detector.detect(frame)
                
                processing_time = time.time() - start_time
                processing_times.append(processing_time)
                
                # Calculate FPS
                if len(processing_times) > 10:
                    processing_times.pop(0)  # Keep only last 10 frames for FPS calculation
                
                avg_time = sum(processing_times) / len(processing_times)
                current_fps = 1.0 / avg_time if avg_time > 0 else 0.0
                
                # Annotate frame
                annotated_frame = visualize_bib_detections(
                    frame, 
                    tracked_dets, 
                    show_track_id=tracking_enabled
                )
                
                # Add FPS counter
                if show_fps:
                    annotated_frame = add_fps_counter(annotated_frame, current_fps)
                
                # Write frame if requested
                if writer is not None:
                    writer.write(annotated_frame)
                
                # Display frame
                cv2.imshow('BIB Detection (Press q to quit)', annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                
                frame_idx += 1
                
        finally:
            # Release resources
            cap.release()
            if writer is not None:
                writer.release()
            cv2.destroyAllWindows()
        
        # Print final statistics
        if processing_times:
            avg_time = sum(processing_times) / len(processing_times)
            avg_fps = 1.0 / avg_time if avg_time > 0 else 0.0
            print(f"Camera processing ended.")
            print(f"Processed {frame_idx} frames")
            print(f"Average FPS: {avg_fps:.2f}")
            if output_path is not None:
                print(f"Output saved to: {output_path}")


def main():
    """Main function for BIB detection inference."""
    parser = argparse.ArgumentParser(description='Run BIB detection inference')
    
    parser.add_argument('input', type=str, help='Path to input image/video or camera ID')
    parser.add_argument('--output', type=str, default=None, help='Path to save output')
    parser.add_argument('--bib_model', type=str, required=True, help='Path to BIB detector model')
    parser.add_argument('--digit_model', type=str, required=True, help='Path to digit detector model')
    parser.add_argument('--config', type=str, default=None, help='Path to configuration file')
    parser.add_argument('--device', type=str, default=None, help='Device to run inference on')
    parser.add_argument('--onnx', action='store_true', help='Use ONNX Runtime for inference')
    parser.add_argument('--tracking', action='store_true', help='Use tracking for video inference')
    parser.add_argument('--no_display', action='store_true', help='Do not display video while processing')
    parser.add_argument('--camera', action='store_true', help='Input is camera ID')
    
    args = parser.parse_args()
    
    # Initialize inference
    inference = BibDetectionInference(
        bib_model_path=args.bib_model,
        digit_model_path=args.digit_model,
        config_path=args.config,
        device=args.device,
        use_onnx=args.onnx,
        use_tracking=args.tracking
    )
    
    # Check if input is a number (camera ID)
    if args.camera:
        try:
            camera_id = int(args.input)
            inference.process_camera(
                camera_id=camera_id,
                output_path=args.output,
                show_fps=True
            )
        except ValueError:
            print(f"Invalid camera ID: {args.input}")
            return
    else:
        # Check if input is an image or video
        input_path = args.input
        if not Path(input_path).exists():
            print(f"Input file not found: {input_path}")
            return
        
        # Determine if input is image or video
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        video_extensions = ['.mp4', '.avi', '.mov', '.mkv']
        
        input_ext = Path(input_path).suffix.lower()
        
        if input_ext in image_extensions:
            # Process image
            detections, annotated_img = inference.detect_image(input_path)
            
            # Print detections
            print(f"Detected {len(detections)} BIBs:")
            for i, det in enumerate(detections):
                print(f"  BIB {i+1}: Number={det.get('number', 'Unknown')}, "
                      f"Confidence={det['confidence']:.2f}")
            
            # Save output if requested
            if args.output:
                output_path = args.output
                Path(output_path).parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(output_path, annotated_img)
                print(f"Output saved to: {output_path}")
            
            # Display image
            if not args.no_display:
                cv2.imshow('BIB Detection', annotated_img)
                cv2.waitKey(0)
                cv2.destroyAllWindows()
                
        elif input_ext in video_extensions:
            # Process video
            inference.process_video(
                input_path=input_path,
                output_path=args.output,
                display=not args.no_display
            )
        else:
            print(f"Unsupported file type: {input_ext}")
            return


if __name__ == '__main__':
    main()