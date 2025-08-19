#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Marathon BIB Detection System - Testing Script (Fixed Version with Precision Fix)
This script tests the complete BIB and digit detection pipeline.
"""

import os
import sys
import time
import argparse
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union
import cv2
import numpy as np
import torch
import yaml
import matplotlib.pyplot as plt
from tqdm import tqdm

# Add parent directory to path to import from parent modules
sys.path.append(str(Path(__file__).parent))


class PrecisionSafeModel:
    """
    A model wrapper that handles precision issues during loading.
    """
    
    def __init__(
        self, 
        model_path: str, 
        device: str = 'cpu',
        conf_threshold: float = 0.25,
        force_float32: bool = True
    ):
        """
        Initialize a precision-safe model.
        
        Args:
            model_path: Path to the model weights
            device: Device to run on ('cuda', 'cpu')
            conf_threshold: Confidence threshold for detections
            force_float32: Whether to force FP32 precision
        """
        from ultralytics import YOLO
        
        # Store parameters
        self.model_path = model_path
        self.device = device
        self.conf_threshold = conf_threshold
        self.force_float32 = force_float32
        
        # Load the model directly for image processing (avoids fusion)
        try:
            # First try loading with fusion disabled
            self.model = YOLO(model_path)
            
            # Force model to float32 if needed
            if force_float32 and device == 'cuda' and torch.cuda.is_available():
                self.model.to('cuda').float()  # Convert to FP32
            elif device == 'cuda' and torch.cuda.is_available():
                self.model.to('cuda')
            else:
                self.model.to('cpu')
                
            # Set model parameters
            self.model.overrides['conf'] = conf_threshold
                
        except RuntimeError as e:
            print(f"Error loading model with fusion: {e}")
            print("Trying alternative loading method...")
            
            # Alternative loading method without fusing layers
            self.model = YOLO(model_path)
            if device == 'cuda' and torch.cuda.is_available():
                self.model.to('cuda').float()  # Force FP32
            else:
                self.model.to('cpu')
                
            # Set model parameters
            self.model.overrides['conf'] = conf_threshold
    
    def __call__(self, img: np.ndarray, **kwargs):
        """
        Run inference on an image.
        
        Args:
            img: Input image
            
        Returns:
            Detection results
        """
        return self.model(img, verbose=False, **kwargs)


class SimpleTwoStageDetector:
    """
    Simplified two-stage detector that directly uses YOLO models.
    This is a workaround for precision and tracking issues.
    """
    
    def __init__(
        self,
        bib_model_path: str,
        digit_model_path: str,
        config_path: Optional[str] = None,
        device: Optional[str] = None
    ):
        """
        Initialize the simplified two-stage detector.
        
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
        
        # Initialize BIB detector
        self.bib_model = PrecisionSafeModel(
            model_path=bib_model_path,
            device=device,
            conf_threshold=self.config['bib_detector']['conf_threshold'],
            force_float32=True
        )
        
        # Initialize digit detector
        self.digit_model = PrecisionSafeModel(
            model_path=digit_model_path,
            device=device,
            conf_threshold=self.config['digit_detector']['conf_threshold'],
            force_float32=True
        )
        
        # Set parameters
        self.min_bib_size = self.config['two_stage_detector']['min_bib_size']
        self.bib_padding = self.config['two_stage_detector']['bib_padding']
        
        print(f"Simplified two-stage detector initialized with precision fix")
        print(f"BIB model: {Path(bib_model_path).name}")
        print(f"Digit model: {Path(digit_model_path).name}")
    
    def _load_config(self, config_path: Optional[str] = None) -> Dict:
        """Load configuration from file or use defaults."""
        default_config_path = Path(__file__).parent / 'config' / 'default.yaml'
        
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
            List of BIB detections with numbers
        """
        # Ensure image is in BGR format (OpenCV default)
        if img is None or img.ndim != 3 or img.shape[2] != 3:
            raise ValueError("Input image must be valid BGR format with 3 channels")
            
        # Stage 1: Detect BIB regions
        bib_results = self.bib_model(img)
        
        bib_detections = []
        
        # Process BIB detection results
        for result in bib_results:
            boxes = result.boxes.xyxy.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()
            
            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = map(int, box)
                confidence = float(confidences[i])
                
                # Calculate area
                area = (x2 - x1) * (y2 - y1)
                
                bib_detections.append({
                    'box': (x1, y1, x2, y2),
                    'confidence': confidence,
                    'area': area
                })
        
        # Sort detections by area (largest first)
        bib_detections.sort(key=lambda x: x['area'], reverse=True)
        
        # Take only the largest one if requested
        if single and bib_detections:
            bib_detections = [bib_detections[0]]
        
        results = []
        
        # Process each detected BIB
        for bib_det in bib_detections:
            x1, y1, x2, y2 = bib_det['box']
            
            # Skip if area is too small
            area = (x2 - x1) * (y2 - y1)
            if area < self.min_bib_size:
                continue
            
            # Add padding to bib region
            pad_x = int((x2 - x1) * self.bib_padding)
            pad_y = int((y2 - y1) * self.bib_padding)
            
            crop_x1 = max(0, x1 - pad_x)
            crop_y1 = max(0, y1 - pad_y)
            crop_x2 = min(img.shape[1], x2 + pad_x)
            crop_y2 = min(img.shape[0], y2 + pad_y)
            
            # Crop the BIB region
            bib_crop = img[crop_y1:crop_y2, crop_x1:crop_x2]
            
            if bib_crop.size == 0 or bib_crop.shape[0] <= 0 or bib_crop.shape[1] <= 0:
                continue
            
            # Stage 2: Detect digits in the BIB region
            digit_results = self.digit_model(bib_crop)
            
            # Extract digits
            digits = []
            
            for digit_result in digit_results:
                if len(digit_result.boxes) == 0:
                    continue
                    
                digit_boxes = digit_result.boxes.xyxy.cpu().numpy()
                digit_classes = digit_result.boxes.cls.cpu().numpy()
                
                for j, digit_box in enumerate(digit_boxes):
                    d_x1, d_y1, d_x2, d_y2 = map(int, digit_box)
                    digit_class = int(digit_classes[j])
                    
                    # Calculate x center for sorting
                    x_center = (d_x1 + d_x2) // 2
                    
                    digits.append((x_center, str(digit_class)))
            
            # Sort digits from left to right
            digits.sort()  # Sort by x_center
            
            # Combine into BIB number
            bib_number = ''.join([digit for _, digit in digits]) if digits else None
            
            # Add to results
            results.append({
                'box': (x1, y1, x2, y2),
                'confidence': bib_det['confidence'],
                'number': bib_number,
                'area': area
            })
        
        return results
    
    def track(self, img: np.ndarray, frame_id: int = 0) -> List[Dict]:
        """
        This is just a passthrough to detect() since we're not using tracking.
        """
        return self.detect(img)


def visualize_bib_detections(
    image: np.ndarray,
    detections: List[Dict],
    color: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
    font_scale: float = 0.6,
    show_track_id: bool = False
) -> np.ndarray:
    """
    Visualize BIB detections on an image.
    
    Args:
        image: Input image
        detections: List of BIB detections
        color: BGR color tuple for annotations
        thickness: Line thickness
        font_scale: Font scale for text
        show_track_id: Whether to show track ID if available
        
    Returns:
        Annotated image
    """
    annotated_img = image.copy()
    
    for det in detections:
        # Get detection data
        x1, y1, x2, y2 = det['box']
        confidence = det['confidence']
        number = det.get('number', None)
        
        # Format label text
        if number:
            label = f"BIB #{number}: {confidence:.2f}"
        else:
            label = f"BIB: {confidence:.2f}"
        
        # Add track ID if available and requested
        if show_track_id and 'track_id' in det:
            label += f" [ID: {det['track_id']}]"
        
        # Draw bounding box
        cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, thickness)
        
        # Draw label background
        text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0]
        cv2.rectangle(
            annotated_img, 
            (x1, y1 - text_size[1] - 10), 
            (x1 + text_size[0] + 10, y1), 
            color, 
            -1
        )
        
        # Draw label text
        cv2.putText(
            annotated_img, 
            label, 
            (x1 + 5, y1 - 5), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            font_scale, 
            (0, 0, 0), 
            thickness
        )
    
    return annotated_img


def add_fps_counter(
    image: np.ndarray,
    fps: float,
    position: Tuple[int, int] = (10, 30),
    font_scale: float = 1.0,
    color: Tuple[int, int, int] = (0, 0, 255),
    thickness: int = 2
) -> np.ndarray:
    """
    Add FPS counter to an image.
    
    Args:
        image: Input image
        fps: FPS value
        position: Position of the text
        font_scale: Font scale
        color: BGR color tuple
        thickness: Text thickness
        
    Returns:
        Image with FPS counter
    """
    # Format FPS text
    fps_text = f"FPS: {fps:.1f}"
    
    # Add text to image
    cv2.putText(
        image, 
        fps_text, 
        position, 
        cv2.FONT_HERSHEY_SIMPLEX, 
        font_scale, 
        color, 
        thickness
    )
    
    return image


def create_mosaic_visualization(
    images: List[np.ndarray],
    titles: Optional[List[str]] = None,
    cols: int = 4,
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (16, 12)
) -> None:
    """
    Create a mosaic visualization of multiple images.
    
    Args:
        images: List of images to visualize
        titles: List of titles for each image
        cols: Number of columns in the mosaic
        output_path: Path to save the visualization
        figsize: Figure size in inches
    """
    if not images:
        return
    
    # Calculate number of rows
    n_images = len(images)
    rows = (n_images + cols - 1) // cols
    
    # Create figure
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    
    # Flatten axes if needed
    if rows == 1 and cols == 1:
        axes = np.array([axes])
    elif rows == 1 or cols == 1:
        axes = axes.flatten()
    
    # Set titles if provided
    if titles is None:
        titles = [f"Image {i+1}" for i in range(n_images)]
    
    # Display images
    for i, (img, title) in enumerate(zip(images, titles)):
        if i < len(axes):
            # Get axis
            if rows > 1 and cols > 1:
                ax = axes[i // cols, i % cols]
            else:
                ax = axes[i]
            
            # Convert BGR to RGB for matplotlib
            if len(img.shape) == 3 and img.shape[2] == 3:
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            else:
                img_rgb = img
            
            # Display image
            ax.imshow(img_rgb)
            ax.set_title(title)
            ax.axis('off')
    
    # Hide unused subplots
    for i in range(n_images, len(axes.flat) if hasattr(axes, 'flat') else len(axes)):
        if rows > 1 and cols > 1:
            ax = axes[i // cols, i % cols]
        else:
            ax = axes[i]
        ax.axis('off')
    
    # Adjust layout
    plt.tight_layout()
    
    # Save or show
    if output_path:
        plt.savefig(output_path, dpi=200)
        plt.close()
    else:
        plt.show()


def test_single_image(
    detector: SimpleTwoStageDetector,
    image_path: str,
    output_dir: str,
    display: bool = True,
    show_confidence: bool = True,
    show_tracking: bool = False,
    save_crops: bool = False
) -> Dict:
    """
    Test detector on a single image.
    
    Args:
        detector: The detector instance
        image_path: Path to the image
        output_dir: Directory to save results
        display: Whether to display the results
        show_confidence: Whether to show confidence scores
        show_tracking: Whether to show tracking IDs
        save_crops: Whether to save cropped BIB regions
        
    Returns:
        Dictionary with test results
    """
    # Load image
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not load image {image_path}")
        return {}
    
    # Run detection
    start_time = time.time()
    detections = detector.detect(img)
    inference_time = time.time() - start_time
    fps = 1.0 / inference_time if inference_time > 0 else 0
    
    # Print results
    print(f"Processed image: {Path(image_path).name}")
    print(f"Inference time: {inference_time:.3f}s ({fps:.1f} FPS)")
    print(f"Detected {len(detections)} BIBs:")
    
    for i, det in enumerate(detections):
        bib_number = det.get('number', 'Unknown')
        confidence = det.get('confidence', 0.0)
        print(f"  BIB {i+1}: Number={bib_number}, Confidence={confidence:.2f}")
    
    # Annotate image
    annotated_img = visualize_bib_detections(
        img.copy(), 
        detections, 
        show_track_id=show_tracking
    )
    
    # Add FPS counter
    if show_confidence:
        annotated_img = add_fps_counter(annotated_img, fps)
    
    # Create output directory if needed
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Save annotated image
    output_filename = output_path / f"{Path(image_path).stem}_annotated.jpg"
    cv2.imwrite(str(output_filename), annotated_img)
    print(f"Saved annotated image to {output_filename}")
    
    # Save cropped BIB regions if requested
    if save_crops and detections:
        crops_dir = output_path / "crops" / Path(image_path).stem
        crops_dir.mkdir(parents=True, exist_ok=True)
        
        for i, det in enumerate(detections):
            x1, y1, x2, y2 = det['box']
            bib_number = det.get('number', f'unknown_{i}')
            crop = img[y1:y2, x1:x2]
            
            crop_path = crops_dir / f"bib_{bib_number}_{i}.jpg"
            cv2.imwrite(str(crop_path), crop)
        
        print(f"Saved {len(detections)} BIB crops to {crops_dir}")
    
    # Display results if requested
    if display:
        cv2.imshow('BIB Detection', annotated_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    # Return results
    return {
        'path': image_path,
        'detections': detections,
        'inference_time': inference_time,
        'fps': fps
    }


def test_image_directory(
    detector: SimpleTwoStageDetector,
    input_dir: str,
    output_dir: str,
    display: bool = False,
    show_confidence: bool = True,
    show_tracking: bool = False,
    save_crops: bool = False,
    image_extensions: List[str] = ['.jpg', '.jpeg', '.png', '.bmp'],
    create_summary: bool = True
) -> List[Dict]:
    """
    Test detector on a directory of images.
    
    Args:
        detector: The detector instance
        input_dir: Directory containing images
        output_dir: Directory to save results
        display: Whether to display the results
        show_confidence: Whether to show confidence scores
        show_tracking: Whether to show tracking IDs
        save_crops: Whether to save cropped BIB regions
        image_extensions: List of valid image extensions
        create_summary: Whether to create a summary visualization
        
    Returns:
        List of dictionaries with test results
    """
    # Get list of images
    input_path = Path(input_dir)
    images = []
    
    for ext in image_extensions:
        images.extend(list(input_path.glob(f"*{ext}")))
        images.extend(list(input_path.glob(f"*{ext.upper()}")))
    
    if not images:
        print(f"Error: No images found in {input_dir}")
        return []
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Process each image
    results = []
    
    print(f"Processing {len(images)} images...")
    for image_path in tqdm(images):
        # Process in display=False mode to avoid opening windows for each image
        result = test_single_image(
            detector=detector,
            image_path=str(image_path),
            output_dir=output_dir,
            display=False,  # Don't display individual images
            show_confidence=show_confidence,
            show_tracking=show_tracking,
            save_crops=save_crops
        )
        
        results.append(result)
        
        # Display one image at a time if requested
        if display:
            img = cv2.imread(str(output_path / f"{image_path.stem}_annotated.jpg"))
            if img is not None:
                cv2.imshow('BIB Detection', img)
                key = cv2.waitKey(0)
                
                # Press 'q' to quit
                if key == ord('q'):
                    break
    
    if display:
        cv2.destroyAllWindows()
    
    # Create summary statistics
    if results:
        inference_times = [r['inference_time'] for r in results if 'inference_time' in r]
        detections_count = sum(len(r.get('detections', [])) for r in results)
        
        if inference_times:
            avg_time = sum(inference_times) / len(inference_times)
            avg_fps = 1.0 / avg_time if avg_time > 0 else 0
            
            print("\nSummary:")
            print(f"Processed {len(results)} images")
            print(f"Detected {detections_count} BIBs")
            print(f"Average inference time: {avg_time:.3f}s ({avg_fps:.1f} FPS)")
        
        # Create summary visualization if requested
        if create_summary and len(results) > 0:
            # Get paths to annotated images
            annotated_paths = [output_path / f"{Path(r['path']).stem}_annotated.jpg" for r in results if 'path' in r]
            
            # Get a subset of images for the mosaic (at most 16)
            if len(annotated_paths) > 16:
                selected_paths = annotated_paths[:16]
            else:
                selected_paths = annotated_paths
            
            # Load images
            images = []
            titles = []
            
            for path in selected_paths:
                if path.exists():
                    img = cv2.imread(str(path))
                    if img is not None:
                        images.append(img)
                        titles.append(path.stem)
            
            if images:
                # Create mosaic
                summary_path = output_path / "summary.jpg"
                create_mosaic_visualization(
                    images=images,
                    titles=titles,
                    output_path=str(summary_path)
                )
                print(f"Saved summary visualization to {summary_path}")
    
    return results


def test_video(
    detector: SimpleTwoStageDetector,
    video_path: str,
    output_dir: str,
    use_tracking: bool = False,  # Tracking disabled by default
    display: bool = True,
    show_fps: bool = True,
    save_crops: bool = False,
    output_fps: Optional[float] = None
) -> Dict:
    """
    Test detector on a video.
    
    Args:
        detector: The detector instance
        video_path: Path to the video
        output_dir: Directory to save results
        use_tracking: Whether to use tracking (disabled in this simplified version)
        display: Whether to display the results
        show_fps: Whether to show FPS
        save_crops: Whether to save cropped BIB regions
        output_fps: FPS for output video (if None, use input FPS)
        
    Returns:
        Dictionary with test results
    """
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return {}
    
    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Set output FPS
    if output_fps is None:
        output_fps = fps
    
    # Create video writer
    output_video_path = output_path / f"{Path(video_path).stem}_annotated.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(output_video_path), fourcc, output_fps, (width, height))
    
    # Create crops directory if needed
    if save_crops:
        crops_dir = output_path / "crops" / Path(video_path).stem
        crops_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize statistics
    frame_idx = 0
    total_detections = 0
    processing_times = []
    bib_numbers = set()
    
    try:
        # Process frames
        with tqdm(total=total_frames, desc="Processing video") as pbar:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Run detection
                start_time = time.time()
                detections = detector.detect(frame)
                inference_time = time.time() - start_time
                processing_times.append(inference_time)
                
                # Update statistics
                frame_idx += 1
                total_detections += len(detections)
                
                # Add detected BIB numbers to set
                for det in detections:
                    if 'number' in det and det['number'] is not None:
                        bib_numbers.add(det['number'])
                
                # Save crops if requested
                if save_crops and detections:
                    for i, det in enumerate(detections):
                        x1, y1, x2, y2 = det['box']
                        bib_number = det.get('number', 'unknown')
                        
                        # Only save every 10th frame to avoid too many images
                        if frame_idx % 10 == 0:
                            crop = frame[y1:y2, x1:x2]
                            crop_path = crops_dir / f"frame_{frame_idx:06d}_bib_{bib_number}_{i}.jpg"
                            cv2.imwrite(str(crop_path), crop)
                
                # Annotate frame
                annotated_frame = visualize_bib_detections(
                    frame.copy(),
                    detections,
                    show_track_id=False  # No tracking in this simplified version
                )
                
                # Add FPS counter
                if show_fps and processing_times:
                    # Calculate running average FPS over last 30 frames
                    recent_times = processing_times[-30:]
                    avg_time = sum(recent_times) / len(recent_times)
                    avg_fps = 1.0 / avg_time if avg_time > 0 else 0
                    
                    annotated_frame = add_fps_counter(annotated_frame, avg_fps)
                
                # Write annotated frame
                writer.write(annotated_frame)
                
                # Display frame if requested
                if display:
                    cv2.imshow('BIB Detection', annotated_frame)
                    key = cv2.waitKey(1)
                    
                    # Press 'q' to quit
                    if key == ord('q'):
                        break
                
                # Update progress bar
                pbar.update(1)
    
    finally:
        # Release resources
        cap.release()
        writer.release()
        
        if display:
            cv2.destroyAllWindows()
    
    # Calculate statistics
    avg_time = 0
    avg_fps = 0
    if processing_times:
        avg_time = sum(processing_times) / len(processing_times)
        avg_fps = 1.0 / avg_time if avg_time > 0 else 0
        
        print("\nVideo Processing Summary:")
        print(f"Processed {frame_idx} frames")
        print(f"Average inference time: {avg_time:.3f}s ({avg_fps:.1f} FPS)")
        print(f"Total detections: {total_detections}")
        print(f"Unique BIB numbers: {len(bib_numbers)}")
        if bib_numbers:
            print(f"Detected BIB numbers: {', '.join(sorted(bib_numbers))}")
        
        print(f"Output saved to {output_video_path}")
    
    # Return results
    return {
        'path': video_path,
        'frames_processed': frame_idx,
        'total_detections': total_detections,
        'unique_bibs': len(bib_numbers),
        'bib_numbers': list(bib_numbers),
        'avg_inference_time': avg_time,
        'avg_fps': avg_fps
    }


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Marathon BIB Detection System Testing')
    
    # Input/output options
    parser.add_argument('input', type=str, help='Path to image, directory, or video')
    parser.add_argument('--output', '-o', type=str, default='./results', 
                        help='Directory to save results')
    
    # Model options
    parser.add_argument('--bib_model', '-b', type=str, required=True,
                        help='Path to BIB detector model')
    parser.add_argument('--digit_model', '-d', type=str, required=True,
                        help='Path to digit detector model')
    parser.add_argument('--config', '-c', type=str, default=None,
                        help='Path to configuration file')
    
    # Device options
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to run inference on (cuda, cpu)')
    
    # Mode options
    parser.add_argument('--mode', '-m', type=str, choices=['image', 'directory', 'video'], 
                        default=None, help='Processing mode (if not specified, determined from input)')
    
    # Display options
    parser.add_argument('--no_display', action='store_true',
                        help='Disable display of results')
    parser.add_argument('--no_fps', action='store_true',
                        help='Hide FPS counter')
    
    # Processing options
    parser.add_argument('--output_fps', type=float, default=None,
                        help='FPS for output video (if None, use input FPS)')
    parser.add_argument('--save_crops', action='store_true',
                        help='Save cropped BIB regions')
    
    # Additional options
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='Enable verbose output')
    
    return parser.parse_args()


def main():
    """Main function."""
    args = parse_args()
    
    # Determine processing mode if not specified
    if args.mode is None:
        input_path = Path(args.input)
        
        if input_path.is_file():
            # Check if it's a video or image
            video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.flv']
            image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff']
            
            if input_path.suffix.lower() in video_extensions:
                args.mode = 'video'
            elif input_path.suffix.lower() in image_extensions:
                args.mode = 'image'
            else:
                print(f"Warning: Could not determine file type for {args.input}. Assuming image.")
                args.mode = 'image'
        elif input_path.is_dir():
            args.mode = 'directory'
        else:
            print(f"Error: Input {args.input} not found.")
            return
    
    # Validate device
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("Warning: CUDA requested but not available. Using CPU instead.")
        args.device = 'cpu'
    
    # Initialize detector
    print(f"Loading models from {args.bib_model} and {args.digit_model}...")
    detector = SimpleTwoStageDetector(
        bib_model_path=args.bib_model,
        digit_model_path=args.digit_model,
        config_path=args.config,
        device=args.device
    )
    
    # Process according to mode
    if args.mode == 'image':
        print(f"Processing image: {args.input}")
        test_single_image(
            detector=detector,
            image_path=args.input,
            output_dir=args.output,
            display=not args.no_display,
            show_confidence=not args.no_fps,
            show_tracking=False,
            save_crops=args.save_crops
        )
    
    elif args.mode == 'directory':
        print(f"Processing directory: {args.input}")
        test_image_directory(
            detector=detector,
            input_dir=args.input,
            output_dir=args.output,
            display=not args.no_display,
            show_confidence=not args.no_fps,
            show_tracking=False,
            save_crops=args.save_crops,
            create_summary=True
        )
    
    elif args.mode == 'video':
        print(f"Processing video: {args.input}")
        test_video(
            detector=detector,
            video_path=args.input,
            output_dir=args.output,
            use_tracking=False,
            display=not args.no_display,
            show_fps=not args.no_fps,
            save_crops=args.save_crops,
            output_fps=args.output_fps
        )


if __name__ == '__main__':
    main()