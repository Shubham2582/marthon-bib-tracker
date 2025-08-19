import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union, Any


def plot_training_results(results: Any, output_path: str) -> None:
    """
    Plot training results from YOLOv11n training.
    
    Args:
        results: Training results from model.train()
        output_path: Path to save the plot
    """
    # Create figure with subplots
    fig, axs = plt.subplots(2, 2, figsize=(16, 10))
    
    # Plot metrics
    try:
        # Plot loss
        ax = axs[0, 0]
        ax.plot(results.epoch_time, results.box_loss, label='Box Loss')
        ax.plot(results.epoch_time, results.cls_loss, label='Class Loss')
        ax.plot(results.epoch_time, results.dfl_loss, label='DFL Loss')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.set_title('Training Losses')
        ax.legend()
        ax.grid(True)
        
        # Plot mAP
        ax = axs[0, 1]
        ax.plot(results.epoch_time, results.metrics.maps, label='mAP@0.5-0.95')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('mAP')
        ax.set_title('Mean Average Precision')
        ax.legend()
        ax.grid(True)
        
        # Plot precision and recall
        ax = axs[1, 0]
        ax.plot(results.epoch_time, results.metrics.precision, label='Precision')
        ax.plot(results.epoch_time, results.metrics.recall, label='Recall')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Value')
        ax.set_title('Precision and Recall')
        ax.legend()
        ax.grid(True)
        
        # Plot learning rate
        ax = axs[1, 1]
        ax.plot(results.epoch_time, results.lr, label='Learning Rate')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Learning Rate')
        ax.set_title('Learning Rate Schedule')
        ax.legend()
        ax.grid(True)
        
    except (AttributeError, KeyError) as e:
        # Fall back to simpler plot if the results structure doesn't match expectations
        print(f"Warning: Could not plot all metrics due to: {e}")
        print("Trying simplified plotting...")
        
        # Try to extract and plot available metrics
        for i, (title, metrics) in enumerate([
            ('Loss', ['loss', 'box_loss', 'cls_loss', 'dfl_loss']),
            ('Metrics', ['metrics/precision', 'metrics/recall', 'metrics/mAP50', 'metrics/mAP50-95']),
            ('Performance', ['epochs', 'instances', 'resources']),
            ('Learning Rate', ['lr/pg0', 'lr/pg1', 'lr/pg2'])
        ]):
            ax = axs[i // 2, i % 2]
            
            plotted = False
            for metric in metrics:
                try:
                    values = results.results_dict.get(metric)
                    if values is not None:
                        ax.plot(values, label=metric)
                        plotted = True
                except:
                    pass
            
            if plotted:
                ax.set_title(title)
                ax.legend()
                ax.grid(True)
            else:
                ax.set_visible(False)
    
    # Adjust layout
    plt.tight_layout()
    
    # Save plot
    output_dir = str(Path(output_path).parent)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close(fig)
    
    print(f"Training results plot saved to {output_path}")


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


def visualize_digits(
    image: np.ndarray,
    digit_detections: List[Dict],
    color_map: Optional[Dict[str, Tuple[int, int, int]]] = None,
    thickness: int = 2,
    font_scale: float = 0.5
) -> np.ndarray:
    """
    Visualize digit detections on an image.
    
    Args:
        image: Input image
        digit_detections: List of digit detections
        color_map: Dictionary mapping digit string to BGR color tuple
        thickness: Line thickness
        font_scale: Font scale for text
        
    Returns:
        Annotated image
    """
    # Create color map if not provided
    if color_map is None:
        np.random.seed(42)  # For reproducible colors
        color_map = {}
        for i in range(10):
            color_map[str(i)] = tuple(map(int, np.random.randint(0, 255, 3)))
    
    annotated_img = image.copy()
    
    for det in digit_detections:
        # Get detection data
        x1, y1, x2, y2 = det['box']
        confidence = det['confidence']
        digit = det['digit']
        
        # Get color for this digit
        color = color_map.get(digit, (0, 255, 0))
        
        # Draw bounding box
        cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, thickness)
        
        # Draw label
        label = f"{digit}: {confidence:.2f}"
        text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0]
        
        cv2.rectangle(
            annotated_img, 
            (x1, y1 - text_size[1] - 5), 
            (x1 + text_size[0] + 5, y1), 
            color, 
            -1
        )
        
        cv2.putText(
            annotated_img, 
            label, 
            (x1 + 2, y1 - 2), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            font_scale, 
            (0, 0, 0), 
            thickness
        )
    
    # Draw the full number at the top of the image
    if digit_detections:
        # Sort by x position to ensure correct ordering
        sorted_detections = sorted(digit_detections, key=lambda x: x['x_center'])
        number = ''.join([det['digit'] for det in sorted_detections])
        
        label = f"Number: {number}"
        cv2.putText(
            annotated_img, 
            label, 
            (10, 30), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            1, 
            (0, 0, 255), 
            2
        )
    
    return annotated_img


def create_mosaic_visualization(
    images: List[np.ndarray],
    titles: Optional[List[str]] = None,
    cols: int = 2,
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (16, 12)
) -> Optional[plt.Figure]:
    """
    Create a mosaic visualization of multiple images.
    
    Args:
        images: List of images to visualize
        titles: List of titles for each image
        cols: Number of columns in the mosaic
        output_path: Path to save the visualization
        figsize: Figure size in inches
        
    Returns:
        Matplotlib figure if output_path is None, otherwise None
    """
    # Calculate number of rows
    rows = (len(images) + cols - 1) // cols
    
    # Create figure
    fig, axs = plt.subplots(rows, cols, figsize=figsize)
    
    # Ensure axs is a 2D array
    if rows == 1 and cols == 1:
        axs = np.array([[axs]])
    elif rows == 1:
        axs = np.array([axs])
    elif cols == 1:
        axs = np.array([[ax] for ax in axs])
    
    # Set titles if provided
    if titles is None:
        titles = [f"Image {i+1}" for i in range(len(images))]
    
    # Display images
    for i, (img, title) in enumerate(zip(images, titles)):
        row, col = i // cols, i % cols
        ax = axs[row, col]
        
        # Convert from BGR to RGB if the image has 3 channels
        if len(img.shape) == 3 and img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        ax.imshow(img)
        ax.set_title(title)
        ax.axis('off')
    
    # Hide unused subplots
    for i in range(len(images), rows * cols):
        row, col = i // cols, i % cols
        axs[row, col].axis('off')
        axs[row, col].set_visible(False)
    
    # Adjust layout
    plt.tight_layout()
    
    # Save or return figure
    if output_path:
        output_dir = str(Path(output_path).parent)
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=200)
        plt.close(fig)
        return None
    else:
        return fig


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


def add_info_overlay(
    image: np.ndarray,
    info: Dict[str, Any],
    start_position: Tuple[int, int] = (10, 30),
    line_spacing: int = 30,
    font_scale: float = 0.7,
    color: Tuple[int, int, int] = (0, 0, 255),
    thickness: int = 2,
    show_background: bool = True,
    background_color: Tuple[int, int, int] = (0, 0, 0),
    background_alpha: float = 0.5
) -> np.ndarray:
    """
    Add information overlay to an image.
    
    Args:
        image: Input image
        info: Dictionary of information to display
        start_position: Starting position of the text
        line_spacing: Spacing between lines
        font_scale: Font scale
        color: BGR color tuple for text
        thickness: Text thickness
        show_background: Whether to show a semi-transparent background
        background_color: BGR color tuple for background
        background_alpha: Background transparency (0-1, where a larger value is more opaque)
        
    Returns:
        Image with information overlay
    """
    # Create a copy of the image
    result = image.copy()
    
    # Format information text
    lines = []
    for key, value in info.items():
        if isinstance(value, float):
            lines.append(f"{key}: {value:.2f}")
        else:
            lines.append(f"{key}: {value}")
    
    # Calculate text sizes for background
    if show_background:
        max_width = 0
        total_height = 0
        
        for line in lines:
            text_size = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0]
            max_width = max(max_width, text_size[0])
            total_height += line_spacing
        
        # Create semi-transparent background
        overlay = result.copy()
        x, y = start_position
        cv2.rectangle(
            overlay, 
            (x - 10, y - 20), 
            (x + max_width + 10, y + total_height - 10), 
            background_color, 
            -1
        )
        
        # Blend the overlay with the original image
        cv2.addWeighted(overlay, background_alpha, result, 1 - background_alpha, 0, result)
    
    # Add text lines
    for i, line in enumerate(lines):
        y = start_position[1] + i * line_spacing
        cv2.putText(
            result, 
            line, 
            (start_position[0], y), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            font_scale, 
            color, 
            thickness
        )
    
    return result


def create_error_visualization(
    image: np.ndarray,
    true_boxes: List[List[int]],
    pred_boxes: List[List[int]],
    true_color: Tuple[int, int, int] = (0, 255, 0),
    pred_color: Tuple[int, int, int] = (0, 0, 255),
    error_color: Tuple[int, int, int] = (255, 0, 0),
    thickness: int = 2
) -> np.ndarray:
    """
    Create visualization comparing true and predicted bounding boxes.
    
    Args:
        image: Input image
        true_boxes: List of true bounding boxes in format [x1, y1, x2, y2]
        pred_boxes: List of predicted bounding boxes in format [x1, y1, x2, y2]
        true_color: BGR color tuple for true boxes
        pred_color: BGR color tuple for predicted boxes
        error_color: BGR color tuple for error lines
        thickness: Line thickness
        
    Returns:
        Annotated image
    """
    # Create a copy of the image
    result = image.copy()
    
    # Draw true boxes
    for box in true_boxes:
        x1, y1, x2, y2 = box
        cv2.rectangle(result, (x1, y1), (x2, y2), true_color, thickness)
    
    # Draw predicted boxes
    for box in pred_boxes:
        x1, y1, x2, y2 = box
        cv2.rectangle(result, (x1, y1), (x2, y2), pred_color, thickness)
    
    # Connect corresponding boxes with error lines
    min_len = min(len(true_boxes), len(pred_boxes))
    for i in range(min_len):
        t_x1, t_y1, t_x2, t_y2 = true_boxes[i]
        p_x1, p_y1, p_x2, p_y2 = pred_boxes[i]
        
        # Calculate centers
        t_cx, t_cy = (t_x1 + t_x2) // 2, (t_y1 + t_y2) // 2
        p_cx, p_cy = (p_x1 + p_x2) // 2, (p_y1 + p_y2) // 2
        
        # Draw line connecting centers
        cv2.line(result, (t_cx, t_cy), (p_cx, p_cy), error_color, thickness)
    
    # Add legend
    cv2.putText(result, "True", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, true_color, thickness)
    cv2.putText(result, "Predicted", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, pred_color, thickness)
    cv2.putText(result, "Error", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 1, error_color, thickness)
    
    return result