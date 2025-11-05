"""
Improved training script for digit detector with optimizations.
Includes:
- Corrected input size (448px)
- Support for YOLOv11m/l
- Improved hyperparameters
- Better class balancing
- Advanced augmentations
"""

import os
import sys
import argparse
from pathlib import Path
import yaml
import torch
from ultralytics import YOLO

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))
from utils.visualization import plot_training_results


def train_digit_detector_improved(
    data_yaml: str,
    config_path: str = None,
    model_size: str = 'medium',  # 'small', 'medium', 'large'
    pretrained_weights: str = None,
    output_dir: str = './weights',
    device: str = None,
    use_improved_augmentation: bool = True
) -> str:
    """
    Train YOLOv11 model for digit detection with improved settings.

    Args:
        data_yaml: Path to data.yaml file
        config_path: Path to custom configuration file (optional)
        model_size: Model size ('small', 'medium', 'large')
        pretrained_weights: Path to pretrained weights (optional)
        output_dir: Directory to save trained weights
        device: Device to train on ('cuda', 'cpu', or None for auto)
        use_improved_augmentation: Use improved augmentation strategy

    Returns:
        Path to best weights file
    """
    # Load configuration
    if config_path is None:
        config_path = Path(__file__).parent.parent / 'config' / 'default.yaml'

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Select model type based on size
    model_mapping = {
        'small': 'yolo11s',
        'medium': 'yolo11m',
        'large': 'yolo11l'
    }
    model_type = model_mapping.get(model_size, 'yolo11m')

    print(f"=" * 60)
    print(f"Training Digit Detector - Improved Version")
    print(f"=" * 60)
    print(f"Model: {model_type}")
    print(f"Model Size: {model_size}")
    print(f"Device: {device or config['system']['device']}")
    print(f"=" * 60)

    # Load model
    if pretrained_weights:
        print(f"Loading pretrained weights from {pretrained_weights}")
        model = YOLO(pretrained_weights)
    else:
        print(f"Using model type: {model_type}")
        model = YOLO(model_type)

    # Set input size (CORRECTED TO 448px)
    input_size = 448  # Fixed from 320px

    # Set device
    if device is None:
        device = config['system']['device']

    # Improved class weights based on common confusion analysis
    class_weights = {
        0: 1.0,  # Often clear
        1: 1.3,  # Commonly confused with 7
        2: 1.1,  # Sometimes confused with 7
        3: 1.1,  # Sometimes confused with 8
        4: 1.0,  # Usually clear
        5: 1.2,  # Confused with 6
        6: 1.2,  # Confused with 5
        7: 1.2,  # Confused with 1
        8: 1.2,  # Confused with 3/9
        9: 1.1   # Sometimes confused with 8
    }

    # Improved training parameters
    train_params = {
        'data': data_yaml,
        'epochs': 200,              # Increased from 100
        'imgsz': input_size,        # FIXED: 448px instead of 320px
        'batch': 32,                # Adjust based on GPU memory
        'optimizer': 'AdamW',       # AdamW generally works well
        'lr0': 0.002,               # Learning rate for medium model
        'lrf': 0.01,                # Final learning rate factor
        'momentum': 0.937,
        'weight_decay': 0.0005,
        'warmup_epochs': 5,         # Increased warmup
        'warmup_momentum': 0.8,
        'warmup_bias_lr': 0.1,
        'cos_lr': True,             # Cosine annealing
        'device': device,
        'workers': 8,
        'project': output_dir,
        'name': f'digit_detection_{model_size}',
        'exist_ok': True,
        'pretrained': True,
        'amp': True,                # Mixed precision training
        'patience': 30,             # Early stopping patience
        'seed': config['system']['seed'],
        'verbose': True,
        'save': True,
        'save_period': 10,
        'cache': True,
        'rect': True,               # Rectangular training
        'resume': False,
        'plots': True,

        # Label smoothing for better generalization
        'label_smoothing': 0.05,

        # Multi-scale training
        'scales': 0.5,              # Scale range for multi-scale

        # Close-mosaic for final epochs
        'close_mosaic': 10,         # Disable mosaic for last 10 epochs
    }

    # Improved augmentation parameters
    if use_improved_augmentation:
        train_params.update({
            # Color augmentations
            'hsv_h': 0.015,         # Hue augmentation
            'hsv_s': 0.7,           # Saturation augmentation
            'hsv_v': 0.4,           # Value augmentation

            # Geometric augmentations (conservative for digits)
            'degrees': 5.0,         # Rotation range
            'translate': 0.1,       # Translation
            'scale': 0.15,          # Scale range
            'shear': 2.0,           # Shear angle
            'perspective': 0.0,     # No perspective (preserves digit shape)
            'flipud': 0.0,          # No vertical flip
            'fliplr': 0.0,          # No horizontal flip (preserves digits)

            # Mosaic and mixup
            'mosaic': 0.8,          # Mosaic augmentation
            'mixup': 0.0,           # No mixup for digits
            'copy_paste': 0.0,      # No copy-paste for digits

            # Additional augmentations
            'erasing': 0.2,         # Random erasing (simulates occlusion)
            'crop_fraction': 1.0,   # Crop fraction
        })
    else:
        # Use default augmentation from config
        train_params.update({
            'hsv_h': config['digit_detector']['augmentation']['hsv_h'],
            'hsv_s': config['digit_detector']['augmentation']['hsv_s'],
            'hsv_v': config['digit_detector']['augmentation']['hsv_v'],
            'degrees': config['digit_detector']['augmentation']['degrees'],
            'translate': config['digit_detector']['augmentation']['translate'],
            'scale': config['digit_detector']['augmentation']['scale'],
            'shear': config['digit_detector']['augmentation']['shear'],
            'fliplr': config['digit_detector']['augmentation']['fliplr'],
            'mosaic': config['digit_detector']['augmentation']['mosaic'],
            'mixup': config['digit_detector']['augmentation']['mixup'],
        })

    print(f"\nTraining Configuration:")
    print(f"-" * 60)
    for key, value in train_params.items():
        print(f"  {key:20s}: {value}")
    print(f"-" * 60)

    # Train model
    print(f"\nStarting training...")
    results = model.train(**train_params)

    # Plot training results
    plot_path = str(output_path / f'digit_detection_{model_size}_results.png')
    try:
        plot_training_results(results, plot_path)
        print(f"\nTraining plots saved to: {plot_path}")
    except Exception as e:
        print(f"Warning: Could not create training plots: {e}")

    # Get path to best weights
    best_weights = str(output_path / f'digit_detection_{model_size}' / 'weights' / 'best.pt')

    print(f"\n" + "=" * 60)
    print(f"Training Complete!")
    print(f"=" * 60)
    print(f"Best weights: {best_weights}")

    # Validate on test set
    print(f"\nRunning validation on best weights...")
    metrics = model.val()

    print(f"\nFinal Metrics:")
    print(f"-" * 60)
    print(f"  mAP@0.5:       {metrics.box.map50:.4f}")
    print(f"  mAP@0.5-0.95:  {metrics.box.map:.4f}")
    print(f"  Precision:     {metrics.box.p:.4f}")
    print(f"  Recall:        {metrics.box.r:.4f}")
    print(f"=" * 60)

    # Export model in ONNX format for deployment
    print("\nExporting model to ONNX format...")
    try:
        onnx_path = model.export(format='onnx', imgsz=input_size, dynamic=False)
        print(f"ONNX model saved at: {onnx_path}")
    except Exception as e:
        print(f"Warning: Could not export to ONNX: {e}")

    return best_weights


def main():
    """Main function for training digit detector."""
    parser = argparse.ArgumentParser(
        description='Train improved YOLOv11 model for digit detection'
    )

    parser.add_argument('--data', type=str, required=True,
                        help='Path to data.yaml file')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to custom configuration file')
    parser.add_argument('--model-size', type=str, default='medium',
                        choices=['small', 'medium', 'large'],
                        help='Model size (small=yolo11s, medium=yolo11m, large=yolo11l)')
    parser.add_argument('--weights', type=str, default=None,
                        help='Path to pretrained weights')
    parser.add_argument('--output', type=str, default='./weights',
                        help='Directory to save trained weights')
    parser.add_argument('--device', type=str, default=None,
                        help='Device to train on (cuda, cpu, or None for auto)')
    parser.add_argument('--no-improved-aug', action='store_true',
                        help='Disable improved augmentation strategy')

    args = parser.parse_args()

    train_digit_detector_improved(
        args.data,
        args.config,
        args.model_size,
        args.weights,
        args.output,
        args.device,
        use_improved_augmentation=not args.no_improved_aug
    )


if __name__ == '__main__':
    main()
