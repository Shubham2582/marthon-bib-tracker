import os
import sys
import argparse
from pathlib import Path
import yaml
import torch
from ultralytics import YOLO

# Add parent directory to path to import from parent modules
sys.path.append(str(Path(__file__).parent.parent))
from utils.visualization import plot_training_results


def train_digit_detector(
    data_yaml: str,
    config_path: str = None,
    pretrained_weights: str = None,
    output_dir: str = './weights',
    device: str = None
) -> str:
    """
    Train YOLOv11s model for digit detection.
    
    Args:
        data_yaml: Path to data.yaml file
        config_path: Path to custom configuration file (optional)
        pretrained_weights: Path to pretrained weights (optional)
        output_dir: Directory to save trained weights
        device: Device to train on ('cuda', 'cpu', or None for auto)
        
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
    
    # Set model type to YOLOv11s
    model_type = 'yolo11s'  # Changed from config['digit_detector']['model_type'] to larger model
    
    # Load model
    if pretrained_weights:
        print(f"Loading pretrained weights from {pretrained_weights}")
        model = YOLO(pretrained_weights)
    else:
        print(f"Using model type: {model_type}")
        model = YOLO(model_type)
    
    # Set input size
    input_size = config['digit_detector']['input_size']
    
    # Set device
    if device is None:
        device = config['system']['device']
    
    # Extract class weights from config
    class_weights = None
    if 'class_weights' in config['digit_detector']['training']:
        class_weights = {}
        for class_id, weight in config['digit_detector']['training']['class_weights'].items():
            class_weights[int(class_id)] = float(weight)
    
    # Create class weights string for YOLO format if specified
    class_weights_str = None
    if class_weights:
        class_weights_str = [class_weights.get(i, 1.0) for i in range(10)]
    
    # Set training parameters with optimizations
    # Key changes to train_params
    train_params = {
        'data': data_yaml,
        'epochs': 100,              # Reduce from 400 to 100
        'imgsz': 320,               # Reduce from 448 to 320
        'batch': 32,                # Increase batch size if possible
        'optimizer': 'AdamW',         # SGD can be faster than AdamW
        'lr0': 0.0003,                # Higher LR with SGD
        'lrf': 0.01,
        'momentum': 0.937,
        'weight_decay': 0.0005,
        'warmup_epochs': 5,
        'cos_lr': True,
        'device': device,
        'workers': 8,               # Increase worker threads
        'project': output_dir,
        'name': 'digit_detection',
        'exist_ok': True,
        'pretrained': True,
        'amp': True,                # Keep mixed precision
        'patience': 20,             # Add early stopping
        'seed': config['system']['seed'],
        'verbose': True,
        'save': True,
        'save_period': 10,
        'cache': True,              # Enable caching
        'rect': True,               # Use rectangular training (faster)
        
        # Data augmentation (simplified)
        'hsv_h': 0.1,
        'hsv_s': 0.7,
        'hsv_v': 0.7,
        'degrees': 5,
        'translate': 0.1,
        'scale': 0.1,
        'shear': 2,
        'mosaic': 0.8,              # Reduce mosaic augmentation
        'mixup': 0.0,               # Disable mixup (faster)
    }
    
    print(f"Starting training with the following parameters:")
    for key, value in train_params.items():
        print(f"  {key}: {value}")
    
    # Train model
    results = model.train(**train_params)
    
    # Plot training results
    plot_path = str(output_path / 'digit_detection_results.png')
    plot_training_results(results, plot_path)
    
    # Get path to best weights
    best_weights = str(results.best)
    
    print(f"Training complete. Best weights saved at: {best_weights}")
    
    # Export model in ONNX format for deployment
    print("Exporting model to ONNX format...")
    onnx_path = model.export(format='onnx', imgsz=input_size)
    print(f"ONNX model saved at: {onnx_path}")
    
    return best_weights


def main():
    """Main function for training digit detector."""
    parser = argparse.ArgumentParser(description='Train YOLOv11s model for digit detection')
    
    parser.add_argument('--data', type=str, required=True,
                        help='Path to data.yaml file')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to custom configuration file')
    parser.add_argument('--weights', type=str, default=None,
                        help='Path to pretrained weights')
    parser.add_argument('--output', type=str, default='./weights',
                        help='Directory to save trained weights')
    parser.add_argument('--device', type=str, default=None,
                        help='Device to train on (cuda, cpu, or None for auto)')
    
    args = parser.parse_args()
    
    train_digit_detector(
        args.data,
        args.config,
        args.weights,
        args.output,
        args.device
    )


if __name__ == '__main__':
    main()