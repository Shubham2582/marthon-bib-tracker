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


def train_bib_detector(
    data_yaml: str,
    config_path: str = None,
    pretrained_weights: str = None,
    output_dir: str = './weights',
    device: str = None
) -> str:
    """
    Train YOLOv11n model for BIB detection.
    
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
    
    # Set model type
    model_type = config['bib_detector']['model_type']
    
    # Load model
    if pretrained_weights:
        print(f"Loading pretrained weights from {pretrained_weights}")
        model = YOLO(pretrained_weights)
    else:
        print(f"Using model type: {model_type}")
        model = YOLO(model_type)
    
    # Set input size
    input_size = config['bib_detector']['input_size']
    
    # Set device
    if device is None:
        device = config['system']['device']
    
    # Set training parameters
    train_params = {
        'data': data_yaml,
        'epochs': config['bib_detector']['training']['epochs'],
        'imgsz': input_size,
        'batch': config['system']['batch_size'],
        'optimizer': config['bib_detector']['training']['optimizer'],
        'lr0': config['bib_detector']['training']['lr0'],
        'lrf': config['bib_detector']['training']['lrf'],
        'momentum': config['bib_detector']['training']['momentum'],
        'weight_decay': config['bib_detector']['training']['weight_decay'],
        'warmup_epochs': config['bib_detector']['training']['warmup_epochs'],
        'cos_lr': config['bib_detector']['training']['cos_lr'],
        'device': device,
        'workers': config['system']['num_workers'],
        'project': output_dir,
        'name': 'bib_detection',
        'exist_ok': True,
        'pretrained': pretrained_weights is None,  # Use pretrained backbone if no custom weights
        'amp': config['system']['precision'] == 'fp16',  # Use mixed precision if fp16
        'seed': config['system']['seed'],
        'verbose': True,
        'save': True,
        'save_period': 10,  # Save every 10 epochs
        
        # Augmentations
        'hsv_h': 0.1, 
        'hsv_s': 0.7,  
        'hsv_v': 0.7, 
        'degrees': config['bib_detector']['augmentation']['degrees'],
        'translate': config['bib_detector']['augmentation']['translate'],
        'scale': config['bib_detector']['augmentation']['scale'],
        'shear': config['bib_detector']['augmentation']['shear'],
        'flipud': 0.0,  # No vertical flip for BIB detection
        'fliplr': config['bib_detector']['augmentation']['fliplr'],
        'mosaic': config['bib_detector']['augmentation']['mosaic'],
        'mixup': config['bib_detector']['augmentation']['mixup'],
        'perspective': config['bib_detector']['augmentation']['perspective'],
        'copy_paste': 0.0,  # No copy-paste for BIB detection
    }
    
    print(f"Starting training with the following parameters:")
    for key, value in train_params.items():
        print(f"  {key}: {value}")
    
    # Train model
    results = model.train(**train_params)
    
    # Plot training results
    plot_path = str(output_path / 'bib_detection_results.png')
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
    """Main function for training BIB detector."""
    parser = argparse.ArgumentParser(description='Train YOLOv11n model for BIB detection')
    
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
    
    train_bib_detector(
        args.data,
        args.config,
        args.weights,
        args.output,
        args.device
    )


if __name__ == '__main__':
    main()