import os
import sys
import cv2
import numpy as np
import scipy.io as sio
from pathlib import Path
import shutil
import yaml
import argparse
from tqdm import tqdm
import random

# Add parent directory to path to import from parent modules
sys.path.append(str(Path(__file__).parent.parent))
from training.augmentation import augment_image

def convert_mat_to_yolo(
    image_path: str,
    annotation_path: str,
    output_dir: str,
    split: str = 'train'
) -> None:
    """
    Convert RBNR .mat annotation to YOLO format.
    
    Args:
        image_path: Path to image file
        annotation_path: Path to .mat annotation file
        output_dir: Base output directory
        split: 'train' or 'val'
    """
    # Read image to get dimensions
    img = cv2.imread(image_path)
    if img is None:
        print(f"Warning: Could not read image {image_path}. Skipping.")
        return
    
    img_height, img_width = img.shape[:2]
    
    # Read .mat file (RBNR format)
    try:
        mat_data = sio.loadmat(annotation_path)
        boxes = mat_data['tagp']  # RBNR uses 'tagp' for bounding boxes
        numbers = mat_data['number'].flatten()  # BIB numbers
    except Exception as e:
        print(f"Error loading annotation file {annotation_path}: {e}")
        return
    
    # Create output directories if they don't exist
    images_dir = Path(output_dir) / 'images' / split
    labels_dir = Path(output_dir) / 'labels' / split
    
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    
    # Copy image to output directory
    image_name = Path(image_path).name
    image_stem = Path(image_path).stem
    shutil.copy(image_path, images_dir / image_name)
    
    # Create YOLO format annotation
    yolo_annotations = []
    
    for i, box in enumerate(boxes):
        # RBNR box format is [t, b, l, r] (top, bottom, left, right)
        t, b, l, r = map(int, box)
        
        # Convert to YOLO format: class x_center y_center width height
        # All values normalized to [0, 1]
        x_center = (l + r) / 2.0 / img_width
        y_center = (t + b) / 2.0 / img_height
        width = (r - l) / img_width
        height = (b - t) / img_height
        
        # BIB is always class 0
        yolo_annotation = f"0 {x_center} {y_center} {width} {height}"
        yolo_annotations.append(yolo_annotation)
    
    # Write YOLO annotation to file
    with open(labels_dir / f"{image_stem}.txt", 'w') as f:
        f.write('\n'.join(yolo_annotations))

def process_rbnr_dataset(
    rbnr_dir: str,
    output_dir: str,
    augment: bool = True,
    num_augmentations: int = 32,
    train_val_split: float = 0.8,
    seed: int = 42
) -> None:
    """
    Process the RBNR dataset for YOLOv11n training.
    
    Args:
        rbnr_dir: Directory containing RBNR dataset (with set1_org, set2_org, etc.)
        output_dir: Output directory for processed dataset
        augment: Whether to augment the dataset
        num_augmentations: Number of augmentations per image
        train_val_split: Train/validation split ratio
        seed: Random seed for reproducibility
    """
    random.seed(seed)
    
    # Create output directories
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Find RBNR dataset sets
    rbnr_path = Path(rbnr_dir)
    
    # RBNR has three sets: set1_org, set2_org, set3_org
    # Here we use set1 and set2 for training, and set3 for validation
    set_dirs = [d for d in rbnr_path.iterdir() if d.is_dir() and d.name.startswith('set')]
    
    if not set_dirs:
        raise ValueError(f"No RBNR dataset sets found in {rbnr_dir}")
    
    print(f"Found {len(set_dirs)} RBNR dataset sets: {[d.name for d in set_dirs]}")
    
    # Process each set
    for set_dir in set_dirs:
        # Determine if this set should be used for training or validation
        # In original paper, set1 and set2 were used for training, set3 for validation
        split = 'train' if set_dir.name in ['set1_org', 'set2_org'] else 'val'
        
        print(f"Processing {set_dir.name} for {split} split...")
        
        # Get all JPG images in this set
        images = list(set_dir.glob('*.JPG'))
        
        if not images:
            print(f"No images found in {set_dir}")
            continue
        
        # Process each image
        for image_path in tqdm(images, desc=f"Processing {set_dir.name}"):
            # Find corresponding .mat annotation file
            annotation_path = image_path.with_suffix('.JPG.mat')
            
            if not annotation_path.exists():
                print(f"Warning: No annotation file found for {image_path}. Skipping.")
                continue
            
            # Convert to YOLO format
            convert_mat_to_yolo(str(image_path), str(annotation_path), output_dir, split)
            
            # Augment if requested and this is a training image
            if augment and split == 'train':
                augment_rbnr_image(
                    str(image_path),
                    str(annotation_path),
                    output_dir,
                    num_augmentations
                )
    
    # Create dataset.yaml file
    create_dataset_yaml(output_dir)
    
    print(f"RBNR dataset processing complete. Output directory: {output_dir}")
    print_dataset_stats(output_dir)

def augment_rbnr_image(
    image_path: str,
    annotation_path: str,
    output_dir: str,
    num_augmentations: int
) -> None:
    """
    Augment a single RBNR image and its annotations.
    
    Args:
        image_path: Path to image file
        annotation_path: Path to .mat annotation file
        output_dir: Base output directory
        num_augmentations: Number of augmentations to create
    """
    # Read image
    img = cv2.imread(image_path)
    if img is None:
        print(f"Warning: Could not read image {image_path}. Skipping augmentation.")
        return
    
    # Read .mat file
    try:
        mat_data = sio.loadmat(annotation_path)
        boxes = mat_data['tagp']  # RBNR uses 'tagp' for bounding boxes
    except Exception as e:
        print(f"Error loading annotation file {annotation_path}: {e}")
        return
    
    # Create output directories
    images_dir = Path(output_dir) / 'images' / 'train'
    labels_dir = Path(output_dir) / 'labels' / 'train'
    
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    
    # Get image stem for creating augmented filenames
    image_stem = Path(image_path).stem
    
    # Create bounding boxes in format expected by augmentation functions
    # RBNR box format is [t, b, l, r] (top, bottom, left, right)
    # Convert to [x1, y1, x2, y2] format
    bbs = []
    for box in boxes:
        t, b, l, r = map(int, box)
        bbs.append([l, t, r, b])  # x1, y1, x2, y2
    
    # Create augmentations
    for i in range(num_augmentations):
        # Augment image and boxes
        aug_img, aug_bbs = augment_image(img, bbs)
        
        # Save augmented image
        aug_image_path = images_dir / f"{image_stem}_aug{i+1}.jpg"
        cv2.imwrite(str(aug_image_path), aug_img)
        
        # Create YOLO format annotations for augmented boxes
        img_height, img_width = aug_img.shape[:2]
        yolo_annotations = []
        
        for box in aug_bbs:
            if len(box) != 4:
                continue
                
            x1, y1, x2, y2 = box
            
            # Convert to YOLO format: class x_center y_center width height
            x_center = (x1 + x2) / 2.0 / img_width
            y_center = (y1 + y2) / 2.0 / img_height
            width = (x2 - x1) / img_width
            height = (y2 - y1) / img_height
            
            # Ensure values are within [0, 1]
            x_center = max(0, min(1, x_center))
            y_center = max(0, min(1, y_center))
            width = max(0, min(1, width))
            height = max(0, min(1, height))
            
            # BIB is always class 0
            yolo_annotation = f"0 {x_center} {y_center} {width} {height}"
            yolo_annotations.append(yolo_annotation)
        
        # Skip if no valid annotations after augmentation
        if not yolo_annotations:
            continue
            
        # Write YOLO annotation to file
        aug_label_path = labels_dir / f"{image_stem}_aug{i+1}.txt"
        with open(aug_label_path, 'w') as f:
            f.write('\n'.join(yolo_annotations))

def create_dataset_yaml(output_dir: str) -> None:
    """
    Create dataset.yaml file for YOLOv11n training.
    
    Args:
        output_dir: Base output directory
    """
    yaml_path = Path(output_dir) / 'data.yaml'
    
    dataset_config = {
        'path': str(Path(output_dir).absolute()),
        'train': 'images/train',
        'val': 'images/val',
        'names': {0: 'bib'}
    }
    
    with open(yaml_path, 'w') as f:
        yaml.dump(dataset_config, f, default_flow_style=False)

def print_dataset_stats(output_dir: str) -> None:
    """
    Print statistics about the processed dataset.
    
    Args:
        output_dir: Base output directory
    """
    output_path = Path(output_dir)
    
    train_images = list((output_path / 'images' / 'train').glob('*.jpg')) + \
                  list((output_path / 'images' / 'train').glob('*.JPG'))
    val_images = list((output_path / 'images' / 'val').glob('*.jpg')) + \
                list((output_path / 'images' / 'val').glob('*.JPG'))
    
    train_labels = list((output_path / 'labels' / 'train').glob('*.txt'))
    val_labels = list((output_path / 'labels' / 'val').glob('*.txt'))
    
    print("\nDataset Statistics:")
    print(f"Training images: {len(train_images)}")
    print(f"Validation images: {len(val_images)}")
    print(f"Training labels: {len(train_labels)}")
    print(f"Validation labels: {len(val_labels)}")
    
    # Count total number of objects
    train_objects = 0
    for label_file in train_labels:
        with open(label_file, 'r') as f:
            train_objects += len(f.readlines())
    
    val_objects = 0
    for label_file in val_labels:
        with open(label_file, 'r') as f:
            val_objects += len(f.readlines())
    
    print(f"Total training objects: {train_objects}")
    print(f"Total validation objects: {val_objects}")
    print(f"Average objects per training image: {train_objects / len(train_images) if train_images else 0:.2f}")
    print(f"Average objects per validation image: {val_objects / len(val_images) if val_images else 0:.2f}")

def main():
    """Main function for RBNR dataset preparation."""
    parser = argparse.ArgumentParser(description='Prepare RBNR dataset for YOLOv11n training')
    
    parser.add_argument('--rbnr_dir', type=str, required=True,
                        help='Directory containing RBNR dataset (with set1_org, set2_org, etc.)')
    parser.add_argument('--output_dir', type=str, default='./data/rbnr',
                        help='Output directory for processed dataset')
    parser.add_argument('--augment', action='store_true',
                        help='Whether to augment the dataset')
    parser.add_argument('--num_augmentations', type=int, default=32,
                        help='Number of augmentations per image')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')
    
    args = parser.parse_args()
    
    process_rbnr_dataset(
        args.rbnr_dir,
        args.output_dir,
        args.augment,
        args.num_augmentations,
        seed=args.seed
    )

if __name__ == '__main__':
    main()