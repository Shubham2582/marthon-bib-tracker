import os
import sys
import cv2
import numpy as np
import h5py
from pathlib import Path
import shutil
import yaml
import argparse
from tqdm import tqdm
import random

# Add parent directory to path to import from parent modules
sys.path.append(str(Path(__file__).parent.parent))
from training.augmentation import augment_image

def get_img_boxes(f, idx=0):
    """
    Get the 'height', 'left', 'top', 'width', 'label' of bounding boxes of an image
    Adapted from https://www.vitaarca.net/post/tech/access_svhn_data_in_python/

    Args:
        f: digitStruct.mat h5py file
        idx: index of the image
        
    Returns:
        dictionary of bounding box values as integers
    """
    bboxs = f['digitStruct/bbox']
    box = f[bboxs[idx][0]]
    meta = {key: [] for key in box.keys()}

    for key in box.keys():
        if box[key].shape[0] == 1:
            meta[key].append(int(box[key][0][0]))
        else:
            for i in range(box[key].shape[0]):
                meta[key].append(int(f[box[key][i][0]][()].item()))

    return meta
    
def get_img_name(f, idx=0):
    """
    Get the name of an image given its index.
    Adapted from https://www.vitaarca.net/post/tech/access_svhn_data_in_python/

    Args:
        f: digitStruct.mat h5py file
        idx: index of the image
        
    Returns:
        image name as a string
    """
    names = f['digitStruct/name']
    img_name = ''.join(map(chr, f[names[idx][0]][()].flatten()))
    return(img_name)

def convert_svhn_to_yolo(
    svhn_dir: str,
    output_images_dir: str,
    output_labels_dir: str,
    augment: bool = False,
    num_augmentations: int = 10
) -> int:
    """
    Convert SVHN dataset to YOLO format.
    
    Args:
        svhn_dir: Directory containing SVHN dataset with digitStruct.mat
        output_images_dir: Output directory for processed images
        output_labels_dir: Output directory for processed labels
        augment: Whether to augment the dataset
        num_augmentations: Number of augmentations per image
        
    Returns:
        Number of processed images
    """
    # Create output directories
    Path(output_images_dir).mkdir(parents=True, exist_ok=True)
    Path(output_labels_dir).mkdir(parents=True, exist_ok=True)
    
    # Load digitStruct.mat
    mat_path = Path(svhn_dir) / 'digitStruct.mat'
    
    if not mat_path.exists():
        raise FileNotFoundError(f"digitStruct.mat not found in {svhn_dir}")
    
    try:
        f = h5py.File(mat_path, 'r')
    except Exception as e:
        raise RuntimeError(f"Error opening digitStruct.mat: {e}")
    
    # Get number of images
    num_images = len(f['digitStruct/name'])
    print(f"Found {num_images} images in {svhn_dir}")
    
    # Process each image
    processed_count = 0
    
    for idx in tqdm(range(num_images), desc=f"Processing SVHN images in {Path(svhn_dir).name}"):
        # Get image name and bounding boxes
        try:
            img_name = get_img_name(f, idx)
            boxes = get_img_boxes(f, idx)
        except Exception as e:
            print(f"Error processing image {idx}: {e}")
            continue
        
        # Load image
        img_path = Path(svhn_dir) / img_name
        if not img_path.exists():
            print(f"Warning: Image {img_name} not found in {svhn_dir}. Skipping.")
            continue
            
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"Warning: Could not read image {img_path}. Skipping.")
            continue
        
        # Get image dimensions
        img_height, img_width = img.shape[:2]
        
        # Copy image to output directory
        shutil.copy(img_path, Path(output_images_dir) / img_name)
        
        # Create YOLO format annotations
        yolo_annotations = []
        
        # Store boxes for augmentation
        aug_boxes = []
        
        for i in range(len(boxes['label'])):
            # Get original bounding values
            left = boxes['left'][i]
            top = boxes['top'][i]
            width = boxes['width'][i]
            height = boxes['height'][i]
            
            # Ensure box is within image bounds
            left = max(0, left)
            top = max(0, top)
            width = min(width, img_width - left)
            height = min(height, img_height - top)
            
            # Handle 10 as 0 (SVHN specificity)
            label = boxes['label'][i] if boxes['label'][i] != 10 else 0
            
            # Calculate YOLO coordinates
            x_center = (left + width / 2) / img_width
            y_center = (top + height / 2) / img_height
            norm_width = width / img_width
            norm_height = height / img_height
            
            # Ensure values are within [0, 1]
            x_center = max(0, min(1, x_center))
            y_center = max(0, min(1, y_center))
            norm_width = max(0, min(1, norm_width))
            norm_height = max(0, min(1, norm_height))
            
            # Add to YOLO annotations
            yolo_annotations.append(f"{label} {x_center} {y_center} {norm_width} {norm_height}")
            
            # Store box for augmentation
            aug_boxes.append([left, top, left + width, top + height])
        
        # Write YOLO annotations to file
        label_path = Path(output_labels_dir) / f"{Path(img_name).stem}.txt"
        with open(label_path, 'w') as f_out:
            f_out.write('\n'.join(yolo_annotations))
        
        processed_count += 1
        
        # Augment if requested
        if augment and aug_boxes:
            for i in range(num_augmentations):
                # Augment image and boxes
                aug_img, aug_bbs = augment_image(
                    img, 
                    aug_boxes, 
                    augment_digits=True
                )
                
                # Save augmented image
                aug_image_path = Path(output_images_dir) / f"{Path(img_name).stem}_aug{i+1}.png"
                cv2.imwrite(str(aug_image_path), aug_img)
                
                # Create YOLO format annotations for augmented boxes
                aug_height, aug_width = aug_img.shape[:2]
                aug_annotations = []
                
                for j, box in enumerate(aug_bbs):
                    if len(box) != 4:
                        continue
                        
                    x1, y1, x2, y2 = box
                    
                    # Get original label
                    label = boxes['label'][j % len(boxes['label'])] if j < len(boxes['label']) else boxes['label'][0]
                    label = label if label != 10 else 0
                    
                    # Convert to YOLO format
                    x_center = (x1 + x2) / 2.0 / aug_width
                    y_center = (y1 + y2) / 2.0 / aug_height
                    width = (x2 - x1) / aug_width
                    height = (y2 - y1) / aug_height
                    
                    # Ensure values are within [0, 1]
                    x_center = max(0, min(1, x_center))
                    y_center = max(0, min(1, y_center))
                    width = max(0, min(1, width))
                    height = max(0, min(1, height))
                    
                    aug_annotations.append(f"{label} {x_center} {y_center} {width} {height}")
                
                # Skip if no valid annotations after augmentation
                if not aug_annotations:
                    continue
                    
                # Write augmented annotations to file
                aug_label_path = Path(output_labels_dir) / f"{Path(img_name).stem}_aug{i+1}.txt"
                with open(aug_label_path, 'w') as f_out:
                    f_out.write('\n'.join(aug_annotations))
                
                processed_count += 1
    
    return processed_count

def process_svhn_dataset(
    svhn_base_dir: str,
    output_dir: str,
    augment: bool = True,
    num_augmentations: int = 10,
    seed: int = 42
) -> None:
    """
    Process the SVHN dataset for YOLOv11n digit detection training.
    
    Args:
        svhn_base_dir: Base directory containing SVHN dataset (with train, test directories)
        output_dir: Output directory for processed dataset
        augment: Whether to augment the dataset
        num_augmentations: Number of augmentations per image
        seed: Random seed for reproducibility
    """
    random.seed(seed)
    
    # Create output directories
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Define paths for SVHN train and test directories
    svhn_train_dir = Path(svhn_base_dir) / 'train'
    svhn_test_dir = Path(svhn_base_dir) / 'test'
    
    # Verify directories exist
    if not svhn_train_dir.exists():
        raise FileNotFoundError(f"SVHN train directory not found: {svhn_train_dir}")
    
    if not svhn_test_dir.exists():
        raise FileNotFoundError(f"SVHN test directory not found: {svhn_test_dir}")
    
    # Create output directories for images and labels
    train_images_dir = output_path / 'images' / 'train'
    train_labels_dir = output_path / 'labels' / 'train'
    val_images_dir = output_path / 'images' / 'val'
    val_labels_dir = output_path / 'labels' / 'val'
    
    train_images_dir.mkdir(parents=True, exist_ok=True)
    train_labels_dir.mkdir(parents=True, exist_ok=True)
    val_images_dir.mkdir(parents=True, exist_ok=True)
    val_labels_dir.mkdir(parents=True, exist_ok=True)
    
    # Process train data
    print("Processing SVHN train data...")
    train_count = convert_svhn_to_yolo(
        str(svhn_train_dir),
        str(train_images_dir),
        str(train_labels_dir),
        augment,
        num_augmentations
    )
    
    # Process test data (as validation)
    print("Processing SVHN test data...")
    val_count = convert_svhn_to_yolo(
        str(svhn_test_dir),
        str(val_images_dir),
        str(val_labels_dir),
        False  # No augmentation for validation data
    )
    
    # Create dataset.yaml file
    create_dataset_yaml(output_dir)
    
    print(f"SVHN dataset processing complete.")
    print(f"Processed {train_count} training images and {val_count} validation images.")
    print(f"Output directory: {output_dir}")
    print_dataset_stats(output_dir)

def create_dataset_yaml(output_dir: str) -> None:
    """
    Create dataset.yaml file for YOLOv11n training.
    
    Args:
        output_dir: Base output directory
    """
    yaml_path = Path(output_dir) / 'data.yaml'
    
    # Class names (0-9)
    names = {i: str(i) for i in range(10)}
    
    dataset_config = {
        'path': str(Path(output_dir).absolute()),
        'train': 'images/train',
        'val': 'images/val',
        'names': names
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
    
    train_images = list((output_path / 'images' / 'train').glob('*.png'))
    val_images = list((output_path / 'images' / 'val').glob('*.png'))
    
    train_labels = list((output_path / 'labels' / 'train').glob('*.txt'))
    val_labels = list((output_path / 'labels' / 'val').glob('*.txt'))
    
    print("\nDataset Statistics:")
    print(f"Training images: {len(train_images)}")
    print(f"Validation images: {len(val_images)}")
    print(f"Training labels: {len(train_labels)}")
    print(f"Validation labels: {len(val_labels)}")
    
    # Count objects per class
    train_class_counts = {i: 0 for i in range(10)}
    val_class_counts = {i: 0 for i in range(10)}
    
    # Count total number of objects
    train_objects = 0
    for label_file in train_labels:
        with open(label_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5:
                    class_id = int(parts[0])
                    train_class_counts[class_id] += 1
                    train_objects += 1
    
    val_objects = 0
    for label_file in val_labels:
        with open(label_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5:
                    class_id = int(parts[0])
                    val_class_counts[class_id] += 1
                    val_objects += 1
    
    print(f"Total training objects: {train_objects}")
    print(f"Total validation objects: {val_objects}")
    print(f"Average objects per training image: {train_objects / len(train_images) if train_images else 0:.2f}")
    print(f"Average objects per validation image: {val_objects / len(val_images) if val_images else 0:.2f}")
    
    print("\nClass distribution (train):")
    for class_id, count in train_class_counts.items():
        print(f"  Class {class_id}: {count} ({count / train_objects * 100:.2f}%)")
    
    print("\nClass distribution (val):")
    for class_id, count in val_class_counts.items():
        print(f"  Class {class_id}: {count} ({count / val_objects * 100:.2f}%)")

def main():
    """Main function for SVHN dataset preparation."""
    parser = argparse.ArgumentParser(description='Prepare SVHN dataset for YOLOv11n training')
    
    parser.add_argument('--svhn_dir', type=str, required=True,
                        help='Base directory containing SVHN dataset (with train, test directories)')
    parser.add_argument('--output_dir', type=str, default='./data/svhn',
                        help='Output directory for processed dataset')
    parser.add_argument('--augment', action='store_true',
                        help='Whether to augment the dataset')
    parser.add_argument('--num_augmentations', type=int, default=10,
                        help='Number of augmentations per image')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')
    
    args = parser.parse_args()
    
    process_svhn_dataset(
        args.svhn_dir,
        args.output_dir,
        args.augment,
        args.num_augmentations,
        seed=args.seed
    )

if __name__ == '__main__':
    main()