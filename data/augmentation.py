import cv2
import numpy as np
import random
from typing import List, Tuple


def augment_image(
    image: np.ndarray,
    boxes: List[List[int]],
    augment_digits: bool = False
) -> Tuple[np.ndarray, List[List[int]]]:
    """
    Apply augmentations to an image and its bounding boxes.
    
    Args:
        image: Input image (BGR format from OpenCV)
        boxes: List of bounding boxes in format [x1, y1, x2, y2]
        augment_digits: If True, use digit-specific augmentations (less aggressive)
        
    Returns:
        Tuple of (augmented image, augmented boxes)
    """
    # Make a copy of the image and boxes
    image = image.copy()
    boxes = [box.copy() if hasattr(box, 'copy') else box[:] for box in boxes]
    
    # Get image dimensions
    height, width = image.shape[:2]
    
    # Apply different augmentation strategies based on whether we're augmenting digits or bibs
    if augment_digits:
        # Digit-specific augmentations (less aggressive)
        augmented_image, augmented_boxes = _augment_digits(image, boxes)
    else:
        # General augmentations for BIB detection
        augmented_image, augmented_boxes = _augment_bibs(image, boxes)
    
    return augmented_image, augmented_boxes


def _augment_bibs(
    image: np.ndarray,
    boxes: List[List[int]]
) -> Tuple[np.ndarray, List[List[int]]]:
    """
    Apply augmentations specific to BIB detection.
    
    Args:
        image: Input image (BGR format from OpenCV)
        boxes: List of bounding boxes in format [x1, y1, x2, y2]
        
    Returns:
        Tuple of (augmented image, augmented boxes)
    """
    height, width = image.shape[:2]
    aug_image = image.copy()
    aug_boxes = [box.copy() if hasattr(box, 'copy') else box[:] for box in boxes]
    
    # List of augmentations to apply (randomly choose a subset)
    augmentations = [
        _random_brightness_contrast,
        _random_hue_saturation,
        _random_blur,
        _random_noise,
        _random_perspective,
        _random_rotation,
        _random_scale,
        _random_translate,
        _random_shear
    ]
    
    # Randomly select 2-4 augmentations to apply
    num_augs = random.randint(2, 4)
    selected_augs = random.sample(augmentations, num_augs)
    
    # Apply selected augmentations
    for aug_func in selected_augs:
        aug_image, aug_boxes = aug_func(aug_image, aug_boxes)
    
    # Ensure boxes are within image bounds
    aug_boxes = _clip_boxes(aug_boxes, aug_image.shape[1], aug_image.shape[0])
    
    return aug_image, aug_boxes


def _augment_digits(
    image: np.ndarray,
    boxes: List[List[int]]
) -> Tuple[np.ndarray, List[List[int]]]:
    """
    Apply augmentations specific to digit detection (less aggressive).
    
    Args:
        image: Input image (BGR format from OpenCV)
        boxes: List of bounding boxes in format [x1, y1, x2, y2]
        
    Returns:
        Tuple of (augmented image, augmented boxes)
    """
    height, width = image.shape[:2]
    aug_image = image.copy()
    aug_boxes = [box.copy() if hasattr(box, 'copy') else box[:] for box in boxes]
    
    # List of augmentations to apply (randomly choose a subset)
    augmentations = [
        _random_brightness_contrast,
        _random_hue_saturation,
        _random_blur,
        _random_noise,
        # Using gentler versions of geometric transforms for digits
        lambda img, boxes: _random_perspective(img, boxes, max_distort=0.05),
        lambda img, boxes: _random_rotation(img, boxes, max_angle=10),
        lambda img, boxes: _random_scale(img, boxes, min_scale=0.9, max_scale=1.1),
        lambda img, boxes: _random_translate(img, boxes, max_percent=0.1),
        lambda img, boxes: _random_shear(img, boxes, max_shear=5)
    ]
    
    # Randomly select 1-3 augmentations to apply
    num_augs = random.randint(1, 3)
    selected_augs = random.sample(augmentations, num_augs)
    
    # Apply selected augmentations
    for aug_func in selected_augs:
        aug_image, aug_boxes = aug_func(aug_image, aug_boxes)
    
    # Ensure boxes are within image bounds
    aug_boxes = _clip_boxes(aug_boxes, aug_image.shape[1], aug_image.shape[0])
    
    return aug_image, aug_boxes


def _clip_boxes(
    boxes: List[List[int]],
    width: int,
    height: int
) -> List[List[int]]:
    """
    Clip boxes to image boundaries.
    
    Args:
        boxes: List of bounding boxes in format [x1, y1, x2, y2]
        width: Image width
        height: Image height
        
    Returns:
        Clipped boxes
    """
    clipped_boxes = []
    
    for box in boxes:
        x1, y1, x2, y2 = box
        
        # Clip coordinates to image boundaries
        x1 = max(0, min(width - 1, x1))
        y1 = max(0, min(height - 1, y1))
        x2 = max(0, min(width - 1, x2))
        y2 = max(0, min(height - 1, y2))
        
        # Ensure box has non-zero area
        if x2 > x1 and y2 > y1:
            clipped_boxes.append([x1, y1, x2, y2])
    
    return clipped_boxes


def _random_brightness_contrast(
    image: np.ndarray,
    boxes: List[List[int]]
) -> Tuple[np.ndarray, List[List[int]]]:
    """
    Randomly adjust brightness and contrast.
    
    Args:
        image: Input image (BGR format from OpenCV)
        boxes: List of bounding boxes in format [x1, y1, x2, y2]
        
    Returns:
        Tuple of (augmented image, boxes)
    """
    # Convert to float32 for operations
    image_float = image.astype(np.float32) / 255.0
    
    # Random brightness adjustment
    brightness = random.uniform(-0.2, 0.2)
    image_float = image_float + brightness
    
    # Random contrast adjustment
    contrast = random.uniform(0.8, 1.5)
    image_float = (image_float - 0.5) * contrast + 0.5
    
    # Clip values to [0, 1]
    image_float = np.clip(image_float, 0, 1)
    
    # Convert back to uint8
    augmented_image = (image_float * 255).astype(np.uint8)
    
    return augmented_image, boxes


def _random_hue_saturation(
    image: np.ndarray,
    boxes: List[List[int]]
) -> Tuple[np.ndarray, List[List[int]]]:
    """
    Randomly adjust hue and saturation.
    
    Args:
        image: Input image (BGR format from OpenCV)
        boxes: List of bounding boxes in format [x1, y1, x2, y2]
        
    Returns:
        Tuple of (augmented image, boxes)
    """
    # Convert to HSV
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    
    # Random hue adjustment
    hue_shift = random.uniform(-10, 10)
    hsv[:, :, 0] = (hsv[:, :, 0] + hue_shift) % 180
    
    # Random saturation adjustment
    saturation_scale = random.uniform(0.8, 1.5)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * saturation_scale, 0, 255)
    
    # Random value adjustment
    value_scale = random.uniform(0.8, 1.2)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * value_scale, 0, 255)
    
    # Convert back to BGR
    augmented_image = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    
    return augmented_image, boxes


def _random_blur(
    image: np.ndarray,
    boxes: List[List[int]]
) -> Tuple[np.ndarray, List[List[int]]]:
    """
    Apply random blur.
    
    Args:
        image: Input image (BGR format from OpenCV)
        boxes: List of bounding boxes in format [x1, y1, x2, y2]
        
    Returns:
        Tuple of (augmented image, boxes)
    """
    # 50% chance of applying blur
    if random.random() < 0.5:
        return image, boxes
    
    # Random kernel size
    kernel_size = random.choice([3, 5])
    
    # Apply Gaussian blur
    augmented_image = cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
    
    return augmented_image, boxes


def _random_noise(
    image: np.ndarray,
    boxes: List[List[int]]
) -> Tuple[np.ndarray, List[List[int]]]:
    """
    Add random noise.
    
    Args:
        image: Input image (BGR format from OpenCV)
        boxes: List of bounding boxes in format [x1, y1, x2, y2]
        
    Returns:
        Tuple of (augmented image, boxes)
    """
    # 50% chance of adding noise
    if random.random() < 0.5:
        return image, boxes
    
    # Convert to float32
    image_float = image.astype(np.float32)
    
    # Generate random noise
    noise_level = random.uniform(5, 30)
    noise = np.random.normal(0, noise_level, image.shape).astype(np.float32)
    
    # Add noise to image
    image_float = image_float + noise
    
    # Clip values to valid range
    augmented_image = np.clip(image_float, 0, 255).astype(np.uint8)
    
    return augmented_image, boxes


def _random_perspective(
    image: np.ndarray,
    boxes: List[List[int]],
    max_distort: float = 0.1
) -> Tuple[np.ndarray, List[List[int]]]:
    """
    Apply random perspective transform.
    
    Args:
        image: Input image (BGR format from OpenCV)
        boxes: List of bounding boxes in format [x1, y1, x2, y2]
        max_distort: Maximum distortion percentage (relative to image size)
        
    Returns:
        Tuple of (augmented image, transformed boxes)
    """
    height, width = image.shape[:2]
    
    # Define the 4 corners of the image
    points1 = np.float32([
        [0, 0],
        [width, 0],
        [width, height],
        [0, height]
    ])
    
    # Random distortion of the corners
    distort_x = width * max_distort
    distort_y = height * max_distort
    
    points2 = np.float32([
        [random.uniform(0, distort_x), random.uniform(0, distort_y)],
        [random.uniform(width - distort_x, width), random.uniform(0, distort_y)],
        [random.uniform(width - distort_x, width), random.uniform(height - distort_y, height)],
        [random.uniform(0, distort_x), random.uniform(height - distort_y, height)]
    ])
    
    # Get perspective transform matrix
    M = cv2.getPerspectiveTransform(points1, points2)
    
    # Apply perspective transform to image
    augmented_image = cv2.warpPerspective(image, M, (width, height), borderMode=cv2.BORDER_REPLICATE)
    
    # Transform bounding boxes
    transformed_boxes = []
    for box in boxes:
        x1, y1, x2, y2 = box
        
        # Transform the 4 corners of the box
        corners = np.float32([
            [x1, y1, 1],
            [x2, y1, 1],
            [x2, y2, 1],
            [x1, y2, 1]
        ])
        
        # Apply perspective transform to each corner
        transformed_corners = []
        for corner in corners:
            tx = (M[0, 0] * corner[0] + M[0, 1] * corner[1] + M[0, 2]) / (M[2, 0] * corner[0] + M[2, 1] * corner[1] + M[2, 2])
            ty = (M[1, 0] * corner[0] + M[1, 1] * corner[1] + M[1, 2]) / (M[2, 0] * corner[0] + M[2, 1] * corner[1] + M[2, 2])
            transformed_corners.append([tx, ty])
        
        # Get new bounding box from transformed corners
        transformed_corners = np.array(transformed_corners)
        new_x1 = max(0, int(np.min(transformed_corners[:, 0])))
        new_y1 = max(0, int(np.min(transformed_corners[:, 1])))
        new_x2 = min(width, int(np.max(transformed_corners[:, 0])))
        new_y2 = min(height, int(np.max(transformed_corners[:, 1])))
        
        # Add only if box has valid dimensions
        if new_x2 > new_x1 and new_y2 > new_y1:
            transformed_boxes.append([new_x1, new_y1, new_x2, new_y2])
    
    return augmented_image, transformed_boxes


def _random_rotation(
    image: np.ndarray,
    boxes: List[List[int]],
    max_angle: float = 25
) -> Tuple[np.ndarray, List[List[int]]]:
    """
    Apply random rotation.
    
    Args:
        image: Input image (BGR format from OpenCV)
        boxes: List of bounding boxes in format [x1, y1, x2, y2]
        max_angle: Maximum rotation angle in degrees
        
    Returns:
        Tuple of (augmented image, rotated boxes)
    """
    height, width = image.shape[:2]
    
    # Random angle
    angle = random.uniform(-max_angle, max_angle)
    
    # Get rotation matrix
    M = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1)
    
    # Apply rotation to image
    augmented_image = cv2.warpAffine(image, M, (width, height), borderMode=cv2.BORDER_REPLICATE)
    
    # Rotate bounding boxes
    rotated_boxes = []
    for box in boxes:
        x1, y1, x2, y2 = box
        
        # Get the 4 corners of the box
        corners = np.array([
            [x1, y1],
            [x2, y1],
            [x2, y2],
            [x1, y2]
        ], dtype=np.float32)
        
        # Reshape for matrix multiplication
        corners = corners.reshape(-1, 1, 2)
        
        # Apply rotation
        rotated_corners = cv2.transform(corners, M)
        
        # Get new bounding box from rotated corners
        rotated_corners = rotated_corners.reshape(-1, 2)
        new_x1 = max(0, int(np.min(rotated_corners[:, 0])))
        new_y1 = max(0, int(np.min(rotated_corners[:, 1])))
        new_x2 = min(width, int(np.max(rotated_corners[:, 0])))
        new_y2 = min(height, int(np.max(rotated_corners[:, 1])))
        
        # Add only if box has valid dimensions
        if new_x2 > new_x1 and new_y2 > new_y1:
            rotated_boxes.append([new_x1, new_y1, new_x2, new_y2])
    
    return augmented_image, rotated_boxes


def _random_scale(
    image: np.ndarray,
    boxes: List[List[int]],
    min_scale: float = 0.8,
    max_scale: float = 1.2
) -> Tuple[np.ndarray, List[List[int]]]:
    """
    Apply random scaling.
    
    Args:
        image: Input image (BGR format from OpenCV)
        boxes: List of bounding boxes in format [x1, y1, x2, y2]
        min_scale: Minimum scale factor
        max_scale: Maximum scale factor
        
    Returns:
        Tuple of (augmented image, scaled boxes)
    """
    height, width = image.shape[:2]
    
    # Random scale factor
    scale_x = random.uniform(min_scale, max_scale)
    scale_y = random.uniform(min_scale, max_scale)
    
    # Calculate scaled dimensions
    scaled_width = int(width * scale_x)
    scaled_height = int(height * scale_y)
    
    # Scale the image
    scaled_image = cv2.resize(image, (scaled_width, scaled_height))
    
    # Create a blank canvas of original size
    augmented_image = np.zeros_like(image)
    
    # Calculate padding to center the scaled image
    pad_x = max(0, (width - scaled_width) // 2)
    pad_y = max(0, (height - scaled_height) // 2)
    
    # Crop if scaled dimensions are larger than original
    crop_x = max(0, (scaled_width - width) // 2)
    crop_y = max(0, (scaled_height - height) // 2)
    
    # Paste the scaled image onto the canvas
    if scaled_width <= width and scaled_height <= height:
        # Scaled image fits within original size
        augmented_image[pad_y:pad_y+scaled_height, pad_x:pad_x+scaled_width] = scaled_image
    else:
        # Scaled image is larger than original size
        crop_width = min(scaled_width, width)
        crop_height = min(scaled_height, height)
        augmented_image = scaled_image[crop_y:crop_y+crop_height, crop_x:crop_x+crop_width]
        # Resize back to original dimensions if needed
        if augmented_image.shape[:2] != (height, width):
            augmented_image = cv2.resize(augmented_image, (width, height))
    
    # Scale and translate bounding boxes
    scaled_boxes = []
    for box in boxes:
        x1, y1, x2, y2 = box
        
        # Scale box coordinates
        new_x1 = int(x1 * scale_x) - crop_x + pad_x
        new_y1 = int(y1 * scale_y) - crop_y + pad_y
        new_x2 = int(x2 * scale_x) - crop_x + pad_x
        new_y2 = int(y2 * scale_y) - crop_y + pad_y
        
        # Clip to image boundaries
        new_x1 = max(0, min(width - 1, new_x1))
        new_y1 = max(0, min(height - 1, new_y1))
        new_x2 = max(0, min(width - 1, new_x2))
        new_y2 = max(0, min(height - 1, new_y2))
        
        # Add only if box has valid dimensions
        if new_x2 > new_x1 and new_y2 > new_y1:
            scaled_boxes.append([new_x1, new_y1, new_x2, new_y2])
    
    return augmented_image, scaled_boxes


def _random_translate(
    image: np.ndarray,
    boxes: List[List[int]],
    max_percent: float = 0.2
) -> Tuple[np.ndarray, List[List[int]]]:
    """
    Apply random translation.
    
    Args:
        image: Input image (BGR format from OpenCV)
        boxes: List of bounding boxes in format [x1, y1, x2, y2]
        max_percent: Maximum translation as a percentage of image dimensions
        
    Returns:
        Tuple of (augmented image, translated boxes)
    """
    height, width = image.shape[:2]
    
    # Random translation amounts
    translate_x = int(width * random.uniform(-max_percent, max_percent))
    translate_y = int(height * random.uniform(-max_percent, max_percent))
    
    # Create translation matrix
    M = np.float32([
        [1, 0, translate_x],
        [0, 1, translate_y]
    ])
    
    # Apply translation to image
    augmented_image = cv2.warpAffine(image, M, (width, height), borderMode=cv2.BORDER_REPLICATE)
    
    # Translate bounding boxes
    translated_boxes = []
    for box in boxes:
        x1, y1, x2, y2 = box
        
        # Translate box coordinates
        new_x1 = x1 + translate_x
        new_y1 = y1 + translate_y
        new_x2 = x2 + translate_x
        new_y2 = y2 + translate_y
        
        # Clip to image boundaries
        new_x1 = max(0, min(width - 1, new_x1))
        new_y1 = max(0, min(height - 1, new_y1))
        new_x2 = max(0, min(width - 1, new_x2))
        new_y2 = max(0, min(height - 1, new_y2))
        
        # Add only if box has valid dimensions
        if new_x2 > new_x1 and new_y2 > new_y1:
            translated_boxes.append([new_x1, new_y1, new_x2, new_y2])
    
    return augmented_image, translated_boxes


def _random_shear(
    image: np.ndarray,
    boxes: List[List[int]],
    max_shear: float = 8
) -> Tuple[np.ndarray, List[List[int]]]:
    """
    Apply random shear transform.
    
    Args:
        image: Input image (BGR format from OpenCV)
        boxes: List of bounding boxes in format [x1, y1, x2, y2]
        max_shear: Maximum shear angle in degrees
        
    Returns:
        Tuple of (augmented image, sheared boxes)
    """
    height, width = image.shape[:2]
    
    # Random shear angles
    shear_x = random.uniform(-max_shear, max_shear)
    shear_y = random.uniform(-max_shear, max_shear)
    
    # Convert angles to radians
    shear_x_rad = np.deg2rad(shear_x)
    shear_y_rad = np.deg2rad(shear_y)
    
    # Create shear matrix
    M = np.float32([
        [1, np.tan(shear_x_rad), 0],
        [np.tan(shear_y_rad), 1, 0]
    ])
    
    # Apply shear to image
    augmented_image = cv2.warpAffine(image, M, (width, height), borderMode=cv2.BORDER_REPLICATE)
    
    # Shear bounding boxes
    sheared_boxes = []
    for box in boxes:
        x1, y1, x2, y2 = box
        
        # Get the 4 corners of the box
        corners = np.array([
            [x1, y1, 1],
            [x2, y1, 1],
            [x2, y2, 1],
            [x1, y2, 1]
        ], dtype=np.float32)
        
        # Apply shear transform to corners
        M_extended = np.vstack([M, [0, 0, 1]])
        sheared_corners = np.dot(corners, M_extended.T)
        
        # Get new bounding box from sheared corners
        new_x1 = max(0, int(np.min(sheared_corners[:, 0])))
        new_y1 = max(0, int(np.min(sheared_corners[:, 1])))
        new_x2 = min(width, int(np.max(sheared_corners[:, 0])))
        new_y2 = min(height, int(np.max(sheared_corners[:, 1])))
        
        # Add only if box has valid dimensions
        if new_x2 > new_x1 and new_y2 > new_y1:
            sheared_boxes.append([new_x1, new_y1, new_x2, new_y2])
    
    return augmented_image, sheared_boxes