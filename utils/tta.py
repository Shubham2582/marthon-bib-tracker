"""
Test-Time Augmentation (TTA) for improved digit detection accuracy.
Runs inference on multiple augmented versions and ensembles results.
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional, Callable
from ultralytics import YOLO
import torch


class TTADigitDetector:
    """
    Test-Time Augmentation wrapper for YOLO digit detector.
    Significantly improves accuracy at the cost of inference speed.
    """

    def __init__(
        self,
        model: YOLO,
        augmentation_level: str = 'medium',  # 'light', 'medium', 'heavy'
        iou_threshold: float = 0.5,
        conf_threshold: float = 0.3
    ):
        """
        Initialize TTA detector.

        Args:
            model: YOLO digit detector model
            augmentation_level: How many augmentations to apply
            iou_threshold: IoU threshold for NMS during ensembling
            conf_threshold: Confidence threshold for detections
        """
        self.model = model
        self.iou_threshold = iou_threshold
        self.conf_threshold = conf_threshold

        # Define augmentation strategies
        self.augmentation_configs = {
            'light': 3,    # 3 augmentations (2x slower)
            'medium': 5,   # 5 augmentations (4x slower)
            'heavy': 8     # 8 augmentations (7x slower)
        }

        self.num_augmentations = self.augmentation_configs.get(augmentation_level, 5)

    def detect_with_tta(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Detect digits with test-time augmentation.

        Args:
            image: Input BIB region image (BGR)

        Returns:
            Tuple of (boxes, scores, labels) after TTA ensemble
        """
        h, w = image.shape[:2]

        # Collect all detections from different augmentations
        all_boxes = []
        all_scores = []
        all_labels = []

        # Original image (always included)
        boxes, scores, labels = self._detect_single(image)
        all_boxes.append(boxes)
        all_scores.append(scores)
        all_labels.append(labels)

        # Apply augmentations
        augmentations = self._get_augmentations(image)

        for aug_func, inverse_func in augmentations[:self.num_augmentations-1]:
            # Apply augmentation
            aug_img = aug_func(image)

            # Detect on augmented image
            aug_boxes, aug_scores, aug_labels = self._detect_single(aug_img)

            # Inverse transform boxes back to original coordinates
            if inverse_func is not None:
                aug_boxes = inverse_func(aug_boxes, h, w)

            all_boxes.append(aug_boxes)
            all_scores.append(aug_scores)
            all_labels.append(aug_labels)

        # Ensemble all detections
        final_boxes, final_scores, final_labels = self._ensemble_detections(
            all_boxes, all_scores, all_labels
        )

        return final_boxes, final_scores, final_labels

    def _detect_single(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Run detection on a single image.

        Returns:
            Tuple of (boxes, scores, labels)
        """
        results = self.model(image, verbose=False)[0]

        if len(results.boxes) == 0:
            return np.array([]), np.array([]), np.array([])

        boxes = results.boxes.xyxy.cpu().numpy()
        scores = results.boxes.conf.cpu().numpy()
        labels = results.boxes.cls.cpu().numpy().astype(int)

        # Filter by confidence
        mask = scores >= self.conf_threshold
        boxes = boxes[mask]
        scores = scores[mask]
        labels = labels[mask]

        return boxes, scores, labels

    def _get_augmentations(self, image: np.ndarray) -> List[Tuple[Callable, Optional[Callable]]]:
        """
        Get list of augmentation functions and their inverse transforms.

        Returns:
            List of (augmentation_func, inverse_transform_func) tuples
        """
        h, w = image.shape[:2]

        augmentations = [
            # Brightness adjustments
            (
                lambda img: self._adjust_brightness(img, 1.15),
                None  # No coordinate transform needed
            ),
            (
                lambda img: self._adjust_brightness(img, 0.85),
                None
            ),

            # Contrast adjustments
            (
                lambda img: self._adjust_contrast(img, 1.2),
                None
            ),

            # Slight blur (simulates motion)
            (
                lambda img: cv2.GaussianBlur(img, (3, 3), 0),
                None
            ),

            # Sharpening
            (
                lambda img: self._sharpen_image(img),
                None
            ),

            # Slight scale up
            (
                lambda img: cv2.resize(img, None, fx=1.1, fy=1.1, interpolation=cv2.INTER_LINEAR),
                lambda boxes, h, w: boxes / 1.1  # Scale boxes back
            ),

            # Slight scale down
            (
                lambda img: cv2.resize(img, None, fx=0.95, fy=0.95, interpolation=cv2.INTER_LINEAR),
                lambda boxes, h, w: boxes / 0.95  # Scale boxes back
            ),

            # Histogram equalization
            (
                lambda img: self._equalize_histogram(img),
                None
            )
        ]

        return augmentations

    def _ensemble_detections(
        self,
        all_boxes: List[np.ndarray],
        all_scores: List[np.ndarray],
        all_labels: List[np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Ensemble detections from multiple augmentations using Weighted Boxes Fusion.

        Args:
            all_boxes: List of box arrays from different augmentations
            all_scores: List of score arrays
            all_labels: List of label arrays

        Returns:
            Tuple of (final_boxes, final_scores, final_labels)
        """
        # Collect all valid detections
        combined_boxes = []
        combined_scores = []
        combined_labels = []

        for boxes, scores, labels in zip(all_boxes, all_scores, all_labels):
            if len(boxes) > 0:
                combined_boxes.append(boxes)
                combined_scores.append(scores)
                combined_labels.append(labels)

        if not combined_boxes:
            return np.array([]), np.array([]), np.array([])

        # Concatenate all detections
        combined_boxes = np.vstack(combined_boxes)
        combined_scores = np.concatenate(combined_scores)
        combined_labels = np.concatenate(combined_labels)

        # Apply class-wise NMS
        final_boxes = []
        final_scores = []
        final_labels = []

        for class_id in range(10):  # 10 digit classes (0-9)
            class_mask = combined_labels == class_id
            class_boxes = combined_boxes[class_mask]
            class_scores = combined_scores[class_mask]

            if len(class_boxes) == 0:
                continue

            # Apply NMS
            keep_indices = self._nms(class_boxes, class_scores, self.iou_threshold)

            final_boxes.append(class_boxes[keep_indices])
            final_scores.append(class_scores[keep_indices])
            final_labels.append(np.full(len(keep_indices), class_id))

        if not final_boxes:
            return np.array([]), np.array([]), np.array([])

        final_boxes = np.vstack(final_boxes)
        final_scores = np.concatenate(final_scores)
        final_labels = np.concatenate(final_labels)

        return final_boxes, final_scores, final_labels

    def _nms(self, boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
        """
        Apply Non-Maximum Suppression.

        Args:
            boxes: Nx4 array of boxes (x1, y1, x2, y2)
            scores: N array of scores
            iou_threshold: IoU threshold for suppression

        Returns:
            Indices of boxes to keep
        """
        if len(boxes) == 0:
            return np.array([], dtype=int)

        # Sort by score
        order = scores.argsort()[::-1]

        keep = []
        while len(order) > 0:
            i = order[0]
            keep.append(i)

            if len(order) == 1:
                break

            # Calculate IoU with remaining boxes
            ious = self._calculate_iou(boxes[i], boxes[order[1:]])

            # Keep boxes with IoU below threshold
            order = order[1:][ious <= iou_threshold]

        return np.array(keep, dtype=int)

    def _calculate_iou(self, box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        """Calculate IoU between one box and multiple boxes."""
        # Calculate intersection
        x1 = np.maximum(box[0], boxes[:, 0])
        y1 = np.maximum(box[1], boxes[:, 1])
        x2 = np.minimum(box[2], boxes[:, 2])
        y2 = np.minimum(box[3], boxes[:, 3])

        intersection = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)

        # Calculate union
        box_area = (box[2] - box[0]) * (box[3] - box[1])
        boxes_area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        union = box_area + boxes_area - intersection

        return intersection / (union + 1e-6)

    # Augmentation helper functions
    @staticmethod
    def _adjust_brightness(image: np.ndarray, factor: float) -> np.ndarray:
        """Adjust image brightness."""
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * factor, 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    @staticmethod
    def _adjust_contrast(image: np.ndarray, factor: float) -> np.ndarray:
        """Adjust image contrast."""
        img_float = image.astype(np.float32) / 255.0
        img_float = (img_float - 0.5) * factor + 0.5
        img_float = np.clip(img_float, 0, 1)
        return (img_float * 255).astype(np.uint8)

    @staticmethod
    def _sharpen_image(image: np.ndarray) -> np.ndarray:
        """Apply sharpening filter."""
        kernel = np.array([[-1, -1, -1],
                          [-1,  9, -1],
                          [-1, -1, -1]])
        return cv2.filter2D(image, -1, kernel)

    @staticmethod
    def _equalize_histogram(image: np.ndarray) -> np.ndarray:
        """Apply histogram equalization."""
        yuv = cv2.cvtColor(image, cv2.COLOR_BGR2YUV)
        yuv[:, :, 0] = cv2.equalizeHist(yuv[:, :, 0])
        return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)


# Convenience function for quick TTA usage
def detect_with_tta(
    model: YOLO,
    image: np.ndarray,
    augmentation_level: str = 'medium'
) -> Dict:
    """
    Convenience function for TTA detection.

    Args:
        model: YOLO digit detector model
        image: Input image
        augmentation_level: 'light', 'medium', or 'heavy'

    Returns:
        Dictionary with detection results
    """
    tta_detector = TTADigitDetector(model, augmentation_level=augmentation_level)
    boxes, scores, labels = tta_detector.detect_with_tta(image)

    return {
        'boxes': boxes,
        'scores': scores,
        'labels': labels,
        'count': len(boxes)
    }
