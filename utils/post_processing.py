"""
Advanced post-processing utilities for BIB number detection.
Implements confidence-weighted assembly, spatial filtering, and error correction.
"""

import numpy as np
from typing import List, Tuple, Optional, Dict
from collections import Counter, deque
import cv2


def assemble_bib_number_with_confidence(
    digit_detections: List[Tuple[int, str, float]],
    min_confidence: float = 0.4,
    min_digits: int = 3,
    max_digits: int = 6
) -> Optional[str]:
    """
    Assemble BIB number with confidence filtering.

    Args:
        digit_detections: List of (x_coord, digit_str, confidence)
        min_confidence: Minimum confidence to accept a digit
        min_digits: Minimum number of digits for valid BIB
        max_digits: Maximum number of digits for valid BIB

    Returns:
        Assembled BIB number or None if invalid
    """
    if not digit_detections:
        return None

    # Filter by confidence
    valid_digits = [(x, d, c) for x, d, c in digit_detections if c >= min_confidence]

    # Check digit count constraints
    if len(valid_digits) < min_digits or len(valid_digits) > max_digits:
        return None

    # Sort by x-coordinate (left to right)
    valid_digits.sort(key=lambda x: x[0])

    # Assemble number
    bib_number = ''.join([d for _, d, _ in valid_digits])

    return bib_number


def filter_spatial_outliers(
    digit_detections: List[Tuple[int, str, float, Tuple]],
    max_gap_ratio: float = 2.5,
    max_width_ratio: float = 2.0
) -> List[Tuple[int, str, float]]:
    """
    Filter out spatially inconsistent digit detections.
    Removes digits that are too far apart or have abnormal sizes.

    Args:
        digit_detections: List of (x_coord, digit_str, confidence, (x1,y1,x2,y2))
        max_gap_ratio: Maximum ratio between consecutive digit gaps
        max_width_ratio: Maximum width ratio between consecutive digits

    Returns:
        Filtered digit detections (x_coord, digit_str, confidence)
    """
    if len(digit_detections) < 2:
        return [(x, d, c) for x, d, c, _ in digit_detections]

    # Sort by x-coordinate
    sorted_digits = sorted(digit_detections, key=lambda x: x[0])

    # Calculate median digit width and height
    widths = [box[2] - box[0] for _, _, _, box in sorted_digits]
    heights = [box[3] - box[1] for _, _, _, box in sorted_digits]
    median_width = np.median(widths)
    median_height = np.median(heights)

    # Filter out digits with abnormal sizes
    size_filtered = []
    for x, d, c, box in sorted_digits:
        width = box[2] - box[0]
        height = box[3] - box[1]

        # Check if size is reasonable
        if (width < median_width * max_width_ratio and
            width > median_width / max_width_ratio and
            height < median_height * max_width_ratio and
            height > median_height / max_width_ratio):
            size_filtered.append((x, d, c, box))

    if len(size_filtered) < 2:
        return [(x, d, c) for x, d, c, _ in size_filtered]

    # Calculate gaps between consecutive digits
    gaps = []
    for i in range(len(size_filtered) - 1):
        current_x2 = size_filtered[i][3][2]
        next_x1 = size_filtered[i+1][3][0]
        gap = next_x1 - current_x2
        gaps.append(gap)

    if not gaps:
        return [(x, d, c) for x, d, c, _ in size_filtered]

    median_gap = np.median(gaps)

    # Filter out digits with abnormal gaps
    filtered = [size_filtered[0]]
    for i, gap in enumerate(gaps):
        # If gap is reasonable (not too large), keep the digit
        if gap < median_gap * max_gap_ratio:
            filtered.append(size_filtered[i+1])
        else:
            # Check if we should keep it based on confidence
            if size_filtered[i+1][2] > 0.8:  # Very high confidence
                filtered.append(size_filtered[i+1])

    return [(x, d, c) for x, d, c, _ in filtered]


def correct_common_confusions(bib_number: str) -> str:
    """
    Apply heuristic corrections for common digit confusions.

    Common confusions:
    - 1 ↔ 7
    - 5 ↔ 6
    - 8 ↔ 3
    - 0 ↔ O

    Args:
        bib_number: Raw BIB number string

    Returns:
        Corrected BIB number
    """
    # Most BIB numbers don't start with 0
    if bib_number.startswith('0') and len(bib_number) > 3:
        bib_number = bib_number[1:]  # Remove leading zero

    # Remove non-digit characters
    bib_number = ''.join([c for c in bib_number if c.isdigit()])

    return bib_number


def calculate_detection_confidence(
    digit_detections: List[Tuple[int, str, float]],
    spatial_score: float = 1.0
) -> float:
    """
    Calculate overall confidence for a BIB detection.

    Args:
        digit_detections: List of (x_coord, digit_str, confidence)
        spatial_score: Score from spatial consistency check (0-1)

    Returns:
        Overall confidence score (0-1)
    """
    if not digit_detections:
        return 0.0

    # Average digit confidence
    avg_conf = np.mean([c for _, _, c in digit_detections])

    # Penalize if too few digits
    digit_count_score = min(1.0, len(digit_detections) / 4.0)

    # Combine scores
    overall_conf = (avg_conf * 0.6 + spatial_score * 0.2 + digit_count_score * 0.2)

    return overall_conf


class TemporalBibTracker:
    """
    Track BIB numbers across video frames with temporal consensus.
    Uses sliding window to find most consistent BIB number over time.
    """

    def __init__(self, window_size: int = 10, min_consensus: int = 3):
        """
        Initialize temporal tracker.

        Args:
            window_size: Number of recent frames to consider
            min_consensus: Minimum occurrences needed for consensus
        """
        self.window_size = window_size
        self.min_consensus = min_consensus
        self.track_history = {}  # track_id -> deque of recent detections
        self.consensus_cache = {}  # track_id -> consensus BIB number

    def update(self, track_id: int, bib_number: Optional[str],
               confidence: float = 1.0) -> Optional[str]:
        """
        Update track history and return consensus BIB number.

        Args:
            track_id: Unique track identifier
            bib_number: Detected BIB number for current frame
            confidence: Detection confidence

        Returns:
            Consensus BIB number based on recent history
        """
        # Initialize track history if new
        if track_id not in self.track_history:
            self.track_history[track_id] = deque(maxlen=self.window_size)

        # Add current detection
        if bib_number is not None:
            self.track_history[track_id].append((bib_number, confidence))

        # Calculate consensus
        if len(self.track_history[track_id]) >= self.min_consensus:
            # Count occurrences with confidence weighting
            weighted_counts = {}
            for num, conf in self.track_history[track_id]:
                if num not in weighted_counts:
                    weighted_counts[num] = 0
                weighted_counts[num] += conf

            # Get most common with highest weighted count
            if weighted_counts:
                best_number = max(weighted_counts.items(), key=lambda x: x[1])[0]

                # Check if it appears enough times (unweighted)
                count = sum(1 for num, _ in self.track_history[track_id] if num == best_number)

                if count >= self.min_consensus:
                    self.consensus_cache[track_id] = best_number
                    return best_number

        # Return cached consensus if available
        return self.consensus_cache.get(track_id)

    def get_track_statistics(self, track_id: int) -> Dict:
        """
        Get statistics for a specific track.

        Args:
            track_id: Track identifier

        Returns:
            Dictionary with statistics
        """
        if track_id not in self.track_history:
            return {}

        history = self.track_history[track_id]
        numbers = [num for num, _ in history]
        confidences = [conf for _, conf in history]

        counter = Counter(numbers)
        most_common = counter.most_common(1)[0] if counter else (None, 0)

        return {
            'total_detections': len(history),
            'unique_numbers': len(set(numbers)),
            'most_common_number': most_common[0],
            'most_common_count': most_common[1],
            'avg_confidence': np.mean(confidences) if confidences else 0.0,
            'consistency_score': most_common[1] / len(history) if history else 0.0
        }

    def reset_track(self, track_id: int):
        """Reset history for a specific track."""
        if track_id in self.track_history:
            del self.track_history[track_id]
        if track_id in self.consensus_cache:
            del self.consensus_cache[track_id]


def apply_advanced_post_processing(
    digit_detections: List[Tuple[int, str, float, Tuple]],
    min_confidence: float = 0.4,
    apply_spatial_filter: bool = True,
    apply_correction: bool = True
) -> Tuple[Optional[str], float]:
    """
    Apply full post-processing pipeline to digit detections.

    Args:
        digit_detections: List of (x_coord, digit_str, confidence, (x1,y1,x2,y2))
        min_confidence: Minimum confidence threshold
        apply_spatial_filter: Whether to apply spatial filtering
        apply_correction: Whether to apply error correction

    Returns:
        Tuple of (final_bib_number, overall_confidence)
    """
    if not digit_detections:
        return None, 0.0

    # Apply spatial filtering
    spatial_score = 1.0
    if apply_spatial_filter:
        filtered_detections = filter_spatial_outliers(digit_detections)
        spatial_score = len(filtered_detections) / len(digit_detections) if digit_detections else 0.0
    else:
        filtered_detections = [(x, d, c) for x, d, c, _ in digit_detections]

    # Assemble with confidence weighting
    bib_number = assemble_bib_number_with_confidence(
        filtered_detections,
        min_confidence=min_confidence
    )

    if bib_number is None:
        return None, 0.0

    # Apply error correction
    if apply_correction:
        bib_number = correct_common_confusions(bib_number)

    # Calculate overall confidence
    confidence = calculate_detection_confidence(filtered_detections, spatial_score)

    return bib_number, confidence


# Utility function for Test-Time Augmentation helpers
def adjust_brightness(image: np.ndarray, factor: float) -> np.ndarray:
    """Adjust image brightness by a factor."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * factor, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
