"""
Evaluation script to measure impact of different improvements.
Helps you A/B test different configurations and measure actual gains.
"""

import os
import sys
import argparse
from pathlib import Path
import json
import time
import numpy as np
import cv2
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from models.two_stage_detector import TwoStageDetector
from utils.post_processing import (
    apply_advanced_post_processing,
    TemporalBibTracker
)
from utils.tta import TTADigitDetector


class ImprovedTwoStageDetector(TwoStageDetector):
    """
    Enhanced two-stage detector with post-processing improvements.
    """

    def __init__(
        self,
        bib_model_path: str,
        digit_model_path: str,
        config_path: str = None,
        device: str = None,
        use_advanced_pp: bool = True,
        use_tta: bool = False,
        tta_level: str = 'medium'
    ):
        super().__init__(bib_model_path, digit_model_path, config_path, device)

        self.use_advanced_pp = use_advanced_pp
        self.use_tta = use_tta

        if use_tta:
            self.tta_detector = TTADigitDetector(
                self.digit_detector,
                augmentation_level=tta_level
            )

        self.temporal_tracker = TemporalBibTracker(window_size=10, min_consensus=3)

    def detect(self, img: np.ndarray, single: bool = False) -> List[Dict]:
        """
        Enhanced detection with optional post-processing improvements.
        """
        if img is None or img.ndim != 3 or img.shape[2] != 3:
            raise ValueError("Input image must be valid BGR format with 3 channels")

        # Stage 1: Detect BIB regions
        bib_results = self.bib_detector(img, verbose=False)

        results = []

        for bib_result in bib_results:
            if not len(bib_result.boxes):
                continue

            boxes = bib_result.boxes.xyxy.cpu().numpy()
            confs = bib_result.boxes.conf.cpu().numpy()

            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = map(int, box)
                confidence = float(confs[i])
                area = (x2 - x1) * (y2 - y1)

                if area < self.min_bib_size:
                    continue

                # Crop BIB region with padding
                pad_x, pad_y = int((x2-x1)*self.bib_padding), int((y2-y1)*self.bib_padding)
                crop_x1, crop_y1 = max(0, x1-pad_x), max(0, y1-pad_y)
                crop_x2, crop_y2 = min(img.shape[1], x2+pad_x), min(img.shape[0], y2+pad_y)

                bib_roi = img[crop_y1:crop_y2, crop_x1:crop_x2].copy()

                if bib_roi.size == 0 or bib_roi.shape[0] <= 0 or bib_roi.shape[1] <= 0:
                    continue

                # Stage 2: Detect digits (with optional TTA)
                if self.use_tta:
                    digit_boxes, digit_scores, digit_labels = self.tta_detector.detect_with_tta(bib_roi)
                else:
                    digit_results = self.digit_detector(bib_roi, verbose=False)
                    if len(digit_results[0].boxes) == 0:
                        continue
                    digit_boxes = digit_results[0].boxes.xyxy.cpu().numpy()
                    digit_scores = digit_results[0].boxes.conf.cpu().numpy()
                    digit_labels = digit_results[0].boxes.cls.cpu().numpy().astype(int)

                # Process digit detections
                digit_detections = []
                for j, d_box in enumerate(digit_boxes):
                    d_x = int(d_box[0])
                    digit = str(int(digit_labels[j]))
                    digit_conf = float(digit_scores[j])
                    digit_detections.append((d_x, digit, digit_conf, tuple(d_box)))

                # Apply advanced post-processing if enabled
                if self.use_advanced_pp and digit_detections:
                    bib_number, overall_conf = apply_advanced_post_processing(
                        digit_detections,
                        min_confidence=0.35,  # Lowered from 0.5
                        apply_spatial_filter=True,
                        apply_correction=True
                    )
                else:
                    # Original simple assembly
                    if digit_detections:
                        digit_detections.sort()
                        bib_number = ''.join([d for _, d, _ in digit_detections])
                        overall_conf = confidence
                    else:
                        bib_number = None
                        overall_conf = confidence

                results.append({
                    'box': (x1, y1, x2, y2),
                    'confidence': overall_conf if self.use_advanced_pp else confidence,
                    'number': bib_number,
                    'area': area,
                    'digit_count': len(digit_detections)
                })

        if single and results:
            results.sort(key=lambda x: x['area'], reverse=True)
            return [results[0]]

        return results


def evaluate_model(
    detector: ImprovedTwoStageDetector,
    test_images_dir: str,
    ground_truth_file: str = None
) -> Dict:
    """
    Evaluate model performance on test set.

    Args:
        detector: Detector instance
        test_images_dir: Directory with test images
        ground_truth_file: Optional JSON file with ground truth annotations

    Returns:
        Dictionary with evaluation metrics
    """
    test_dir = Path(test_images_dir)
    image_files = list(test_dir.glob('*.jpg')) + list(test_dir.glob('*.png'))

    if not image_files:
        print(f"No images found in {test_images_dir}")
        return {}

    # Load ground truth if provided
    ground_truth = {}
    if ground_truth_file and Path(ground_truth_file).exists():
        with open(ground_truth_file, 'r') as f:
            ground_truth = json.load(f)

    results = {
        'total_images': len(image_files),
        'total_detections': 0,
        'correct_detections': 0,
        'inference_times': [],
        'confidence_scores': [],
        'digit_counts': []
    }

    print(f"Evaluating on {len(image_files)} images...")

    for img_path in image_files:
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        # Measure inference time
        start_time = time.time()
        detections = detector.detect(img)
        inference_time = (time.time() - start_time) * 1000  # ms

        results['inference_times'].append(inference_time)
        results['total_detections'] += len(detections)

        for det in detections:
            if det['number']:
                results['confidence_scores'].append(det['confidence'])
                results['digit_counts'].append(det['digit_count'])

                # Check against ground truth
                if img_path.name in ground_truth:
                    gt_number = str(ground_truth[img_path.name])
                    if det['number'] == gt_number:
                        results['correct_detections'] += 1

    # Calculate metrics
    results['avg_inference_time'] = np.mean(results['inference_times'])
    results['std_inference_time'] = np.std(results['inference_times'])
    results['avg_confidence'] = np.mean(results['confidence_scores']) if results['confidence_scores'] else 0
    results['avg_digit_count'] = np.mean(results['digit_counts']) if results['digit_counts'] else 0

    if ground_truth:
        results['accuracy'] = results['correct_detections'] / len(ground_truth) if ground_truth else 0
        results['precision'] = results['correct_detections'] / results['total_detections'] if results['total_detections'] > 0 else 0

    return results


def compare_configurations(
    bib_model_path: str,
    digit_model_path: str,
    test_images_dir: str,
    ground_truth_file: str = None,
    output_dir: str = './evaluation_results'
):
    """
    Compare different configuration combinations.

    Args:
        bib_model_path: Path to BIB detector model
        digit_model_path: Path to digit detector model
        test_images_dir: Directory with test images
        ground_truth_file: Optional ground truth annotations
        output_dir: Where to save results
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    configurations = [
        {
            'name': 'Baseline',
            'use_advanced_pp': False,
            'use_tta': False
        },
        {
            'name': 'Advanced Post-Processing',
            'use_advanced_pp': True,
            'use_tta': False
        },
        {
            'name': 'TTA Light',
            'use_advanced_pp': False,
            'use_tta': True,
            'tta_level': 'light'
        },
        {
            'name': 'Advanced PP + TTA Light',
            'use_advanced_pp': True,
            'use_tta': True,
            'tta_level': 'light'
        },
        {
            'name': 'Advanced PP + TTA Medium',
            'use_advanced_pp': True,
            'use_tta': True,
            'tta_level': 'medium'
        }
    ]

    all_results = {}

    for config in configurations:
        print(f"\n{'='*60}")
        print(f"Testing Configuration: {config['name']}")
        print(f"{'='*60}")

        # Create detector with current configuration
        detector = ImprovedTwoStageDetector(
            bib_model_path=bib_model_path,
            digit_model_path=digit_model_path,
            use_advanced_pp=config.get('use_advanced_pp', False),
            use_tta=config.get('use_tta', False),
            tta_level=config.get('tta_level', 'medium')
        )

        # Evaluate
        results = evaluate_model(detector, test_images_dir, ground_truth_file)
        all_results[config['name']] = results

        # Print results
        print(f"\nResults:")
        print(f"  Avg Inference Time: {results['avg_inference_time']:.2f} ms")
        print(f"  Total Detections: {results['total_detections']}")
        print(f"  Avg Confidence: {results['avg_confidence']:.3f}")
        print(f"  Avg Digit Count: {results['avg_digit_count']:.2f}")

        if 'accuracy' in results:
            print(f"  Accuracy: {results['accuracy']*100:.2f}%")
            print(f"  Precision: {results['precision']*100:.2f}%")

    # Save results
    results_file = output_path / 'comparison_results.json'
    with open(results_file, 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'='*60}")
    print(f"Results saved to: {results_file}")
    print(f"{'='*60}")

    # Create comparison plots
    create_comparison_plots(all_results, output_path)


def create_comparison_plots(results: Dict, output_dir: Path):
    """Create visualization plots comparing configurations."""
    configs = list(results.keys())

    # Extract metrics
    inference_times = [results[c]['avg_inference_time'] for c in configs]
    confidences = [results[c]['avg_confidence'] for c in configs]
    accuracies = [results[c].get('accuracy', 0) * 100 for c in configs]

    # Create figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Plot 1: Inference Time
    axes[0].bar(configs, inference_times, color='skyblue')
    axes[0].set_ylabel('Inference Time (ms)')
    axes[0].set_title('Inference Speed Comparison')
    axes[0].tick_params(axis='x', rotation=45)

    # Plot 2: Confidence
    axes[1].bar(configs, confidences, color='lightgreen')
    axes[1].set_ylabel('Average Confidence')
    axes[1].set_title('Detection Confidence Comparison')
    axes[1].set_ylim([0, 1])
    axes[1].tick_params(axis='x', rotation=45)

    # Plot 3: Accuracy (if available)
    if any(accuracies):
        axes[2].bar(configs, accuracies, color='salmon')
        axes[2].set_ylabel('Accuracy (%)')
        axes[2].set_title('Accuracy Comparison')
        axes[2].set_ylim([0, 100])
        axes[2].tick_params(axis='x', rotation=45)

    plt.tight_layout()
    plot_file = output_dir / 'comparison_plots.png'
    plt.savefig(plot_file, dpi=150)
    print(f"Comparison plots saved to: {plot_file}")


def main():
    parser = argparse.ArgumentParser(
        description='Evaluate improvements to BIB detection system'
    )

    parser.add_argument('--bib-model', type=str, required=True,
                        help='Path to BIB detector model')
    parser.add_argument('--digit-model', type=str, required=True,
                        help='Path to digit detector model')
    parser.add_argument('--test-dir', type=str, required=True,
                        help='Directory with test images')
    parser.add_argument('--ground-truth', type=str, default=None,
                        help='Ground truth annotations file (JSON)')
    parser.add_argument('--output', type=str, default='./evaluation_results',
                        help='Output directory for results')

    args = parser.parse_args()

    compare_configurations(
        args.bib_model,
        args.digit_model,
        args.test_dir,
        args.ground_truth,
        args.output
    )


if __name__ == '__main__':
    main()
