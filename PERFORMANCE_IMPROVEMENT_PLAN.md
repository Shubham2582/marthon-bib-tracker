# Marathon BIB Detection System - Performance Improvement Plan

## Executive Summary

This document outlines **12 concrete, actionable improvements** to boost the performance of your two-stage YOLO detection system from 86.7% mAP@0.5 to potentially **92-95% mAP@0.5** for digit recognition.

---

## Current System Analysis

### Current Performance
- **BIB Detection (Stage 1):** 90.7% mAP@0.5 ✅ (Excellent)
- **Digit Recognition (Stage 2):** 86.7% mAP@0.5 ⚠️ (Good, but improvable)
- **Inference Speed:** 2.4ms (Stage 2) - 200+ FPS total ✅

### Identified Issues
1. **Input size mismatch:** Config says 448px, training script uses 320px
2. **Model size:** Using YOLOv11s (small) - could upgrade to medium/large
3. **Confidence threshold:** 0.5 is quite high, may miss valid digits
4. **Post-processing:** Simple left-to-right digit assembly, no error correction
5. **No test-time augmentation (TTA)**
6. **No ensemble methods**
7. **No hard negative mining or active learning**

---

## Improvement Strategy: Quick Wins → Advanced Techniques

---

## 🚀 PHASE 1: Quick Wins (Expected: +2-3% mAP)

### 1. Fix Input Size Mismatch ⭐⭐⭐
**Impact:** Medium | **Effort:** Low | **Expected Gain:** +1-2% mAP

**Issue:** Config specifies 448px but training uses 320px

**Fix:**
```python
# In train/train_digit_detector.py, line 80
# CHANGE:
'imgsz': 320,  # Current

# TO:
'imgsz': 448,  # Matches config and gives better resolution
```

**Why:** Higher resolution = better small digit detection

---

### 2. Adjust Confidence Thresholds ⭐⭐⭐
**Impact:** High | **Effort:** Low | **Expected Gain:** +1-2% mAP

**Issue:** conf_threshold=0.5 is too conservative, missing valid detections

**Fix:**
```yaml
# In config/default.yaml
digit_detector:
  conf_threshold: 0.35  # Lower from 0.5 to 0.35
  iou_threshold: 0.40   # Lower from 0.45 to 0.40 (less aggressive NMS)
```

**Test:** Run evaluation with different thresholds: [0.25, 0.30, 0.35, 0.40, 0.45]

---

### 3. Upgrade to YOLOv11m (Medium Model) ⭐⭐⭐
**Impact:** High | **Effort:** Low | **Expected Gain:** +2-4% mAP

**Issue:** YOLOv11s is the smallest model, limited capacity

**Fix:**
```python
# In train/train_digit_detector.py, line 46
# CHANGE:
model_type = 'yolo11s'  # Current

# TO:
model_type = 'yolo11m'  # Medium model - better accuracy
```

**Trade-offs:**
- Model size: 2.7MB → 15MB (still very reasonable)
- Inference time: 2.4ms → 5-6ms (still real-time: 170 FPS)
- Accuracy: +2-4% expected improvement

**Alternative:** `yolo11l` (large) if accuracy is more important than speed

---

### 4. Increase Training Epochs with Early Stopping ⭐⭐
**Impact:** Medium | **Effort:** Low | **Expected Gain:** +0.5-1% mAP

**Issue:** Training only 100 epochs, may not be converged

**Fix:**
```python
# In train/train_digit_detector.py, line 79
# CHANGE:
'epochs': 100,
'patience': 20,

# TO:
'epochs': 200,  # Allow more training
'patience': 30,  # More patience for early stopping
```

---

## 🎯 PHASE 2: Post-Processing Improvements (Expected: +1-3% mAP)

### 5. Implement Confidence-Weighted Digit Assembly ⭐⭐⭐
**Impact:** High | **Effort:** Medium | **Expected Gain:** +1-2% mAP

**Issue:** Current system treats all digits equally, no confidence weighting

**Implementation:** Create `utils/post_processing.py`

```python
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
        Assembled BIB number or None
    """
    # Filter by confidence
    valid_digits = [(x, d, c) for x, d, c in digit_detections if c >= min_confidence]

    if len(valid_digits) < min_digits or len(valid_digits) > max_digits:
        return None

    # Sort by x-coordinate (left to right)
    valid_digits.sort(key=lambda x: x[0])

    # Assemble number
    bib_number = ''.join([d for _, d, _ in valid_digits])

    return bib_number
```

---

### 6. Add Spatial Consistency Filtering ⭐⭐
**Impact:** Medium | **Effort:** Medium | **Expected Gain:** +0.5-1% mAP

**Issue:** Sometimes digits detected are too far apart or overlapping

**Implementation:**
```python
def filter_spatial_outliers(
    digit_detections: List[Tuple[int, str, float, Tuple]],
    max_gap_ratio: float = 2.0
) -> List[Tuple[int, str, float]]:
    """
    Filter out spatially inconsistent digit detections.

    Args:
        digit_detections: List of (x_coord, digit_str, confidence, (x1,y1,x2,y2))
        max_gap_ratio: Maximum ratio between consecutive digit gaps

    Returns:
        Filtered digit detections
    """
    if len(digit_detections) < 2:
        return digit_detections

    # Sort by x-coordinate
    sorted_digits = sorted(digit_detections, key=lambda x: x[0])

    # Calculate median digit width
    widths = [box[2] - box[0] for _, _, _, box in sorted_digits]
    median_width = np.median(widths)

    # Calculate gaps between consecutive digits
    gaps = []
    for i in range(len(sorted_digits) - 1):
        gap = sorted_digits[i+1][0] - (sorted_digits[i][3][2])  # next_x1 - current_x2
        gaps.append(gap)

    # Filter out digits with abnormal gaps
    filtered = [sorted_digits[0]]
    for i, gap in enumerate(gaps):
        # If gap is reasonable (not too large), keep the digit
        if gap < median_width * max_gap_ratio:
            filtered.append(sorted_digits[i+1])

    return filtered
```

---

### 7. Implement Multi-Frame Consensus (for video) ⭐⭐⭐
**Impact:** High (for video) | **Effort:** Medium | **Expected Gain:** +2-4% accuracy

**Issue:** Single-frame detection can have errors, video has temporal info

**Implementation:**
```python
class TemporalBibTracker:
    """Track BIB numbers across video frames with consensus."""

    def __init__(self, window_size: int = 10):
        self.window_size = window_size
        self.track_history = {}  # track_id -> deque of recent detections

    def update(self, track_id: int, bib_number: Optional[str]) -> Optional[str]:
        """
        Update track history and return consensus BIB number.

        Args:
            track_id: Unique track identifier
            bib_number: Detected BIB number for current frame

        Returns:
            Consensus BIB number based on recent history
        """
        from collections import Counter, deque

        # Initialize track history if new
        if track_id not in self.track_history:
            self.track_history[track_id] = deque(maxlen=self.window_size)

        # Add current detection
        if bib_number is not None:
            self.track_history[track_id].append(bib_number)

        # Return most common BIB number in recent history
        if len(self.track_history[track_id]) > 0:
            counter = Counter(self.track_history[track_id])
            most_common = counter.most_common(1)[0]

            # Only return if we have enough confidence (appeared multiple times)
            if most_common[1] >= min(3, len(self.track_history[track_id]) // 2):
                return most_common[0]

        return None
```

---

## 🔬 PHASE 3: Advanced Training Techniques (Expected: +2-4% mAP)

### 8. Implement Test-Time Augmentation (TTA) ⭐⭐⭐
**Impact:** High | **Effort:** Medium | **Expected Gain:** +1-3% mAP

**What:** Run inference on multiple augmented versions of the image and ensemble results

**Implementation:**
```python
def detect_with_tta(
    model: YOLO,
    image: np.ndarray,
    num_augmentations: int = 5
) -> List[Dict]:
    """
    Detect digits with test-time augmentation.

    Args:
        model: YOLO digit detector model
        image: Input BIB region image
        num_augmentations: Number of augmented versions to test

    Returns:
        Ensemble detection results
    """
    all_detections = []

    # Original image
    results = model(image, verbose=False)
    all_detections.append(results)

    # Augmented versions
    augmentations = [
        lambda img: cv2.flip(img, 1),  # Horizontal flip
        lambda img: cv2.GaussianBlur(img, (3, 3), 0),  # Slight blur
        lambda img: adjust_brightness(img, 1.1),  # Brighter
        lambda img: adjust_brightness(img, 0.9),  # Darker
        lambda img: cv2.resize(img, None, fx=1.05, fy=1.05)  # Slight scale
    ]

    for aug_func in augmentations[:num_augmentations-1]:
        aug_img = aug_func(image)
        results = model(aug_img, verbose=False)
        all_detections.append(results)

    # Ensemble: Keep detections that appear in multiple augmentations
    return ensemble_detections(all_detections)
```

**Trade-off:** Slower inference (5x), but much higher accuracy

---

### 9. Add Hard Negative Mining ⭐⭐
**Impact:** Medium | **Effort:** High | **Expected Gain:** +1-2% mAP

**What:** Identify common false positives and add them to training as hard negatives

**Process:**
1. Run inference on validation set
2. Collect false positive detections
3. Add these as negative examples to training
4. Retrain with balanced positive/negative samples

**Implementation:**
```python
def collect_hard_negatives(
    model: YOLO,
    image_dir: str,
    output_dir: str,
    conf_threshold: float = 0.3
):
    """
    Collect false positive detections as hard negatives.

    Args:
        model: Current digit detector model
        image_dir: Directory with validation images
        output_dir: Where to save hard negative crops
        conf_threshold: Confidence threshold for FP collection
    """
    hard_negatives = []

    for img_path in Path(image_dir).glob('*.jpg'):
        img = cv2.imread(str(img_path))
        results = model(img, verbose=False)

        # Analyze predictions vs ground truth
        # If detection doesn't match ground truth → hard negative
        # Save crop for retraining
        # ... implementation details

    return hard_negatives
```

---

### 10. Use Class Balancing for Difficult Digits ⭐⭐
**Impact:** Medium | **Effort:** Low | **Expected Gain:** +0.5-1% mAP

**Issue:** Some digits (1, 7, 8) are commonly confused

**Fix:**
```yaml
# In config/default.yaml, expand class_weights
digit_detector:
  training:
    class_weights:
      1: 1.3  # Often confused with 7
      7: 1.2  # Often confused with 1
      8: 1.2  # Often confused with 3/9
      6: 1.2  # Often confused with 5
      5: 1.2  # Often confused with 6
      2: 1.1  # Often confused with 7
```

**How to determine:** Run confusion matrix analysis on validation set

---

### 11. Data Augmentation Tuning ⭐⭐
**Impact:** Medium | **Effort:** Medium | **Expected Gain:** +1-2% mAP

**Issue:** Current augmentation may be too aggressive or insufficient

**Recommendations:**
```python
# Add BIB-specific augmentations in data/augmentation.py

def augment_marathon_bib(image, boxes):
    """
    Augmentations specific to marathon BIB conditions:
    - Motion blur (runners moving)
    - Occlusions (arms, other runners)
    - Lighting variations (outdoor races)
    - Perspective distortions (camera angles)
    """

    # Motion blur (simulates runner movement)
    if random.random() < 0.3:
        kernel_size = random.choice([5, 7, 9])
        kernel = np.zeros((kernel_size, kernel_size))
        kernel[int((kernel_size-1)/2), :] = np.ones(kernel_size)
        kernel = kernel / kernel_size
        image = cv2.filter2D(image, -1, kernel)

    # Random occlusions (simulates arms/shadows)
    if random.random() < 0.2:
        h, w = image.shape[:2]
        occlude_h = random.randint(10, h//3)
        occlude_w = random.randint(10, w//3)
        occlude_x = random.randint(0, w - occlude_w)
        occlude_y = random.randint(0, h - occlude_h)
        image[occlude_y:occlude_y+occlude_h, occlude_x:occlude_x+occlude_w] = 0

    # High contrast variations (bright sunlight)
    if random.random() < 0.3:
        alpha = random.uniform(1.2, 1.8)  # High contrast
        image = cv2.convertScaleAbs(image, alpha=alpha, beta=0)

    return image, boxes
```

---

## 🏆 PHASE 4: Ensemble & Advanced Methods (Expected: +2-5% mAP)

### 12. Model Ensemble ⭐⭐⭐
**Impact:** Very High | **Effort:** Medium | **Expected Gain:** +2-4% mAP

**What:** Train multiple models and combine predictions

**Strategy:**
```python
class EnsembleDigitDetector:
    """Ensemble of multiple YOLO digit detectors."""

    def __init__(self, model_paths: List[str]):
        self.models = [YOLO(path) for path in model_paths]

    def detect_ensemble(self, image: np.ndarray) -> List[Dict]:
        """
        Run inference with all models and ensemble results.

        Ensemble methods:
        1. Weighted Box Fusion (WBF)
        2. Non-Maximum Weighted (NMW)
        3. Soft-NMS
        """
        all_boxes = []
        all_scores = []
        all_labels = []

        for model in self.models:
            results = model(image, verbose=False)
            # Extract boxes, scores, labels
            # ... implementation

        # Apply Weighted Boxes Fusion
        from ensemble_boxes import weighted_boxes_fusion

        boxes, scores, labels = weighted_boxes_fusion(
            all_boxes, all_scores, all_labels,
            weights=[1.0] * len(self.models),
            iou_thr=0.5,
            skip_box_thr=0.3
        )

        return boxes, scores, labels
```

**Models to ensemble:**
- YOLOv11m (primary)
- YOLOv11s (fast)
- YOLOv11l (accurate)

**Expected:** +2-4% mAP with 3-model ensemble

---

## 📊 Implementation Priority Matrix

| Improvement | Expected Gain | Effort | Speed Impact | Priority |
|-------------|---------------|--------|--------------|----------|
| 1. Fix input size | +1-2% | Low | None | 🔥 HIGH |
| 2. Adjust thresholds | +1-2% | Low | None | 🔥 HIGH |
| 3. Upgrade to YOLOv11m | +2-4% | Low | -2ms | 🔥 HIGH |
| 4. More epochs | +0.5-1% | Low | None | ⚡ MEDIUM |
| 5. Confidence weighting | +1-2% | Medium | None | 🔥 HIGH |
| 6. Spatial filtering | +0.5-1% | Medium | Minimal | ⚡ MEDIUM |
| 7. Temporal consensus | +2-4% (video) | Medium | None | 🔥 HIGH |
| 8. TTA | +1-3% | Medium | -10ms | ⚡ MEDIUM |
| 9. Hard negative mining | +1-2% | High | None | 💡 LOW |
| 10. Class balancing | +0.5-1% | Low | None | ⚡ MEDIUM |
| 11. Aug tuning | +1-2% | Medium | None | ⚡ MEDIUM |
| 12. Ensemble | +2-4% | Medium | -10ms | 🔥 HIGH |

---

## 🎯 Recommended Roadmap

### Week 1: Quick Wins (Expected: 88-90% mAP)
1. Fix input size to 448px
2. Adjust confidence thresholds
3. Train YOLOv11m model
4. Implement confidence-weighted assembly

### Week 2: Post-Processing (Expected: 90-92% mAP)
5. Add spatial consistency filtering
6. Implement temporal consensus for video
7. Tune class weights based on confusion matrix

### Week 3: Advanced Training (Expected: 92-94% mAP)
8. Implement TTA
9. Add BIB-specific augmentations
10. Increase training epochs with early stopping

### Week 4: Ensemble (Expected: 94-95% mAP)
11. Train 2-3 different model variants
12. Implement ensemble inference
13. Hard negative mining for final boost

---

## 📈 Expected Final Results

### Conservative Estimate:
- **Current:** 86.7% mAP@0.5
- **After Phase 1-2:** 90-91% mAP@0.5 (+3-4%)
- **After Phase 3:** 92-93% mAP@0.5 (+5-6%)
- **After Phase 4:** 93-95% mAP@0.5 (+6-8%)

### Speed Impact:
- **Current:** 2.4ms (Stage 2)
- **With YOLOv11m:** 5-6ms (still 170+ FPS)
- **With TTA:** 25ms (40 FPS, optional for images)
- **With Ensemble:** 15-18ms (60+ FPS, optional)

---

## 🛠️ Tools & Libraries Needed

```bash
# For ensemble methods
pip install ensemble-boxes

# For advanced augmentations
pip install albumentations

# For confusion matrix analysis
pip install scikit-learn seaborn

# For TTA
pip install ttach  # Test-Time Augmentation library
```

---

## 📝 Next Steps

1. **Start with Quick Wins (Phase 1)** - Low hanging fruit
2. **Measure after each change** - Run validation to quantify improvement
3. **Keep a performance log** - Track what works and what doesn't
4. **A/B test thresholds** - Find optimal conf_threshold empirically
5. **Analyze failures** - Look at images where system fails to improve

**Ready to implement?** Start with items 1-3 from Phase 1 - you'll see immediate results!
