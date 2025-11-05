# Quick Start Guide: Implementing Performance Improvements

This guide helps you implement the improvements to boost your digit detection from **86.7%** to **92-95% mAP@0.5**.

---

## 📋 Prerequisites

```bash
# Install additional dependencies
pip install ensemble-boxes scikit-learn seaborn matplotlib
```

---

## 🚀 Phase 1: Quick Wins (30 minutes → +3-4% improvement)

### Step 1: Train with YOLOv11m (Medium Model)

**Current:** YOLOv11s (small), 86.7% mAP@0.5
**Target:** YOLOv11m (medium), ~90-91% mAP@0.5

```bash
# Train improved digit detector with medium model
python train/train_digit_detector_improved.py \
    --data path/to/your/digit_data.yaml \
    --model-size medium \
    --output ./weights/improved \
    --device cuda
```

**Expected Training Time:** ~4-5 hours on RTX 3060
**Expected Result:** 89-91% mAP@0.5 (+2-4% improvement)

---

### Step 2: Update Config with Better Thresholds

Edit `config/default.yaml`:

```yaml
digit_detector:
  conf_threshold: 0.35  # CHANGED: Lower from 0.5 to catch more detections
  iou_threshold: 0.40   # CHANGED: Lower from 0.45 for less aggressive NMS
  input_size: 448       # CONFIRMED: Make sure this matches training
```

**Expected Result:** +0.5-1% improvement from better threshold tuning

---

### Step 3: Test Your Improvements

```bash
# Evaluate on your test set
python scripts/evaluate_improvements.py \
    --bib-model weights/bib_detection/best.pt \
    --digit-model weights/improved/digit_detection_medium/weights/best.pt \
    --test-dir path/to/test/images \
    --output evaluation_results
```

This will:
1. Test baseline vs improved configurations
2. Generate comparison plots
3. Show inference time trade-offs

---

## 🎯 Phase 2: Advanced Post-Processing (1 hour → +1-2% improvement)

### Step 1: Integrate Post-Processing in Your Detector

Update your `models/two_stage_detector.py` to use advanced post-processing:

```python
# Add import at top
from utils.post_processing import apply_advanced_post_processing

# In your detect() method, replace simple digit assembly with:
if digit_detections:
    bib_number, overall_conf = apply_advanced_post_processing(
        digit_detections,
        min_confidence=0.35,
        apply_spatial_filter=True,
        apply_correction=True
    )
```

### Step 2: Test Post-Processing Impact

```python
# Quick test script
from utils.post_processing import (
    apply_advanced_post_processing,
    filter_spatial_outliers
)

# Your existing digit detections
digit_detections = [...]  # (x, digit, conf, box) tuples

# Apply advanced post-processing
bib_number, confidence = apply_advanced_post_processing(
    digit_detections,
    min_confidence=0.35
)

print(f"BIB: {bib_number}, Confidence: {confidence:.3f}")
```

---

## 🔬 Phase 3: Test-Time Augmentation (Optional, for maximum accuracy)

### When to Use TTA:
- ✅ **Images:** When accuracy is more important than speed
- ✅ **Difficult cases:** Low-light, motion blur, occlusions
- ❌ **Real-time video:** Too slow (25ms vs 2.4ms)

### Usage Example:

```python
from utils.tta import TTADigitDetector
from ultralytics import YOLO

# Load your digit detector
digit_model = YOLO('weights/improved/best.pt')

# Create TTA wrapper
tta_detector = TTADigitDetector(
    digit_model,
    augmentation_level='medium'  # 'light', 'medium', or 'heavy'
)

# Detect with TTA
boxes, scores, labels = tta_detector.detect_with_tta(bib_roi_image)

# boxes, scores, labels are numpy arrays
```

**Expected:** +1-3% accuracy, but 5-10x slower inference

---

## 📊 Phase 4: Video-Specific: Temporal Consensus

### For Video Processing:

```python
from utils.post_processing import TemporalBibTracker

# Initialize temporal tracker
temporal_tracker = TemporalBibTracker(
    window_size=10,      # Look at last 10 frames
    min_consensus=3      # Need 3 occurrences for consensus
)

# In your video processing loop:
for frame in video:
    detections = detector.detect(frame)

    for det in detections:
        track_id = det.get('track_id')  # From your existing tracker
        bib_number = det['number']

        # Get consensus BIB number
        consensus_number = temporal_tracker.update(
            track_id,
            bib_number,
            confidence=det['confidence']
        )

        # Use consensus instead of single-frame detection
        det['number'] = consensus_number
```

**Expected:** +2-4% accuracy on video, eliminates flickering

---

## 📈 Measuring Your Improvements

### Create a Performance Log

```bash
# Create a simple CSV to track improvements
cat > performance_log.csv << EOF
Date,Config,mAP@0.5,Precision,Recall,Inference_Time_ms
2025-01-01,Baseline,86.7,88.5,82.1,2.4
EOF
```

After each improvement, run evaluation and add a row:

```bash
# Example after training YOLOv11m
echo "2025-01-02,YOLOv11m,90.2,89.8,85.3,5.1" >> performance_log.csv
```

---

## 🎯 Realistic Expectations

| Improvement | Accuracy Gain | Speed Impact | Difficulty |
|------------|---------------|--------------|-----------|
| **YOLOv11m model** | +2-4% | 2x slower (still fast) | ⭐ Easy |
| **Lower conf threshold** | +0.5-1% | None | ⭐ Easy |
| **Advanced post-proc** | +1-2% | Minimal | ⭐⭐ Medium |
| **TTA** | +1-3% | 5-10x slower | ⭐⭐ Medium |
| **Temporal consensus** | +2-4% (video) | None | ⭐⭐ Medium |
| **All combined** | +6-10% | Depends on config | ⭐⭐⭐ Advanced |

---

## 🏆 Recommended Roadmap

### Week 1: Core Improvements
```bash
# Day 1-2: Train YOLOv11m
python train/train_digit_detector_improved.py \
    --data data/digit_data.yaml \
    --model-size medium

# Day 3: Update config thresholds and test
# Edit config/default.yaml
python scripts/evaluate_improvements.py ...

# Day 4-5: Integrate advanced post-processing
# Modify models/two_stage_detector.py
```

**Expected after Week 1:** 89-91% mAP@0.5 (baseline: 86.7%)

### Week 2: Fine-Tuning
```bash
# Day 1-2: Analyze failure cases
# Look at images where detection fails
# Adjust confidence thresholds per-digit

# Day 3-4: Test TTA on difficult images
# Implement selective TTA (only for low-confidence detections)

# Day 5: Implement temporal consensus for video
```

**Expected after Week 2:** 91-93% mAP@0.5

### Week 3: Advanced (Optional)
```bash
# Train YOLOv11l (large) model
python train/train_digit_detector_improved.py \
    --data data/digit_data.yaml \
    --model-size large

# Create ensemble of yolo11m + yolo11l
# Implement weighted box fusion
```

**Expected after Week 3:** 93-95% mAP@0.5

---

## 🐛 Troubleshooting

### Issue: Training fails with OOM (Out of Memory)

**Solution:** Reduce batch size

```python
# In train_digit_detector_improved.py, line ~90
'batch': 16,  # Reduce from 32 to 16 or even 8
```

### Issue: TTA is too slow

**Solution:** Use 'light' level or apply selectively

```python
# Only use TTA when confidence is low
if bib_confidence < 0.7:
    boxes, scores, labels = tta_detector.detect_with_tta(bib_roi)
else:
    # Use normal detection
    results = model(bib_roi)
```

### Issue: Post-processing removes valid digits

**Solution:** Adjust spatial filtering parameters

```python
# In utils/post_processing.py
filter_spatial_outliers(
    digit_detections,
    max_gap_ratio=3.0,      # Increase from 2.5 to be more lenient
    max_width_ratio=2.5     # Increase from 2.0
)
```

---

## 📝 Next Steps

1. **Start with Quick Wins:** Train YOLOv11m model → Immediate +2-4% gain
2. **Measure Everything:** Use `evaluate_improvements.py` after each change
3. **Iterate:** Keep what works, discard what doesn't
4. **Document:** Update your `performance_log.csv` after each experiment

**Good luck! You should see 90%+ mAP@0.5 within a week of implementing these changes.**

---

## 💡 Pro Tips

1. **Always validate:** Don't just look at training metrics, test on real images
2. **Speed matters:** If you need real-time, stick with YOLOv11m + basic post-processing
3. **Video is different:** Temporal consensus is VERY effective for video
4. **Class weights:** If certain digits are problematic, increase their class weights
5. **Data > Models:** If accuracy plateaus, collect more training data of failure cases

---

## 📞 Need Help?

If something doesn't work:
1. Check the detailed plan in `PERFORMANCE_IMPROVEMENT_PLAN.md`
2. Run `evaluate_improvements.py` to identify bottlenecks
3. Review training logs to ensure convergence
4. Analyze failure cases to understand what's going wrong
