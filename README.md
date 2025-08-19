# Marathon BIB Detection System

A sophisticated computer vision and deep learning project implementing a real-time marathon runner bib number detection system using YOLOv11 and PyTorch.

## 🏃‍♂️ Project Overview

This is a production-ready AI system that combines advanced computer vision techniques with deep learning to automatically detect and recognize bib numbers on marathon runners in real-time. The system achieves **90.7% mAP@0.5** and processes images at **200+ FPS**.

## 🔧 Technical Architecture

### Two-Stage Detection Pipeline

1. **Stage 1: BIB Region Detection**
   - YOLOv11s model (640×640 input)
   - Trained on RBNR dataset with 32 augmentations per image
   - **90.7% mAP@0.5** and **63.4% mAP@0.5-0.95**
   - P=0.832, R=0.832 with confidence threshold 0.3

2. **Stage 2: Digit Recognition**
   - YOLOv11s model (320×320 input)
   - Trained on SVHN subset dataset (10 digit classes)
   - **86.7% mAP@0.5** and **39.5% mAP@0.5-0.95**
   - P=0.885, R=0.821 with optimized hyperparameters

## 📊 Performance Results

- **Inference Speed**: 4.9ms per image (200+ FPS)
- **Model Size**: 19.2MB (optimized YOLO11s)
- **GPU Usage**: ~4GB VRAM
- **Training Time**: 3.8 hours on RTX 3060

## 🎯 Detection Examples

### BIB Detection Results
![BIB Detection](weights/bib_detection/val_batch1_labels.jpg)
*BIB region detection with bounding boxes and confidence scores*

### Digit Recognition Results
![Digit Detection](weights/digit_detection/val_batch2_labels.jpg)
*Individual digit recognition within detected BIB regions*

## 🚀 Features

### Advanced Deep Learning Stack
- **YOLOv11** (Ultralytics) with PyTorch backend
- **ONNX Runtime** for optimized inference
- **TensorRT** integration with FP16/INT8 quantization
- **CUDA Graph** optimization for reduced latency

### Production-Ready Optimizations
- **Model Quantization**: INT8 dynamic quantization for 2x speed improvement
- **Memory Management**: Automated garbage collection and cache optimization
- **Multi-format Export**: ONNX, TensorRT, and quantized model support
- **Real-time Processing**: Optimized for live video streams

### Advanced Tracking System
- **BYTETracker Integration**: State-of-the-art multi-object tracking
- **Custom Centroid Tracker**: Backup algorithm with IoU association
- **Track Management**: Configurable track buffer and confidence thresholds

## 📁 Project Structure

```
marathon-bib-detection/
├── config/                 # YAML configuration files
├── data/                   # Dataset preparation scripts
├── models/                 # Model definitions and utilities
├── src/                    # Core source code
├── weights/                # Trained model weights
│   ├── bib_detection/      # BIB detection model
│   └── digit_detection/    # Digit recognition model
├── utils/                  # Utility functions
├── tests/                  # Test scripts and validation
├── results/                # Output results and visualizations
└── details/                # Project documentation
```

## 🛠️ Installation

```bash
# Clone the repository
git clone https://github.com/Shubham2582/marthon-bib-tracker.git
cd marthon-bib-tracker

# Install dependencies
pip install -r requirements.txt

# Install PyTorch with CUDA support (if available)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

## 🚦 Quick Start

### Basic Usage

```python
from src.marathon_bib_detector import MarathonBibDetector

# Initialize detector
detector = MarathonBibDetector()

# Detect from image
results = detector.detect_image("path/to/image.jpg")

# Process video
detector.process_video("path/to/video.mp4", output_path="output.mp4")
```

### Training Custom Models

```bash
# Train BIB detection model
python train_bib_detector.py --data config/bib_data.yaml --epochs 300

# Train digit recognition model
python train_digit_detector.py --data config/digit_data.yaml --epochs 100
```

## 📈 Performance Benchmarks

| Metric | BIB Detection | Digit Recognition |
|--------|---------------|-------------------|
| mAP@0.5 | 90.7% | 86.7% |
| mAP@0.5-0.95 | 63.4% | 39.5% |
| Precision | 83.2% | 88.5% |
| Recall | 83.2% | 82.1% |
| Inference Time | 2.5ms | 2.4ms |

## 🔬 Technical Innovations

### Data Engineering
- **Custom MATLAB to YOLO Converter** for .mat annotation files
- **Intelligent Augmentation Pipeline** with 32 variations per image
- **Automated Quality Control** with bounding box validation

### Model Optimization
- **Multi-scale Anchor Optimization** for varying BIB sizes
- **Mixed Precision Training** with FP16 and automatic loss scaling
- **Gradient Checkpointing** for memory-efficient training
- **Cosine Annealing** with warm restarts

### Production Features
- **Configuration Management** via YAML files
- **Comprehensive Testing Framework** with automated validation
- **Modular Architecture** with plugin-based design
- **Error Handling** with graceful degradation

## 📊 Dataset Information

- **RBNR Dataset**: Marathon runner images with BIB annotations
- **SVHN Subset**: Street View House Numbers for digit recognition
- **Custom Preprocessing**: Automated data preparation and validation
- **Augmentation**: 32x data augmentation for improved generalization

## 🏆 Key Achievements

✅ **90.7% mAP@0.5** on BIB detection task  
✅ **200+ FPS** real-time processing capability  
✅ **Production-ready** optimization with multiple export formats  
✅ **Comprehensive testing** framework with automated validation  
✅ **Modular architecture** supporting multiple tracking algorithms  
✅ **Advanced visualization** suite with performance metrics  

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [Ultralytics](https://github.com/ultralytics/ultralytics) for YOLOv11 implementation
- [ByteTrack](https://github.com/ifzhang/ByteTrack) for multi-object tracking
- RBNR and SVHN dataset contributors

## 📧 Contact

**Shubham** - [@Shubham2582](https://github.com/Shubham2582)

Project Link: [https://github.com/Shubham2582/marthon-bib-tracker](https://github.com/Shubham2582/marthon-bib-tracker)

---

⭐ **Star this repository if you found it helpful!**