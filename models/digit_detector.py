import cv2
import numpy as np
import torch
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union
import yaml
from ultralytics import YOLO

class DigitDetector:
    """
    YOLO-based detector for digit recognition within marathon bibs.
    Uses YOLOv11n model optimized for digit detection.
    """
    
    def __init__(
        self,
        model_path: str,
        config_path: Optional[str] = None,
        device: Optional[str] = None
    ):
        """
        Initialize the digit detector.
        
        Args:
            model_path: Path to the YOLOv11n model for digit detection
            config_path: Path to the configuration file (optional)
            device: Device to run inference on ('cuda', 'cpu', or 'auto')
        """
        # Load configuration
        self.config = self._load_config(config_path)
        
        # Set device
        if device is None:
            device = self.config['system']['device']
        
        # Load model
        self.model = self._load_model(model_path, device)
        
        # Set model parameters
        conf_threshold = self.config['digit_detector']['conf_threshold']
        iou_threshold = self.config['digit_detector']['iou_threshold']
        
        self.model.overrides['conf'] = conf_threshold
        self.model.overrides['iou'] = iou_threshold
        self.model.overrides['device'] = device
        
        # Set other parameters
        self.input_size = self.config['digit_detector']['input_size']
        self.max_detections = self.config['digit_detector']['max_detections']
        
        # Class names mapping
        self.class_names = {i: str(i) for i in range(10)}
        
        print(f"Digit detector initialized with model: {Path(model_path).name}")
    
    def _load_config(self, config_path: Optional[str] = None) -> Dict:
        """Load configuration from file or use defaults."""
        default_config_path = Path(__file__).parent.parent / 'config' / 'default.yaml'
        
        with open(default_config_path, 'r') as f:
            config = yaml.safe_load(f)
            
        if config_path is not None and Path(config_path).exists():
            with open(config_path, 'r') as f:
                user_config = yaml.safe_load(f)
                # Recursively update the default config with user config
                self._update_config(config, user_config)
                
        return config
    
    def _update_config(self, default_config: Dict, user_config: Dict) -> None:
        """Recursively update default config with user config."""
        for key, value in user_config.items():
            if isinstance(value, dict) and key in default_config:
                self._update_config(default_config[key], value)
            else:
                default_config[key] = value
    
    def _load_model(self, model_path: str, device: str) -> YOLO:
        """Load a YOLO model with optimized settings."""
        model = YOLO(model_path)
        
        # Optimize for inference
        if device == 'cuda' or (device == 'auto' and torch.cuda.is_available()):
            # Use half precision for faster inference
            if self.config['system']['precision'] == 'fp16':
                model.model = model.model.half()
                
        return model
    
    def preprocess(self, img: np.ndarray) -> np.ndarray:
        """
        Preprocess image for detection.
        
        Args:
            img: Input image (BGR format from OpenCV)
            
        Returns:
            Preprocessed image
        """
        # Convert to RGB (YOLOv11n expects RGB)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Apply specific preprocessing for digits
        # 1. Ensure good contrast
        img_yuv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2YUV)
        img_yuv[:,:,0] = cv2.equalizeHist(img_yuv[:,:,0])
        img_enhanced = cv2.cvtColor(img_yuv, cv2.COLOR_YUV2RGB)
        
        # 2. Resize to model input size
        img_resized = cv2.resize(
            img_enhanced, 
            (self.input_size, self.input_size), 
            interpolation=cv2.INTER_LINEAR
        )
        
        return img_resized
    
    def detect(self, img: np.ndarray, raw_output: bool = False) -> Union[List[Dict], YOLO]:
        """
        Detect digits in an image.
        
        Args:
            img: Input image (BGR format from OpenCV)
            raw_output: If True, return raw YOLO results
            
        Returns:
            List of digit detections in format:
            [{'box': (x1, y1, x2, y2), 'confidence': float, 'digit': str, 'x_center': int}]
            or raw YOLO results if raw_output=True
        """
        if img is None or img.size == 0 or img.shape[0] == 0 or img.shape[1] == 0:
            if raw_output:
                return []
            return []
        
        # Preprocess image (optional for YOLOv11n since it has its own preprocessing)
        # img_processed = self.preprocess(img)
        
        # Run inference
        results = self.model(img, verbose=False)
        
        if raw_output:
            return results
        
        detections = []
        
        # Process results
        for result in results:
            if not len(result.boxes):
                continue
                
            boxes = result.boxes.xyxy.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()
            cls_ids = result.boxes.cls.cpu().numpy()
            
            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = map(int, box)
                confidence = float(confs[i])
                class_id = int(cls_ids[i])
                
                # Get digit
                digit = self.class_names[class_id]
                
                # Calculate x center for sorting left to right
                x_center = (x1 + x2) // 2
                
                detections.append({
                    'box': (x1, y1, x2, y2),
                    'confidence': confidence,
                    'digit': digit,
                    'x_center': x_center
                })
        
        # Sort by confidence and limit to max_detections
        detections.sort(key=lambda x: x['confidence'], reverse=True)
        detections = detections[:self.max_detections]
        
        # Sort by x_center for left-to-right reading
        detections.sort(key=lambda x: x['x_center'])
        
        return detections
    
    def read_number(self, img: np.ndarray) -> Dict:
        """
        Read a number from an image containing digits.
        
        Args:
            img: Input image (BGR format from OpenCV)
            
        Returns:
            Dictionary with the number and confidence:
            {'number': str, 'confidence': float, 'detections': List[Dict]}
        """
        detections = self.detect(img)
        
        if not detections:
            return {'number': None, 'confidence': 0.0, 'detections': []}
        
        # Create number from left-to-right sorted digits
        number = ''.join([det['digit'] for det in detections])
        
        # Calculate average confidence
        avg_confidence = sum([det['confidence'] for det in detections]) / len(detections)
        
        return {
            'number': number,
            'confidence': avg_confidence,
            'detections': detections
        }
    
    def annotate_image(
        self, 
        img: np.ndarray, 
        detections: List[Dict], 
        thickness: int = 2
    ) -> np.ndarray:
        """
        Draw digit detections on an image.
        
        Args:
            img: Input image
            detections: List of detections from detect()
            thickness: Line thickness
            
        Returns:
            Annotated image
        """
        annotated_img = img.copy()
        
        # Generate random colors for each digit class
        np.random.seed(42)  # For consistent colors
        colors = {}
        for i in range(10):
            colors[str(i)] = tuple(map(int, np.random.randint(0, 255, 3)))
        
        for det in detections:
            x1, y1, x2, y2 = det['box']
            digit = det['digit']
            confidence = det['confidence']
            
            # Get color for this digit
            color = colors[digit]
            
            # Draw bounding box
            cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, thickness)
            
            # Draw digit and confidence
            text = f"{digit}: {confidence:.2f}"
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, thickness)[0]
            
            cv2.rectangle(
                annotated_img, 
                (x1, y1-text_size[1]-5), 
                (x1+text_size[0]+5, y1), 
                color, 
                -1
            )
            
            cv2.putText(
                annotated_img, 
                text, 
                (x1+2, y1-2), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.5, 
                (0, 0, 0), 
                thickness
            )
            
        # Draw the full number at the top of the image
        number = ''.join([det['digit'] for det in detections])
        if number:
            cv2.putText(
                annotated_img, 
                f"Number: {number}", 
                (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                1, 
                (0, 0, 255), 
                2
            )
            
        return annotated_img

    def export_model(self, format: str = 'onnx', dynamic: bool = True) -> str:
        """
        Export the model to different formats for deployment.
        
        Args:
            format: Export format ('onnx', 'torchscript', 'tflite', etc.)
            dynamic: Whether to use dynamic axes for ONNX export
            
        Returns:
            Path to exported model
        """
        export_path = self.model.export(format=format, dynamic=dynamic, imgsz=self.input_size)
        return str(export_path)