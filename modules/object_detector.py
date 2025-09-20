from ultralytics import YOLO
import cv2 as cv
import numpy as np


class ObjectDetector:
    def __init__(self, model_path="yolov8n.pt", use_gpu=True):
        """
        Initialize the object detector with YOLOv8 model
        model_path: path to YOLOv8 model weights (default: yolov8n.pt)
        use_gpu: whether to use GPU acceleration (RTX 3050)
        """
        try:
            self.model = YOLO(model_path)

            # Enable GPU if available and requested
            if use_gpu:
                try:
                    import torch
                    print(f"PyTorch version: {torch.__version__}")
                    print(f"CUDA available: {torch.cuda.is_available()}")

                    if torch.cuda.is_available():
                        self.device = 'cuda:0'  # Explicitly specify GPU 0
                        # Move model to GPU
                        self.model.to(self.device)
                        print(f"✅ GPU acceleration enabled - Using: {torch.cuda.get_device_name(0)}")
                        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory // 1024 ** 3} GB")
                    else:
                        self.device = 'cpu'
                        print("⚠️ GPU not available, using CPU")
                        print("Possible fixes:")
                        print(
                            "1. Install GPU PyTorch: pip install torch --index-url https://download.pytorch.org/whl/cu118")
                        print("2. Update NVIDIA drivers")
                        print("3. Check CUDA installation")
                except ImportError:
                    self.device = 'cpu'
                    print("❌ PyTorch not found")
            else:
                self.device = 'cpu'
                print("ℹ️ Using CPU (GPU disabled)")

            print(f"✓ Successfully loaded model: {model_path}")
        except Exception as e:
            print(f"✗ Error loading model {model_path}: {e}")
            raise

    def detect(self, frame):
        """
        Detect objects in a single frame
        Args:
            frame: Input frame (numpy array)
        Returns:
            tuple: (annotated_frame, detections_list)
            detections_list: [(class_name, confidence, (x1,y1,x2,y2)), ...]
        """
        if frame is None:
            return None, []

        try:
            # Make a copy of the frame to avoid modifying the original
            annotated_frame = frame.copy()

            # Run inference with GPU acceleration
            results = self.model.predict(
                frame,
                verbose=False,
                conf=0.5,
                device=self.device,
                half=True if self.device == 'cuda' else False  # Use FP16 for GPU speedup
            )

            if not results or len(results) == 0:
                return annotated_frame, []

            result = results[0]  # Take the first result
            detections = []

            # Check if there are any detections
            if result.boxes is None or len(result.boxes) == 0:
                return annotated_frame, []

            # Extract detection information
            for box, cls, conf in zip(result.boxes.xyxy, result.boxes.cls, result.boxes.conf):
                x1, y1, x2, y2 = map(int, box.cpu().numpy())  # Ensure we're working with CPU tensors
                class_name = self.model.names[int(cls)]
                confidence = float(conf)

                # Only process detections above minimum confidence
                if confidence > 0.5:
                    detections.append((class_name, confidence, (x1, y1, x2, y2)))

                    # Draw bounding box
                    cv.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                    # Draw label with background for better visibility
                    label = f"{class_name} {confidence:.2f}"
                    label_size = cv.getTextSize(label, cv.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]

                    # Draw label background
                    cv.rectangle(annotated_frame,
                                 (x1, y1 - label_size[1] - 10),
                                 (x1 + label_size[0], y1),
                                 (0, 255, 0), -1)

                    # Draw label text
                    cv.putText(annotated_frame, label, (x1, y1 - 5),
                               cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)

            return annotated_frame, detections

        except Exception as e:
            print(f"Error during detection: {e}")
            return frame, []

    def get_model_classes(self):
        """
        Get all available class names from the model
        Returns:
            dict: Dictionary of class names
        """
        return self.model.names

    def set_confidence_threshold(self, threshold):
        """
        Set confidence threshold for detections
        Args:
            threshold: float between 0.0 and 1.0
        """
        if 0.0 <= threshold <= 1.0:
            self.confidence_threshold = threshold
        else:
            print("Confidence threshold must be between 0.0 and 1.0")