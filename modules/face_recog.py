# modules/simple_face_recog.py - OpenCV-only face recognition
import os
import cv2
import numpy as np
import pickle
import json
from datetime import datetime
from pathlib import Path
import logging
from typing import List, Tuple, Dict, Optional


class SimpleFaceRecognizer:
    def __init__(self,
                 database_path="data/face_database",
                 unknown_faces_path="data/unknown_faces",
                 recognition_threshold=0.8):
        """
        Simple face recognition using OpenCV LBPH (Local Binary Pattern Histogram)
        This doesn't require external libraries like face_recognition or deepface
        """
        self.database_path = Path(database_path)
        self.unknown_faces_path = Path(unknown_faces_path)
        self.recognition_threshold = recognition_threshold

        # Create directories
        self.database_path.mkdir(parents=True, exist_ok=True)
        self.unknown_faces_path.mkdir(parents=True, exist_ok=True)

        # Initialize OpenCV face recognizer and detector
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.face_recognizer = cv2.face.LBPHFaceRecognizer_create()

        # Face database
        self.known_face_names = []
        self.is_trained = False

        # Setup logging
        self.logger = self._setup_logging()

        # Load/train face database
        self.load_or_train_model()

        print(f"✅ Simple Face Recognition initialized with {len(self.known_face_names)} known faces")

    def _setup_logging(self):
        """Setup logging for face recognition events"""
        logger = logging.getLogger('SimpleFaceRecognition')
        logger.setLevel(logging.INFO)

        logs_dir = Path("logs")
        logs_dir.mkdir(exist_ok=True)

        if not logger.handlers:
            fh = logging.FileHandler(logs_dir / 'face_recognition.log')
            ch = logging.StreamHandler()

            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            fh.setFormatter(formatter)
            ch.setFormatter(formatter)

            fh.setLevel(logging.INFO)
            ch.setLevel(logging.INFO)

            logger.addHandler(fh)
            logger.addHandler(ch)

        return logger

    def load_or_train_model(self):
        """Load existing model or train new one"""
        model_file = self.database_path / "lbph_model.yml"
        names_file = self.database_path / "names.json"

        if model_file.exists() and names_file.exists():
            try:
                # Load existing model
                self.face_recognizer.read(str(model_file))

                with open(names_file, 'r') as f:
                    self.known_face_names = json.load(f)

                self.is_trained = True
                print(f"📂 Loaded existing face model with {len(self.known_face_names)} faces")
                return
            except Exception as e:
                print(f"⚠️ Error loading model: {e}")

        # Train new model
        self._train_model()

    def _train_model(self):
        """Train the face recognition model"""
        print("🔄 Training face recognition model...")

        faces = []
        labels = []
        label_map = {}
        current_label = 0

        # Process each person directory
        person_dirs = [d for d in self.database_path.iterdir() if d.is_dir()]

        if not person_dirs:
            print("⚠️ No person directories found in database")
            return

        for person_dir in person_dirs:
            person_name = person_dir.name
            print(f"Processing {person_name}...")

            # Find image files
            image_files = []
            for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
                image_files.extend(list(person_dir.glob(ext)))

            if not image_files:
                print(f"⚠️ No images found for {person_name}")
                continue

            label_map[current_label] = person_name

            for image_file in image_files:
                try:
                    # Load and process image
                    img = cv2.imread(str(image_file))
                    if img is None:
                        continue

                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

                    # Detect faces
                    detected_faces = self.face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))

                    for (x, y, w, h) in detected_faces:
                        # Extract face region and resize to standard size
                        face_region = gray[y:y + h, x:x + w]
                        face_region = cv2.resize(face_region, (100, 100))

                        faces.append(face_region)
                        labels.append(current_label)

                except Exception as e:
                    print(f"⚠️ Error processing {image_file}: {e}")

            current_label += 1

        if len(faces) == 0:
            print("❌ No faces found in any images!")
            return

        # Train the recognizer
        try:
            self.face_recognizer.train(faces, np.array(labels))
            self.known_face_names = [label_map[i] for i in range(len(label_map))]
            self.is_trained = True

            # Save the model
            model_file = self.database_path / "lbph_model.yml"
            names_file = self.database_path / "names.json"

            self.face_recognizer.save(str(model_file))

            with open(names_file, 'w') as f:
                json.dump(self.known_face_names, f)

            print(f"✅ Model trained successfully with {len(self.known_face_names)} people")
            print(f"   Faces processed: {len(faces)}")
            print(f"   Known faces: {self.known_face_names}")

        except Exception as e:
            print(f"❌ Error training model: {e}")

    def detect_faces(self, frame):
        """Detect faces in frame"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, 1.1, 5, minSize=(30, 30)
        )
        return faces

    def recognize_faces(self, frame):
        """Recognize faces in frame"""
        if not self.is_trained:
            return []

        faces = self.detect_faces(frame)
        recognition_results = []

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        for (x, y, w, h) in faces:
            # Extract and resize face region
            face_region = gray[y:y + h, x:x + w]
            face_region = cv2.resize(face_region, (100, 100))

            try:
                # Predict using LBPH recognizer
                label, confidence = self.face_recognizer.predict(face_region)

                # Convert confidence to similarity (lower confidence = better match)
                # LBPH confidence: lower is better, typical range 0-100+
                similarity = max(0, (100 - confidence) / 100)

                if confidence < 50:  # Threshold for recognition
                    name = self.known_face_names[label]
                    recognition_results.append((name, similarity, (x, y, w, h)))

                    # Log recognition
                    self.logger.info(f"Recognized: {name} (confidence: {confidence:.2f})")
                else:
                    recognition_results.append(("Unknown", similarity, (x, y, w, h)))
                    # Save unknown face
                    self._save_unknown_face(frame[y:y + h, x:x + w])

            except Exception as e:
                print(f"⚠️ Error recognizing face: {e}")
                recognition_results.append(("Error", 0.0, (x, y, w, h)))

        return recognition_results

    def _save_unknown_face(self, face_region):
        """Save unknown face for later identification"""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            filename = f"unknown_{timestamp}.jpg"
            filepath = self.unknown_faces_path / filename
            cv2.imwrite(str(filepath), face_region)
        except Exception as e:
            print(f"⚠️ Error saving unknown face: {e}")

    def add_person(self, name, image_path):
        """Add a new person to the database"""
        person_dir = self.database_path / name
        person_dir.mkdir(exist_ok=True)

        # Copy image to person directory
        import shutil
        destination = person_dir / f"{name}_new.jpg"
        shutil.copy2(image_path, destination)

        # Retrain model
        self._train_model()
        print(f"✅ Added {name} to face database")

    def draw_faces(self, frame, recognition_results):
        """Draw face detection and recognition results on frame"""
        annotated_frame = frame.copy()

        for name, confidence, (x, y, w, h) in recognition_results:
            # Choose color based on recognition
            if name == "Unknown":
                color = (0, 0, 255)  # Red
            elif name == "Error":
                color = (0, 165, 255)  # Orange
            else:
                color = (0, 255, 0)  # Green

            # Draw rectangle
            cv2.rectangle(annotated_frame, (x, y), (x + w, y + h), color, 2)

            # Draw label
            label = f"{name}: {confidence:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]

            # Label background
            cv2.rectangle(annotated_frame,
                          (x, y - label_size[1] - 10),
                          (x + label_size[0], y),
                          color, -1)

            # Label text
            cv2.putText(annotated_frame, label, (x, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        return annotated_frame

    def get_statistics(self):
        """Get face recognition statistics"""
        return {
            "known_faces": len(self.known_face_names),
            "is_trained": self.is_trained,
            "database_path": str(self.database_path),
            "unknown_faces_path": str(self.unknown_faces_path),
            "threshold": self.recognition_threshold,
            "backend": "OpenCV LBPH",
            "face_names": self.known_face_names
        }