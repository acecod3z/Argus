# debug_face_database.py - Debug face database issues
import os
import cv2
import numpy as np
from pathlib import Path


def check_face_database():
    """Debug face database structure and images"""

    print("🔍 DEBUGGING FACE DATABASE")
    print("=" * 50)

    # Check directory structure
    base_dir = Path("data/face_database")
    print(f"📁 Base directory: {base_dir}")
    print(f"   Exists: {base_dir.exists()}")

    if not base_dir.exists():
        print("❌ Face database directory doesn't exist!")
        return

    # Check subdirectories
    person_dirs = [d for d in base_dir.iterdir() if d.is_dir()]
    print(f"👥 Found {len(person_dirs)} person directories:")

    total_images = 0
    for person_dir in person_dirs:
        print(f"\n📂 {person_dir.name}:")

        # Find image files
        image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']
        image_files = []
        for ext in image_extensions:
            image_files.extend(list(person_dir.glob(ext)))

        print(f"   Images found: {len(image_files)}")
        total_images += len(image_files)

        # Check each image
        for i, img_file in enumerate(image_files):
            print(f"   {i + 1}. {img_file.name}")

            # Check if image can be loaded
            try:
                img = cv2.imread(str(img_file))
                if img is not None:
                    h, w = img.shape[:2]
                    print(f"      ✅ Loaded successfully - Size: {w}x{h}")

                    # Test face detection
                    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    faces = face_cascade.detectMultiScale(gray, 1.1, 5)

                    if len(faces) > 0:
                        print(f"      👤 {len(faces)} face(s) detected")
                    else:
                        print(f"      ⚠️ No faces detected in this image")
                else:
                    print(f"      ❌ Could not load image")
            except Exception as e:
                print(f"      ❌ Error loading image: {e}")

    print(f"\n📊 SUMMARY:")
    print(f"   Total persons: {len(person_dirs)}")
    print(f"   Total images: {total_images}")

    # Check cache files
    print(f"\n💾 CACHE FILES:")
    cache_file = base_dir / "encodings.pkl"
    print(f"   Cache file: {cache_file}")
    print(f"   Exists: {cache_file.exists()}")
    if cache_file.exists():
        print(f"   Size: {cache_file.stat().st_size} bytes")


def test_single_image():
    """Test face detection on a single image"""
    print("\n🧪 TESTING SINGLE IMAGE")
    print("=" * 30)

    # Get first available image
    base_dir = Path("data/face_database")

    for person_dir in base_dir.iterdir():
        if person_dir.is_dir():
            image_files = list(person_dir.glob("*.jpg")) + list(person_dir.glob("*.jpeg")) + list(
                person_dir.glob("*.png"))
            if image_files:
                test_image = image_files[0]
                print(f"Testing with: {test_image}")

                try:
                    # Load image
                    img = cv2.imread(str(test_image))
                    if img is None:
                        print("❌ Could not load image")
                        return

                    print(f"✅ Image loaded: {img.shape}")

                    # Test OpenCV face detection
                    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    faces = face_cascade.detectMultiScale(gray, 1.1, 5)

                    print(f"👤 OpenCV detected {len(faces)} faces")

                    # Test face_recognition library if available
                    try:
                        import face_recognition
                        fr_img = face_recognition.load_image_from_file(str(test_image))
                        fr_faces = face_recognition.face_locations(fr_img)
                        fr_encodings = face_recognition.face_encodings(fr_img)

                        print(f"🔍 face_recognition library detected {len(fr_faces)} faces")
                        print(f"📊 Generated {len(fr_encodings)} encodings")

                    except ImportError:
                        print("⚠️ face_recognition library not available")
                    except Exception as e:
                        print(f"❌ face_recognition error: {e}")

                    # Test DeepFace if available
                    try:
                        from deepface import DeepFace
                        # Convert BGR to RGB for DeepFace
                        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        embedding = DeepFace.represent(img_path=img_rgb, model_name="VGG-Face", enforce_detection=False)
                        print(f"🧠 DeepFace generated embedding of size: {len(embedding[0]['embedding'])}")

                    except ImportError:
                        print("⚠️ DeepFace library not available")
                    except Exception as e:
                        print(f"❌ DeepFace error: {e}")

                except Exception as e:
                    print(f"❌ Error testing image: {e}")

                return

    print("❌ No images found to test")


def fix_database():
    """Try to fix common database issues"""
    print("\n🔧 FIXING DATABASE ISSUES")
    print("=" * 30)

    base_dir = Path("data/face_database")

    # Remove cache file to force rebuild
    cache_file = base_dir / "encodings.pkl"
    if cache_file.exists():
        cache_file.unlink()
        print("🗑️ Removed old cache file")

    # Try to rebuild database manually
    try:
        from modules.face_recog import FaceRecognizer
        print("🔄 Rebuilding face database...")

        face_recognizer = FaceRecognizer(
            database_path="data/face_database",
            use_deepface=False  # Try with face_recognition first
        )

        print(f"✅ Database rebuilt successfully!")
        print(f"   Known faces: {len(face_recognizer.known_face_names)}")
        print(f"   Face names: {face_recognizer.known_face_names}")

    except Exception as e:
        print(f"❌ Error rebuilding database: {e}")

        # Try with DeepFace
        try:
            print("🔄 Trying with DeepFace...")
            face_recognizer = FaceRecognizer(
                database_path="data/face_database",
                use_deepface=True
            )
            print(f"✅ Database rebuilt with DeepFace!")
            print(f"   Known faces: {len(face_recognizer.known_face_names)}")

        except Exception as e2:
            print(f"❌ DeepFace also failed: {e2}")


def main():
    """Main debug menu"""
    while True:
        print("\n" + "=" * 50)
        print("🔍 FACE DATABASE DEBUG TOOL")
        print("=" * 50)
        print("1. Check database structure")
        print("2. Test single image")
        print("3. Fix database issues")
        print("4. Exit")

        choice = input("\nSelect option (1-4): ").strip()

        if choice == '1':
            check_face_database()
        elif choice == '2':
            test_single_image()
        elif choice == '3':
            fix_database()
        elif choice == '4':
            break
        else:
            print("❌ Invalid choice")


if __name__ == "__main__":
    main()