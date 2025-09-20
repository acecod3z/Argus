# setup_face_recognition.py - Setup and test face recognition
import os
import cv2
from pathlib import Path
from modules.face_recog import SimpleFaceRecognizer


def setup_face_database():
    """Setup face database structure and capture sample faces"""

    print("🔧 Setting up Face Recognition Database...")

    # Create directory structure
    base_dir = Path("data/face_database")
    unknown_dir = Path("data/unknown_faces")

    base_dir.mkdir(parents=True, exist_ok=True)
    unknown_dir.mkdir(parents=True, exist_ok=True)

    print("📁 Database directories created")

    # Example: Create sample person directories
    sample_persons = ["John_Doe", "Jane_Smith", "Security_Guard"]

    for person in sample_persons:
        person_dir = base_dir / person
        person_dir.mkdir(exist_ok=True)

        # Create a placeholder README file
        readme_file = person_dir / "README.txt"
        with open(readme_file, 'w') as f:
            f.write(f"Add {person.replace('_', ' ')}'s photos here.\n")
            f.write("Supported formats: .jpg, .jpeg, .png\n")
            f.write("Recommended: 3-5 clear face photos\n")

    print(f"✅ Created sample directories: {', '.join(sample_persons)}")
    print("\n📋 Next steps:")
    print("1. Add photos to data/face_database/[person_name]/ folders")
    print("2. Run test_face_recognition() to verify setup")
    print("3. Integration with main CCTV system will be automatic")


def capture_face_samples():
    """Capture face samples using webcam"""
    print("📸 Starting face capture mode...")
    print("Instructions:")
    print("- Press 's' to save face sample")
    print("- Press 'q' to quit")

    # Get person name
    person_name = input("Enter person's name (e.g., John_Doe): ").strip().replace(' ', '_')
    if not person_name:
        print("❌ Invalid name")
        return

    # Create person directory
    person_dir = Path("data/face_database") / person_name
    person_dir.mkdir(parents=True, exist_ok=True)

    # Initialize camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Could not open camera")
        return

    # Face detection
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    sample_count = 0
    max_samples = 5

    print(f"📷 Capturing samples for {person_name}...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Detect faces
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        # Draw rectangles around faces
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # Show sample count
            cv2.putText(frame, f"Samples: {sample_count}/{max_samples}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # Show instructions
            cv2.putText(frame, "Press 's' to save, 'q' to quit",
                        (10, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow('Face Capture', frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('s') and len(faces) > 0 and sample_count < max_samples:
            # Save the face sample
            (x, y, w, h) = faces[0]  # Take the first face
            face_sample = frame[y:y + h, x:x + w]

            filename = person_dir / f"{person_name}_{sample_count + 1:02d}.jpg"
            cv2.imwrite(str(filename), face_sample)

            sample_count += 1
            print(f"✅ Saved sample {sample_count}: {filename}")

            if sample_count >= max_samples:
                print(f"🎉 Captured {max_samples} samples for {person_name}")
                break

        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    if sample_count > 0:
        print(f"✅ Successfully captured {sample_count} samples for {person_name}")
        print("🔄 Rebuilding face database...")

        # Initialize face recognizer to rebuild database
        face_recognizer = FaceRecognizer()
    else:
        print("⚠️ No samples captured")


def test_face_recognition():
    """Test face recognition with webcam"""
    print("🧪 Testing Face Recognition...")

    # Initialize face recognizer
    try:
        face_recognizer = FaceRecognizer()

        if len(face_recognizer.known_face_names) == 0:
            print("⚠️ No faces in database. Run capture_face_samples() first.")
            return

        print(f"✅ Loaded {len(face_recognizer.known_face_names)} known faces")
        print("Known faces:", face_recognizer.known_face_names)

    except Exception as e:
        print(f"❌ Error initializing face recognizer: {e}")
        return

    # Initialize camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Could not open camera")
        return

    print("🎥 Starting live face recognition test...")
    print("Press 'q' to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Recognize faces
        recognition_results = face_recognizer.recognize_faces(frame)

        # Draw results
        annotated_frame = face_recognizer.draw_faces(frame, recognition_results)

        # Add instructions
        cv2.putText(annotated_frame, "Press 'q' to quit",
                    (10, annotated_frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow('Face Recognition Test', annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("✅ Face recognition test completed")


def main():
    """Main menu for face recognition setup"""
    while True:
        print("\n" + "=" * 50)
        print("🔍 FACE RECOGNITION SETUP")
        print("=" * 50)
        print("1. Setup face database structure")
        print("2. Capture face samples")
        print("3. Test face recognition")
        print("4. Show statistics")
        print("5. Exit")

        choice = input("\nSelect option (1-5): ").strip()

        if choice == '1':
            setup_face_database()
        elif choice == '2':
            capture_face_samples()
        elif choice == '3':
            test_face_recognition()
        elif choice == '4':
            try:
                face_recognizer = FaceRecognizer()
                stats = face_recognizer.get_statistics()
                print("\n📊 Face Recognition Statistics:")
                for key, value in stats.items():
                    print(f"  {key}: {value}")
            except Exception as e:
                print(f"❌ Error getting statistics: {e}")
        elif choice == '5':
            print("👋 Goodbye!")
            break
        else:
            print("❌ Invalid choice. Please select 1-5.")


if __name__ == "__main__":
    main()