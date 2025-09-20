# main.py - AI CCTV System with Object Detection and Face Recognition
import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'  # Fix OpenMP conflict

from modules.video_stream import VideoStream
from modules.object_detector import ObjectDetector
from modules.face_recog import SimpleFaceRecognizer
import cv2 as cv
import time


def main():
    print("🚀 Starting AI CCTV System...")

    try:
        # IP Webcam URL - try different endpoints
        ip_camera_urls = [
            "http://192.168.0.161:8080/video",
            "http://192.168.0.161:8080/videostream.cgi?user=admin&pwd=admin",
            "http://192.168.0.161:8080/mjpeg",
            "http://192.168.0.161:8080/cam/1/stream"
        ]

        # Try to connect to IP camera first, fallback to laptop camera
        stream = None
        for url in ip_camera_urls:
            try:
                print(f"Trying to connect to: {url}")
                stream = VideoStream(source=url, max_width=1280, max_height=720)
                print(f"✓ Successfully connected to IP camera: {url}")
                break
            except Exception as e:
                print(f"✗ Failed to connect to {url}: {e}")
                continue

        # If IP camera fails, try laptop camera as fallback
        if stream is None:
            try:
                print("Trying laptop camera as fallback...")
                stream = VideoStream(source=0, max_width=1280, max_height=720)
                print("✓ Successfully connected to laptop camera")
            except Exception as e:
                print(f"✗ Failed to connect to laptop camera: {e}")
                raise IOError("Could not connect to any camera source")

        # Initialize AI modules
        print("🤖 Initializing AI modules...")

        # Object detection with GPU acceleration
        detector = ObjectDetector(model_path="yolov8n.pt", use_gpu=True)

        # Face recognition (OpenCV-only version)
        face_recognizer = SimpleFaceRecognizer(
            database_path="data/face_database",
            unknown_faces_path="data/unknown_faces",
            recognition_threshold=0.8
        )

        print("🎮 Controls:")
        print("  'q' - Quit")
        print("  'd' - Toggle object detection")
        print("  'f' - Toggle face recognition")
        print("  'r' - Record current frame")
        print("🚀 System ready!")

        # Processing flags
        enable_object_detection = True
        enable_face_recognition = True
        frame_count = 0
        fps_display_interval = 30  # Update FPS every 30 frames

        while True:
            frame = stream.get_frame()
            if frame is None:
                continue

            processed_frame = frame.copy()
            detections_info = []

            # Object Detection
            if enable_object_detection:
                try:
                    processed_frame, object_detections = detector.detect(processed_frame)
                    if object_detections:
                        detections_info.extend([f"Objects: {len(object_detections)}"])
                except Exception as e:
                    print(f"⚠️ Object detection error: {e}")

            # Face Recognition
            if enable_face_recognition:
                try:
                    face_results = face_recognizer.recognize_faces(processed_frame)
                    processed_frame = face_recognizer.draw_faces(processed_frame, face_results)

                    if face_results:
                        recognized_faces = [name for name, conf, _ in face_results if name != "Unknown"]
                        unknown_faces = [name for name, conf, _ in face_results if name == "Unknown"]

                        if recognized_faces:
                            detections_info.append(f"Known: {len(recognized_faces)}")
                        if unknown_faces:
                            detections_info.append(f"Unknown: {len(unknown_faces)}")

                except Exception as e:
                    print(f"⚠️ Face recognition error: {e}")

            # Add system status to frame
            status_y = 110
            if detections_info:
                status_text = " | ".join(detections_info)
                cv.putText(processed_frame, f"Detections: {status_text}", (10, status_y),
                           cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                status_y += 30

            # Add mode indicators
            mode_text = []
            if enable_object_detection:
                mode_text.append("OBJ")
            if enable_face_recognition:
                mode_text.append("FACE")

            if mode_text:
                cv.putText(processed_frame, f"Mode: {' + '.join(mode_text)}", (10, status_y),
                           cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            # Display frame
            if stream.display_frame(processed_frame):
                break

            # Handle keyboard input
            key = cv.waitKey(1) & 0xFF
            if key == ord('d'):
                enable_object_detection = not enable_object_detection
                status = "ON" if enable_object_detection else "OFF"
                print(f"🎯 Object Detection: {status}")

            elif key == ord('f'):
                enable_face_recognition = not enable_face_recognition
                status = "ON" if enable_face_recognition else "OFF"
                print(f"👤 Face Recognition: {status}")

            elif key == ord('r'):
                # Save current frame
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                filename = f"data/captures/capture_{timestamp}.jpg"

                # Create captures directory if it doesn't exist
                os.makedirs("data/captures", exist_ok=True)
                cv.imwrite(filename, processed_frame)
                print(f"📸 Frame saved: {filename}")

            elif key == ord('s'):
                # Show statistics
                print("\n" + "=" * 50)
                print("📊 SYSTEM STATISTICS")
                print("=" * 50)

                # Object detection stats
                print("🎯 Object Detection:")
                print(f"   Status: {'ON' if enable_object_detection else 'OFF'}")
                if hasattr(detector, 'get_model_classes'):
                    classes = detector.get_model_classes()
                    print(f"   Available classes: {len(classes)}")

                # Face recognition stats
                print("👤 Face Recognition:")
                print(f"   Status: {'ON' if enable_face_recognition else 'OFF'}")
                face_stats = face_recognizer.get_statistics()
                for key, value in face_stats.items():
                    print(f"   {key}: {value}")

                # System info
                print("🖥️ System:")
                print(f"   Camera source: {stream.source}")
                print(f"   Frame rate: {int(stream.fps)} FPS")
                print("=" * 50)

            frame_count += 1

    except KeyboardInterrupt:
        print("\n⏹️ System interrupted by user")
    except Exception as e:
        print(f"❌ System error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Clean up resources
        print("🧹 Cleaning up resources...")
        if 'stream' in locals():
            stream.release()
        cv.destroyAllWindows()
        print("✅ Cleanup complete")


def show_help():
    """Display help information"""
    print("\n" + "=" * 60)
    print("🤖 AI CCTV SYSTEM - HELP")
    print("=" * 60)
    print("KEYBOARD CONTROLS:")
    print("  'q' - Quit the application")
    print("  'd' - Toggle object detection ON/OFF")
    print("  'f' - Toggle face recognition ON/OFF")
    print("  'r' - Record/save current frame")
    print("  's' - Show system statistics")
    print("  'h' - Show this help menu")
    print("")
    print("FEATURES:")
    print("  🎯 Object Detection - Detects people, cars, etc.")
    print("  👤 Face Recognition - Identifies known faces")
    print("  📹 Multi-source - IP camera or laptop webcam")
    print("  🖥️ GPU Acceleration - Uses RTX 3050 for speed")
    print("  💾 Auto-save - Unknown faces saved automatically")
    print("")
    print("SETUP:")
    print("  1. Run 'python setup_face_recognition.py' first")
    print("  2. Add face samples to data/face_database/")
    print("  3. Run 'python main.py' to start system")
    print("=" * 60)


if __name__ == "__main__":
    # Check if help is requested
    import sys

    if len(sys.argv) > 1 and sys.argv[1] in ['-h', '--help', 'help']:
        show_help()
    else:
        print("🤖 AI CCTV System Starting...")
        print("Press 'h' during runtime for help")
        main()