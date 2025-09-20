import cv2 as cv
import time as tm
from threading import Thread


class VideoStream:
    def __init__(self, source=0, max_width=1280, max_height=720):  # Increased default resolution
        self.source = source
        self.max_width = max_width
        self.max_height = max_height

        # Configure VideoCapture for optimal performance
        self.cap = cv.VideoCapture(source)

        # Performance optimizations
        self.cap.set(cv.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffer for lower latency
        self.cap.set(cv.CAP_PROP_FPS, 30)  # Request 30 FPS

        # Set higher resolution for better quality
        self.cap.set(cv.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv.CAP_PROP_FRAME_HEIGHT, 720)

        # For IP cameras, set network timeouts
        if isinstance(source, str) and source.startswith('http'):
            self.cap.set(cv.CAP_PROP_OPEN_TIMEOUT_MSEC, 3000)
            self.cap.set(cv.CAP_PROP_READ_TIMEOUT_MSEC, 3000)

        if not self.cap.isOpened():
            raise IOError(f"Couldn't open webcam or video source: {source}")

        # Try to read a test frame to ensure the connection works
        ret, test_frame = self.cap.read()
        if not ret or test_frame is None:
            self.cap.release()
            raise IOError(f"Could not read frame from source: {source}")

        # Print actual camera settings
        actual_width = int(self.cap.get(cv.CAP_PROP_FRAME_WIDTH))
        actual_height = int(self.cap.get(cv.CAP_PROP_FRAME_HEIGHT))
        actual_fps = self.cap.get(cv.CAP_PROP_FPS)
        print(f"📹 Camera settings: {actual_width}x{actual_height} @ {actual_fps} FPS")

        # Threading variables for better performance
        self.ret, self.frame = ret, test_frame
        self.stopped = False
        self.thread = Thread(target=self.update, daemon=True)
        self.thread.start()

        # FPS calculation
        self.prev_tm = tm.time()
        self.fps = 0

    # Background thread with optimized frame reading
    def update(self):
        while not self.stopped:
            ret, frame = self.cap.read()
            if ret:
                self.ret, self.frame = ret, frame
            else:
                # If frame reading fails, wait a bit before retrying
                tm.sleep(0.01)

    # Return latest frame
    def get_frame(self):
        return self.frame

    # Display frame with automatic window adjustment and FPS
    def display_frame(self, frame, window_name="AI CCTV"):
        if frame is None:
            return False

        # Calculate FPS
        current_tm = tm.time()
        self.fps = 1 / (current_tm - self.prev_tm)
        self.prev_tm = current_tm

        # Add FPS and resolution info to frame
        height, width = frame.shape[:2]
        cv.putText(frame, f"FPS: {int(self.fps)}", (10, 30),
                   cv.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv.putText(frame, f"Resolution: {width}x{height}", (10, 70),
                   cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Create resizable window that adjusts automatically
        cv.namedWindow(window_name, cv.WINDOW_NORMAL | cv.WINDOW_KEEPRATIO)

        # Set window to be resizable and maintain aspect ratio
        cv.resizeWindow(window_name, self.max_width, self.max_height)

        # Display frame (OpenCV will handle the scaling automatically)
        cv.imshow(window_name, frame)

        # Return True if 'q' is pressed to quit
        return (cv.waitKey(1) & 0xFF == ord('q'))

    # Stop thread and release resources
    def release(self):
        self.stopped = True
        self.cap.release()
        cv.destroyAllWindows()