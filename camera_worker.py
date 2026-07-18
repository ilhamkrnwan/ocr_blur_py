"""
camera_worker.py — Background QThread for webcam capture + MediaPipe AI inference.

Captures frames from OpenCV VideoCapture, runs MediaPipe Face Mesh and Hand Landmarker
on each frame, computes glasses-detection heuristic and hand-face overlap, and emits
processed data to the UI thread.
"""

import time
import uuid
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal, QMutex, QMutexLocker


# ---------------------------------------------------------------------------
# Data classes for structured detection results
# ---------------------------------------------------------------------------

@dataclass
class FaceData:
    """Stores per-face detection results for one frame."""
    id: str
    bbox: Tuple[int, int, int, int]  # (x, y, w, h) in frame-pixel space
    has_glasses: bool = False
    hand_overlapping: bool = False
    should_blur: bool = False
    landmarks: list = field(default_factory=list)  # raw normalized landmarks


@dataclass
class HandData:
    """Stores per-hand bounding box for one frame."""
    id: str
    bbox: Tuple[int, int, int, int]  # (x, y, w, h) in frame-pixel space
    gesture: str = "TRACKING"


# ---------------------------------------------------------------------------
# Glasses detection heuristic (ported from React checkGlasses)
# ---------------------------------------------------------------------------

def _compute_edge_density(gray_crop: np.ndarray, threshold: int = 18) -> float:
    """
    Compute the edge density of a grayscale image crop.

    Uses simple gradient approximation (horizontal + vertical pixel differences).
    Returns the fraction of pixels exceeding the gradient threshold.
    """
    if gray_crop.size == 0 or gray_crop.shape[0] < 3 or gray_crop.shape[1] < 3:
        return 0.0

    h, w = gray_crop.shape
    # Convert to float for gradient calculation
    img = gray_crop.astype(np.float32)

    # Horizontal gradient (difference with right neighbor)
    grad_x = np.abs(img[1:-1, 1:-1] - img[1:-1, 2:])
    # Vertical gradient (difference with bottom neighbor)
    grad_y = np.abs(img[1:-1, 1:-1] - img[2:, 1:-1])

    # Combined gradient magnitude
    grad = grad_x + grad_y

    # Count pixels above threshold
    edge_count = int(np.sum(grad > threshold))
    total = h * w
    return edge_count / total if total > 0 else 0.0


def check_glasses(frame_rgb: np.ndarray, landmarks: list) -> bool:
    """
    Heuristic glasses detection using Canny edge density.

    Compares the edge density of the eye region and nose bridge vs. a smooth cheek control region.
    This avoids false positives from forehead hair/bangs and increases sensitivity.
    """
    height, width = frame_rgb.shape[:2]

    # Key landmarks: 130 (left eye outer), 359 (right eye outer), 168 (nose bridge)
    if len(landmarks) < 360:
        return False

    p130 = landmarks[130]
    p359 = landmarks[359]
    p168 = landmarks[168]

    left_x = p130.x * width
    right_x = p359.x * width
    bridge_y = p168.y * height
    face_w = right_x - left_x

    # 1. Eye region (expanded height to capture rims)
    eye_w = face_w * 1.15
    eye_h = face_w * 0.48
    eye_x = left_x - face_w * 0.08
    eye_y = bridge_y - eye_h * 0.55

    # 2. Nose bridge region (where glasses sit)
    bridge_w = face_w * 0.25
    bridge_h = face_w * 0.20
    bridge_x = p168.x * width - bridge_w * 0.5
    bridge_y_crop = p168.y * height - bridge_h * 0.5

    # 3. Control region: Cheek (smooth skin, no hair/eyebrows)
    cheek_w = face_w * 0.35
    cheek_h = face_w * 0.25
    cheek_x = left_x + face_w * 0.15
    cheek_y = bridge_y + eye_h * 0.65

    # Crop and compute edge density
    gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
    gray_blurred = cv2.GaussianBlur(gray, (3, 3), 0)

    def _safe_crop(img: np.ndarray, rx: float, ry: float, rw: float, rh: float) -> np.ndarray:
        """Safely crop a region from the image, clamping to bounds."""
        h_img, w_img = img.shape[:2]
        x1 = max(0, min(w_img - 1, int(rx)))
        y1 = max(0, min(h_img - 1, int(ry)))
        x2 = max(x1 + 1, min(w_img, int(rx + rw)))
        y2 = max(y1 + 1, min(h_img, int(ry + rh)))
        return img[y1:y2, x1:x2]

    eye_crop = _safe_crop(gray_blurred, eye_x, eye_y, eye_w, eye_h)
    bridge_crop = _safe_crop(gray_blurred, bridge_x, bridge_y_crop, bridge_w, bridge_h)
    cheek_crop = _safe_crop(gray_blurred, cheek_x, cheek_y, cheek_w, cheek_h)

    def _get_canny_density(crop: np.ndarray) -> float:
        """Compute the edge density of a crop using Canny edge detection."""
        if crop.size == 0 or crop.shape[0] < 3 or crop.shape[1] < 3:
            return 0.0
        # Use lower thresholds to detect thin/rimless glasses frames
        edges = cv2.Canny(crop, 30, 80)
        return float(np.sum(edges > 0) / edges.size)

    eye_density = _get_canny_density(eye_crop)
    bridge_density = _get_canny_density(bridge_crop)
    cheek_density = _get_canny_density(cheek_crop)

    # Heuristic criteria:
    # 1. Edge detected crossing the nose bridge (very reliable indicator of glasses)
    # 2. Or, eye region has significantly more edges than smooth cheek skin
    has_bridge_edge = bridge_density > 0.03
    has_eye_edges = eye_density > cheek_density * 1.8 and eye_density > 0.03

    return has_bridge_edge or has_eye_edges


# ---------------------------------------------------------------------------
# AABB intersection check for hand-face overlap
# ---------------------------------------------------------------------------

def _boxes_overlap(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> bool:
    """Check if two axis-aligned bounding boxes (x, y, w, h) overlap."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return (ax < bx + bw and ax + aw > bx and
            ay < by + bh and ay + ah > by)

def detect_gesture(landmarks) -> str:
    """Classify hand gesture based on finger extension states."""
    if not landmarks or len(landmarks) < 21:
        return "TRACKING"

    # y-coordinate increases downwards in MediaPipe.
    # A finger is considered extended if the tip is higher (smaller y) than the PIP joint.
    index_up = landmarks[8].y < landmarks[6].y
    middle_up = landmarks[12].y < landmarks[10].y
    ring_up = landmarks[16].y < landmarks[14].y
    pinky_up = landmarks[20].y < landmarks[18].y

    # For thumb, check if the tip is higher than the joint at index 2
    thumb_up = landmarks[4].y < landmarks[2].y - 0.02

    up_count = sum([index_up, middle_up, ring_up, pinky_up, thumb_up])

    if up_count == 5:
        return "PALM"
    elif up_count == 0:
        return "FIST"
    elif index_up and middle_up and not ring_up and not pinky_up:
        return "PEACE"
    elif index_up and not middle_up and not ring_up and not pinky_up:
        return "POINTING"
    elif index_up and pinky_up and not middle_up and not ring_up:
        return "ROCK"
    elif thumb_up and not index_up and not middle_up and not ring_up and not pinky_up:
        return "THUMBS UP"
    else:
        return "TRACKING"


# ---------------------------------------------------------------------------
# Camera Worker QThread
# ---------------------------------------------------------------------------

class CameraWorker(QThread):
    """
    Background thread that captures webcam frames and runs MediaPipe inference.

    Signals:
        frame_ready: Emitted each frame with (rgb_ndarray, faces, hands).
        camera_started: Emitted when the camera opens successfully.
        camera_stopped: Emitted when capture stops.
        camera_error: Emitted with an error message string.
    """

    frame_ready = Signal(np.ndarray, list, list)  # (frame_rgb, List[FaceData], List[HandData])
    camera_started = Signal()
    camera_stopped = Signal()
    camera_error = Signal(str)

    def __init__(self, camera_index: int = 0, parent=None):
        super().__init__(parent)
        self._camera_index = camera_index
        self._running = False
        self._mutex = QMutex()

        # MediaPipe solutions (initialized in thread)
        self._face_mesh = None
        self._hands = None

    def set_camera_index(self, index: int):
        """Set the camera index (call before starting or restart needed)."""
        with QMutexLocker(self._mutex):
            self._camera_index = index

    def stop_capture(self):
        """Signal the capture loop to stop."""
        with QMutexLocker(self._mutex):
            self._running = False

    def run(self):
        """Main thread loop: open camera, capture + process frames, emit signals."""
        import urllib.request
        import os
        import mediapipe as mp
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions

        # Setup local paths for task files
        base_dir = os.path.dirname(os.path.abspath(__file__))
        face_task = os.path.join(base_dir, 'face_landmarker.task')
        hand_task = os.path.join(base_dir, 'hand_landmarker.task')

        # Download models if not present
        try:
            if not os.path.exists(face_task):
                self.camera_error.emit("Downloading Face Landmark model (~5.6MB)...")
                urllib.request.urlretrieve(
                    'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
                    face_task
                )
            if not os.path.exists(hand_task):
                self.camera_error.emit("Downloading Hand Landmark model (~5.6MB)...")
                urllib.request.urlretrieve(
                    'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
                    hand_task
                )
        except Exception as e:
            self.camera_error.emit(f"Failed to download MediaPipe models: {e}")
            return

        # Open camera
        cap = cv2.VideoCapture(self._camera_index)
        if not cap.isOpened():
            self.camera_error.emit(
                f"Failed to open camera index {self._camera_index}. "
                "Check that a webcam is connected and permissions are granted."
            )
            return

        # Set preferred resolution
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        # Initialize MediaPipe models
        try:
            face_options = vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=face_task),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=5
            )
            self._face_mesh = vision.FaceLandmarker.create_from_options(face_options)

            hand_options = vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=hand_task),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=4
            )
            self._hands = vision.HandLandmarker.create_from_options(hand_options)
        except Exception as e:
            self.camera_error.emit(f"Failed to initialize MediaPipe models: {e}")
            cap.release()
            return

        self._running = True
        self.camera_started.emit()

        target_fps = 30
        frame_delay = 1.0 / target_fps

        while True:
            # Check if we should stop
            with QMutexLocker(self._mutex):
                if not self._running:
                    break

            loop_start = time.time()

            ret, bgr_frame = cap.read()
            if not ret:
                # Camera read failed — may be disconnected
                self.camera_error.emit("Camera read failed. The device may have been disconnected.")
                break

            # Convert BGR → RGB for MediaPipe and for the UI
            rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            h, w = rgb_frame.shape[:2]

            faces: List[FaceData] = []
            hands: List[HandData] = []

            # Create mediapipe image and timestamp
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            timestamp_ms = int(time.time() * 1000)

            # --- Hand detection ---
            try:
                hand_result = self._hands.detect_for_video(mp_image, timestamp_ms)
                if hand_result and hand_result.hand_landmarks:
                    for i, hand_lms in enumerate(hand_result.hand_landmarks):
                        xs = [lm.x for lm in hand_lms]
                        ys = [lm.y for lm in hand_lms]
                        x_min = int(min(xs) * w)
                        y_min = int(min(ys) * h)
                        x_max = int(max(xs) * w)
                        y_max = int(max(ys) * h)
                        gesture = detect_gesture(hand_lms)
                        hands.append(HandData(
                            id=f"hand_{i}",
                            bbox=(x_min, y_min, x_max - x_min, y_max - y_min),
                            gesture=gesture
                        ))
            except Exception:
                pass  # Non-fatal: skip hand detection this frame

            # --- Face detection ---
            try:
                face_result = self._face_mesh.detect_for_video(mp_image, timestamp_ms)
                if face_result and face_result.face_landmarks:
                    for i, face_lms in enumerate(face_result.face_landmarks):
                        xs = [lm.x for lm in face_lms]
                        ys = [lm.y for lm in face_lms]
                        x_min = int(min(xs) * w)
                        y_min = int(min(ys) * h)
                        x_max = int(max(xs) * w)
                        y_max = int(max(ys) * h)
                        face_bbox = (x_min, y_min, x_max - x_min, y_max - y_min)

                        # Glasses heuristic
                        has_glasses = check_glasses(rgb_frame, face_lms)

                        # Hand overlap check
                        hand_overlapping = any(
                            _boxes_overlap(face_bbox, hd.bbox) for hd in hands
                        )

                        faces.append(FaceData(
                            id=f"face_{i}",
                            bbox=face_bbox,
                            has_glasses=has_glasses,
                            hand_overlapping=hand_overlapping,
                            should_blur=has_glasses or hand_overlapping,
                            landmarks=list(face_lms),
                        ))
            except Exception:
                pass  # Non-fatal: skip face detection this frame

            # Emit the processed frame + detections
            self.frame_ready.emit(rgb_frame, faces, hands)

            # Throttle to target FPS
            elapsed = time.time() - loop_start
            sleep_time = frame_delay - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

        # Cleanup
        cap.release()
        if self._face_mesh:
            self._face_mesh.close()
        if self._hands:
            self._hands.close()
        self._face_mesh = None
        self._hands = None
        self.camera_stopped.emit()
