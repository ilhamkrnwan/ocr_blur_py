"""
widgets.py — Custom PySide6 widgets for the OCR Blur Workspace.

Contains:
  - VideoCanvas: Main viewport displaying the camera feed with blur overlays,
    interactive OCR word/face clicking, and manual redaction drawing.
  - VisualizerWidget: Animated equalizer-style bar visualization.
  - MusicPlayerWidget: Ambient music player with play/pause/skip/volume controls,
    track loading, and audio visualizer.
"""

import os
import random
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PySide6.QtCore import (
    Qt, QTimer, QRect, QPoint, QSize, Signal, Slot,
)
from PySide6.QtGui import (
    QImage, QPixmap, QPainter, QPen, QBrush, QColor, QFont,
    QLinearGradient, QMouseEvent, QPaintEvent, QResizeEvent,
)
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QSlider, QFileDialog, QSizePolicy, QFrame,
)

# Import data classes from our workers
from camera_worker import FaceData, HandData
from ocr_worker import OcrWord


# ═══════════════════════════════════════════════════════════════════════════════
#  VIDEO CANVAS — Main viewport for camera feed + interactive overlays
# ═══════════════════════════════════════════════════════════════════════════════

class VideoCanvas(QWidget):
    """
    Custom widget that displays the processed camera feed with:
    - Gaussian-blurred regions for faces, OCR words, and manual boxes
    - Semi-transparent overlay rectangles for detected elements
    - Mouse interaction for selecting words/faces and drawing manual redaction boxes

    All blur is applied on the numpy frame before conversion to QPixmap,
    ensuring high performance. Overlay rectangles are painted via QPainter
    on top for interactivity.
    """

    # Emitted when the user clicks on a face overlay in Select mode
    face_clicked = Signal(str)   # face_id
    # Emitted when the user clicks on an OCR word overlay in Select mode
    word_clicked = Signal(str)   # word_id
    # Emitted when a manual redaction box is finalized
    manual_box_added = Signal(int, int, int, int)  # x, y, w, h in frame space

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(320, 240)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)

        # Current frame data
        self._frame: Optional[np.ndarray] = None        # Raw RGB frame
        self._display_pixmap: Optional[QPixmap] = None   # Rendered pixmap

        # Detection data
        self._faces: List[FaceData] = []
        self._hands: List[HandData] = []
        self._ocr_words: List[OcrWord] = []
        self._manual_boxes: List[Tuple[int, int, int, int]] = []  # (x,y,w,h) in frame space

        # Settings
        self._blur_radius: int = 18
        self._auto_blur_faces: bool = True
        self._show_overlays: bool = True
        self._tool_mode: str = "select"  # "select" or "draw"
        self._is_frozen: bool = False

        # Drawing state (in widget coordinates)
        self._is_drawing: bool = False
        self._draw_start: Optional[QPoint] = None
        self._draw_current: Optional[QPoint] = None

        # Coordinate mapping: frame → widget
        self._scale_x: float = 1.0
        self._scale_y: float = 1.0
        self._offset_x: int = 0
        self._offset_y: int = 0
        self._display_w: int = 0
        self._display_h: int = 0

    # --- Public API ---

    def update_frame(self, frame: np.ndarray, faces: List[FaceData], hands: List[HandData]):
        """
        Called from the camera worker signal. Updates the frame and detection data,
        then triggers a repaint.
        """
        if self._is_frozen:
            return  # Don't update when frozen
        self._frame = frame
        self._faces = faces
        self._hands = hands
        self._render_and_repaint()

    def set_frozen_frame(self, frame: np.ndarray):
        """Set a frozen frame for OCR/manual editing mode."""
        self._frame = frame
        self._is_frozen = True
        self._render_and_repaint()

    def set_ocr_words(self, words: List[OcrWord]):
        """Set the OCR word detection results."""
        self._ocr_words = words
        self._render_and_repaint()

    def set_blur_radius(self, radius: int):
        """Set the Gaussian blur kernel size (must be odd)."""
        self._blur_radius = radius if radius % 2 == 1 else radius + 1
        self._render_and_repaint()

    def set_auto_blur_faces(self, enabled: bool):
        self._auto_blur_faces = enabled
        self._render_and_repaint()

    def set_show_overlays(self, show: bool):
        self._show_overlays = show
        self.update()

    def set_tool_mode(self, mode: str):
        """Set tool mode: 'select' or 'draw'."""
        self._tool_mode = mode
        self.setCursor(Qt.CrossCursor if mode == "draw" else Qt.ArrowCursor)

    def set_frozen(self, frozen: bool):
        self._is_frozen = frozen

    def clear_manual_boxes(self):
        self._manual_boxes.clear()
        self._render_and_repaint()

    def clear_ocr_words(self):
        self._ocr_words.clear()
        self._render_and_repaint()

    def get_frame(self) -> Optional[np.ndarray]:
        """Return the current raw frame (for OCR scanning)."""
        return self._frame.copy() if self._frame is not None else None

    def get_rendered_frame(self) -> Optional[np.ndarray]:
        """Return the frame with all blurs applied (for saving)."""
        if self._frame is None:
            return None
        return self._apply_blurs(self._frame.copy())

    def add_manual_box(self, x: int, y: int, w: int, h: int):
        """Add a manual redaction box in frame-pixel space."""
        self._manual_boxes.append((x, y, w, h))
        self._render_and_repaint()

    @property
    def faces(self) -> List[FaceData]:
        return self._faces

    @faces.setter
    def faces(self, value: List[FaceData]):
        self._faces = value
        self._render_and_repaint()

    @property
    def ocr_words(self) -> List[OcrWord]:
        return self._ocr_words

    @ocr_words.setter
    def ocr_words(self, value: List[OcrWord]):
        self._ocr_words = value
        self._render_and_repaint()

    @property
    def manual_boxes(self) -> List[Tuple[int, int, int, int]]:
        return self._manual_boxes

    # --- Internal rendering ---

    def _compute_mapping(self):
        """Compute scale and offset to fit the frame inside the widget (aspect-fit)."""
        if self._frame is None:
            return
        fh, fw = self._frame.shape[:2]
        ww, wh = self.width(), self.height()

        scale = min(ww / fw, wh / fh)
        self._scale_x = scale
        self._scale_y = scale
        self._display_w = int(fw * scale)
        self._display_h = int(fh * scale)
        self._offset_x = (ww - self._display_w) // 2
        self._offset_y = (wh - self._display_h) // 2

    def _frame_to_widget(self, fx: int, fy: int) -> QPoint:
        """Convert frame-pixel coordinates to widget coordinates."""
        wx = int(fx * self._scale_x) + self._offset_x
        wy = int(fy * self._scale_y) + self._offset_y
        return QPoint(wx, wy)

    def _widget_to_frame(self, wx: int, wy: int) -> Tuple[int, int]:
        """Convert widget coordinates to frame-pixel coordinates."""
        fx = int((wx - self._offset_x) / self._scale_x)
        fy = int((wy - self._offset_y) / self._scale_y)
        return (fx, fy)

    def _frame_rect_to_widget(self, x: int, y: int, w: int, h: int) -> QRect:
        """Convert a frame-space rect to a widget-space QRect."""
        tl = self._frame_to_widget(x, y)
        br = self._frame_to_widget(x + w, y + h)
        return QRect(tl, br)

    def _apply_blurs(self, frame: np.ndarray) -> np.ndarray:
        """Apply Gaussian blur to all marked regions on the frame."""
        h, w = frame.shape[:2]
        ksize = max(5, self._blur_radius)
        if ksize % 2 == 0:
            ksize += 1

        regions = []

        # Face blur regions
        if self._auto_blur_faces:
            for face in self._faces:
                if face.should_blur:
                    regions.append(face.bbox)

        # OCR word blur regions
        for word in self._ocr_words:
            if word.is_blurred:
                regions.append((word.x, word.y, word.w, word.h))

        # Manual redaction boxes
        for box in self._manual_boxes:
            regions.append(box)

        # Apply blur to each region
        for (rx, ry, rw, rh) in regions:
            # Clamp to frame bounds
            x1 = max(0, min(w, rx))
            y1 = max(0, min(h, ry))
            x2 = max(0, min(w, rx + rw))
            y2 = max(0, min(h, ry + rh))
            if x2 <= x1 or y2 <= y1:
                continue

            roi = frame[y1:y2, x1:x2]
            blurred_roi = cv2.GaussianBlur(roi, (ksize, ksize), 0)
            frame[y1:y2, x1:x2] = blurred_roi

        return frame

    def _render_and_repaint(self):
        """Apply blurs to the frame, convert to QPixmap, and schedule repaint."""
        if self._frame is None:
            self._display_pixmap = None
            self.update()
            return

        self._compute_mapping()

        # Apply blurs on a copy
        rendered = self._apply_blurs(self._frame.copy())

        # Convert RGB numpy array → QImage → QPixmap
        h, w, ch = rendered.shape
        bytes_per_line = ch * w
        qimg = QImage(rendered.data, w, h, bytes_per_line, QImage.Format_RGB888)
        self._display_pixmap = QPixmap.fromImage(qimg).scaled(
            self._display_w, self._display_h,
            Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.update()

    # --- Paint event ---

    def paintEvent(self, event: QPaintEvent):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        # Dark background
        painter.fillRect(self.rect(), QColor("#07080d"))

        if self._display_pixmap is None:
            # No frame — draw placeholder
            painter.setPen(QColor("#64748b"))
            font = QFont("Segoe UI", 13)
            painter.setFont(font)
            painter.drawText(self.rect(), Qt.AlignCenter, "CAMERA INACTIVE\nToggle the camera feed from the control panel to begin.")
            painter.end()
            return

        # Draw the processed frame
        painter.drawPixmap(self._offset_x, self._offset_y, self._display_pixmap)

        if not self._show_overlays:
            # Draw the current drag box preview even if overlays are hidden
            if self._is_drawing and self._draw_start and self._draw_current:
                self._paint_drag_preview(painter)
            painter.end()
            return

        # --- Draw overlay rectangles ---

        # Face overlays (only in live mode or always)
        for face in self._faces:
            rect = self._frame_rect_to_widget(*face.bbox)
            is_blurred = face.should_blur and self._auto_blur_faces

            # Border
            pen_color = QColor("#EF4444") if is_blurred else QColor("#10B981")
            pen = QPen(pen_color, 2.5 if is_blurred else 2.0)
            if not is_blurred:
                pen.setStyle(Qt.DashLine)
            painter.setPen(pen)

            # Fill
            if is_blurred:
                painter.setBrush(QBrush(QColor(239, 68, 68, 38)))  # ~15% opacity
            else:
                painter.setBrush(Qt.NoBrush)

            painter.drawRect(rect)

            # Badge above the face box
            badge_color = QColor("#EF4444") if is_blurred else QColor("#10B981")
            badge_rect = QRect(rect.x() - 2, rect.y() - 24, 220, 20)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QBrush(badge_color))
            painter.drawRoundedRect(badge_rect, 4, 4)

            # Badge text
            painter.setPen(QColor("white"))
            font = QFont("Segoe UI", 8, QFont.Bold)
            painter.setFont(font)
            label = "REDACTED" if is_blurred else "FACE DETECTED"
            tags = []
            if face.has_glasses:
                tags.append("GLASSES")
            if face.hand_overlapping:
                tags.append("HAND OVERLAP")
            if tags:
                label += f" | {', '.join(tags)}"
            painter.drawText(badge_rect, Qt.AlignCenter, label)

            # --- Rotating Eye Reticle for Glasses (Motion/Animation) ---
            if face.has_glasses and len(face.landmarks) > 359:
                p130 = face.landmarks[130]
                p359 = face.landmarks[359]
                if self._frame is not None:
                    fh_img, fw_img = self._frame.shape[:2]
                    pos130 = self._frame_to_widget(int(p130.x * fw_img), int(p130.y * fh_img))
                    pos359 = self._frame_to_widget(int(p359.x * fw_img), int(p359.y * fh_img))
                    cx = (pos130.x() + pos359.x()) // 2
                    cy = (pos130.y() + pos359.y()) // 2
                    import math
                    r = int(math.hypot(pos359.x() - pos130.x(), pos359.y() - pos130.y()) * 0.55)

                    painter.save()
                    painter.translate(cx, cy)
                    import time
                    angle = int(time.time() * 120) % 360
                    painter.rotate(angle)
                    
                    pen = QPen(QColor("#06B6D4"), 1.5)
                    pen.setStyle(Qt.DashLine)
                    painter.setPen(pen)
                    painter.setBrush(Qt.NoBrush)
                    painter.drawEllipse(-r, -r, r * 2, r * 2)

                    pen.setStyle(Qt.SolidLine)
                    painter.setPen(pen)
                    painter.drawLine(-r - 4, 0, -r + 4, 0)
                    painter.drawLine(r - 4, 0, r + 4, 0)
                    painter.drawLine(0, -r - 4, 0, -r + 4)
                    painter.drawLine(0, r - 4, 0, r + 4)
                    painter.restore()

        # Hand overlays (Cybernetic Corner brackets + Gesture tag)
        for hand in self._hands:
            rect = self._frame_rect_to_widget(*hand.bbox)
            x, y, w, h = rect.x(), rect.y(), rect.width(), rect.height()
            
            # Corner line length
            cl = min(15, w // 4, h // 4)
            if cl > 0:
                pen = QPen(QColor("#A855F7"), 2.0)
                painter.setPen(pen)
                painter.setBrush(Qt.NoBrush)
                
                # Top-left
                painter.drawLine(x, y, x + cl, y)
                painter.drawLine(x, y, x, y + cl)
                # Top-right
                painter.drawLine(x + w, y, x + w - cl, y)
                painter.drawLine(x + w, y, x + w, y + cl)
                # Bottom-left
                painter.drawLine(x, y + h, x + cl, y + h)
                painter.drawLine(x, y + h, x, y + h - cl)
                # Bottom-right
                painter.drawLine(x + w, y + h, x + w - cl, y + h)
                painter.drawLine(x + w, y + h, x + w, y + h - cl)

            # Badge above hand
            badge_color = QColor("#A855F7")
            badge_rect = QRect(x - 2, y - 24, 150, 20)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QBrush(badge_color))
            painter.drawRoundedRect(badge_rect, 4, 4)

            # Text
            painter.setPen(QColor("white"))
            font = QFont("Segoe UI", 8, QFont.Bold)
            painter.setFont(font)
            painter.drawText(badge_rect, Qt.AlignCenter, f"HAND | {hand.gesture}")

        # OCR word overlays (only when frozen and in select mode)
        if self._is_frozen and self._tool_mode == "select":
            for word in self._ocr_words:
                rect = self._frame_rect_to_widget(word.x, word.y, word.w, word.h)

                if word.is_blurred:
                    pen = QPen(QColor("#A855F7"), 1.5)
                    painter.setPen(pen)
                    painter.setBrush(QBrush(QColor(168, 85, 247, 38)))
                else:
                    pen = QPen(QColor("#06B6D4"), 1.0)
                    pen.setStyle(Qt.DashLine)
                    painter.setPen(pen)
                    painter.setBrush(QBrush(QColor(6, 182, 212, 10)))

                painter.drawRect(rect)

        # Manual box overlays
        for box in self._manual_boxes:
            rect = self._frame_rect_to_widget(*box)
            pen = QPen(QColor("#A855F7"), 1.5)
            pen.setStyle(Qt.DashDotLine)
            painter.setPen(pen)
            painter.setBrush(QBrush(QColor(168, 85, 247, 20)))
            painter.drawRect(rect)

        # Current drag preview
        if self._is_drawing and self._draw_start and self._draw_current:
            self._paint_drag_preview(painter)

        painter.end()

    def _paint_drag_preview(self, painter: QPainter):
        """Draw the current drag selection rectangle."""
        x1 = min(self._draw_start.x(), self._draw_current.x())
        y1 = min(self._draw_start.y(), self._draw_current.y())
        x2 = max(self._draw_start.x(), self._draw_current.x())
        y2 = max(self._draw_start.y(), self._draw_current.y())
        rect = QRect(x1, y1, x2 - x1, y2 - y1)

        pen = QPen(QColor("#A855F7"), 1.5)
        pen.setStyle(Qt.DashLine)
        painter.setPen(pen)
        painter.setBrush(QBrush(QColor(168, 85, 247, 25)))
        painter.drawRect(rect)

    # --- Mouse events ---

    def mousePressEvent(self, event: QMouseEvent):
        if event.button() != Qt.LeftButton:
            return

        pos = event.position().toPoint()

        if self._tool_mode == "draw":
            self._is_drawing = True
            self._draw_start = pos
            self._draw_current = pos
        elif self._tool_mode == "select":
            self._handle_click(pos)

    def mouseMoveEvent(self, event: QMouseEvent):
        if self._is_drawing and self._draw_start:
            self._draw_current = event.position().toPoint()
            self.update()  # Repaint to show drag preview

    def mouseReleaseEvent(self, event: QMouseEvent):
        if event.button() != Qt.LeftButton:
            return

        if self._is_drawing and self._draw_start and self._draw_current:
            self._is_drawing = False

            # Calculate rect in widget space
            x1 = min(self._draw_start.x(), self._draw_current.x())
            y1 = min(self._draw_start.y(), self._draw_current.y())
            x2 = max(self._draw_start.x(), self._draw_current.x())
            y2 = max(self._draw_start.y(), self._draw_current.y())

            w = x2 - x1
            h = y2 - y1

            # Only register if the box is big enough
            if w > 5 and h > 5:
                # Convert widget coords → frame coords
                fx1, fy1 = self._widget_to_frame(x1, y1)
                fx2, fy2 = self._widget_to_frame(x2, y2)
                fw = fx2 - fx1
                fh = fy2 - fy1
                if fw > 0 and fh > 0:
                    self.manual_box_added.emit(fx1, fy1, fw, fh)

            self._draw_start = None
            self._draw_current = None
            self.update()

    def _handle_click(self, pos: QPoint):
        """Handle a click in Select mode — check if it hits a face or OCR word."""
        # Check face overlays
        for face in self._faces:
            rect = self._frame_rect_to_widget(*face.bbox)
            if rect.contains(pos):
                self.face_clicked.emit(face.id)
                return

        # Check OCR word overlays (only when frozen)
        if self._is_frozen:
            for word in self._ocr_words:
                rect = self._frame_rect_to_widget(word.x, word.y, word.w, word.h)
                if rect.contains(pos):
                    self.word_clicked.emit(word.id)
                    return

    def resizeEvent(self, event: QResizeEvent):
        super().resizeEvent(event)
        self._compute_mapping()
        self._render_and_repaint()


# ═══════════════════════════════════════════════════════════════════════════════
#  VISUALIZER WIDGET — Animated equalizer bars
# ═══════════════════════════════════════════════════════════════════════════════

class VisualizerWidget(QWidget):
    """
    A custom-painted widget that draws animated equalizer-style bars.
    When active (music playing), bars animate with randomized heights.
    When inactive, bars settle to minimum height.
    """

    NUM_BARS = 18
    MIN_HEIGHT_FRAC = 0.08   # Minimum bar height as fraction of widget height
    MAX_HEIGHT_FRAC = 0.92   # Maximum bar height as fraction of widget height

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(44)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        self._active = False
        self._bar_heights = [self.MIN_HEIGHT_FRAC] * self.NUM_BARS
        self._target_heights = [self.MIN_HEIGHT_FRAC] * self.NUM_BARS

        # Animation timer
        self._timer = QTimer(self)
        self._timer.setInterval(60)
        self._timer.timeout.connect(self._animate)

    def set_active(self, active: bool):
        """Start or stop the visualizer animation."""
        self._active = active
        if active and not self._timer.isActive():
            self._timer.start()
        elif not active:
            # Settle bars to min
            self._target_heights = [self.MIN_HEIGHT_FRAC] * self.NUM_BARS

    def _animate(self):
        """Update bar heights towards targets, then randomize targets if active."""
        if self._active:
            # Randomize targets
            self._target_heights = [
                random.uniform(0.15, self.MAX_HEIGHT_FRAC) for _ in range(self.NUM_BARS)
            ]

        # Smooth interpolation
        for i in range(self.NUM_BARS):
            diff = self._target_heights[i] - self._bar_heights[i]
            self._bar_heights[i] += diff * 0.35

        # Stop timer if fully settled and not active
        if not self._active:
            if all(abs(h - self.MIN_HEIGHT_FRAC) < 0.01 for h in self._bar_heights):
                self._timer.stop()

        self.update()

    def paintEvent(self, event: QPaintEvent):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        # Background
        painter.fillRect(self.rect(), QColor(0, 0, 0, 50))

        w = self.width()
        h = self.height()
        margin = 8
        usable_w = w - 2 * margin
        bar_gap = 3
        bar_w = max(2, (usable_w - (self.NUM_BARS - 1) * bar_gap) // self.NUM_BARS)

        for i in range(self.NUM_BARS):
            x = margin + i * (bar_w + bar_gap)
            bar_h = max(2, int(self._bar_heights[i] * (h - 8)))
            y = h - 4 - bar_h

            # Gradient fill: purple at bottom → cyan at top
            grad = QLinearGradient(x, y + bar_h, x, y)
            grad.setColorAt(0.0, QColor("#A855F7"))
            grad.setColorAt(1.0, QColor("#06B6D4"))

            painter.setPen(Qt.NoPen)
            painter.setBrush(QBrush(grad))
            painter.drawRoundedRect(x, y, bar_w, bar_h, 2, 2)

        painter.end()


