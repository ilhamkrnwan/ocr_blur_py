"""
main.py — Entry point for the OCR Blur Workspace desktop application.

Sets up the QApplication, MainWindow with glassmorphic dark UI, loads QSS styles,
and wires together the camera worker, OCR worker, and custom widgets.
"""

import sys
import os
from typing import List

import numpy as np
import cv2
from PySide6.QtCore import Qt, Slot, QSize
from PySide6.QtGui import QFont, QIcon, QColor, QPixmap
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QSlider, QCheckBox, QFrame, QScrollArea,
    QSizePolicy, QFileDialog, QMessageBox,
)

from camera_worker import CameraWorker, FaceData, HandData
from ocr_worker import OcrWorker, OcrWord
from widgets import VideoCanvas


# ═══════════════════════════════════════════════════════════════════════════════
#  GLOBAL QSS STYLESHEET — Cyberpunk Dark Theme
# ═══════════════════════════════════════════════════════════════════════════════

STYLESHEET = """
/* ── Global ── */
QMainWindow, QWidget {
    background-color: #0B0F19;
    color: #F8FAFC;
    font-family: "Segoe UI", "Outfit", sans-serif;
    font-size: 13px;
}

/* ── Scroll Area ── */
QScrollArea {
    border: none;
    background: transparent;
}
QScrollArea > QWidget > QWidget {
    background: transparent;
}
QScrollBar:vertical {
    background: #0B0D16;
    width: 8px;
    border: none;
}
QScrollBar::handle:vertical {
    background: rgba(255,255,255,0.1);
    border-radius: 4px;
    min-height: 30px;
}
QScrollBar::handle:vertical:hover {
    background: #A855F7;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}

/* ── Side Panel ── */
QFrame#sidePanel {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                               stop:0 rgba(20, 26, 45, 0.75),
                               stop:1 rgba(10, 14, 25, 0.92));
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-top: 1px solid rgba(255, 255, 255, 0.22);
    border-left: 1px solid rgba(255, 255, 255, 0.15);
    border-radius: 16px;
}

/* ── Section Cards ── */
QFrame#sectionCard {
    background: rgba(255, 255, 255, 0.025);
    border: 1px solid rgba(255, 255, 255, 0.05);
    border-top: 1px solid rgba(255, 255, 255, 0.12);
    border-left: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 10px;
    padding: 12px;
}

/* ── Labels ── */
QLabel#headerTitle {
    font-size: 17px;
    font-weight: 700;
    color: #06B6D4;
    font-family: "Segoe UI", "Space Grotesk", sans-serif;
}
QLabel#statusLabel {
    font-size: 11px;
    padding: 6px 12px;
    border-radius: 6px;
}
QLabel#statusLoading {
    background: rgba(168,85,247,0.1);
    border: 1px solid rgba(168,85,247,0.4);
    color: #A855F7;
}
QLabel#statusSuccess {
    background: rgba(16,185,129,0.1);
    border: 1px solid rgba(16,185,129,0.4);
    color: #10B981;
}
QLabel#statusError {
    background: rgba(239,68,68,0.1);
    border: 1px solid rgba(239,68,68,0.4);
    color: #EF4444;
}
QLabel#sectionTitle {
    font-size: 11px;
    color: #64748B;
    text-transform: uppercase;
    letter-spacing: 1px;
    font-weight: 600;
}

/* ── Primary Action Button (gradient) ── */
QPushButton#primaryBtn {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
        stop:0 #A855F7, stop:1 #06B6D4);
    color: white;
    border: none;
    border-radius: 8px;
    padding: 10px 18px;
    font-weight: 600;
    font-size: 13px;
}
QPushButton#primaryBtn:hover {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
        stop:0 #C084FC, stop:1 #22D3EE);
}
QPushButton#primaryBtn:disabled {
    background: rgba(100,100,100,0.3);
    color: #64748B;
}

/* ── Secondary / Quick Buttons ── */
QPushButton#quickBtn {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.08);
    color: #94A3B8;
    border-radius: 8px;
    padding: 6px 12px;
    font-size: 12px;
    font-weight: 500;
}
QPushButton#quickBtn:hover {
    background: rgba(255,255,255,0.08);
    color: #F8FAFC;
}

/* ── Danger Button ── */
QPushButton#dangerBtn {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.08);
    color: #94A3B8;
    border-radius: 8px;
    padding: 6px 12px;
    font-size: 12px;
    font-weight: 500;
}
QPushButton#dangerBtn:hover {
    background: rgba(239,68,68,0.15);
    border-color: #EF4444;
    color: #EF4444;
}

/* ── Success Button ── */
QPushButton#successBtn {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.08);
    color: #94A3B8;
    border-radius: 8px;
    padding: 6px 12px;
    font-size: 12px;
    font-weight: 600;
}
QPushButton#successBtn:hover {
    background: rgba(16,185,129,0.15);
    border-color: #10B981;
    color: #10B981;
}

/* ── Tool Mode Buttons ── */
QPushButton#toolBtn {
    background: none;
    border: 1px solid rgba(255,255,255,0.06);
    color: #94A3B8;
    border-radius: 6px;
    padding: 6px 14px;
    font-size: 12px;
    font-weight: 500;
}
QPushButton#toolBtn:hover {
    color: #F8FAFC;
    background: rgba(255,255,255,0.05);
}
QPushButton#toolBtnActive {
    background: #0B0D16;
    border: 1px solid rgba(6,182,212,0.4);
    color: #06B6D4;
    border-radius: 6px;
    padding: 6px 14px;
    font-size: 12px;
    font-weight: 500;
    box-shadow: 0 2px 6px rgba(0,0,0,0.4);
}

/* ── Collapse Toggle ── */
QPushButton#collapseBtn {
    background: rgba(17, 21, 37, 0.85);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-top: 1px solid rgba(255, 255, 255, 0.25);
    border-left: 1px solid rgba(255, 255, 255, 0.18);
    color: #F8FAFC;
    border-radius: 16px;
    font-size: 14px;
    font-weight: bold;
}
QPushButton#collapseBtn:hover {
    background: rgba(168, 85, 247, 0.25);
    border-color: #A855F7;
    color: #06B6D4;
}

/* ── Sliders ── */
QSlider::groove:horizontal {
    background: rgba(255,255,255,0.1);
    height: 4px;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: #06B6D4;
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 7px;
}
QSlider::handle:horizontal:hover {
    background: #22D3EE;
    width: 16px;
    height: 16px;
    margin: -6px 0;
    border-radius: 8px;
}

/* ── Checkbox ── */
QCheckBox {
    spacing: 8px;
    font-size: 12px;
    color: #F8FAFC;
}
QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border: 2px solid rgba(255,255,255,0.2);
    border-radius: 4px;
    background: rgba(0,0,0,0.2);
}
QCheckBox::indicator:checked {
    background: #A855F7;
    border-color: #A855F7;
}
QCheckBox::indicator:hover {
    border-color: #A855F7;
}
"""


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN WINDOW
# ═══════════════════════════════════════════════════════════════════════════════

class MainWindow(QMainWindow):
    """
    The main application window — combines the VideoCanvas, side panel controls,
    and music player into a cohesive glassmorphic dark UI.
    """

    def __init__(self):
        super().__init__()
        self.setWindowTitle("OCR Blur Workspace")
        self.setMinimumSize(1100, 700)
        self.resize(1400, 850)

        # State
        self._camera_active = False
        self._is_frozen = False
        self._tool_mode = "select"
        self._auto_blur_faces = True
        self._show_overlays = True

        # Workers
        self._camera_worker: CameraWorker | None = None
        self._ocr_worker: OcrWorker | None = None

        # Build UI
        self._build_ui()
        self._connect_signals()

    # ── UI Construction ──────────────────────────────────────────────────────

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)

        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # --- Video Canvas (left, expandable) ---
        self._canvas = VideoCanvas()
        main_layout.addWidget(self._canvas, 1)

        # --- Side Panel (right, fixed width) ---
        self._panel_container = QWidget()
        self._panel_container.setFixedWidth(380)
        panel_outer_layout = QVBoxLayout(self._panel_container)
        panel_outer_layout.setContentsMargins(12, 12, 12, 12)
        panel_outer_layout.setSpacing(0)

        # Scrollable inner panel
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        panel_frame = QFrame()
        panel_frame.setObjectName("sidePanel")
        panel_layout = QVBoxLayout(panel_frame)
        panel_layout.setContentsMargins(18, 18, 18, 18)
        panel_layout.setSpacing(14)

        # ── Header ──
        header_row = QHBoxLayout()
        title = QLabel("CyberBlur Dashboard")
        title.setObjectName("headerTitle")
        header_row.addWidget(title)
        header_row.addStretch()

        self._collapse_btn = QPushButton(">")
        self._collapse_btn.setObjectName("collapseBtn")
        self._collapse_btn.setFixedSize(32, 32)
        self._collapse_btn.setCursor(Qt.PointingHandCursor)
        self._collapse_btn.setToolTip("Collapse Panel")
        self._collapse_btn.clicked.connect(self._toggle_panel)
        header_row.addWidget(self._collapse_btn)
        panel_layout.addLayout(header_row)

        # Separator
        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet("color: rgba(255,255,255,0.08);")
        panel_layout.addWidget(sep)

        # ── Status Area ──
        self._status_label = QLabel("")
        self._status_label.setObjectName("statusLabel")
        self._status_label.setWordWrap(True)
        self._status_label.setVisible(False)
        panel_layout.addWidget(self._status_label)

        # ── Camera Controls ──
        cam_section = self._make_section("CAMERA")

        self._toggle_cam_btn = QPushButton("Start Camera")
        self._toggle_cam_btn.setObjectName("primaryBtn")
        self._toggle_cam_btn.setCursor(Qt.PointingHandCursor)
        self._toggle_cam_btn.clicked.connect(self._toggle_camera)
        cam_section.layout().addWidget(self._toggle_cam_btn)

        # Freeze / OCR Scan / Resume row
        freeze_row = QHBoxLayout()
        freeze_row.setSpacing(8)

        self._freeze_btn = QPushButton("Scan OCR Text")
        self._freeze_btn.setObjectName("primaryBtn")
        self._freeze_btn.setCursor(Qt.PointingHandCursor)
        self._freeze_btn.setEnabled(False)
        self._freeze_btn.clicked.connect(self._toggle_freeze)
        freeze_row.addWidget(self._freeze_btn)

        cam_section.layout().addLayout(freeze_row)
        panel_layout.addWidget(cam_section)

        # ── Blur Settings ──
        blur_section = self._make_section("BLUR SETTINGS")

        # Blur radius slider
        blur_slider_row = QVBoxLayout()
        blur_slider_row.setSpacing(4)
        self._blur_label = QLabel("Blur Intensity: 18px")
        self._blur_label.setStyleSheet("font-size: 12px; color: #94A3B8;")
        blur_slider_row.addWidget(self._blur_label)

        self._blur_slider = QSlider(Qt.Horizontal)
        self._blur_slider.setRange(5, 99)
        self._blur_slider.setValue(18)
        self._blur_slider.setSingleStep(2)
        self._blur_slider.valueChanged.connect(self._on_blur_changed)
        blur_slider_row.addWidget(self._blur_slider)
        blur_section.layout().addLayout(blur_slider_row)

        # Tool mode selector
        tool_row = QHBoxLayout()
        tool_row.setSpacing(4)
        tool_label = QLabel("Redaction Mode:")
        tool_label.setStyleSheet("font-size: 12px; color: #94A3B8;")
        tool_row.addWidget(tool_label)

        tool_btns = QHBoxLayout()
        tool_btns.setSpacing(2)
        self._select_btn = QPushButton("Select")
        self._select_btn.setObjectName("toolBtnActive")
        self._select_btn.setCursor(Qt.PointingHandCursor)
        self._select_btn.clicked.connect(lambda: self._set_tool_mode("select"))
        tool_btns.addWidget(self._select_btn)

        self._draw_btn = QPushButton("Draw")
        self._draw_btn.setObjectName("toolBtn")
        self._draw_btn.setCursor(Qt.PointingHandCursor)
        self._draw_btn.clicked.connect(lambda: self._set_tool_mode("draw"))
        tool_btns.addWidget(self._draw_btn)
        tool_row.addLayout(tool_btns)
        blur_section.layout().addLayout(tool_row)

        # Auto-blur checkbox
        self._auto_blur_cb = QCheckBox("Auto Blur Faces (Glasses / Hand)")
        self._auto_blur_cb.setChecked(True)
        self._auto_blur_cb.stateChanged.connect(self._on_auto_blur_changed)
        blur_section.layout().addWidget(self._auto_blur_cb)

        panel_layout.addWidget(blur_section)

        # ── Quick Actions ──
        actions_section = self._make_section("QUICK ACTIONS")
        actions_grid = QHBoxLayout()
        actions_grid.setSpacing(6)

        self._blur_all_btn = QPushButton("Blur All")
        self._blur_all_btn.setObjectName("quickBtn")
        self._blur_all_btn.setCursor(Qt.PointingHandCursor)
        self._blur_all_btn.clicked.connect(lambda: self._toggle_all_blur(True))
        actions_grid.addWidget(self._blur_all_btn)

        self._unblur_all_btn = QPushButton("Unblur All")
        self._unblur_all_btn.setObjectName("quickBtn")
        self._unblur_all_btn.setCursor(Qt.PointingHandCursor)
        self._unblur_all_btn.clicked.connect(lambda: self._toggle_all_blur(False))
        actions_grid.addWidget(self._unblur_all_btn)

        self._overlay_btn = QPushButton("Hide Overlays")
        self._overlay_btn.setObjectName("quickBtn")
        self._overlay_btn.setCursor(Qt.PointingHandCursor)
        self._overlay_btn.clicked.connect(self._toggle_overlays)
        actions_grid.addWidget(self._overlay_btn)

        actions_section.layout().addLayout(actions_grid)

        actions_row2 = QHBoxLayout()
        actions_row2.setSpacing(6)

        self._clear_btn = QPushButton("Reset All")
        self._clear_btn.setObjectName("dangerBtn")
        self._clear_btn.setCursor(Qt.PointingHandCursor)
        self._clear_btn.clicked.connect(self._clear_all)
        actions_row2.addWidget(self._clear_btn)

        self._save_btn = QPushButton("Save PNG")
        self._save_btn.setObjectName("successBtn")
        self._save_btn.setCursor(Qt.PointingHandCursor)
        self._save_btn.clicked.connect(self._save_image)
        actions_row2.addWidget(self._save_btn)

        actions_section.layout().addLayout(actions_row2)
        panel_layout.addWidget(actions_section)



        # Stretch at bottom
        panel_layout.addStretch()

        scroll.setWidget(panel_frame)
        panel_outer_layout.addWidget(scroll)

        main_layout.addWidget(self._panel_container)

        # ── Expand button (shown when panel collapsed) ──
        self._expand_btn = QPushButton("<")
        self._expand_btn.setObjectName("collapseBtn")
        self._expand_btn.setFixedSize(32, 32)
        self._expand_btn.setCursor(Qt.PointingHandCursor)
        self._expand_btn.setToolTip("Open Control Panel")
        self._expand_btn.clicked.connect(self._toggle_panel)
        self._expand_btn.setVisible(False)

        # Position the expand button in the top-right corner (absolute)
        self._expand_btn.setParent(central)
        self._expand_btn.move(self.width() - 68, 20)

    def _make_section(self, title: str) -> QFrame:
        """Create a styled section card with a title label."""
        frame = QFrame()
        frame.setObjectName("sectionCard")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(10)

        label = QLabel(title)
        label.setObjectName("sectionTitle")
        layout.addWidget(label)

        return frame

    # ── Signal Connections ────────────────────────────────────────────────────

    def _connect_signals(self):
        """Wire up canvas signals."""
        self._canvas.face_clicked.connect(self._on_face_clicked)
        self._canvas.word_clicked.connect(self._on_word_clicked)
        self._canvas.manual_box_added.connect(self._on_manual_box_added)

    # ── Camera Control ────────────────────────────────────────────────────────

    def _toggle_camera(self):
        if self._camera_active:
            self._stop_camera()
        else:
            self._start_camera()

    def _start_camera(self):
        """Initialize and start the camera worker thread."""
        self._set_status("Loading AI models & starting camera...", "loading")

        # Reset state
        self._is_frozen = False
        self._canvas.set_frozen(False)
        self._canvas.clear_ocr_words()
        self._canvas.clear_manual_boxes()

        # Create and start worker
        self._camera_worker = CameraWorker(camera_index=0)
        self._camera_worker.frame_ready.connect(self._on_frame_ready)
        self._camera_worker.camera_started.connect(self._on_camera_started)
        self._camera_worker.camera_stopped.connect(self._on_camera_stopped)
        self._camera_worker.camera_error.connect(self._on_camera_error)
        self._camera_worker.start()

    def _stop_camera(self):
        """Stop the camera worker thread."""
        if self._camera_worker:
            self._camera_worker.stop_capture()
            self._camera_worker.wait(3000)
            self._camera_worker = None
        self._camera_active = False
        self._is_frozen = False
        self._toggle_cam_btn.setText("Start Camera")
        self._freeze_btn.setEnabled(False)
        self._set_status("", "")

    @Slot(np.ndarray, list, list)
    def _on_frame_ready(self, frame: np.ndarray, faces: list, hands: list):
        """Receive a processed frame from the camera worker."""
        self._canvas.update_frame(frame, faces, hands)

    @Slot()
    def _on_camera_started(self):
        self._camera_active = True
        self._toggle_cam_btn.setText("Stop Camera")
        self._freeze_btn.setEnabled(True)
        self._freeze_btn.setText("Scan OCR Text")
        self._set_status("Camera active — AI face/hand detection running.", "success")

    @Slot()
    def _on_camera_stopped(self):
        self._camera_active = False
        self._toggle_cam_btn.setText("Start Camera")
        self._freeze_btn.setEnabled(False)
        self._set_status("", "")

    @Slot(str)
    def _on_camera_error(self, msg: str):
        self._set_status(msg, "error")
        self._camera_active = False
        self._toggle_cam_btn.setText("Start Camera")
        self._freeze_btn.setEnabled(False)

    # ── Freeze / OCR ──────────────────────────────────────────────────────────

    def _toggle_freeze(self):
        if not self._is_frozen:
            self._freeze_frame()
        else:
            self._resume_live()

    def _freeze_frame(self):
        """Capture the current frame, freeze the feed, and start OCR scan."""
        frame = self._canvas.get_frame()
        if frame is None:
            return

        # Stop camera updates to the canvas
        self._is_frozen = True
        self._canvas.set_frozen(True)
        self._canvas.set_frozen_frame(frame)

        # Update UI
        self._freeze_btn.setText("Resume Live")
        self._set_status("Scanning text (OCR)...", "loading")

        # Start OCR worker
        self._ocr_worker = OcrWorker()
        self._ocr_worker.set_frame(frame)
        self._ocr_worker.ocr_done.connect(self._on_ocr_done)
        self._ocr_worker.ocr_progress.connect(self._on_ocr_progress)
        self._ocr_worker.ocr_error.connect(self._on_ocr_error)
        self._ocr_worker.start()

    def _resume_live(self):
        """Resume live camera feed from frozen/OCR state."""
        self._is_frozen = False
        self._canvas.set_frozen(False)
        self._canvas.clear_ocr_words()
        self._freeze_btn.setText("Scan OCR Text")
        self._set_status("Camera active — AI face/hand detection running.", "success")

    @Slot(list)
    def _on_ocr_done(self, words: list):
        self._canvas.set_ocr_words(words)
        count = len(words)
        self._set_status(f"OCR complete — {count} words detected. Click to toggle blur.", "success")

    @Slot(str)
    def _on_ocr_progress(self, msg: str):
        self._set_status(msg, "loading")

    @Slot(str)
    def _on_ocr_error(self, msg: str):
        self._set_status(msg, "error")

    # ── Click Handlers ────────────────────────────────────────────────────────

    @Slot(str)
    def _on_face_clicked(self, face_id: str):
        """Toggle the blur state of a clicked face."""
        faces = self._canvas.faces
        for face in faces:
            if face.id == face_id:
                face.should_blur = not face.should_blur
                break
        self._canvas.faces = faces

    @Slot(str)
    def _on_word_clicked(self, word_id: str):
        """Toggle the blur state of a clicked OCR word."""
        words = self._canvas.ocr_words
        for word in words:
            if word.id == word_id:
                word.is_blurred = not word.is_blurred
                break
        self._canvas.ocr_words = words

    @Slot(int, int, int, int)
    def _on_manual_box_added(self, x: int, y: int, w: int, h: int):
        """Add a manually drawn redaction box."""
        self._canvas.add_manual_box(x, y, w, h)

    # ── Settings Handlers ─────────────────────────────────────────────────────

    def _on_blur_changed(self, value: int):
        # Ensure odd kernel size
        if value % 2 == 0:
            value += 1
        self._blur_label.setText(f"Blur Intensity: {value}px")
        self._canvas.set_blur_radius(value)

    def _on_auto_blur_changed(self, state: int):
        self._auto_blur_faces = bool(state)
        self._canvas.set_auto_blur_faces(self._auto_blur_faces)

    def _set_tool_mode(self, mode: str):
        self._tool_mode = mode
        self._canvas.set_tool_mode(mode)

        if mode == "select":
            self._select_btn.setObjectName("toolBtnActive")
            self._draw_btn.setObjectName("toolBtn")
        else:
            self._select_btn.setObjectName("toolBtn")
            self._draw_btn.setObjectName("toolBtnActive")

        # Force stylesheet refresh
        self._select_btn.style().unpolish(self._select_btn)
        self._select_btn.style().polish(self._select_btn)
        self._draw_btn.style().unpolish(self._draw_btn)
        self._draw_btn.style().polish(self._draw_btn)

    # ── Quick Actions ─────────────────────────────────────────────────────────

    def _toggle_all_blur(self, blur: bool):
        """Set all detected faces and OCR words to blurred or unblurred."""
        faces = self._canvas.faces
        for face in faces:
            face.should_blur = blur
        self._canvas.faces = faces

        words = self._canvas.ocr_words
        for word in words:
            word.is_blurred = blur
        self._canvas.ocr_words = words

    def _toggle_overlays(self):
        self._show_overlays = not self._show_overlays
        self._canvas.set_show_overlays(self._show_overlays)
        self._overlay_btn.setText("Hide Overlays" if self._show_overlays else "Show Overlays")

    def _clear_all(self):
        """Clear all blurs, manual boxes, and OCR words."""
        faces = self._canvas.faces
        for face in faces:
            face.should_blur = False
        self._canvas.faces = faces

        words = self._canvas.ocr_words
        for word in words:
            word.is_blurred = False
        self._canvas.ocr_words = words

        self._canvas.clear_manual_boxes()

    def _save_image(self):
        """Save the current rendered frame (with blurs) as a PNG file."""
        rendered = self._canvas.get_rendered_frame()
        if rendered is None:
            QMessageBox.warning(self, "No Frame", "No frame available to save.")
            return

        path, _ = QFileDialog.getSaveFileName(
            self, "Save Redacted Image", f"redacted_snapshot.png",
            "PNG Images (*.png);;JPEG Images (*.jpg);;All Files (*)"
        )
        if not path:
            return

        # Convert RGB → BGR for OpenCV imwrite
        bgr = cv2.cvtColor(rendered, cv2.COLOR_RGB2BGR)
        success = cv2.imwrite(path, bgr)
        if success:
            self._set_status(f"Image saved: {os.path.basename(path)}", "success")
        else:
            self._set_status("Failed to save image.", "error")

    # ── Panel Collapse/Expand ─────────────────────────────────────────────────

    def _toggle_panel(self):
        if self._panel_container.isVisible():
            self._panel_container.setVisible(False)
            self._expand_btn.setVisible(True)
            self._expand_btn.raise_()
        else:
            self._panel_container.setVisible(True)
            self._expand_btn.setVisible(False)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # Reposition expand button
        if self._expand_btn.isVisible():
            self._expand_btn.move(self.width() - 68, 20)

    # ── Status Updates ────────────────────────────────────────────────────────

    def _set_status(self, msg: str, level: str):
        """
        Update the status label.
        level: 'loading', 'success', 'error', or '' to hide.
        """
        if not msg:
            self._status_label.setVisible(False)
            return

        self._status_label.setText(msg)
        self._status_label.setVisible(True)

        # Apply appropriate style
        style_map = {
            "loading": "background: rgba(168,85,247,0.1); border: 1px solid rgba(168,85,247,0.4); color: #A855F7;",
            "success": "background: rgba(16,185,129,0.1); border: 1px solid rgba(16,185,129,0.4); color: #10B981;",
            "error": "background: rgba(239,68,68,0.1); border: 1px solid rgba(239,68,68,0.4); color: #EF4444;",
        }
        base = "font-size: 11px; padding: 6px 12px; border-radius: 6px;"
        extra = style_map.get(level, "")
        self._status_label.setStyleSheet(base + extra)

    # ── Cleanup ───────────────────────────────────────────────────────────────

    def closeEvent(self, event):
        """Ensure clean shutdown of worker threads."""
        if self._camera_worker:
            self._camera_worker.stop_capture()
            self._camera_worker.wait(3000)
        if self._ocr_worker and self._ocr_worker.isRunning():
            self._ocr_worker.quit()
            self._ocr_worker.wait(3000)
        event.accept()


# ═══════════════════════════════════════════════════════════════════════════════
#  APPLICATION ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    app = QApplication(sys.argv)

    # Apply global stylesheet
    app.setStyleSheet(STYLESHEET)

    # Set application metadata
    app.setApplicationName("OCR Blur Workspace")
    app.setApplicationDisplayName("OCR Blur Workspace")

    # Create and show the main window
    window = MainWindow()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
