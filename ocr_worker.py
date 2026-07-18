"""
ocr_worker.py — Background QThread for EasyOCR text detection.

Runs EasyOCR on a frozen frame to detect text bounding boxes without blocking
the main UI thread. Emits detected words with coordinates for interactive
blur toggling.
"""

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from PySide6.QtCore import QThread, Signal


# ---------------------------------------------------------------------------
# Data class for OCR word results
# ---------------------------------------------------------------------------

@dataclass
class OcrWord:
    """Single detected word with bounding box and blur state."""
    id: str
    text: str
    x: int      # top-left x in frame-pixel space
    y: int      # top-left y in frame-pixel space
    w: int      # width in pixels
    h: int      # height in pixels
    is_blurred: bool = False


# ---------------------------------------------------------------------------
# OCR Worker QThread
# ---------------------------------------------------------------------------

class OcrWorker(QThread):
    """
    Background thread that runs EasyOCR on a single frame.

    The EasyOCR reader is lazily initialized on first use (downloads the model
    on first run, ~100MB). Subsequent calls reuse the cached reader instance.

    Signals:
        ocr_done: Emitted with a list of OcrWord when OCR completes.
        ocr_progress: Emitted with status message strings during processing.
        ocr_error: Emitted with an error message string on failure.
    """

    ocr_done = Signal(list)       # List[OcrWord]
    ocr_progress = Signal(str)    # Status message
    ocr_error = Signal(str)       # Error message

    # Class-level reader so it persists across multiple scan requests
    _reader = None

    def __init__(self, parent=None):
        super().__init__(parent)
        self._frame: Optional[np.ndarray] = None

    def set_frame(self, frame: np.ndarray):
        """
        Set the frame to scan. Must be called before start().

        Args:
            frame: RGB numpy array of the frame to process.
        """
        self._frame = frame.copy()

    def run(self):
        """Execute OCR on the stored frame and emit results."""
        if self._frame is None:
            self.ocr_error.emit("No frame provided for OCR scanning.")
            return

        try:
            # Lazy-initialize the EasyOCR reader (first call downloads model)
            if OcrWorker._reader is None:
                self.ocr_progress.emit("Initializing OCR engine (first-time download ~100MB)...")
                import easyocr
                OcrWorker._reader = easyocr.Reader(
                    ['en'],
                    gpu=False,  # CPU for broad compatibility; set True if CUDA available
                    verbose=False,
                )

            self.ocr_progress.emit("Scanning text (OCR)...")

            # Run EasyOCR — returns list of (bbox, text, confidence)
            # bbox is [[x1,y1], [x2,y2], [x3,y3], [x4,y4]] as polygon corners
            results = OcrWorker._reader.readtext(self._frame)

            words: List[OcrWord] = []
            for idx, (bbox, text, confidence) in enumerate(results):
                # Skip very low-confidence detections
                if confidence < 0.15:
                    continue

                # Convert polygon bbox to axis-aligned rect (x, y, w, h)
                # bbox is a list of 4 corner points: TL, TR, BR, BL
                xs = [pt[0] for pt in bbox]
                ys = [pt[1] for pt in bbox]
                x_min = int(min(xs))
                y_min = int(min(ys))
                x_max = int(max(xs))
                y_max = int(max(ys))

                words.append(OcrWord(
                    id=f"word_{idx}_{id(self)}",
                    text=text.strip(),
                    x=x_min,
                    y=y_min,
                    w=max(1, x_max - x_min),
                    h=max(1, y_max - y_min),
                    is_blurred=False,
                ))

            self.ocr_progress.emit(f"OCR complete — {len(words)} words detected.")
            self.ocr_done.emit(words)

        except ImportError:
            self.ocr_error.emit(
                "EasyOCR is not installed. Run: pip install easyocr"
            )
        except Exception as e:
            self.ocr_error.emit(f"OCR scanning failed: {e}")
