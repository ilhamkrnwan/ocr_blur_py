# OCR Blur Workspace

OCR Blur Workspace is a premium, high-performance desktop application built with Python and PySide6 (Qt for Python). It provides real-time video redaction, face/hand tracking, glasses detection, and interactive text-blurring (OCR) for privacy protection.

Designed with a futuristic, clean glassmorphic dark theme, it operates entirely on-device for maximum data privacy.

---

## Key Features

- **Real-Time Camera Capture**: High-performance camera feed integration via OpenCV.
- **AI Face & Hand Tracking**: Powered by MediaPipe Tasks (FaceLandmarker & HandLandmarker) running asynchronously on-device.
- **Finger Gesture Recognition**: Advanced rule-based hand gesture detection (recognizes Palm, Fist, Peace, Pointing, Rock, and Thumbs Up) displayed in cybernetic overlays.
- **Cybernetic Glasses Detection**: A robust Canny edge-detection heuristic focused on the nose bridge and smooth cheek control regions, triggering a rotating HUD targeting reticle.
- **Interactive OCR Text Redaction**: Instantly freeze the camera feed to run EasyOCR, detecting text and allowing word-by-word toggle blurs.
- **Manual Redaction Brushes**: Drag-and-draw custom blurring boxes over any region of the canvas.
- **Futuristic Glassmorphic UI**: Elegant collapsible sidebar controls, translucent gradient backings, and beveled highlight borders.

---

## Tech Stack

- **GUI Framework**: PySide6 (Qt 6)
- **Image Processing**: OpenCV (`opencv-python`)
- **AI Tracking**: MediaPipe Tasks (`mediapipe`)
- **Text Recognition**: EasyOCR (`easyocr`)
- **Numerical Computations**: NumPy (`numpy`)

---

## Installation & Setup

### Prerequisites

- Python 3.10+ (Fully tested and compatible with **Python 3.14**)

### 1. Clone the Repository

```bash
git clone https://github.com/ilhamkrnwan/ocr_blur_py.git
cd ocr_blur_py
```

### 2. Install Dependencies

Install the required packages directly using `pip`:

```bash
pip install -r requirements.txt
```

*Note: Pustaka MediaPipe model tasks (`face_landmarker.task` dan `hand_landmarker.task`) akan diunduh secara otomatis pada saat kamera pertama kali diaktifkan.*

---

## How to Run

Launch the application entry point using Python:

```bash
python main.py
```

---

## Project Structure

```text
ocr_blur_py/
│
├── main.py              # Application entry point, window styling, and layout
├── camera_worker.py     # Background thread for camera feed and MediaPipe AI models
├── ocr_worker.py        # Background thread for lazy-loaded EasyOCR scanning
├── widgets.py           # Custom VideoCanvas viewport and layout modules
├── requirements.txt     # Python package requirements list
└── .gitignore           # Ignores model binaries, caches, and IDE structures
```

---

## License

This project is open-source and available under the [MIT License](LICENSE).
