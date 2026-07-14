"""
config.py
---------
Central place for all tunable paths, thresholds and rule parameters.
Edit this file first when you move to a new camera / junction / video.
"""

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------
# MODEL WEIGHTS
# ---------------------------------------------------------------------
# Pretrained COCO YOLOv8 already detects: car, motorcycle, bus, truck.
# Good enough for Day-1. Swap to a custom-trained model later if you want
# to also classify vehicle sub-types (auto-rickshaw, e-rickshaw, etc.)
VEHICLE_MODEL_PATH = "yolov8n.pt"          # auto-downloaded by ultralytics on first run
VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}  # COCO ids

# Plate detector: for a real deployment you should fine-tune a YOLOv8 model
# on an Indian number-plate dataset (e.g. "Indian Number Plate Dataset" on
# Kaggle / Roboflow Universe). Point PLATE_MODEL_PATH to those weights.
# Until you have that, plate_detector.py falls back to a classical
# contour + aspect-ratio heuristic so the pipeline still runs end-to-end.
PLATE_MODEL_PATH = os.path.join(BASE_DIR, "detection", "plate_yolov8.pt")  # optional
USE_TRAINED_PLATE_MODEL = os.path.exists(PLATE_MODEL_PATH)

# ---------------------------------------------------------------------
# VIDEO / CAMERA
# ---------------------------------------------------------------------
VIDEO_SOURCE = os.path.join(BASE_DIR, "sample_media", "sample_traffic.mp4")  # or 0 for webcam / RTSP url
OUTPUT_VIDEO_PATH = os.path.join(BASE_DIR, "outputs", "annotated_output.mp4")
VIOLATION_LOG_CSV = os.path.join(BASE_DIR, "outputs", "violations_log.csv")
SNAPSHOT_DIR = os.path.join(BASE_DIR, "outputs", "violation_snapshots")

# ---------------------------------------------------------------------
# DATABASE
# ---------------------------------------------------------------------
DB_PATH = os.path.join(BASE_DIR, "database", "rc_database.sqlite3")

# ---------------------------------------------------------------------
# TRAFFIC RULE ZONES  (pixel coordinates, tune per camera)
# ---------------------------------------------------------------------
# Stop line for red-light-jump detection: a horizontal (or angled) line.
# Format: ((x1,y1), (x2,y2))
STOP_LINE = ((150, 420), (900, 420))

# Region considered "inside the intersection" -- if a vehicle's centroid
# crosses STOP_LINE while signal_is_red == True -> violation.
SIGNAL_IS_RED = True   # wire this to your actual signal-state input
                        # (hardware GPIO / a second model / manual override)

# No-parking / restricted lane polygon (list of (x,y) points)
NO_PARKING_ZONE = [(50, 500), (400, 500), (400, 650), (50, 650)]

# Speed estimation needs a real-world calibration: how many meters does
# PIXELS_PER_METER correspond to in your camera view (measure once using
# a known-length object, e.g. the zebra crossing width).
PIXELS_PER_METER = 12.0
SPEED_LIMIT_KMPH = 40
FRAME_RATE_FALLBACK = 25  # used if video FPS metadata is missing

# ---------------------------------------------------------------------
# OCR / PLATE TEXT CLEANUP
# ---------------------------------------------------------------------
# Indian plate format regex (state code + district + series + number)
# e.g. KA51MA1234 , MH12AB1234 , DL3CAF1234
PLATE_REGEX = r"^[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{4}$"

# Common OCR confusions on Indian plates -> corrections
OCR_CORRECTIONS = {
    "O": "0", "I": "1", "Z": "2", "S": "5", "B": "8"
    # NOTE: applied selectively (only to the numeric segments) inside
    # ocr_reader.py -- do not blindly replace letters in the state code.
}
