"""
config.py
Central configuration: paths, thresholds, and the official Indian
number-plate format rules (as per the Central Motor Vehicles Rules,
1989 / HSRP norms) used for format validation.
"""

import os
import re

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
SAMPLE_IMAGES_DIR = os.path.join(BASE_DIR, "sample_images")
OUTPUT_DIR = os.path.join(BASE_DIR, "sample_output")
MOCK_DB_PATH = os.path.join(DATA_DIR, "mock_rto_database.json")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# YOLO vehicle classes we care about (COCO class ids)
VEHICLE_CLASS_NAMES = {"car", "motorcycle", "bus", "truck"}

# Confidence thresholds
VEHICLE_CONF_THRESH = 0.35
PLATE_CONF_THRESH = 0.20

# Standard Indian number plate format: SS DD LL(1-3) DDDD
# e.g. KA 25 MN 1234  /  HR26DK8337  (state, RTO code, series letters, number)
INDIA_PLATE_REGEX = re.compile(r"^[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{4}$")

# BH-series (Bharat series, portable registration) format: YY BH DDDD LL
BH_SERIES_REGEX = re.compile(r"^[0-9]{2}BH[0-9]{4}[A-Z]{1,2}$")

# Valid Indian state/UT codes (first two letters of a standard plate)
VALID_STATE_CODES = {
    "AP", "AR", "AS", "BR", "CG", "CH", "DD", "DL", "DN", "GA", "GJ", "HR",
    "HP", "JH", "JK", "KA", "KL", "LA", "LD", "MH", "ML", "MN", "MP", "MZ",
    "NL", "OD", "OR", "PB", "PY", "RJ", "SK", "TN", "TR", "TS", "UK", "UP",
    "WB", "AN", "CC",  # CC = Diplomatic corps series
}

# OCR often confuses these characters on Indian plates; used for cleanup
OCR_CHAR_FIXES = {
    "O": "0", "I": "1", "|": "1", "Z": "2", "S": "5", "B": "8",
}
