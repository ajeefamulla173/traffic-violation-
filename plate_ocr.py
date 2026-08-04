"""
plate_ocr.py
Stage 3: read the characters off the localized plate crop, clean up
common OCR confusions, and validate the result against the official
Indian plate format.

Uses Tesseract OCR (pytesseract) restricted to a single-line,
alphanumeric whitelist - this is the same OCR engine used in many
production ANPR pipelines as the text-recognition stage.
"""

import re
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
import pytesseract

from config import INDIA_PLATE_REGEX, BH_SERIES_REGEX, VALID_STATE_CODES


@dataclass
class PlateReading:
    raw_text: str
    cleaned_text: str
    is_format_valid: bool
    format_reason: str


def _preprocess_for_ocr(plate_crop_bgr):
    h, w = plate_crop_bgr.shape[:2]
    # Trim the plate's outer frame/border (a common OCR confuser) by
    # cropping a small margin in from each edge before upscaling.
    mx, my = int(w * 0.06), int(h * 0.12)
    inner = plate_crop_bgr[my:h - my, mx:w - mx] if h - 2 * my > 5 and w - 2 * mx > 5 else plate_crop_bgr

    gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=4.0, fy=4.0, interpolation=cv2.INTER_CUBIC)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh


def read_plate_text(plate_crop_bgr) -> PlateReading:
    processed = _preprocess_for_ocr(plate_crop_bgr)

    config = "--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    raw = pytesseract.image_to_string(processed, config=config)

    cleaned = re.sub(r"[^A-Z0-9]", "", raw.upper())
    is_valid, reason = validate_plate_format(cleaned)

    return PlateReading(
        raw_text=raw.strip(),
        cleaned_text=cleaned,
        is_format_valid=is_valid,
        format_reason=reason,
    )


def validate_plate_format(plate: str) -> (bool, str):
    """Check a cleaned plate string against Indian HSRP/RTO format rules."""
    if not plate:
        return False, "No text recognized on plate"

    if BH_SERIES_REGEX.match(plate):
        return True, "Valid BH-series (Bharat series) format"

    if INDIA_PLATE_REGEX.match(plate):
        state_code = plate[:2]
        if state_code not in VALID_STATE_CODES:
            return False, f"Unrecognized state/UT code '{state_code}'"
        return True, "Valid standard state-series format"

    return False, "Does not match standard Indian plate format (SS DD LL DDDD)"
