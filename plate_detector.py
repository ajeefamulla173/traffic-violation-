"""
plate_detector.py
Stage 2 of the pipeline: given a cropped vehicle image, localize the
number plate region inside it.

Two detectors are combined for robustness on a student project budget
(no custom-labelled plate dataset needed):

1. Haar Cascade ('haarcascade_russian_plate_number.xml', shipped with
   OpenCV) - a real, classical object detector trained specifically to
   find rectangular plate regions. Works well on frontal/rear shots.
2. A contour + aspect-ratio fallback (classic edge detection ->
   contours -> filter by the ~2:1 to 5:1 width:height ratio of Indian
   plates) for cases the cascade misses.

For a production system, swap this module for a YOLOv8 model
fine-tuned on a labelled Indian plate dataset (e.g. Roboflow's
"Indian Vehicle Number Plate" set) - the rest of the pipeline
(OCR, RTO lookup, violation engine) does not need to change.
"""

from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np


@dataclass
class PlateDetection:
    box: tuple  # (x1, y1, x2, y2) in pixel coords, relative to the image passed in


class PlateDetector:
    def __init__(self):
        cascade_path = cv2.data.haarcascades + "haarcascade_russian_plate_number.xml"
        self.cascade = cv2.CascadeClassifier(cascade_path)

    def detect(self, vehicle_crop_bgr) -> List[PlateDetection]:
        gray = cv2.cvtColor(vehicle_crop_bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]

        detections = []

        # --- Detector 1: Haar cascade ---
        plates = self.cascade.detectMultiScale(
            gray, scaleFactor=1.05, minNeighbors=4, minSize=(int(w * 0.1), int(h * 0.03))
        )
        for (x, y, pw, ph) in plates:
            detections.append(PlateDetection((x, y, x + pw, y + ph)))

        # --- Detector 2: contour / aspect-ratio fallback ---
        if not detections:
            fallback = self._contour_fallback(gray)
            if fallback is not None:
                detections.append(fallback)

        return detections

    @staticmethod
    def _contour_fallback(gray) -> Optional[PlateDetection]:
        h, w = gray.shape[:2]
        blur = cv2.bilateralFilter(gray, 11, 17, 17)
        edges = cv2.Canny(blur, 30, 200)
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:15]

        best = None
        best_score = 0
        for c in contours:
            x, y, cw, ch = cv2.boundingRect(c)
            if ch == 0:
                continue
            aspect = cw / float(ch)
            area_frac = (cw * ch) / float(w * h)
            # Indian plates are roughly 2:1 to 5:1 and occupy a
            # plausible fraction of the vehicle crop
            if 1.8 <= aspect <= 6.0 and 0.01 <= area_frac <= 0.5:
                score = area_frac  # prefer larger plausible boxes
                if score > best_score:
                    best_score = score
                    best = (x, y, x + cw, y + ch)

        return PlateDetection(best) if best else None
