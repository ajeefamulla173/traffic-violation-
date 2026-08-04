"""
vehicle_detector.py
Stage 1 of the pipeline: find every vehicle in the frame.

Uses a pretrained YOLOv8 model (trained on COCO) to localize cars,
motorcycles, buses and trucks. This part is REAL object detection -
no mocking - since COCO already has strong vehicle classes and needs
no custom training data to get production-usable boxes.

For a deployed traffic-camera system you would later fine-tune this
on Indian traffic footage (auto-rickshaws, overloaded two-wheelers,
etc.) for higher recall, but COCO-pretrained YOLOv8 is a solid
starting point and is what most academic ANPR projects use.
"""

from dataclasses import dataclass
from typing import List

from ultralytics import YOLO

from config import VEHICLE_CLASS_NAMES, VEHICLE_CONF_THRESH


@dataclass
class VehicleDetection:
    box: tuple          # (x1, y1, x2, y2) in pixel coords
    label: str           # 'car' / 'motorcycle' / 'bus' / 'truck'
    confidence: float


class VehicleDetector:
    def __init__(self, weights_path: str = "yolov8n.pt"):
        self.model = YOLO(weights_path)

    def detect(self, image_bgr) -> List[VehicleDetection]:
        results = self.model.predict(
            image_bgr, verbose=False, conf=VEHICLE_CONF_THRESH
        )[0]

        detections = []
        for box in results.boxes:
            cls_id = int(box.cls[0])
            label = self.model.names[cls_id]
            if label not in VEHICLE_CLASS_NAMES:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf = float(box.conf[0])
            detections.append(VehicleDetection((x1, y1, x2, y2), label, conf))

        return detections
