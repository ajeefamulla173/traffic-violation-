"""
congestion_analysis.py
The "Congestion Analysis" half of the project: uses the same YOLOv8
vehicle detections to estimate how busy a stretch of road is in a
given frame, and (for a video/CCTV feed) to track congestion over
time.

Two things a traffic-management dashboard typically wants:
  1. Per-frame density: vehicle count, count-by-type, and how much of
     the frame area the vehicles occupy (a proxy for how packed the
     road is).
  2. A simple congestion level (Free / Moderate / Heavy) derived from
     vehicle count vs. a configurable road-capacity threshold - this
     threshold should be calibrated per camera site in a real
     deployment (a narrow lane vs. a 6-lane highway need different
     numbers), so it's exposed as a parameter here rather than hard-coded
     science.
"""

from dataclasses import dataclass
from typing import List

from vehicle_detector import VehicleDetection


@dataclass
class CongestionReport:
    vehicle_count: int
    counts_by_type: dict
    frame_occupancy_pct: float
    congestion_level: str


def analyze_congestion(
    vehicles: List[VehicleDetection],
    image_shape,
    free_threshold: int = 4,
    heavy_threshold: int = 10,
) -> CongestionReport:
    """
    image_shape: (h, w, c) from image.shape
    free_threshold / heavy_threshold: vehicle-count cut-offs that separate
        Free -> Moderate -> Heavy congestion. Tune these per camera/road.
    """
    h, w = image_shape[:2]
    frame_area = float(h * w)

    counts_by_type = {}
    occupied_area = 0
    for v in vehicles:
        counts_by_type[v.label] = counts_by_type.get(v.label, 0) + 1
        x1, y1, x2, y2 = v.box
        occupied_area += max(0, x2 - x1) * max(0, y2 - y1)

    occupancy_pct = round(100.0 * occupied_area / frame_area, 1) if frame_area else 0.0
    count = len(vehicles)

    if count <= free_threshold:
        level = "FREE FLOW"
    elif count <= heavy_threshold:
        level = "MODERATE"
    else:
        level = "HEAVY / CONGESTED"

    return CongestionReport(count, counts_by_type, occupancy_pct, level)
