"""
main.py
-------
End-to-end pipeline:

  video frame
     -> detect vehicles (YOLOv8)
     -> track vehicles across frames (centroid tracker)
     -> ONCE per new track: crop -> detect plate -> OCR -> DB lookup
     -> every frame: check behavioural violations (red light / speed / parking)
     -> combine document violations + behavioural violations
     -> draw overlay, log to CSV, save snapshot on first violation

Run:
    python main.py

Edit config.py to point VIDEO_SOURCE at your own traffic footage
(or set it to 0 to use a live webcam for a quick demo).
"""

import cv2
import csv
import os
import time
import datetime

import config
from detection.vehicle_detector import VehicleDetector
from detection.plate_detector import PlateDetector
from detection.ocr_reader import PlateOCR
from lookup.rc_lookup import RCLookup
from violation.rules import ViolationRuleEngine
from violation.congestion import CongestionAnalyzer
from utils.tracker import CentroidTracker
from utils.draw_utils import (
    draw_vehicle_box,
    draw_plate_box,
    draw_violation_list,
    draw_static_zones,
)


def ensure_dirs():
    os.makedirs(os.path.dirname(config.OUTPUT_VIDEO_PATH), exist_ok=True)
    os.makedirs(config.SNAPSHOT_DIR, exist_ok=True)


def init_csv_log():
    new_file = not os.path.exists(config.VIOLATION_LOG_CSV)
    f = open(config.VIOLATION_LOG_CSV, "a", newline="")
    writer = csv.writer(f)
    if new_file:
        writer.writerow(
            ["timestamp", "frame_number", "track_id", "plate_number", "violations", "snapshot"]
        )
    return f, writer


def main():
    ensure_dirs()
    log_file, log_writer = init_csv_log()

    vehicle_detector = VehicleDetector()
    plate_detector = PlateDetector()
    ocr = PlateOCR(gpu=False)   # set gpu=True if CUDA available
    rc_lookup = RCLookup()
    rule_engine = ViolationRuleEngine()
    congestion_analyzer = CongestionAnalyzer()
    tracker = CentroidTracker(max_disappeared=30, max_distance=90)

    congestion_log_path = os.path.join(os.path.dirname(config.VIOLATION_LOG_CSV), "congestion_log.csv")
    congestion_new_file = not os.path.exists(congestion_log_path)
    congestion_file = open(congestion_log_path, "a", newline="")
    congestion_writer = csv.writer(congestion_file)
    if congestion_new_file:
        congestion_writer.writerow(
            ["frame_number", "vehicle_count", "avg_speed_kmph", "queue_length", "congestion_level"]
        )

    cap = cv2.VideoCapture(config.VIDEO_SOURCE)
    if not cap.isOpened():
        print(f"[ERROR] Could not open video source: {config.VIDEO_SOURCE}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or config.FRAME_RATE_FALLBACK
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_writer = cv2.VideoWriter(config.OUTPUT_VIDEO_PATH, fourcc, fps, (width, height))

    # Cache so we only run plate detection + OCR + DB lookup ONCE per
    # tracked vehicle (expensive steps), not every single frame.
    track_plate_cache = {}   # track_id -> {"plate_text", "plate_box", "doc_violations", "lookup_result"}

    frame_number = 0
    print("[main] Starting pipeline... press 'q' to stop early.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_number += 1

        detections = vehicle_detector.detect(frame)
        boxes = [d["box"] for d in detections]
        tracked = tracker.update(boxes)  # {track_id: (centroid, box)}

        draw_static_zones(frame)

        for track_id, (centroid, box) in tracked.items():
            x1, y1, x2, y2 = box
            vehicle_crop = frame[max(0, y1) : y2, max(0, x1) : x2]

            # ---- Step 1: plate detection + OCR + DB lookup (once per track) ----
            if track_id not in track_plate_cache:
                plate_box = plate_detector.detect(vehicle_crop)
                plate_text, is_valid_format, ocr_conf = (None, False, 0.0)
                doc_violations = []
                lookup_result = None

                if plate_box is not None:
                    px1, py1, px2, py2 = plate_box
                    plate_crop = vehicle_crop[py1:py2, px1:px2]
                    plate_text, is_valid_format, ocr_conf = ocr.read(plate_crop)

                    if plate_text and ocr_conf > 0.3:
                        lookup_result = rc_lookup.lookup(plate_text)
                        doc_violations = rc_lookup.is_violation(lookup_result)
                        if not is_valid_format:
                            doc_violations.append("PLATE FORMAT INVALID / TAMPERED")
                    else:
                        doc_violations.append("PLATE UNREADABLE")

                track_plate_cache[track_id] = {
                    "plate_box": plate_box,
                    "plate_text": plate_text,
                    "doc_violations": doc_violations,
                    "lookup_result": lookup_result,
                }

            cache = track_plate_cache[track_id]

            # ---- Step 2: behavioural violations (every frame, track moves) ----
            behavioural_violations = rule_engine.check(
                track_id, centroid, frame_number, fps
            )

            all_violations = list(cache["doc_violations"]) + behavioural_violations
            is_violator = len(all_violations) > 0

            # ---- Step 3: draw everything ----
            label = f"ID{track_id} {cache['plate_text'] or '???'}"
            draw_vehicle_box(frame, box, label, is_violator)
            draw_plate_box(frame, box, cache["plate_box"], cache["plate_text"])
            draw_violation_list(frame, box, all_violations)

            # ---- Step 4: log + snapshot on violation ----
            if all_violations:
                timestamp = datetime.datetime.now().isoformat()
                snapshot_path = ""
                # only snapshot once per track to avoid flooding disk
                snapshot_marker = f"_snap_taken_{track_id}"
                if snapshot_marker not in track_plate_cache:
                    snapshot_path = os.path.join(
                        config.SNAPSHOT_DIR, f"track{track_id}_frame{frame_number}.jpg"
                    )
                    cv2.imwrite(snapshot_path, frame)
                    track_plate_cache[snapshot_marker] = True

                log_writer.writerow(
                    [
                        timestamp,
                        frame_number,
                        track_id,
                        cache["plate_text"],
                        "; ".join(all_violations),
                        snapshot_path,
                    ]
                )

        # ---- Congestion analysis (uses this frame's tracked vehicles) ----
        vehicle_count = len(tracked)
        speeds = [
            rule_engine.get_last_speed_kmph(tid)
            for tid in tracked.keys()
            if rule_engine.get_last_speed_kmph(tid) is not None
        ]
        avg_speed = sum(speeds) / len(speeds) if speeds else 0.0
        centroids_only = [c for c, _ in tracked.values()]
        queue_len = congestion_analyzer.queue_length(centroids_only)
        congestion_stats = congestion_analyzer.update(vehicle_count, avg_speed)

        cv2.putText(
            frame,
            f"Vehicles:{vehicle_count} Queue:{queue_len} {congestion_stats['congestion_level']}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 140, 255),
            2,
        )
        congestion_writer.writerow(
            [
                frame_number,
                vehicle_count,
                round(avg_speed, 1),
                queue_len,
                congestion_stats["congestion_level"],
            ]
        )

        out_writer.write(frame)
        cv2.imshow("Traffic Violation & Congestion Analysis", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    out_writer.release()
    log_file.close()
    congestion_file.close()
    cv2.destroyAllWindows()
    print(f"[main] Done. Annotated video saved to {config.OUTPUT_VIDEO_PATH}")
    print(f"[main] Violation log saved to {config.VIOLATION_LOG_CSV}")


if __name__ == "__main__":
    main()
