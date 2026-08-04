"""
main.py
Full end-to-end pipeline:

    image  ->  detect vehicles (YOLOv8)
           ->  for each vehicle: detect plate region (Haar/contour)
           ->  OCR the plate (Tesseract) + format-validate
           ->  look up owner/RC/PUC/insurance/HSRP (mock RTO DB)
           ->  run violation rules
           ->  draw the annotated result + save a JSON report

Run:
    python3 main.py --image sample_images/traffic_scene_1.jpg
    python3 main.py --image sample_images/plate_closeup_1.jpg --manual_plate HR26DK8337

--manual_plate lets you type the plate number yourself when OCR can't
read a low-quality / angled / occluded plate reliably - this satisfies
the "or somewhere I have to enter the image / plate" requirement so
the system is never a dead end even on a hard image.
"""

import argparse
import json
import os
from dataclasses import asdict

import cv2

from config import OUTPUT_DIR, SAMPLE_IMAGES_DIR
from vehicle_detector import VehicleDetector
from plate_detector import PlateDetector
from plate_ocr import read_plate_text, validate_plate_format, PlateReading
from rto_database import RTODatabase
from violation_engine import evaluate
from annotate import draw_result, pad_canvas_for_text, draw_congestion_banner
from congestion_analysis import analyze_congestion


def run_pipeline(image_path: str, manual_plate: str = None, save_prefix: str = None):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    vdet = VehicleDetector()
    pdet = PlateDetector()
    db = RTODatabase()

    vehicles = vdet.detect(image)
    print(f"[1] Vehicle detection: found {len(vehicles)} vehicle(s) in '{os.path.basename(image_path)}'")

    congestion = analyze_congestion(vehicles, image.shape)
    print(f"    Congestion: {congestion.congestion_level}  "
          f"(count={congestion.vehicle_count}, breakdown={congestion.counts_by_type}, "
          f"road occupancy={congestion.frame_occupancy_pct}%)")

    canvas = pad_canvas_for_text(image, extra_bottom=140)
    results = []

    if not vehicles:
        print("    No vehicles detected — nothing further to check.")

    for i, veh in enumerate(vehicles, start=1):
        x1, y1, x2, y2 = veh.box
        crop = image[max(0, y1):y2, max(0, x1):x2]
        if crop.size == 0:
            continue

        print(f"\n[2] Vehicle #{i}: {veh.label} (conf={veh.confidence:.2f}) box={veh.box}")

        # ---- Plate localization ----
        plate_box_abs = None
        plate_crop = None
        plates = pdet.detect(crop)
        if plates:
            px1, py1, px2, py2 = plates[0].box
            plate_crop = crop[py1:py2, px1:px2]
            plate_box_abs = (x1 + px1, y1 + py1, x1 + px2, y1 + py2)
            print(f"    Plate localized within vehicle crop at {plates[0].box}")
        else:
            print("    Plate not auto-localized in this crop.")

        # ---- OCR (or manual override) ----
        if manual_plate and len(vehicles) == 1:
            is_valid, reason = validate_plate_format(manual_plate.upper())
            reading = PlateReading(manual_plate, manual_plate.upper(), is_valid, reason)
            print(f"    Using manually entered plate: {manual_plate.upper()}")
        elif plate_crop is not None and plate_crop.size > 0:
            reading = read_plate_text(plate_crop)
            print(f"    OCR raw: '{reading.raw_text}'  ->  cleaned: '{reading.cleaned_text}'")
        else:
            reading = PlateReading("", "", False, "Plate region not found — provide manual_plate")

        # ---- RTO lookup ----
        record = db.get_vehicle_record(reading.cleaned_text) if reading.cleaned_text else None

        # ---- Violation rules ----
        report = evaluate(reading, record)
        status = "COMPLIANT" if report.is_compliant else f"{len(report.violations)} VIOLATION(S)"
        print(f"    Result: {report.plate_text} -> {status}")
        for k, v in report.checks.items():
            print(f"        {k:14s}: {v}")

        # ---- Draw on canvas ----
        canvas = draw_result(canvas, veh.box, plate_box_abs, report.plate_text, report)

        results.append({
            "vehicle_index": i,
            "vehicle_type": veh.label,
            "vehicle_confidence": round(veh.confidence, 3),
            "plate_text": report.plate_text,
            "plate_format_valid": reading.is_format_valid,
            "is_compliant": report.is_compliant,
            "violations": report.violations,
            "checks": report.checks,
            "owner_record": asdict(record) if record else None,
        })

    # ---- Save outputs ----
    canvas = draw_congestion_banner(canvas, congestion)
    prefix = save_prefix or os.path.splitext(os.path.basename(image_path))[0]
    out_img_path = os.path.join(OUTPUT_DIR, f"{prefix}_annotated.jpg")
    out_json_path = os.path.join(OUTPUT_DIR, f"{prefix}_report.json")

    cv2.imwrite(out_img_path, canvas)
    with open(out_json_path, "w") as f:
        json.dump({
            "source_image": image_path,
            "congestion": {
                "level": congestion.congestion_level,
                "vehicle_count": congestion.vehicle_count,
                "counts_by_type": congestion.counts_by_type,
                "road_occupancy_pct": congestion.frame_occupancy_pct,
            },
            "vehicles": results,
        }, f, indent=2)

    print(f"\n[3] Saved annotated image -> {out_img_path}")
    print(f"[3] Saved JSON report     -> {out_json_path}")
    return out_img_path, out_json_path, results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Traffic Violation & Congestion Analysis pipeline")
    parser.add_argument("--image", required=True, help="Path to input image (real photo or a saved frame)")
    parser.add_argument("--manual_plate", default=None,
                         help="Optional: manually type the plate number if OCR can't read it reliably "
                              "(only used when exactly one vehicle is detected)")
    parser.add_argument("--save_prefix", default=None, help="Prefix for output filenames")
    args = parser.parse_args()

    run_pipeline(args.image, manual_plate=args.manual_plate, save_prefix=args.save_prefix)
