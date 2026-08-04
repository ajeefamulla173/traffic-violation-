"""
annotate.py
Draws the final human-readable result directly onto the real vehicle
photo: vehicle box, plate box + recognized text, and a green/red
compliance stamp with the specific violations listed - this is the
image your supervisor actually looks at.
"""

import cv2

GREEN = (0, 200, 0)
RED = (0, 0, 255)
YELLOW = (0, 200, 255)
WHITE = (255, 255, 255)


def draw_result(image_bgr, vehicle_box, plate_box_abs, plate_text, report):
    img = image_bgr.copy()
    img_h, img_w = img.shape[:2]
    vx1, vy1, vx2, vy2 = vehicle_box
    color = GREEN if report.is_compliant else RED

    # Vehicle bounding box
    cv2.rectangle(img, (vx1, vy1), (vx2, vy2), color, 3)

    # Plate box (absolute coords)
    if plate_box_abs is not None:
        px1, py1, px2, py2 = plate_box_abs
        cv2.rectangle(img, (px1, py1), (px2, py2), YELLOW, 2)

    # Label banner above the vehicle — clamped so it never runs off the frame
    status_text = "COMPLIANT" if report.is_compliant else "VIOLATION DETECTED"
    label = f"{plate_text} | {status_text}"
    font_scale = 0.6
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
    while tw > img_w - 20 and font_scale > 0.35:
        font_scale -= 0.05
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)

    lx1 = max(0, min(vx1, img_w - tw - 12))
    ly = max(th + 10, vy1 - 10)
    cv2.rectangle(img, (lx1, ly - th - 12), (lx1 + tw + 12, ly + 4), color, -1)
    cv2.putText(img, label, (lx1 + 6, ly - 4), cv2.FONT_HERSHEY_SIMPLEX, font_scale, WHITE, 2)

    # Violation list beneath the vehicle box, wrapped/clamped to stay in frame
    if not report.is_compliant:
        text_x = max(4, min(vx1, img_w - 260))
        y_text = vy2 + 20
        cv2.putText(img, "Violations:", (text_x, y_text), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, RED, 2)
        for v in report.violations:
            y_text += 18
            line = f"- {v}"
            max_chars = max(20, (img_w - text_x - 10) // 7)
            if len(line) > max_chars:
                line = line[:max_chars - 3] + "..."
            cv2.putText(img, line, (text_x, y_text), cv2.FONT_HERSHEY_SIMPLEX,
                        0.42, RED, 1)

    return img


def draw_congestion_banner(image_bgr, congestion):
    img = image_bgr.copy()
    img_w = img.shape[1]
    text = (f"Congestion: {congestion.congestion_level} | "
            f"Vehicles: {congestion.vehicle_count} | "
            f"Road occupancy: {congestion.frame_occupancy_pct}%")
    banner_color = {
        "FREE FLOW": GREEN,
        "MODERATE": YELLOW,
        "HEAVY / CONGESTED": RED,
    }.get(congestion.congestion_level, WHITE)

    font_scale = 0.55
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
    while tw > img_w - 20 and font_scale > 0.3:
        font_scale -= 0.05
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)

    cv2.rectangle(img, (0, 0), (min(tw + 20, img_w), th + 20), (30, 30, 30), -1)
    cv2.putText(img, text, (10, th + 10), cv2.FONT_HERSHEY_SIMPLEX, font_scale, banner_color, 2)
    return img


def pad_canvas_for_text(image_bgr, extra_bottom=160):
    """Add whitespace below the image so violation text has room to render
    without being clipped, for vehicles detected near the bottom edge."""
    h, w = image_bgr.shape[:2]
    import numpy as np
    canvas = 255 * np.ones((h + extra_bottom, w, 3), dtype="uint8")
    canvas[:h, :w] = image_bgr
    return canvas
