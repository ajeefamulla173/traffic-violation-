# Traffic Violation and Congestion Analysis

An automatic, camera-based traffic enforcement pipeline built for the
IIIT Dharwad Computer Vision internship project. Instead of pulling a
vehicle aside to manually check paperwork, the system:

1. **Detects every vehicle** in a frame (car / bike / bus / truck)
2. **Localizes and reads its number plate**
3. **Looks up the vehicle's Registration, PUC, Insurance and HSRP status**
4. **Automatically flags any violation** — expired papers, missing HSRP,
   an illegal/non-standard plate, or a plate that isn't in the registry at all
5. **Estimates road congestion** (vehicle count / density) for the same frame

The output is a single annotated image with the vehicle boxed in
green (compliant) or red (violation), the plate boxed in yellow, the
recognized plate number, and a plain-English list of exactly which
rule was broken — plus a machine-readable JSON report per vehicle.

---

## Pipeline architecture

```
                 ┌─────────────────────┐
   image/frame → │  vehicle_detector.py │ → vehicle boxes (YOLOv8, COCO-pretrained)
                 └─────────────────────┘
                            │  (crop each vehicle)
                            ▼
                 ┌─────────────────────┐
                 │  plate_detector.py   │ → plate box within the vehicle crop
                 │  (Haar cascade +     │
                 │   contour fallback)  │
                 └─────────────────────┘
                            │  (crop the plate)
                            ▼
                 ┌─────────────────────┐
                 │   plate_ocr.py        │ → plate text + format validation
                 │   (Tesseract OCR)      │    (regex against Indian plate rules)
                 └─────────────────────┘
                            │
                            ▼
                 ┌─────────────────────┐
                 │  rto_database.py      │ → owner, RC/PUC/insurance/HSRP dates
                 │  (mock RTO/VAHAN DB)  │
                 └─────────────────────┘
                            │
                            ▼
                 ┌─────────────────────┐
                 │ violation_engine.py   │ → compliant? which rules failed?
                 └─────────────────────┘
                            │
                            ▼
                 ┌─────────────────────┐
                 │    annotate.py        │ → final image with boxes + verdict
                 └─────────────────────┘

   (in parallel)  congestion_analysis.py → vehicle count / density / congestion level
```

`main.py` orchestrates all of the above for one image. `app_streamlit.py`
wraps it in a browser UI so you can literally upload a photo and see
the result — this is the "automatic checkpoint" experience instead of
manually pulling a vehicle aside.

---

## What's real vs. what's simulated (be upfront about this in your demo/viva)

| Component | Status | Notes |
|---|---|---|
| Vehicle detection | **Real** | YOLOv8, pretrained on COCO. Genuinely detects cars/bikes/buses/trucks in any photo. |
| Plate localization | **Real** | Classical CV (Haar cascade + contour/aspect-ratio fallback) — no labelled plate dataset was needed. |
| OCR | **Real** | Tesseract actually reads the plate pixels; tested and verified on real photos. |
| Plate format validation | **Real logic** | Regex checks against the actual Indian CMVR plate format (`SS DD LL DDDD`) and valid state codes, plus BH-series support. |
| Owner / RC / PUC / Insurance / HSRP data | **Simulated** | Comes from `data/mock_rto_database.json`. The real VAHAN e-Governance database is access-controlled to RTOs, insurers, and traffic police — a student project cannot and should not query it directly. |
| Violation rules | **Real logic, run against simulated data** | The date-comparison / expiry logic is genuine; only the input records are mock data. |
| Congestion analysis | **Real** | Computed live from actual detection counts and bounding-box area on the frame you give it. |

**Why this is the right way to build this project:** `rto_database.py`
exposes exactly one function, `get_vehicle_record(plate_number)`. Every
other module only talks to that function — none of them know or care
whether the data came from a JSON file or a real government API. To
go from "demo" to "production" you would swap the *inside* of that one
function for a real VAHAN API call; nothing else in the pipeline
changes. That's a legitimate, standard way to build and demo a system
like this before you have institutional API access.

---

## Setup

```bash
pip install -r requirements.txt
sudo apt-get install tesseract-ocr   # OCR engine (not a pip package)
```

The first run auto-downloads YOLOv8's pretrained weights
(`yolov8n.pt`, ~6 MB) from Ultralytics — no manual download needed.

## Usage

### Command line
```bash
# Automatic — detect vehicle, localize plate, OCR it, check records
python3 main.py --image sample_images/indian_car_3.jpg

# If a plate can't be read reliably (bad angle, low resolution, glare),
# type it in yourself — this is the "or I have to enter it" fallback:
python3 main.py --image sample_images/indian_car_2.jpg --manual_plate MP09CP9052
```

Each run produces, in `sample_output/`:
- `<name>_annotated.jpg` — the real photo with boxes + verdict drawn on it
- `<name>_report.json` — full structured report (per-vehicle checks, congestion stats)

### Interactive web demo (recommended for showing your supervisor)
```bash
streamlit run app_streamlit.py
```
Upload any vehicle photo (or pick a bundled sample), and it runs the
whole pipeline live in the browser with an expandable per-vehicle report.

---

## Sample results (included in `sample_output/`)

- **`indian_car_3_annotated.jpg`** — a real Toyota Innova photo, plate `KL 43 B 2344`
  correctly read and matched against the mock DB → **COMPLIANT**, all
  four checks (RC/PUC/Insurance/HSRP) valid.
- **`traffic_scene_1_annotated.jpg`** — a real 3-car traffic photo. All
  three vehicles detected, two plates localized and read; the system
  correctly flags them as **non-standard format / not in registry**
  (they're foreign plates) — demonstrating the "unregistered/illegal
  plate" detection path and the congestion banner (`FREE FLOW`, 3 vehicles).
- **`indian_car_2_violation_demo_annotated.jpg`** — manual-plate-entry
  path, matched to a mock record with an expired RC, PUC, insurance,
  and no HSRP fitted → **4 violations**, all listed on the image.

---

## Rules checked (each one independent, all shown in the JSON report)

1. **Plate format / HSRP-compliant printing** — regex-matched against
   the official `SS DD LL DDDD` format and valid state/UT codes (plus
   BH-series portable registration).
2. **Registration Certificate (RC) validity**
3. **Pollution Under Control (PUC) certificate validity**
4. **Insurance validity**
5. **High Security Registration Plate (HSRP) fitted + valid**
6. **Plate exists in the RTO registry at all** (catches fake/cloned/unregistered plates)

---

## Congestion analysis

For every frame, `congestion_analysis.py` reports vehicle count, a
breakdown by type, what percentage of the frame's area the vehicles
occupy, and a `FREE FLOW / MODERATE / HEAVY` congestion level. The
count thresholds (`free_threshold`, `heavy_threshold`) are parameters,
not hardcoded — they should be calibrated per camera/road (a narrow
college-gate camera and a 6-lane highway camera need different cutoffs).

---

## Project structure

```
traffic_violation_system/
├── main.py                    # pipeline orchestrator (CLI)
├── app_streamlit.py           # browser demo UI
├── config.py                  # paths, thresholds, Indian plate regex rules
├── vehicle_detector.py        # YOLOv8 vehicle detection
├── plate_detector.py          # Haar cascade + contour plate localization
├── plate_ocr.py               # Tesseract OCR + format validation
├── rto_database.py            # mock RTO/VAHAN lookup (swap-out point for real API)
├── violation_engine.py        # rule engine (RC/PUC/insurance/HSRP/format checks)
├── congestion_analysis.py     # vehicle density / congestion level
├── annotate.py                # draws the final result onto the real image
├── data/
│   └── mock_rto_database.json # simulated vehicle records
├── sample_images/             # real test photos (Indian + generic traffic scenes)
├── sample_output/             # generated annotated images + JSON reports
└── requirements.txt
```

---

## Limitations & honest next steps (good to mention in your report/viva)

- **Plate localization** uses classical CV (Haar cascade), which is
  fast and needs no training data, but is less robust than a
  fine-tuned detector on angled, occluded, or low-light plates (you
  can see this in `indian_car_2.jpg`, where the manual-entry fallback
  had to be used). The natural upgrade is a YOLOv8 model fine-tuned on
  a labelled Indian plate dataset (e.g. from Roboflow) — the rest of
  the pipeline needs zero changes to support that swap.
- **OCR** (Tesseract) can misread characters on worn, dirty, or
  stylized plates; a next step is adding a second OCR pass (e.g.
  EasyOCR) and voting between the two, or fine-tuning on Indian font
  styles.
- **Real-time video**: the pipeline currently runs per-image; for a
  live camera feed, wrap `run_pipeline()`'s inner loop around
  `cv2.VideoCapture` frames, and add simple object tracking (e.g.
  ByteTrack, already available in `ultralytics`) so the same vehicle
  isn't re-flagged as a new violation on every frame.
- **RTO data**: as noted above, this needs an official VAHAN API
  integration (institutional/government authorization required) to
  move from demo to real deployment.
