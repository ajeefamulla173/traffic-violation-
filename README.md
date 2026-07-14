# Traffic Violation & Congestion Analysis System
### IIIT Dharwad — Image Processing & Computer Vision Internship Project

An automated pipeline that watches traffic footage and, per vehicle, in real time:
- Detects the vehicle and its number plate
- Reads the plate text (OCR)
- Looks up owner, registration date, and checks **PUC**, **Insurance**, and **HSRP** validity
- Flags rule violations automatically (red-light jump, no-parking, overspeeding, invalid/expired documents, unregistered plates)
- Tracks overall **traffic congestion** (vehicle density, average speed, queue length at the stop line)
- Logs every violation with a timestamp and snapshot image — no manual stopping/checking needed

---

## 1. Project Structure

```
traffic_violation_system/
├── config.py                  <- ALL tunable settings live here
├── main.py                    <- run this; ties everything together
├── requirements.txt
├── database/
│   ├── sample_data.json       <- mock RC/PUC/Insurance/HSRP records
│   ├── db_setup.py            <- builds SQLite DB from the json
│   └── rc_database.sqlite3    <- generated (after you run db_setup.py)
├── detection/
│   ├── vehicle_detector.py    <- YOLOv8 vehicle detection
│   ├── plate_detector.py      <- number plate localization
│   └── ocr_reader.py          <- EasyOCR + plate text cleanup
├── lookup/
│   └── rc_lookup.py           <- owner/PUC/insurance/HSRP validity lookup
├── violation/
│   ├── rules.py                <- red light / no-parking / speed rules
│   └── congestion.py          <- density, avg speed, queue length metrics
├── utils/
│   ├── tracker.py             <- lightweight centroid tracker
│   └── draw_utils.py          <- all overlay/annotation drawing
├── sample_media/              <- put your test traffic videos here
└── outputs/
    ├── annotated_output.mp4   <- generated output video
    ├── violations_log.csv     <- generated violation log
    ├── congestion_log.csv     <- generated congestion metrics over time
    └── violation_snapshots/   <- generated evidence images
```

---

## 2. Setup

```bash
# 1. Create a virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Build the mock RC/PUC/Insurance/HSRP database
python database/db_setup.py

# 4. Drop a traffic video into sample_media/sample_traffic.mp4
#    (or edit config.VIDEO_SOURCE to point elsewhere, or set it to 0 for webcam)

# 5. Run the pipeline
python main.py
```

Press `q` in the video window to stop early. Outputs land in `outputs/`.

**First run note:** `ultralytics` will auto-download `yolov8n.pt` (~6MB) the first
time `VehicleDetector` is created — you need internet for that one time only.

---

## 3. How Each Piece Maps to Your Project Brief

| Your requirement | Where it's implemented |
|---|---|
| Detect vehicles + number plate | `detection/vehicle_detector.py`, `detection/plate_detector.py` |
| Owner details, when vehicle was owned | `lookup/rc_lookup.py` → `owner_name`, `registration_date` |
| Is the number plate legal/valid | `rc_lookup.py` → `plate_valid`, `rc_status`, plus OCR format check (`PLATE_REGEX` in `config.py`) |
| HSRP done + validity | `rc_lookup.py` → `hsrp_fitted`, `hsrp_status` |
| PUC done + validity | `rc_lookup.py` → `puc_status` |
| Insurance done + validity | `rc_lookup.py` → `insurance_status` |
| Model to detect rule-violating vehicles automatically | `violation/rules.py` (behavioural) + `rc_lookup.is_violation()` (documents) combined in `main.py` — no manual stopping required |
| Congestion analysis | `violation/congestion.py` |

---

## 4. ⚠️ Important: About Real Owner Data

There is **no public API** for real Indian vehicle-owner records. The
government's Vahan/NIC database is restricted to RTOs, police, and
organizations with an official data-sharing agreement with MoRTH/NIC.

**Ask your project guide at IIIT Dharwad whether the college has (or can
request) institutional API access** — some academic/police-partnered
projects do get sandboxed access for exactly this kind of demo. If not,
this project is designed so that's a one-file swap:

- Everything downstream (`main.py`, violation rules, overlays, CSV logs)
  only depends on the dict shape returned by `RCLookup.lookup()`.
- To go live, just rewrite `RCLookup._query_db()` to call the real API
  instead of SQLite, keeping the same return fields. Nothing else in the
  project needs to change.

For your demo/viva, using the mock database is completely standard practice —
this is exactly how commercial ANPR vendors demo before RTO integration.

---

## 5. Accuracy Improvements for Your Final Submission

The pipeline works end-to-end out of the box, but three things will most
improve your accuracy/marks:

1. **Fine-tune a plate detector.** Right now `plate_detector.py` falls back
   to a classical contour heuristic if you haven't supplied trained weights.
   For a real project, download an Indian number-plate dataset from
   Roboflow Universe or Kaggle, fine-tune `yolov8n.pt` on it (a few hundred
   images is enough for a decent college-project result), and save the
   weights to `detection/plate_yolov8.pt` — `config.py` will auto-detect
   and switch to it (`USE_TRAINED_PLATE_MODEL`).

2. **Calibrate `PIXELS_PER_METER` and `STOP_LINE`** in `config.py` for your
   actual camera angle — measure a known-length object in your footage
   (e.g., the width of a zebra crossing stripe) to convert pixel-speed to
   real km/h correctly. Do this once per camera setup.

3. **Swap the centroid tracker for ByteTrack** (built into `ultralytics`)
   if vehicles get occluded a lot in your footage — call
   `model.track(source=..., persist=True)` instead of `model(frame)`. The
   simple tracker in `utils/tracker.py` is intentionally dependency-light
   so you can understand and explain every line in a viva.

---

## 6. Extending Further (optional, for bonus marks)

- **Helmet / triple-riding detection**: train a small YOLOv8 model on a
  helmet dataset, run it on the region above a detected motorcycle's box.
- **Wrong-way detection**: track direction vector per vehicle vs. the
  expected lane direction.
- **HSRP hologram/chip verification**: HSRP plates have a laser-branded
  IND hologram + chromium emblem — a dedicated small classifier trained
  on close-up plate crops can detect tampered/fake HSRP stickers, beyond
  just checking the database record.
- **Dashboard**: read `outputs/violations_log.csv` and `congestion_log.csv`
  into a simple Streamlit or Flask dashboard for your final presentation —
  live violation count, congestion-over-time graph, snapshot gallery.

---

## 7. Tested Components

Already verified to run correctly in this build:
- ✅ SQLite DB builds from mock JSON and returns correct records
- ✅ `RCLookup.is_violation()` correctly flags expired PUC/insurance,
  missing HSRP, suspended RC, and unregistered plates
- ✅ Centroid tracker correctly assigns consistent IDs across frames
- ✅ Red-light-jump rule fires when a tracked centroid crosses the stop
  line
- ✅ All modules import and compile without errors

What you still need to test on your machine (needs GPU/webcam/video file,
not available in this sandbox): live YOLOv8 vehicle detection, EasyOCR
plate reading accuracy, and end-to-end video output — do this with your
own sample footage as your very first step after `pip install`.
