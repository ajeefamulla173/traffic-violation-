"""
app_streamlit.py
Interactive demo UI — this is what makes the system feel like the
"automatic checkpoint" your project brief describes: upload a photo
(or point it at a saved camera frame), and instead of a vehicle being
pulled aside for manual paperwork checks, the system detects it,
reads the plate, looks up its records, and instantly shows whether it
is compliant or which rules it violates.

Run:
    streamlit run app_streamlit.py
"""

import os
import tempfile

import cv2
import streamlit as st

from main import run_pipeline
from config import SAMPLE_IMAGES_DIR

st.set_page_config(page_title="Traffic Violation & Congestion Analysis", layout="wide")

st.title("🚦 Traffic Violation & Congestion Analysis")
st.caption(
    "Automatic vehicle + number-plate detection, RTO record lookup, and "
    "PUC / Insurance / HSRP / Registration violation checking — no manual "
    "pull-over needed. Built for the IIIT Dharwad CV internship project."
)

with st.sidebar:
    st.header("About this demo")
    st.markdown(
        "- **Vehicle detection:** YOLOv8 (pretrained)\n"
        "- **Plate localization:** Haar cascade + contour fallback\n"
        "- **OCR:** Tesseract\n"
        "- **Owner / RC / PUC / Insurance / HSRP data:** a **simulated** "
        "mock RTO database (`data/mock_rto_database.json`) — real "
        "deployment would call the official VAHAN API under RTO "
        "authorization.\n"
    )
    st.divider()
    st.markdown("**Try a bundled sample image**, or upload your own below.")

sample_files = sorted(
    f for f in os.listdir(SAMPLE_IMAGES_DIR)
    if f.lower().endswith((".jpg", ".jpeg", ".png")) and os.path.isfile(os.path.join(SAMPLE_IMAGES_DIR, f))
)

col_a, col_b = st.columns(2)
with col_a:
    chosen_sample = st.selectbox("Use a bundled sample image", ["(none)"] + sample_files)
with col_b:
    uploaded = st.file_uploader("...or upload your own vehicle photo", type=["jpg", "jpeg", "png"])

manual_plate = st.text_input(
    "Manual plate override (optional — use this if OCR can't read a hard/angled photo, "
    "or to test a specific plate against the mock database)",
    placeholder="e.g. KL43B2344",
)

run_clicked = st.button("Run detection", type="primary")

if run_clicked:
    image_path = None
    if uploaded is not None:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded.name)[1])
        tmp.write(uploaded.read())
        tmp.close()
        image_path = tmp.name
    elif chosen_sample != "(none)":
        image_path = os.path.join(SAMPLE_IMAGES_DIR, chosen_sample)

    if image_path is None:
        st.warning("Pick a bundled sample or upload an image first.")
    else:
        with st.spinner("Detecting vehicles, reading plates, checking records..."):
            out_img_path, out_json_path, results = run_pipeline(
                image_path,
                manual_plate=manual_plate.strip() or None,
                save_prefix="streamlit_run",
            )

        st.image(out_img_path, caption="Annotated result", use_container_width=True)

        st.subheader("Per-vehicle report")
        if not results:
            st.info("No vehicles were detected in this image.")
        for r in results:
            status_emoji = "✅" if r["is_compliant"] else "🚫"
            with st.expander(f"{status_emoji} Vehicle {r['vehicle_index']} — {r['plate_text']} ({r['vehicle_type']})"):
                st.json(r)

        with open(out_json_path, "rb") as f:
            st.download_button("Download full JSON report", f, file_name=os.path.basename(out_json_path))
