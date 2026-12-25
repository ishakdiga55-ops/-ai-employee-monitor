import os
import tempfile
import time
import cv2
import streamlit as st
import yaml

from src.zones import load_zones
from src.tracker import YoloTracker
from src.state_machine import StateMachine
from src.draw import draw_zone_status, draw_hud


st.set_page_config(page_title="AI Employee Monitor", layout="wide")
st.title("🧠 AI Employee Monitoring System (YOLO + OpenCV)")

with open("config.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

source_type = st.sidebar.radio("المصدر", ["رفع فيديو", "كاميرا الويب"])
video_file = None
cam_index = 0

if source_type == "رفع فيديو":
    video_file = st.sidebar.file_uploader("اختر فيديو", type=["mp4", "avi", "mov"])
else:
    cam_index = st.sidebar.number_input("رقم الكاميرا", min_value=0, max_value=5, value=0)

run_btn = st.sidebar.button("تشغيل التحليل")

frame_placeholder = st.empty()
status_placeholder = st.empty()

if run_btn:
    zones = load_zones(config)
    tracker = YoloTracker(config)
    sm = StateMachine(zones, config)

    tmp_path = None
    if video_file is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(video_file.read())
        tfile.close()
        source = tfile.name
        tmp_path = tfile.name
    else:
        source = cam_index

    cap = cv2.VideoCapture(source)
    start = time.time()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        elapsed = time.time() - start
        dets = tracker.track(frame)
        statuses = sm.update(dets, frame.shape[1], frame.shape[0])

        for st in statuses:
            draw_zone_status(
                frame,
                st,
                show_phone_box=config["display"].get("show_phone_box", True),
            )
        draw_hud(frame, statuses, elapsed)

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)

        summary = [{"ID": s.name, "الحالة": s.state.value} for s in statuses]
        status_placeholder.table(summary)

    cap.release()
    if tmp_path and os.path.exists(tmp_path):
        os.unlink(tmp_path)