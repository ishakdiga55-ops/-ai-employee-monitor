import os
import tempfile
import threading
import time
import cv2
import numpy as np
import streamlit as st
import yaml

try:
    from streamlit_webrtc import (
        RTCConfiguration, VideoProcessorBase, WebRtcMode, webrtc_streamer
    )
    WEBRTC_AVAILABLE = True
except Exception:
    WEBRTC_AVAILABLE = False

from src.zones import load_zones
from src.tracker import YoloTracker
from src.state_machine import StateMachine
from src.draw import draw_zone_status, draw_hud

st.set_page_config(page_title="AI Continuous Camera Monitor", layout="wide")
st.title("📹 AI Employee Monitoring — مراقبة كاميرا مستمرة (YOLOv8)")

with open("config.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

@st.cache_resource(show_spinner="⏳ تحميل نموذج YOLOv8...")
def load_tracker():
    return YoloTracker(config)

tracker = load_tracker()
track_lock = threading.Lock()

tab_stream, tab_webrtc, tab_video = st.tabs([
    "📡 كاميرا IP / بث مستمر (بدون WebRTC)",
    "🎥 كاميرا الجهاز المستمرة (WebRTC)",
    "🎬 فيديو مسجل"
])

def process_frame_bgr(frame_bgr, office_mode=False, state_machine=None, elapsed=0.0):
    h, w = frame_bgr.shape[:2]
    with track_lock:
        dets = tracker.track(frame_bgr)

    person_cls = int(config["classes"]["person"])
    phone_cls = int(config["classes"]["cell_phone"])
    persons = [d for d in dets if d.cls_id == person_cls]
    phones = [d for d in dets if d.cls_id == phone_cls]

    if office_mode and state_machine is not None:
        statuses = state_machine.update(dets, frame_w=w, frame_h=h)
        for s in statuses:
            draw_zone_status(frame_bgr, s, show_phone_box=True)
        draw_hud(frame_bgr, statuses, elapsed)
        return frame_bgr, [{"ID": s.name, "الحالة": s.state.value} for s in statuses]

    persons.sort(key=lambda d: d.box[0])
    table = []
    for idx, p in enumerate(persons[:8]):
        name = f"ID {idx + 1}"
        px1, py1, px2, py2 = map(int, p.box)
        matched_phone = None
        for ph in phones:
            pcx, pcy = (ph.box[0] + ph.box[2]) / 2.0, (ph.box[1] + ph.box[3]) / 2.0
            if px1 - 20 <= pcx <= px2 + 20 and py1 <= pcy <= py2:
                matched_phone = ph
                break
        color = (60, 220, 60)
        state = "WORKING"
        if matched_phone:
            color = (0, 180, 255)
            state = "PHONE_USAGE"
            fx1, fy1, fx2, fy2 = map(int, matched_phone.box)
            cv2.rectangle(frame_bgr, (fx1, fy1), (fx2, fy2), (255, 235, 0), 2)
        cv2.rectangle(frame_bgr, (px1, py1), (px2, py2), color, 2)
        cv2.putText(frame_bgr, f"{name} - {state}", (px1, max(py1 - 8, 18)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        table.append({"ID": name, "الحالة": state})
    return frame_bgr, table

# ===== 1) بث مستمر من كاميرا IP / هاتف IP Webcam =====
with tab_stream:
    st.markdown("ضع رابط بث الكاميرا المستمر (مثال: `http://192.168.1.10:8080/video` أو RTSP).")
    cam_url = st.text_input("رابط الكاميرا المستمر", value="")
    office_mode_stream = st.checkbox("وضع 6 مكاتب ثابتة", value=False)

    col1, col2 = st.columns(2)
    start_btn = col1.button("▶️ بدء المراقبة المستمرة")
    stop_btn = col2.button("⏹ إيقاف المراقبة")

    if "stream_running" not in st.session_state:
        st.session_state.stream_running = False

    if start_btn and cam_url:
        st.session_state.stream_running = True
    if stop_btn:
        st.session_state.stream_running = False

    frame_box = st.empty()
    table_box = st.empty()

    if st.session_state.stream_running and cam_url:
        cap = cv2.VideoCapture(cam_url)
        sm = StateMachine(load_zones(config), config) if office_mode_stream else None
        start_t = time.time()
        try:
            while st.session_state.stream_running and cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    st.warning("انقطع بث الكاميرا أو الرابط غير متاح.")
                    break
                annotated, table = process_frame_bgr(
                    frame, office_mode=office_mode_stream,
                    state_machine=sm, elapsed=time.time() - start_t
                )
                frame_box.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                                channels="RGB", use_container_width=True)
                if table:
                    table_box.table(table)
        finally:
            cap.release()
    else:
        st.info("أدخل رابط الكاميرا ثم اضغط بدء المراقبة المستمرة.")

# ===== 2) كاميرا الجهاز المباشرة WebRTC =====
with tab_webrtc:
    office_mode = st.radio(
        "وضع التشغيل:",
        ["🎯 تتبع حر تلقائي", "🏢 مكاتب ثابتة (6 ID)"],
        horizontal=True
    ).startswith("🏢")

    if WEBRTC_AVAILABLE:
        RTC_CONFIG = RTCConfiguration({
            "iceServers": [
                {"urls": ["stun:stun.l.google.com:19302"]},
                {"urls": ["stun:stun1.l.google.com:19302"]},
                {
                    "urls": [
                        "turn:openrelay.metered.ca:80",
                        "turn:openrelay.metered.ca:443",
                        "turns:openrelay.metered.ca:443",
                    ],
                    "username": "openrelayproject",
                    "credential": "openrelayproject",
                },
            ]
        })

        class LiveProcessor(VideoProcessorBase):
            def __init__(self):
                self.sm = StateMachine(load_zones(config), config) if office_mode else None
                self.t0 = time.time()

            def recv(self, frame):
                img = frame.to_ndarray(format="bgr24")
                annotated, _ = process_frame_bgr(
                    img, office_mode=office_mode,
                    state_machine=self.sm, elapsed=time.time() - self.t0
                )
                return frame.from_ndarray(annotated, format="bgr24")

        webrtc_streamer(
            key=f"live-{office_mode}",
            mode=WebRtcMode.SENDRECV,
            video_processor_factory=LiveProcessor,
            rtc_configuration=RTC_CONFIG,
            media_stream_constraints={"video": True, "audio": False},
        )
        st.caption("💡 على 4G قد يحتاج WebRTC إلى خادم TURN مدفوع. للاستخدام الفوري على الهاتف استعمل تبويب IP/بث مستمر أو صفحة GitHub Pages.")
    else:
        st.warning("streamlit-webrtc غير مثبت.")

# ===== 3) فيديو مسجل =====
with tab_video:
    video_file = st.file_uploader("ارفع فيديو", type=["mp4", "avi", "mov"])
    if video_file and st.button("🚀 تحليل الفيديو"):
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(video_file.read()); tfile.close()
        cap = cv2.VideoCapture(tfile.name)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        box = st.empty()
        idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            if idx % 2 == 0:
                annotated, _ = process_frame_bgr(frame, elapsed=idx / fps)
                writer.write(annotated)
                if idx % 10 == 0:
                    box.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                              channels="RGB", use_container_width=True)
            idx += 1
        cap.release(); writer.release()
        st.success("✅ انتهى التحليل")
        with open(out_path, "rb") as vf:
            st.download_button("⬇️ تحميل الفيديو", vf.read(),
                               file_name="output.mp4", mime="video/mp4")
        os.unlink(tfile.name)
        os.unlink(out_path)