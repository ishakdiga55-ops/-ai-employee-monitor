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
        RTCConfiguration,
        VideoProcessorBase,
        WebRtcMode,
        webrtc_streamer,
    )
    WEBRTC_AVAILABLE = True
except Exception:
    WEBRTC_AVAILABLE = False

from src.zones import load_zones
from src.tracker import YoloTracker
from src.state_machine import StateMachine
from src.draw import draw_zone_status, draw_hud

st.set_page_config(page_title="AI Live Camera Monitor", layout="wide")
st.title("📷 AI Employee Monitoring — مراقبة مباشرة (YOLOv8)")

with open("config.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)


@st.cache_resource(show_spinner="⏳ تحميل نموذج YOLOv8...")
def load_tracker():
    return YoloTracker(config)


tracker = load_tracker()
track_lock = threading.Lock()

tab_live, tab_capture, tab_video = st.tabs(
    ["🎥 بث الكاميرا المباشر (WebRTC)", "📸 التقاط صورة بالهاتف", "🎬 تحليل فيديو"]
)

with tab_live:
    mode = st.radio(
        "وضع التشغيل:",
        [
            "🎯 تتبع حر تلقائي (مناسب لأي كاميرا/مكان)",
            "🏢 مكاتب ثابتة (6 ID)",
        ],
        horizontal=True,
        key="mode_live",
    )
    office_mode = mode.startswith("🏢")

    # إعدادات STUN + TURN لتجاوز جدار الحماية وشبكات 4G
    RTC_CONFIG = RTCConfiguration(
        {
            "iceServers": [
                {"urls": ["stun:stun.l.google.com:19302"]},
                {"urls": ["stun:stun1.l.google.com:19302"]},
                {"urls": ["stun:global.stun.twilio.com:3478"]},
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
        }
    )

    class LiveYoloProcessor(VideoProcessorBase):
        def __init__(self, use_office_mode: bool):
            self.person_cls = int(config["classes"]["person"])
            self.phone_cls = int(config["classes"]["cell_phone"])
            self.office_mode = use_office_mode
            self.state_machine = (
                StateMachine(load_zones(config), config)
                if use_office_mode
                else None
            )
            self.start_time = time.time()

        def recv(self, frame):
            img = frame.to_ndarray(format="bgr24")
            h, w = img.shape[:2]

            with track_lock:
                dets = tracker.track(img)

            persons = [d for d in dets if d.cls_id == self.person_cls]
            phones = [d for d in dets if d.cls_id == self.phone_cls]

            if self.office_mode and self.state_machine is not None:
                statuses = self.state_machine.update(dets, frame_w=w, frame_h=h)
                for s in statuses:
                    draw_zone_status(img, s, show_phone_box=True)
                draw_hud(img, statuses, time.time() - self.start_time)
            else:
                persons.sort(key=lambda d: d.box[0])
                for idx, p in enumerate(persons[:8]):
                    name = f"ID {idx + 1}"
                    px1, py1, px2, py2 = map(int, p.box)

                    matched_phone = None
                    for ph in phones:
                        pcx = (ph.box[0] + ph.box[2]) / 2.0
                        pcy = (ph.box[1] + ph.box[3]) / 2.0
                        if px1 - 20 <= pcx <= px2 + 20 and py1 <= pcy <= py2:
                            matched_phone = ph
                            break

                    color = (60, 220, 60)
                    label = f"{name} - WORKING"
                    if matched_phone:
                        color = (0, 180, 255)
                        label = f"{name} - PHONE_USAGE"
                        fx1, fy1, fx2, fy2 = map(int, matched_phone.box)
                        cv2.rectangle(img, (fx1, fy1), (fx2, fy2), (255, 235, 0), 2)

                    cv2.rectangle(img, (px1, py1), (px2, py2), color, 2)
                    cv2.putText(
                        img,
                        label,
                        (px1, max(py1 - 8, 18)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        color,
                        2,
                    )

            return frame.from_ndarray(img, format="bgr24")

    if WEBRTC_AVAILABLE:
        def make_processor():
            return LiveYoloProcessor(office_mode)

        webrtc_streamer(
            key=f"live-yolo-monitor-{'office' if office_mode else 'auto'}",
            mode=WebRtcMode.SENDRECV,
            video_processor_factory=make_processor,
            rtc_configuration=RTC_CONFIG,
            media_stream_constraints={"video": True, "audio": False},
        )
        st.info(
            "💡 إذا استمر تعذر الاتصال على شبكة 4G، جرّب Wi-Fi أو استخدم تبويب "
            "(📸 التقاط صورة بالهاتف) أو صفحة GitHub Pages (`index.html`)."
        )
    else:
        st.warning("⚠️ مكتبة streamlit-webrtc غير مثبتة أو غير متوافقة.")


def process_image_array(frame_bgr):
    with track_lock:
        dets = tracker.track(frame_bgr)

    person_cls = int(config["classes"]["person"])
    phone_cls = int(config["classes"]["cell_phone"])
    persons = [d for d in dets if d.cls_id == person_cls]
    phones = [d for d in dets if d.cls_id == phone_cls]
    persons.sort(key=lambda d: d.box[0])

    results_table = []
    for idx, p in enumerate(persons[:8]):
        name = f"ID {idx + 1}"
        px1, py1, px2, py2 = map(int, p.box)

        matched_phone = None
        for ph in phones:
            pcx = (ph.box[0] + ph.box[2]) / 2.0
            pcy = (ph.box[1] + ph.box[3]) / 2.0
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
        cv2.putText(
            frame_bgr,
            f"{name} - {state}",
            (px1, max(py1 - 8, 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )
        results_table.append({"المعرف": name, "الحالة": state})

    return frame_bgr, results_table


with tab_capture:
    img_file = st.camera_input("التقط صورة للمكتب/الغرفة")
    if img_file is not None:
        file_bytes = np.asarray(bytearray(img_file.read()), dtype=np.uint8)
        frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        annotated, table = process_image_array(frame)
        st.image(
            cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
            channels="RGB",
            use_container_width=True,
        )
        if table:
            st.table(table)
        else:
            st.info("لم يتم اكتشاف أشخاص في الصورة.")


with tab_video:
    video_file = st.file_uploader(
        "ارفع فيديو للتحليل", type=["mp4", "avi", "mov"]
    )
    if video_file is not None and st.button("🚀 بدء تحليل الفيديو"):
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(video_file.read())
        tfile.close()
        tmp_path = tfile.name

        cap = cv2.VideoCapture(tmp_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        out_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
        writer = cv2.VideoWriter(
            out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
        )

        progress = st.progress(0)
        preview = st.empty()
        idx = 0
        step = 2

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if idx % step == 0:
                annotated, _ = process_image_array(frame)
                writer.write(annotated)
                if idx % (step * 5) == 0:
                    preview.image(
                        cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                        channels="RGB",
                        use_container_width=True,
                    )
                    if total > 0:
                        progress.progress(min(idx / total, 1.0))
            idx += 1

        cap.release()
        writer.release()
        progress.progress(1.0)
        st.success("✅ تم تحليل الفيديو بنجاح")

        with open(out_path, "rb") as vf:
            st.download_button(
                "⬇️ تحميل الفيديو المحلل",
                vf.read(),
                file_name="annotated_output.mp4",
                mime="video/mp4",
            )

        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        if os.path.exists(out_path):
            os.unlink(out_path)