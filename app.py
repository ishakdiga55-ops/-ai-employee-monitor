import os
import tempfile
import time
import cv2
import streamlit as st
import yaml
import numpy as np

from src.zones import load_zones
from src.tracker import YoloTracker
from src.state_machine import StateMachine
from src.draw import draw_zone_status, draw_hud


st.set_page_config(page_title="AI Employee Monitor", layout="wide", initial_sidebar_state="expanded")
st.title("🧠 AI Employee Monitoring System (YOLO + OpenCV)")
st.caption("ارفع صورة/فيديو أو التقط صورة بكاميرا الهاتف للكشف الحقيقي عن الحالات: WORKING / ABSENT / PHONE_USAGE")

# تحميل الإعدادات
with open("config.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

# تحميل النموذج وآلة الحالة مرة واحدة
@st.cache_resource(show_spinner="⏳ جاري تحميل نموذج YOLOv8...")
def load_engine():
    zones = load_zones(config)
    tracker = YoloTracker(config)
    sm = StateMachine(zones, config)
    return tracker, sm

tracker, sm = load_engine()

mode = st.radio(
    "اختر طريقة الإدخال:",
    ["📸 التقاط صورة بالكاميرا", "🎬 رفع فيديو", "🖼️ رفع صورة"],
    horizontal=True,
)

show_phone_box = bool(config["display"].get("show_phone_box", True))
show_hud = bool(config["display"].get("show_hud", True))


def process_frame(frame_bgr, elapsed=0.0):
    dets = tracker.track(frame_bgr)
    statuses = sm.update(dets, frame_w=frame_bgr.shape[1], frame_h=frame_bgr.shape[0])
    for s in statuses:
        draw_zone_status(frame_bgr, s, show_phone_box=show_phone_box)
    if show_hud:
        draw_hud(frame_bgr, statuses, elapsed)
    return frame_bgr, statuses


# 1) التقاط صورة بكاميرا الهاتف
if mode == "📸 التقاط صورة بالكاميرا":
    img_file = st.camera_input("وجّه الكاميرا نحو المكتب ثم اضغط تصوير")
    if img_file is not None:
        file_bytes = np.asarray(bytearray(img_file.read()), dtype=np.uint8)
        frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        with st.spinner("🔍 جاري تحليل الصورة بـ YOLOv8..."):
            annotated, statuses = process_frame(frame)

        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
        st.subheader("📊 حالة الموظفين")
        st.table([{"المعرف": s.name, "الحالة": s.state.value} for s in statuses])

# 2) رفع صورة
elif mode == "🖼️ رفع صورة":
    img_file = st.file_uploader("اختر صورة (JPG / PNG)", type=["jpg", "jpeg", "png"])
    if img_file is not None:
        file_bytes = np.asarray(bytearray(img_file.read()), dtype=np.uint8)
        frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        with st.spinner("🔍 جاري تحليل الصورة..."):
            annotated, statuses = process_frame(frame)

        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
        st.subheader("📊 حالة الموظفين")
        st.table([{"المعرف": s.name, "الحالة": s.state.value} for s in statuses])

# 3) رفع فيديو
else:
    video_file = st.file_uploader("اختر فيديو (MP4 / AVI / MOV)", type=["mp4", "avi", "mov"])
    if video_file is not None:
        tmp_path = None
        try:
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            tfile.write(video_file.read())
            tfile.close()
            tmp_path = tfile.name

            cap = cv2.VideoCapture(tmp_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            out_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
            writer = cv2.VideoWriter(
                out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
            )

            frame_placeholder = st.empty()
            progress = st.progress(0)
            status_box = st.empty()

            frame_idx = 0
            start = time.time()
            # معالجة كل ثاني إطار للسرعة على السيرفر المجاني
            step = 2

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_idx % step == 0:
                    elapsed = frame_idx / fps
                    annotated, statuses = process_frame(frame, elapsed=elapsed)
                    writer.write(annotated)

                    if frame_idx % (step * 5) == 0:
                        frame_placeholder.image(
                            cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                            channels="RGB",
                            use_container_width=True,
                        )
                        status_box.table(
                            [{"المعرف": s.name, "الحالة": s.state.value} for s in statuses]
                        )
                        if total_frames > 0:
                            progress.progress(min(frame_idx / total_frames, 1.0))

                frame_idx += 1

            cap.release()
            writer.release()
            progress.progress(1.0)
            st.success(f"✅ تم التحليل بنجاح في {time.time() - start:.1f} ثانية")

            with open(out_path, "rb") as vf:
                st.download_button(
                    "⬇️ تحميل الفيديو بعد التحليل",
                    vf.read(),
                    file_name="annotated_output.mp4",
                    mime="video/mp4",
                )

            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)
            if os.path.exists(out_path):
                os.unlink(out_path)
        except Exception as e:
            st.error(f"حدث خطأ أثناء معالجة الفيديو: {e}")