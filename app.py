import cv2
import streamlit as st
import yaml
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration

from src.zones import load_zones
from src.tracker import YoloTracker
from src.state_machine import StateMachine
from src.draw import draw_zone_status, draw_hud

st.set_page_config(page_title="AI Live Camera Monitor", layout="wide")
st.title("📷 AI Employee Monitoring — كاميرا مباشرة مستمرة (YOLOv8)")

with open("config.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

@st.cache_resource(show_spinner="⏳ تحميل نموذج YOLOv8...")
def load_tracker():
    return YoloTracker(config)

tracker = load_tracker()

mode = st.radio(
    "وضع التشغيل:",
    ["🎯 تتبع حر تلقائي (مناسب لأي كاميرا/مكان)", "🏢 مكاتب ثابتة (6 ID)"],
    horizontal=True,
)
office_mode = mode.startswith("🏢")

RTC_CONFIG = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)

class LiveYoloProcessor(VideoProcessorBase):
    def __init__(self, use_office_mode: bool):
        self.person_cls = int(config["classes"]["person"])
        self.phone_cls = int(config["classes"]["cell_phone"])
        self.office_mode = use_office_mode
        self.state_machine = (
            StateMachine(load_zones(config), config) if use_office_mode else None
        )

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        h, w = img.shape[:2]
        dets = tracker.track(img)

        persons = [d for d in dets if d.cls_id == self.person_cls]
        phones = [d for d in dets if d.cls_id == self.phone_cls]

        if self.office_mode and self.state_machine is not None:
            statuses = self.state_machine.update(dets, frame_w=w, frame_h=h)
            for s in statuses:
                draw_zone_status(img, s, show_phone_box=True)
            draw_hud(img, statuses, 0.0)
        else:
            persons.sort(key=lambda d: d.box[0])
            for idx, p in enumerate(persons[:8]):
                name = f"ID {idx+1}"
                px1, py1, px2, py2 = map(int, p.box)

                matched_phone = None
                for ph in phones:
                    pcx = (ph.box[0] + ph.box[2]) / 2
                    pcy = (ph.box[1] + ph.box[3]) / 2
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

st.markdown("### 🎥 البث المباشر للكاميرا + التحليل الفوري")

def make_processor():
    return LiveYoloProcessor(office_mode)

webrtc_streamer(
    key=f"live-yolo-monitor-{'office' if office_mode else 'auto'}",
    mode="sendrecv",
    video_processor_factory=make_processor,
    rtc_configuration=RTC_CONFIG,
    media_stream_constraints={"video": True, "audio": False},
)

st.info(
    "💡 إذا لم تعمل الكاميرا المباشرة على شبكة هاتف ضعيفة، استخدم صفحة "
    "GitHub Pages (`index.html`) لأنها تشغل الذكاء الاصطناعي مباشرة داخل المتصفح."
)
