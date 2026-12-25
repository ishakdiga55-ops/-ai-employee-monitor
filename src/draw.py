import cv2
import numpy as np
from typing import List
from src.state_machine import ZoneStatus, EmployeeState


COLORS = {
    EmployeeState.WORKING: (60, 220, 60),
    EmployeeState.ABSENT: (40, 40, 230),
    EmployeeState.PHONE_USAGE: (30, 60, 240),
}
PHONE_COLOR = (0, 235, 255)
HUD_BG = (15, 15, 15)
HUD_TEXT = (235, 235, 235)


def draw_zone_status(frame: np.ndarray, status: ZoneStatus, show_phone_box: bool = True):
    color = COLORS.get(status.state, (200, 200, 200))
    x1, y1, x2, y2 = status.box_px

    thickness = 3 if status.state == EmployeeState.WORKING else 2
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

    label = f"{status.name} - {status.state.value}"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)

    text_y = max(y1 - 8, th + 8)
    cv2.rectangle(frame, (x1, text_y - th - 6), (x1 + tw + 8, text_y + 4), color, -1)
    cv2.putText(
        frame,
        label,
        (x1 + 4, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    if show_phone_box and status.phone_box_px is not None:
        px1, py1, px2, py2 = status.phone_box_px
        cv2.rectangle(frame, (px1, py1), (px2, py2), PHONE_COLOR, 2)
        cv2.putText(
            frame,
            "PHONE",
            (px1, max(py1 - 5, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            PHONE_COLOR,
            1,
            cv2.LINE_AA,
        )


def draw_hud(frame: np.ndarray, statuses: List[ZoneStatus], elapsed_sec: float):
    panel_w = 265
    line_h = 22
    header_h = 58
    panel_h = header_h + len(statuses) * line_h + 30

    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), HUD_BG, -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    cv2.putText(
        frame,
        "AI EMPLOYEE MONITORING",
        (20, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        HUD_TEXT,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"t = {elapsed_sec:06.1f}s",
        (20, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (180, 180, 180),
        1,
        cv2.LINE_AA,
    )

    y = 76
    working = 0
    alerts = 0
    for st in statuses:
        if st.state == EmployeeState.WORKING:
            working += 1
        else:
            alerts += 1

        color = COLORS.get(st.state, (200, 200, 200))
        cv2.circle(frame, (24, y - 5), 4, color, -1)
        cv2.putText(
            frame,
            f"{st.name} - {st.state.value}",
            (36, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            color,
            1,
            cv2.LINE_AA,
        )
        y += line_h

    cv2.putText(
        frame,
        f"Working: {working}  Alerts: {alerts}",
        (20, y + 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        HUD_TEXT,
        1,
        cv2.LINE_AA,
    )