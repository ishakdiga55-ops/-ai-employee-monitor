from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple
import time
from src.tracker import Detection
from src.zones import DeskZone, box_iou, point_in_box


class EmployeeState(str, Enum):
    WORKING = "WORKING"
    ABSENT = "ABSENT"
    PHONE_USAGE = "PHONE_USAGE"


@dataclass
class ZoneStatus:
    desk_id: int
    name: str
    state: EmployeeState
    box_px: Tuple[int, int, int, int]
    person_box_px: Optional[Tuple[int, int, int, int]] = None
    phone_box_px: Optional[Tuple[int, int, int, int]] = None
    last_seen: float = 0.0


class StateMachine:
    def __init__(self, zones: List[DeskZone], config: dict):
        thresholds = config["thresholds"]
        self.phone_min_seconds = float(thresholds["phone_min_seconds"])
        self.absent_after_seconds = float(thresholds["absent_after_seconds"])
        self.zone_match_iou = float(thresholds["zone_match_iou"])

        self.person_cls = int(config["classes"]["person"])
        self.phone_cls = int(config["classes"]["cell_phone"])

        self.zones = zones
        self.zone_last_seen: Dict[int, float] = {z.desk_id: 0.0 for z in zones}
        self.zone_phone_since: Dict[int, Optional[float]] = {z.desk_id: None for z in zones}
        self.zone_states: Dict[int, ZoneStatus] = {}

    @staticmethod
    def _phone_near_person(person_box, phone_box) -> bool:
        px1, py1, px2, py2 = person_box
        fx, fy = (phone_box[0] + phone_box[2]) / 2.0, (phone_box[1] + phone_box[3]) / 2.0

        inside = px1 <= fx <= px2 and py1 <= fy <= py2
        near = box_iou(person_box, phone_box) > 0.02
        upper_body = py1 - (py2 - py1) * 0.15 <= fy <= py1 + (py2 - py1) * 0.85
        return (inside or near) and upper_body

    def update(
        self,
        detections: List[Detection],
        frame_w: int,
        frame_h: int,
        now: Optional[float] = None,
    ) -> List[ZoneStatus]:
        if now is None:
            now = time.time()

        persons = [d for d in detections if d.cls_id == self.person_cls]
        phones = [d for d in detections if d.cls_id == self.phone_cls]

        statuses: List[ZoneStatus] = []

        for zone in self.zones:
            z_box = zone.to_pixels(frame_w, frame_h)

            best_person = None
            best_score = 0.0
            for p in persons:
                iou_score = box_iou(z_box, p.box)
                cx, cy = (p.box[0] + p.box[2]) / 2.0, (p.box[1] + p.box[3]) / 2.0
                center_in = point_in_box((cx, cy), z_box)
                score = iou_score + (0.35 if center_in else 0.0)
                if score > best_score:
                    best_score = score
                    best_person = p

            if best_person and (
                best_score >= self.zone_match_iou or best_score >= 0.35
            ):
                self.zone_last_seen[zone.desk_id] = now

                matched_phone = None
                for ph in phones:
                    if self._phone_near_person(best_person.box, ph.box):
                        matched_phone = ph
                        break

                if matched_phone:
                    if self.zone_phone_since[zone.desk_id] is None:
                        self.zone_phone_since[zone.desk_id] = now
                    duration = now - self.zone_phone_since[zone.desk_id]
                    state = (
                        EmployeeState.PHONE_USAGE
                        if duration >= self.phone_min_seconds
                        else EmployeeState.WORKING
                    )
                else:
                    self.zone_phone_since[zone.desk_id] = None
                    state = EmployeeState.WORKING

                statuses.append(
                    ZoneStatus(
                        desk_id=zone.desk_id,
                        name=zone.name,
                        state=state,
                        box_px=z_box,
                        person_box_px=tuple(map(int, best_person.box)),
                        phone_box_px=tuple(map(int, matched_phone.box)) if matched_phone else None,
                        last_seen=self.zone_last_seen[zone.desk_id],
                    )
                )
            else:
                self.zone_phone_since[zone.desk_id] = None
                statuses.append(
                    ZoneStatus(
                        desk_id=zone.desk_id,
                        name=zone.name,
                        state=EmployeeState.ABSENT,
                        box_px=z_box,
                        last_seen=self.zone_last_seen[zone.desk_id],
                    )
                )

        self.zone_states = {s.desk_id: s for s in statuses}
        return statuses