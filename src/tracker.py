from dataclasses import dataclass
from typing import List
import numpy as np
from ultralytics import YOLO


@dataclass
class Detection:
    track_id: int
    cls_id: int
    conf: float
    box: tuple


class YoloTracker:
    def __init__(self, config: dict):
        model_cfg = config["model"]
        self.model = YOLO(model_cfg["weights"])
        self.conf_person = float(model_cfg.get("conf_person", 0.35))
        self.conf_phone = float(model_cfg.get("conf_phone", 0.30))
        self.iou = float(model_cfg.get("iou", 0.45))
        self.device = model_cfg.get("device", "cpu")
        self.tracker = model_cfg.get("tracker", "bytetrack.yaml")

        classes_cfg = config["classes"]
        self.person_cls = int(classes_cfg["person"])
        self.phone_cls = int(classes_cfg["cell_phone"])

    def track(self, frame: np.ndarray) -> List[Detection]:
        results = self.model.track(
            source=frame,
            persist=True,
            classes=[self.person_cls, self.phone_cls],
            conf=min(self.conf_person, self.conf_phone),
            iou=self.iou,
            device=self.device,
            tracker=self.tracker,
            verbose=False,
        )

        detections: List[Detection] = []
        if not results or results[0].boxes is None:
            return detections

        boxes = results[0].boxes
        xyxy = boxes.xyxy.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy()
        ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else None

        for i in range(len(xyxy)):
            cls_id = int(clss[i])
            conf = float(confs[i])

            if cls_id == self.person_cls and conf < self.conf_person:
                continue
            if cls_id == self.phone_cls and conf < self.conf_phone:
                continue

            track_id = int(ids[i]) if ids is not None else -(i + 1)
            detections.append(
                Detection(
                    track_id=track_id,
                    cls_id=cls_id,
                    conf=conf,
                    box=tuple(map(float, xyxy[i])),
                )
            )
        return detections