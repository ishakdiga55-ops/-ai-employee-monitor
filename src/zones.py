from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class DeskZone:
    desk_id: int
    name: str
    box_norm: Tuple[float, float, float, float]

    def to_pixels(self, width: int, height: int) -> Tuple[int, int, int, int]:
        x1, y1, x2, y2 = self.box_norm
        return (
            int(x1 * width),
            int(y1 * height),
            int(x2 * width),
            int(y2 * height),
        )


def load_zones(config: dict) -> List[DeskZone]:
    zones = []
    for item in config.get("desks", []):
        x1, y1, x2, y2 = item["box"]
        zones.append(
            DeskZone(
                desk_id=int(item["id"]),
                name=str(item.get("name", f"ID {item['id']}")),
                box_norm=(float(x1), float(y1), float(x2), float(y2)),
            )
        )
    return zones


def box_iou(box_a, box_b) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)

    union = area_a + area_b - inter_area
    return float(inter_area / union) if union > 0 else 0.0


def point_in_box(point, box) -> bool:
    px, py = point
    x1, y1, x2, y2 = box
    return x1 <= px <= x2 and y1 <= py <= y2


def box_center(box) -> Tuple[float, float]:
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0