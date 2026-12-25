import argparse
import os
import time
import cv2
import yaml

from src.zones import load_zones
from src.tracker import YoloTracker
from src.state_machine import StateMachine
from src.draw import draw_zone_status, draw_hud


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_source(source: str):
    return int(source) if source.isdigit() else source


def main():
    parser = argparse.ArgumentParser(description="AI Employee Monitoring System")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--source", default="0", help="0 for webcam or path to video file")
    parser.add_argument("--out", default="runs/annotated.mp4", help="Output video path")
    parser.add_argument("--show", action="store_true", help="Show live window")
    args = parser.parse_args()

    config = load_config(args.config)
    zones = load_zones(config)
    tracker = YoloTracker(config)
    state_machine = StateMachine(zones, config)

    cap = cv2.VideoCapture(resolve_source(args.source))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source: {args.source}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.out, fourcc, fps, (width, height))

    start_time = time.time()
    show_phone_box = bool(config["display"].get("show_phone_box", True))
    show_hud = bool(config["display"].get("show_hud", True))

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            elapsed = time.time() - start_time
            detections = tracker.track(frame)
            statuses = state_machine.update(
                detections, frame_w=frame.shape[1], frame_h=frame.shape[0]
            )

            for st in statuses:
                draw_zone_status(frame, st, show_phone_box=show_phone_box)

            if show_hud:
                draw_hud(frame, statuses, elapsed)

            if writer is not None:
                writer.write(frame)

            if args.show:
                cv2.imshow(config["display"].get("window_name", "AI Monitor"), frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

    print(f"[DONE] Output saved to: {args.out}")


if __name__ == "__main__":
    main()