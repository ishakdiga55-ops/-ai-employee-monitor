import argparse
import cv2
import yaml


def main():
    parser = argparse.ArgumentParser(description="Draw desk zones interactively")
    parser.add_argument("--source", default="0", help="Camera index or video path")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--desks", type=int, default=6)
    args = parser.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("Cannot read source frame")

    h, w = frame.shape[:2]
    current_pts = []
    boxes = []

    def mouse_cb(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            current_pts.append((x, y))
            if len(current_pts) == 2:
                x1, y1 = current_pts[0]
                x2, y2 = current_pts[1]
                boxes.append((min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)))
                current_pts.clear()

    win = "Draw zones (2 clicks per desk, q to finish)"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, mouse_cb)

    while True:
        display = frame.copy()
        for idx, (x1, y1, x2, y2) in enumerate(boxes, start=1):
            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 220, 0), 2)
            cv2.putText(
                display,
                f"ID {idx}",
                (x1 + 5, y1 + 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 220, 0),
                2,
            )
        if len(current_pts) == 1:
            cv2.circle(display, current_pts[0], 5, (0, 0, 255), -1)
        cv2.imshow(win, display)
        if cv2.waitKey(20) & 0xFF == ord("q"):
            break

    cv2.destroyAllWindows()

    if not boxes:
        print("No boxes selected.")
        return

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    desks = []
    for idx, (x1, y1, x2, y2) in enumerate(boxes[: args.desks], start=1):
        desks.append(
            {
                "id": idx,
                "name": f"ID {idx}",
                "box": [
                    round(x1 / w, 4),
                    round(y1 / h, 4),
                    round(x2 / w, 4),
                    round(y2 / h, 4),
                ],
            }
        )

    cfg["desks"] = desks
    with open(args.config, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)

    print(f"Saved {len(desks)} zones to {args.config}")


if __name__ == "__main__":
    main()