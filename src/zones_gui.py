import json
import sys
import cv2
import numpy as np
from pathlib import Path


def draw_zones(video_path: str, out_json: str = "configs/zones.json"):
    cap = cv2.VideoCapture(video_path)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Cannot read video: {video_path}")

    zones = []
    current = []

    def redraw():
        vis = frame.copy()
        for z in zones:
            pts = np.array(z["polygon"], np.int32)
            cv2.polylines(vis, [pts], True, (0, 0, 255), 2)
            cv2.putText(vis, z["name"], tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        if len(current) > 0:
            pts = np.array(current, np.int32)
            cv2.polylines(vis, [pts], False, (0, 255, 255), 2)
            for p in current:
                cv2.circle(vis, tuple(p), 4, (0, 255, 255), -1)
        return vis

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            current.append([x, y])
            cv2.imshow(win, redraw())

    win = "L-Click: add vertex | 'n': finish zone | 'r': reset current | 's': save & quit"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    cv2.imshow(win, frame)

    while True:
        k = cv2.waitKey(20) & 0xFF
        if k == ord("n") and len(current) >= 3:
            name = input(f"Zone #{len(zones)+1} name (e.g. Restricted_Server): ").strip() or f"Zone_{len(zones)+1}"
            zones.append({"name": name, "polygon": current.copy()})
            current.clear()
            cv2.imshow(win, redraw())
        elif k == ord("r"):
            current.clear()
            cv2.imshow(win, redraw())
        elif k == ord("s"):
            break

    cv2.destroyAllWindows()
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump({"zones": zones}, f, indent=2)
    print(f"Saved {len(zones)} zone(s) to {out_json}")


if __name__ == "__main__":
    vid = sys.argv[1] if len(sys.argv) > 1 else "data/raw_videos/test.mp4"
    draw_zones(vid)