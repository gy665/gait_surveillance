import json
import sys
import cv2
import numpy as np
from pathlib import Path


def calibrate_homography(video_path: str, out_json: str = "configs/homography.json"):
    cap = cv2.VideoCapture(video_path)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Cannot read video: {video_path}")

    pts_px = []
    clone = frame.copy()

    def on_click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts_px) < 4:
            pts_px.append([x, y])
            cv2.circle(clone, (x, y), 6, (0, 255, 0), -1)
            cv2.putText(clone, f"P{len(pts_px)}", (x + 8, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("Click 4 floor points (press any key when done)", clone)

    win = "Click 4 floor points (press any key when done)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_click)
    cv2.imshow(win, clone)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    if len(pts_px) != 4:
        raise ValueError(f"Need exactly 4 points, got {len(pts_px)}")

    pts_m = []
    print("\nEnter real-world ground coordinates (in meters) for each clicked point:")
    for i, (px, py) in enumerate(pts_px, 1):
        val = input(f"  P{i} (pixel {px},{py}) -> X_meters,Y_meters (e.g. 0,0 or 3.5,2.0): ")
        xm, ym = map(float, val.strip().split(","))
        pts_m.append([xm, ym])

    H, _ = cv2.findHomography(np.array(pts_px, np.float32), np.array(pts_m, np.float32))
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump({"pts_px": pts_px, "pts_m": pts_m, "H": H.tolist()}, f, indent=2)
    print(f"Saved homography to {out_json}")


if __name__ == "__main__":
    vid = sys.argv[1] if len(sys.argv) > 1 else "data/raw_videos/test.mp4"
    calibrate_homography(vid)