import json
import cv2
import numpy as np
import matplotlib.pyplot as plt
from collections import deque


class GroundAnalytics:
    def __init__(self, homography_json: str, zones_json: str, fps: float = 30.0, loiter_sec: float = 5.0):
        with open(homography_json) as f:
            self.H = np.array(json.load(f)["H"], dtype=np.float64)
        with open(zones_json) as f:
            self.zones = [
                {"name": z["name"], "poly": np.array(z["polygon"], dtype=np.int32)}
                for z in json.load(f)["zones"]
            ]
        self.fps = fps
        self.loiter_sec = loiter_sec
        self.pos_hist = {}       # tid -> deque of (frame_idx, xm, ym)
        self.speed_hist = {}     # tid -> deque of speed_mps
        self.zone_enter = {}     # (tid, zone_name) -> first frame inside
        self.all_feet_px = []    # for heatmap generation

    def pixel_to_meters(self, pt_px) -> np.ndarray:
        p = np.array([[[float(pt_px[0]), float(pt_px[1])]]], dtype=np.float64)
        out = cv2.perspectiveTransform(p, self.H)[0, 0]
        return out  # (x_m, y_m)

    def update(self, tid: int, frame_idx: int, foot_px: np.ndarray, action_label: str):
        self.all_feet_px.append(foot_px.copy())
        pos_m = self.pixel_to_meters(foot_px)

        hist = self.pos_hist.setdefault(tid, deque(maxlen=15))
        hist.append((frame_idx, pos_m[0], pos_m[1]))

        speed_mps, accel_mps2 = 0.0, 0.0
        if len(hist) >= 6:
            f0, x0, y0 = hist[0]
            f1, x1, y1 = hist[-1]
            dt = max((f1 - f0) / self.fps, 1e-3)
            speed_mps = float(np.hypot(x1 - x0, y1 - y0) / dt)

        sh = self.speed_hist.setdefault(tid, deque(maxlen=10))
        sh.append(speed_mps)
        if len(sh) >= 2:
            accel_mps2 = float((sh[-1] - sh[0]) / max(len(sh) / self.fps, 1e-3))

        # Check foot-in-polygon for all restricted zones
        in_zones = []
        loitering = False
        pt_tuple = (float(foot_px[0]), float(foot_px[1]))
        for z in self.zones:
            inside = cv2.pointPolygonTest(z["poly"], pt_tuple, False) >= 0
            key = (tid, z["name"])
            if inside:
                in_zones.append(z["name"])
                if key not in self.zone_enter:
                    self.zone_enter[key] = frame_idx
                dwell_sec = (frame_idx - self.zone_enter[key]) / self.fps
                if dwell_sec >= self.loiter_sec and (speed_mps < 0.5 or action_label == "idle"):
                    loitering = True
            else:
                self.zone_enter.pop(key, None)

        return {
            "x_m": round(float(pos_m[0]), 2),
            "y_m": round(float(pos_m[1]), 2),
            "speed_mps": round(speed_mps, 2),
            "accel_mps2": round(accel_mps2, 2),
            "in_zones": in_zones,
            "loitering": loitering,
        }

    def save_heatmap(self, bg_frame: np.ndarray, out_path: str):
        if not self.all_feet_px:
            return
        h, w = bg_frame.shape[:2]
        acc = np.zeros((h, w), dtype=np.float32)
        for x, y in self.all_feet_px:
            xi, yi = int(round(x)), int(round(y))
            if 0 <= xi < w and 0 <= yi < h:
                cv2.circle(acc, (xi, yi), 18, 1.0, -1)
        acc = cv2.GaussianBlur(acc, (51, 51), 0)
        acc_norm = (255 * acc / (acc.max() + 1e-6)).astype(np.uint8)
        heat = cv2.applyColorMap(acc_norm, cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(bg_frame, 0.55, heat, 0.45, 0)
        cv2.imwrite(out_path, overlay)