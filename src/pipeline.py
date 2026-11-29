import argparse
from collections import Counter, deque
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from ultralytics import YOLO

from skeleton import clean_track, extract_foot_points, normalize_seq
from models import MOTION_CLASSES, MotionCNN1D, MotionGRU, GaitIDNet
from kinematics import GroundAnalytics

# Define who is allowed inside restricted zones
AUTHORIZED_PEOPLE = {"Person_1"}

COCO_EDGES = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),   # shoulders & arms
    (5, 11), (6, 12), (11, 12),                # torso
    (11, 13), (13, 15), (12, 14), (14, 16),    # legs
    (0, 5), (0, 6),                            # head-to-shoulders
]

def draw_skeleton(frame, kp, conf_thr=0.3):
    for a, b in COCO_EDGES:
        if kp[a, 2] >= conf_thr and kp[b, 2] >= conf_thr:
            pt1 = (int(kp[a, 0]), int(kp[a, 1]))
            pt2 = (int(kp[b, 0]), int(kp[b, 1]))
            cv2.line(frame, pt1, pt2, (255, 255, 0), 2)
    for j in range(17):
        if kp[j, 2] >= conf_thr:
            cv2.circle(frame, (int(kp[j, 0]), int(kp[j, 1])), 4, (0, 255, 0), -1)
class SurveillancePipeline:
    def __init__(
        self,
        motion_ckpt: str,
        gait_ckpt: str,
        gallery_ckpt: str,
        homography_json: str,
        zones_json: str,
        yolo_weights: str = "yolov8s-pose.pt",
        motion_arch: str = "cnn",
        gait_threshold: float = 0.55,
        fps: float = 30.0,
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.yolo = YOLO(yolo_weights)

        # Load MotionNet
        self.motion_net = MotionGRU() if motion_arch == "gru" else MotionCNN1D()
        self.motion_net.load_state_dict(torch.load(motion_ckpt, map_location=self.device))
        self.motion_net.to(self.device).eval()

        # Load GaitID + Gallery
        self.gait_net = GaitIDNet()
        self.gait_net.load_state_dict(torch.load(gait_ckpt, map_location=self.device))
        self.gait_net.to(self.device).eval()
        self.gallery = {
            k: v.to(self.device) for k, v in torch.load(gallery_ckpt, map_location=self.device).items()
        }
        self.gait_threshold = gait_threshold

        self.analytics = GroundAnalytics(homography_json, zones_json, fps=fps)
        self.kpt_buf = {}         # tid -> deque of (17, 3)
        self.box_buf = {}         # tid -> deque of (4,)
        self.motion_votes = {}    # tid -> deque of str
        self.id_votes = {}        # tid -> deque of (str, float)
        self.trails = {}          # tid -> deque of (int_x, int_y)

    @torch.no_grad()
    def _predict_motion(self, kpts_arr: np.ndarray) -> str:
        xy = clean_track(kpts_arr[-30:])
        if np.isnan(xy).mean() >= 0.1:
            return "unknown"
        w = normalize_seq(np.nan_to_num(xy, nan=0.0))
        x = torch.from_numpy(w[None]).to(self.device)
        idx = int(self.motion_net(x).argmax(dim=1).item())
        return MOTION_CLASSES[idx]

    @torch.no_grad()
    def _predict_identity(self, kpts_arr: np.ndarray):
        xy = clean_track(kpts_arr[-64:])
        if np.isnan(xy).mean() >= 0.1 or not self.gallery:
            return "Unknown", 0.0
        w = normalize_seq(np.nan_to_num(xy, nan=0.0))
        x = torch.from_numpy(w[None]).to(self.device)
        emb = self.gait_net(x)[0]  # (64,)
        best_name, best_sim = "Unknown", -1.0
        for name, proto in self.gallery.items():
            sim = float(F.cosine_similarity(emb.unsqueeze(0), proto.unsqueeze(0)).item())
            if sim > best_sim:
                best_sim, best_name = sim, name
        if best_sim < self.gait_threshold:
            return "Unknown", best_sim
        return best_name, best_sim

    def run_video(self, video_path: str, out_dir: str = "outputs", imgsz: int = 960):
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        stem = Path(video_path).stem
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        W, H = int(cap.get(3)), int(cap.get(4))
        self.analytics.fps = fps

        out_mp4 = str(Path(out_dir) / f"{stem}_annotated.mp4")
        writer = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

        logs = []
        bg_frame = None
        fi = 0

        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            if bg_frame is None:
                bg_frame = frame.copy()

            res = self.yolo.track(
                frame, persist=True, tracker="bytetrack.yaml",
                imgsz=imgsz, conf=0.25, verbose=False
            )[0]

            # Draw restricted zones
            for z in self.analytics.zones:
                cv2.polylines(frame, [z["poly"]], True, (0, 0, 255), 2)
                cv2.putText(frame, z["name"], tuple(z["poly"][0]),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            if res.boxes is not None and res.boxes.id is not None:
                ids = res.boxes.id.int().cpu().numpy()
                boxes = res.boxes.xyxy.cpu().numpy()
                kpts = res.keypoints.data.cpu().numpy()

                for tid, box, kp in zip(ids, boxes, kpts):
                    tid = int(tid)
                    kb = self.kpt_buf.setdefault(tid, deque(maxlen=64))
                    bb = self.box_buf.setdefault(tid, deque(maxlen=64))
                    kb.append(kp)
                    bb.append(box)

                    # Motion inference every 5 frames once 30 frames exist
                    mv = self.motion_votes.setdefault(tid, deque(maxlen=5))
                    if len(kb) >= 30 and (fi % 5 == 0 or not mv):
                        mv.append(self._predict_motion(np.array(kb)))
                    action = Counter(mv).most_common(1)[0][0] if mv else "collecting..."

                    # GaitID inference every 8 frames once 64 frames exist
                    iv = self.id_votes.setdefault(tid, deque(maxlen=7))
                    if len(kb) >= 64 and (fi % 8 == 0 or not iv):
                        iv.append(self._predict_identity(np.array(kb)))
                    if iv:
                        ident = Counter([x[0] for x in iv]).most_common(1)[0][0]
                        sim = float(np.mean([x[1] for x in iv if x[0] == ident]))
                    else:
                        ident, sim = "Scanning...", 0.0

                    # Kinematics + Zone check using foot midpoint
                    foot_px = extract_foot_points(kp[None], box[None])[0]
                    kin = self.analytics.update(tid, fi, foot_px, action)

                    # Intrusion flag
                    intruder = bool(kin["in_zones"]) and (ident not in AUTHORIZED_PEOPLE)
                    color = (0, 0, 255) if (intruder or action == "fall") else (0, 220, 0)

                    # Draw skeleton + bbox + foot point + trail
                    draw_skeleton(frame, kp)
                    x1, y1, x2, y2 = map(int, box)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    fx, fy = int(foot_px[0]), int(foot_px[1])
                    cv2.circle(frame, (fx, fy), 5, (0, 255, 255), -1)

                    tr = self.trails.setdefault(tid, deque(maxlen=40))
                    tr.append((fx, fy))
                    if len(tr) > 1:
                        cv2.polylines(frame, [np.array(tr, np.int32)], False, color, 2)

                    # 2-line stacked label clamped inside frame width (never clips off-screen)
                    tx = max(8, min(x1, W - 260))
                    ty = max(40, y1 - 8)
                    line1 = f"#{tid} {ident} ({sim:.2f})"
                    line2 = f"{action} | {kin['speed_mps']} m/s"
                    if intruder:
                        line2 += " [INTRUSION!]"
                    elif kin["in_zones"]:
                        line2 += " [AUTHORIZED]"
                    if kin["loitering"]:
                        line2 += " [LOITER]"

                    cv2.putText(frame, line1, (tx, ty - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2)
                    cv2.putText(frame, line2, (tx, ty),      cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 2)

                    # Top-left global alert banner (like your reference image)
                    if intruder:
                        cv2.putText(frame, "INTRUSION DETECTED (UNAUTHORIZED)", (15, 35),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)
                    if action == "fall":
                        cv2.putText(frame, "FALL DETECTED!", (15, 68),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)

                    logs.append({
                        "frame": fi, "time_s": round(fi / fps, 2), "track_id": tid,
                        "identity": ident, "sim": round(sim, 3), "action": action,
                        "x_m": kin["x_m"], "y_m": kin["y_m"], "speed_mps": kin["speed_mps"],
                        "zones": "|".join(kin["in_zones"]), "intrusion": intruder,
                        "loitering": kin["loitering"],
                    })

            writer.write(frame)
            fi += 1

        cap.release()
        writer.release()

        pd.DataFrame(logs).to_csv(Path(out_dir) / f"{stem}_events.csv", index=False)
        if bg_frame is not None:
            self.analytics.save_heatmap(bg_frame, str(Path(out_dir) / f"{stem}_heatmap.png"))
        print(f"Done! Saved video, CSV, and heatmap in {out_dir}/")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--motion", default="weights/motion_best.pt")
    p.add_argument("--gait", default="weights/gait_id.pt")
    p.add_argument("--gallery", default="weights/gallery.pt")
    p.add_argument("--homography", default="configs/homography.json")
    p.add_argument("--zones", default="configs/zones.json")
    p.add_argument("--arch", default="cnn", choices=["cnn", "gru"])
    args = p.parse_args()

    pipe = SurveillancePipeline(
        motion_ckpt=args.motion, gait_ckpt=args.gait, gallery_ckpt=args.gallery,
        homography_json=args.homography, zones_json=args.zones, motion_arch=args.arch
    )
    pipe.run_video(args.video)