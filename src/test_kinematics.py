import sys, numpy as np
from skeleton import extract_foot_points
from kinematics import GroundAnalytics

npz_path = sys.argv[1]  # e.g. data/keypoints/SANdvjao.npz
d = np.load(npz_path)
ga = GroundAnalytics("configs/homography.json", "configs/zones.json", fps=float(d["fps"]))

# Pick longest track
tids, counts = np.unique(d["track_id"], return_counts=True)
main_tid = int(tids[np.argmax(counts)])
m = d["track_id"] == main_tid
o = np.argsort(d["frame"][m])

frames = d["frame"][m][o]
boxes = d["box"][m][o]
kpts = d["kpts"][m][o]
feet = extract_foot_points(kpts, boxes)

speeds, zone_hits = [], 0
for fi, fp in zip(frames, feet):
    res = ga.update(main_tid, int(fi), fp, action_label="walk")
    if res["speed_mps"] > 0:
        speeds.append(res["speed_mps"])
    if res["in_zones"]:
        zone_hits += 1

print(f"Track #{main_tid}: {len(frames)} frames | avg speed = {np.mean(speeds):.2f} m/s | max = {np.max(speeds):.2f} m/s | zone frames = {zone_hits}")