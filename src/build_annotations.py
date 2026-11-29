import csv
from pathlib import Path
import cv2

RAW_DIR = Path("data/raw_videos")
OUT_CSV = Path("data/labels/annotations.csv")
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

def map_person(tag: str) -> str:
    if tag.upper().startswith("P") and tag[1:].isdigit():
        return f"Person_{tag[1:]}"
    if tag.lower().startswith("extra") and tag[5:].isdigit():
        return f"Extra_{tag[5:]}"
    return tag

rows = []
for vp in sorted(RAW_DIR.iterdir()):
    if vp.suffix.lower() not in {".mp4", ".mov", ".avi", ".mkv"}:
        continue
    if vp.name.startswith("TEST_"):
        continue  # skip final evaluation videos from training CSV

    parts = vp.stem.split("_")
    if len(parts) < 5 or not parts[0].upper().startswith("S"):
        print(f"[SKIP] Rename to match S1_P1_walk_front_3m.mp4 -> {vp.name}")
        continue

    cap = cv2.VideoCapture(str(vp))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()
    dur = round(n_frames / fps, 2)

    rows.append({
        "video_name": vp.name,
        "session": int(parts[0][1:]),
        "person_id": map_person(parts[1]),
        "action": parts[2].lower(),
        "angle": parts[3].lower(),
        "distance_m": int(parts[4].lower().rstrip("m")),
        "start_sec": 0.0,
        "end_sec": dur,
    })

with open(OUT_CSV, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=[
        "video_name", "session", "person_id", "action",
        "angle", "distance_m", "start_sec", "end_sec"
    ])
    writer.writeheader()
    writer.writerows(rows)

print(f"Wrote {len(rows)} rows to {OUT_CSV}")