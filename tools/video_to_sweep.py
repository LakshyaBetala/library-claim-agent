"""Turn a phone video into a sweep directory the batch pipeline can run on.

  .venv/Scripts/python tools/video_to_sweep.py room.mp4 --country IN
  .venv/Scripts/python -m pipeline.sweep sweeps/<id>

For testing the measurement and pricing path on real footage, and for re-running a sweep
recorded on a phone. The live agent is not involved, so there are no voice corrections.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--country", default="IN")
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--max-width", type=int, default=1920)
    a = ap.parse_args()
    cap = cv2.VideoCapture(a.video)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    sid = "video-" + datetime.now().strftime("%Y%m%d-%H%M%S")
    out = ROOT / "sweeps" / sid
    (out / "frames").mkdir(parents=True)
    step, i, n = max(1, round(src_fps / a.fps)), 0, 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if i % step == 0:
            if img.shape[1] > a.max_width:
                s = a.max_width / img.shape[1]
                img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(out / "frames" / f"f_{int(i / src_fps * 1000):07d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            n += 1
        i += 1
    from pipeline.pricing import CURRENCY
    session = {"id": sid, "captured_at": datetime.now().astimezone().isoformat(timespec="seconds"),
               "device": f"video file {Path(a.video).name}", "duration_s": round(i / src_fps),
               "country": a.country, "currency": CURRENCY.get(a.country, ""), "corrections": [], "transcript": []}
    (out / "session.json").write_text(json.dumps(session, indent=1), encoding="utf-8")
    print(f"{out}  ({n} frames)")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT))
    main()
