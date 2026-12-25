from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import SceneGeometry, load_config, resolve_path  # noqa: E402
from src.events.flow import FlowAnalyzer  # noqa: E402
from src.events.geometry import point_in_polygon  # noqa: E402
from src.events.line_counter import LineCounter  # noqa: E402
from src.pipeline import probe_video  # noqa: E402

# MOT 标注类别（1 到 10）减 1 后与 VisDrone 的 YOLO 编号一致


def main() -> None:
    parser = argparse.ArgumentParser(description="用真值轨迹计算越线计数")
    parser.add_argument("--config", required=True)
    parser.add_argument("--root", default="data/VisDrone2019-MOT-val")
    parser.add_argument("--seq", default="uav0000305_00000_v")
    parser.add_argument("--start", type=int, default=0, help="片段起始帧序号（从 0 开始）")
    parser.add_argument("--end", type=int, default=None, help="片段结束帧序号（不含）")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    video = resolve_path(cfg, cfg["video"])
    fps, width, height, _ = probe_video(video)
    with open(Path(args.root) / "annotations" / f"{args.seq}.txt", encoding="utf-8") as f:
        rows = [r for r in csv.reader(f) if len(r) >= 8]
    first_frame = min(int(r[0]) for r in rows)
    # 标注坐标基于原始分辨率，需要换算到演示视频的分辨率
    import cv2

    orig = cv2.imread(str(next((Path(args.root) / "sequences" / args.seq).glob("*.jpg"))))
    sx, sy = width / orig.shape[1], height / orig.shape[0]
    end = args.end if args.end is not None else 10**9
    classes = set(int(c) for c in cfg["classes"])
    tracks = defaultdict(list)
    for r in rows:
        frame = int(r[0]) - first_frame - args.start
        if frame < 0 or frame >= end:
            continue
        cls = int(r[7]) - 1
        if cls not in classes:
            continue
        x, y, w, h = map(float, r[2:6])
        tracks[int(r[1])].append((frame, cls, (x + w / 2) * sx, (y + h) * sy))

    counters = [
        LineCounter(
            ln["name"],
            (ln["points"][0][0] * width, ln["points"][0][1] * height),
            (ln["points"][1][0] * width, ln["points"][1][1] * height),
            ln["pos"],
            ln["neg"],
            int(cfg["min_track_frames"]),
            float(cfg["unlock_dist"]),
        )
        for ln in cfg["lines"]
    ]
    geometry = SceneGeometry.from_config(cfg, width, height)
    flow = FlowAnalyzer(geometry.entries, geometry.exits, fps)
    for tid, pts in tracks.items():
        for frame, cls, x, y in sorted(pts):
            for c in counters:
                c.update(frame, fps, tid, cls, (x, y))
            in_zones = [z.name for z in geometry.zones if point_in_polygon((x, y), z.points)]
            flow.update(frame, tid, cls, in_zones)
    result = {
        "video": str(video),
        "frames": [args.start, end],
        "gt_tracks": len(tracks),
        "lines": [c.summary() for c in counters],
        "flow": flow.summary(),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
