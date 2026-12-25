from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2

NAMES = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data/VisDrone2019-MOT-val")
    parser.add_argument("--out", default="data/frames")
    parser.add_argument("--frame", type=int, default=0, help="导出的帧序号（从 0 开始）")
    args = parser.parse_args()
    root = Path(args.root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for seq in sorted((root / "sequences").iterdir()):
        if not seq.is_dir():
            continue
        frames = sorted(seq.glob("*.jpg"))
        if not frames:
            continue
        first = cv2.imread(str(frames[0]))
        h, w = first.shape[:2]
        tracks = defaultdict(list)
        classes = defaultdict(int)
        frame_ids = set()
        with open(root / "annotations" / f"{seq.name}.txt", encoding="utf-8") as f:
            for row in csv.reader(f):
                if len(row) < 8:
                    continue
                frame_ids.add(int(row[0]))
                tracks[int(row[1])].append(int(row[0]))
                classes[int(row[7])] += 1
        durations = sorted(max(v) - min(v) + 1 for v in tracks.values())
        cls_desc = {NAMES[c - 1] if 1 <= c <= 10 else c: n for c, n in sorted(classes.items())}
        print(
            f"{seq.name}: {len(frames)} 帧, {w}x{h}, 标注帧号范围 {min(frame_ids)} 到 {max(frame_ids)}, 标注轨迹 {len(tracks)} 条, "
            f"轨迹长度中位数 {durations[len(durations) // 2] if durations else 0}, 每帧目标约 {sum(classes.values()) / max(len(frame_ids), 1):.0f}, 类别分布 {cls_desc}"
        )
        for fi in {args.frame, len(frames) // 2}:
            img = cv2.imread(str(frames[min(fi, len(frames) - 1)]))
            cv2.imwrite(str(out / f"{seq.name}_f{fi:05d}.jpg"), img)


if __name__ == "__main__":
    main()
