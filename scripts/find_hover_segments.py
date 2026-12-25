from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def shifts_of(seq: Path, width: int = 960) -> list[tuple[float, float]]:
    frames = sorted(seq.glob("*.jpg"))
    prev = None
    out = []
    for f in frames:
        img = cv2.imread(str(f))
        h, w = img.shape[:2]
        img = cv2.resize(img, (width, round(h * width / w)))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev is not None:
            (dx, dy), _ = cv2.phaseCorrelate(prev, gray)
            out.append((dx * w / width, dy * w / width))
        prev = gray
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data/VisDrone2019-MOT-val")
    parser.add_argument("--max-shift", type=float, default=1.0, help="相邻帧偏移超过该像素数视为镜头移动")
    parser.add_argument("--min-length", type=int, default=150, help="最短悬停区间长度（帧）")
    args = parser.parse_args()
    for seq in sorted((Path(args.root) / "sequences").iterdir()):
        if not seq.is_dir():
            continue
        shifts = shifts_of(seq)
        moving = [i + 1 for i, (dx, dy) in enumerate(shifts) if abs(dx) > args.max_shift or abs(dy) > args.max_shift]
        # 找出相邻移动帧之间的静止区间
        segments = []
        start = 0
        for m in moving + [len(shifts) + 1]:
            if m - start >= args.min_length:
                segments.append((start, m))  # 帧序号区间 [start, m)
            start = m + 1
        total = sum(np.hypot(dx, dy) for dx, dy in shifts)
        print(f"{seq.name}: {len(shifts) + 1} 帧, 移动帧数 {len(moving)}, 累计偏移 {total:.0f} 像素, 悬停区间 {segments}")


if __name__ == "__main__":
    main()
