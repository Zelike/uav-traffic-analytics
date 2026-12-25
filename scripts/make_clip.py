from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import cv2


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq", required=True, help="片段目录（含 jpg 帧）")
    parser.add_argument("--out", required=True, help="输出 mp4 路径")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--start", type=int, default=0, help="起始帧序号")
    parser.add_argument("--end", type=int, default=None, help="结束帧序号（不含）")
    parser.add_argument("--width", type=int, default=None, help="输出宽度，按比例缩小")
    args = parser.parse_args()

    frames = sorted(Path(args.seq).glob("*.jpg"))[args.start : args.end]
    if not frames:
        raise SystemExit("没有找到图像帧")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.mp4")
    first = cv2.imread(str(frames[0]))
    h, w = first.shape[:2]
    if args.width and args.width < w:
        w, h = args.width, round(h * args.width / w)
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
    for f in frames:
        img = cv2.imread(str(f))
        if img.shape[1] != w:
            img = cv2.resize(img, (w, h))
        writer.write(img)
    writer.release()

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.visualizer.video import _ffmpeg_exe

    ffmpeg = _ffmpeg_exe()
    if ffmpeg:
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-crf", "20", "-preset", "veryfast", str(out)], check=True)
        tmp.unlink()
    else:
        tmp.replace(out)
    print(f"已生成 {out}，共 {len(frames)} 帧，{w}x{h}，帧率 {args.fps}")


if __name__ == "__main__":
    main()
