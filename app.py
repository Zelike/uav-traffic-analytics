from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import load_config  # noqa: E402
from src.pipeline import run_pipeline  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="无人机视角道路交通流量分析系统（命令行入口）")
    parser.add_argument("--config", required=True, help="YAML 配置文件路径")
    parser.add_argument("--video", help="视频路径，不填则使用配置文件中的 video")
    parser.add_argument("--out", help="输出目录，默认为 outputs 下以视频文件名命名的目录")
    parser.add_argument("--max-frames", type=int, help="只处理前 N 帧，用于快速测试")
    parser.add_argument("--no-video", action="store_true", help="不写出结果视频")
    parser.add_argument("--quiet", action="store_true", help="不打印进度")
    args = parser.parse_args()

    cfg = load_config(args.config)
    root = Path(__file__).resolve().parent
    video = Path(args.video) if args.video else Path(cfg["video"])
    if not video.is_absolute():
        video = root / video
    out = Path(args.out) if args.out else root / "outputs" / video.stem

    def progress(n, total):
        if not args.quiet:
            print(f"已处理 {n} 帧" + (f" / {total}" if total > 0 else ""), flush=True)

    stats = run_pipeline(cfg, video, out, max_frames=args.max_frames, save_video=not args.no_video, progress=progress)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"结果已写入 {out}")


if __name__ == "__main__":
    main()
