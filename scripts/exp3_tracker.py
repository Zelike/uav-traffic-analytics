from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config  # noqa: E402
from src.pipeline import run_pipeline  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="实验三：跟踪算法对比")
    parser.add_argument("--config", required=True)
    parser.add_argument("--video", default=None)
    parser.add_argument("--trackers", nargs="+", default=["bytetrack.yaml", "botsort.yaml"])
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--manual", default="", help="人工核对值，例如 L1:north->south:12,L1:south->north:7")
    parser.add_argument("--out", default="outputs/exp3_tracker.json")
    args = parser.parse_args()

    manual = {}
    for item in filter(None, args.manual.split(",")):
        line, direction, count = item.split(":")
        manual[f"{line}|{direction}"] = int(count)

    base_cfg = load_config(args.config)
    out_path = Path(args.out)
    results = {"video": args.video or base_cfg.get("video"), "trackers": {}}
    for tracker in args.trackers:
        cfg = copy.deepcopy(base_cfg)
        cfg["tracker"] = tracker
        out_dir = out_path.parent / "exp3" / Path(tracker).stem
        stats = run_pipeline(cfg, args.video or base_cfg["video"], out_dir, max_frames=args.max_frames, save_video=False)
        counts = {f"{line['name']}|{d}": n for line in stats["events"]["lines"] for d, n in line["counts"].items()}
        row = {"counts": counts, "frames": stats["frames"], "speed": stats["speed"], "flow": stats["events"]["flow"]["flows"]}
        if manual:
            errors = {}
            for key, n in counts.items():
                if key in manual:
                    errors[key] = n - manual[key]
            row["errors"] = errors
        results["trackers"][tracker] = row
        print(f"{tracker}: {counts}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"结果已写入 {out_path}")


if __name__ == "__main__":
    main()
