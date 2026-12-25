from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ultralytics import YOLO  # noqa: E402

SETTINGS = {
    "full640": {"imgsz": 640, "tile": False},
    "full960": {"imgsz": 960, "tile": False},
    "full1280": {"imgsz": 1280, "tile": False},
    "full1920": {"imgsz": 1920, "tile": False},
    "tile640": {"imgsz": 640, "tile": True},
}


def main() -> None:
    parser = argparse.ArgumentParser(description="实验二：推理方式对比")
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--settings", nargs="+", default=["full640", "full1280", "full1920", "tile640"])
    parser.add_argument("--device", default=None, help="例如 cpu 或 0")
    parser.add_argument("--batch", type=int, default=1, help="验证批大小，计时建议为 1")
    parser.add_argument("--out", default="outputs/exp2_inference.json")
    args = parser.parse_args()

    results = {"model": args.model, "data": args.data, "device": args.device or "auto", "settings": []}
    for name in args.settings:
        if name not in SETTINGS:
            raise SystemExit(f"未知设置 {name}，可选 {list(SETTINGS)}")
        cfg = SETTINGS[name]
        kw = {"data": args.data, "plots": False, "batch": args.batch, **cfg}
        if args.device:
            kw["device"] = args.device
        metrics = YOLO(args.model).val(**kw)
        row = {
            "name": name,
            "imgsz": cfg["imgsz"],
            "tile": cfg["tile"],
            "map50": round(float(metrics.box.map50), 4),
            "map50_95": round(float(metrics.box.map), 4),
            "speed_ms_per_image": {k: round(float(v), 2) for k, v in metrics.speed.items()},
            "total_ms_per_image": round(sum(float(v) for v in metrics.speed.values()), 2),
        }
        results["settings"].append(row)
        print(f"{name}: mAP50 {row['map50']:.4f}  mAP50-95 {row['map50_95']:.4f}  {row['total_ms_per_image']:.1f} ms/帧")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"结果已写入 {out}")


if __name__ == "__main__":
    main()
