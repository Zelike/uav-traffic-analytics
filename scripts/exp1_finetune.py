from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.detector.class_mapping import COCO6_NAMES, COCO_TO_COCO6, VISDRONE_NAMES, VISDRONE_TO_COCO6  # noqa: E402
from src.detector.eval import make_remap_validator  # noqa: E402
from ultralytics import YOLO  # noqa: E402


def metrics_to_dict(metrics, names) -> dict:
    box = metrics.box
    per_class = {}
    for i, c in enumerate(metrics.box.ap_class_index):
        per_class[names[int(c)]] = {
            "precision": round(float(box.p[i]), 4),
            "recall": round(float(box.r[i]), 4),
            "map50": round(float(box.ap50[i]), 4),
            "map50_95": round(float(box.ap[i]), 4),
        }
    return {
        "map50": round(float(box.map50), 4),
        "map50_95": round(float(box.map), 4),
        "precision": round(float(box.mp), 4) if box.mp is not None else None,
        "recall": round(float(box.mr), 4) if box.mr is not None else None,
        "per_class": per_class,
        "speed_ms_per_image": {k: round(float(v), 2) for k, v in metrics.speed.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="实验一：微调效果对比")
    parser.add_argument("--baseline", required=True, help="COCO 预训练权重，例如 yolo26n.pt")
    parser.add_argument("--finetuned", required=True, help="在 VisDrone 上微调后的权重")
    parser.add_argument("--data-visdrone", required=True, help="10 类 VisDrone 数据集配置文件")
    parser.add_argument("--data-coco6", required=True, help="6 类对齐标签副本的数据集配置文件")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--device", default=None, help="例如 cpu 或 0")
    parser.add_argument("--out", default="outputs/exp1_finetune.json")
    args = parser.parse_args()

    kw = {"imgsz": args.imgsz, "plots": False}
    if args.device:
        kw["device"] = args.device
    results = {}

    baseline = YOLO(args.baseline)
    m = baseline.val(data=args.data_coco6, validator=make_remap_validator(COCO_TO_COCO6), **kw)
    results["baseline_coco6"] = {"model": args.baseline, **metrics_to_dict(m, COCO6_NAMES)}

    finetuned = YOLO(args.finetuned)
    m = finetuned.val(data=args.data_visdrone, **kw)
    results["finetuned_visdrone10"] = {"model": args.finetuned, **metrics_to_dict(m, VISDRONE_NAMES)}

    finetuned = YOLO(args.finetuned)
    m = finetuned.val(data=args.data_coco6, validator=make_remap_validator(VISDRONE_TO_COCO6), **kw)
    results["finetuned_coco6"] = {"model": args.finetuned, **metrics_to_dict(m, COCO6_NAMES)}

    results["settings"] = {"imgsz": args.imgsz, "data_visdrone": args.data_visdrone, "data_coco6": args.data_coco6}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in results.items() if k != "settings"}, ensure_ascii=False, indent=2)[:2000])
    print(f"结果已写入 {out}")


if __name__ == "__main__":
    main()
