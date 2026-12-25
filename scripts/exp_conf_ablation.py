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
    parser = argparse.ArgumentParser(description="置信度阈值与跟踪器优化消融实验")
    parser.add_argument("--config", default="configs/demo.yaml")
    parser.add_argument("--gt", default="outputs/gt_uav0000305.json")
    parser.add_argument("--confs", nargs="+", type=float, default=[0.10, 0.20, 0.25, 0.30, 0.35, 0.40])
    parser.add_argument("--tracker", default="bytetrack.yaml")
    parser.add_argument("--out", default="outputs/exp_conf_ablation.json")
    args = parser.parse_args()

    gt_data = json.loads(Path(args.gt).read_text(encoding="utf-8"))
    gt_counts = {f"{ln['name']}|{d}": int(n) for ln in gt_data["lines"] for d, n in ln["counts"].items()}
    gt_total = sum(gt_counts.values())

    base_cfg = load_config(args.config)
    out_path = Path(args.out)
    rows = []
    for conf in args.confs:
        cfg = copy.deepcopy(base_cfg)
        cfg["conf"] = conf
        cfg["tracker"] = args.tracker
        tmp_dir = out_path.parent / "_conf_tmp" / f"c{int(round(conf * 100)):02d}"
        stats = run_pipeline(cfg, base_cfg["video"], tmp_dir, save_video=False, progress_every=0)
        counts = {f"{ln['name']}|{d}": int(n) for ln in stats["events"]["lines"] for d, n in ln["counts"].items()}
        abs_err_sum = sum(abs(counts[k] - gt_counts[k]) for k in gt_counts)
        sys_total = sum(counts.values())
        rows.append(
            {
                "conf": conf,
                "tracker": args.tracker,
                "sys_total": sys_total,
                "gt_total": gt_total,
                "total_diff": sys_total - gt_total,
                "sum_abs_err": abs_err_sum,
                "mae_per_dir": round(abs_err_sum / len(gt_counts), 3),
                "complete_flows": stats["events"]["flow"]["complete_tracks"],
                "flows": stats["events"]["flow"]["flows"],
                "dwell_events": stats["events"]["dwell_events"],
                "fps": stats["speed"]["fps"],
                "counts": counts,
            }
        )
        print(
            f"conf={conf:.2f} | total={sys_total}/{gt_total} | sum_abs_err={abs_err_sum} | "
            f"flows={stats['events']['flow']['complete_tracks']} | dwell={stats['events']['dwell_events']} | fps={stats['speed']['fps']}"
        )

    import shutil

    shutil.rmtree(out_path.parent / "_conf_tmp", ignore_errors=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"gt_counts": gt_counts, "gt_total": gt_total, "gt_flows": gt_data.get("flow", {}).get("flows", []), "trials": rows}
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
