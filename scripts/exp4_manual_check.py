from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def build_rows(stats: dict) -> list[dict]:
    rows = []
    ev = stats["events"]
    for line in ev["lines"]:
        for direction, count in line["counts"].items():
            rows.append({"item": "line_count", "key": f"{line['name']}|{direction}", "system": count})
    crossings = sum(sum(line["counts"].values()) for line in ev["lines"])
    rows.append({"item": "direction_correct", "key": "all_lines", "system": crossings})
    for flow in ev["flow"]["flows"]:
        rows.append({"item": "flow_count", "key": f"{flow['entry']}->{flow['exit']}", "system": flow["count"]})
    rows.append({"item": "dwell_events", "key": "total", "system": ev["dwell_events"]})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="实验四：应用效果人工核对")
    parser.add_argument("--stats", required=True, help="主流程输出的 stats.json")
    parser.add_argument("--sheet", required=True, help="核对表 CSV 路径")
    parser.add_argument("--evaluate", action="store_true", help="根据已填写的核对表计算误差")
    args = parser.parse_args()

    stats = json.loads(Path(args.stats).read_text(encoding="utf-8"))
    sheet = Path(args.sheet)
    rows = build_rows(stats)

    if not args.evaluate:
        sheet.parent.mkdir(parents=True, exist_ok=True)
        with open(sheet, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=["item", "key", "system", "manual", "note"])
            writer.writeheader()
            for r in rows:
                writer.writerow({**r, "manual": "", "note": ""})
        print(f"核对表已生成 {sheet}，请填写 manual 列后加 --evaluate 运行")
        return

    with open(sheet, encoding="utf-8-sig") as f:
        filled = {(r["item"], r["key"]): r for r in csv.DictReader(f)}
    report = []
    for r in rows:
        row = filled.get((r["item"], r["key"]))
        manual = row and row.get("manual", "").strip()
        entry = {**r, "manual": None, "abs_error": None, "direction_accuracy": None}
        if manual not in (None, "", None):
            mv = float(manual)
            entry["manual"] = mv
            entry["abs_error"] = abs(mv - float(r["system"]))
            if r["item"] == "direction_correct":
                entry["direction_accuracy"] = round(mv / float(r["system"]), 4) if r["system"] else None
        report.append(entry)
    out = sheet.with_name("exp4_report.json")
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for e in report:
        print(e)
    print(f"核对结果已写入 {out}")


if __name__ == "__main__":
    main()
