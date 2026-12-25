from __future__ import annotations

COCO6_NAMES = ["person", "bicycle", "car", "motorcycle", "bus", "truck"]

# COCO 80 类编号 -> 6 类编号
COCO_TO_COCO6 = {0: 0, 1: 1, 2: 2, 3: 3, 5: 4, 7: 5}

# VisDrone 10 类编号（0 到 9，与训练标签一致）-> 6 类编号
VISDRONE_NAMES = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"]
VISDRONE_TO_COCO6 = {0: 0, 1: 0, 2: 1, 3: 2, 4: 2, 9: 3, 8: 4, 5: 5}


def visdrone_to_coco6(cls_id: int) -> int | None:
    return VISDRONE_TO_COCO6.get(int(cls_id))


def remap_labels(src_labels_dir, dst_labels_dir, mapping=VISDRONE_TO_COCO6) -> dict:
    from pathlib import Path

    src, dst = Path(src_labels_dir), Path(dst_labels_dir)
    dst.mkdir(parents=True, exist_ok=True)
    stats = {"files": 0, "kept": 0, "dropped": 0}
    for txt in sorted(src.glob("*.txt")):
        lines = []
        for line in txt.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            new_cls = mapping.get(int(float(parts[0])))
            if new_cls is None:
                stats["dropped"] += 1
                continue
            lines.append(" ".join([str(new_cls), *parts[1:5]]))
            stats["kept"] += 1
        (dst / txt.name).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        stats["files"] += 1
    return stats
