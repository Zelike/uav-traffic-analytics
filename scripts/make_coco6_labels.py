from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.detector.class_mapping import COCO6_NAMES, remap_labels  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 6 类对齐评估用的验证集标签副本")
    parser.add_argument("--dataset", required=True, help="转换后的 VisDrone 数据集根目录")
    parser.add_argument("--split", default="val", help="划分名称，默认 val")
    parser.add_argument("--out", required=True, help="输出目录")
    args = parser.parse_args()

    dataset = Path(args.dataset)
    images = dataset / "images" / args.split
    labels = dataset / "labels" / args.split
    out = Path(args.out)
    dst_labels = out / "labels" / args.split
    dst_labels.parent.mkdir(parents=True, exist_ok=True)
    if not dst_labels.exists():
        (dst_labels.parent / "train").mkdir(exist_ok=True)  # 框架要求配置中含 train 键，这里只评估 val
    stats = remap_labels(labels, dst_labels)
    # 框架按 images 到 labels 的目录名对应关系查找标签，标签副本必须配一份独立的图像目录
    dst_images = out / "images" / args.split
    dst_images.mkdir(parents=True, exist_ok=True)
    for img in images.glob("*.jpg"):
        target = dst_images / img.name
        if not target.exists():
            shutil.copy(img, target)
    data_yaml = out / f"visdrone_{args.split}_coco6.yaml"
    with open(data_yaml, "w", encoding="utf-8") as f:
        yaml.safe_dump(
            {"path": str(out.resolve()), "train": str(dst_images.resolve()), args.split: str(dst_images.resolve()),
             "names": dict(enumerate(COCO6_NAMES))},
            f,
            allow_unicode=True,
            sort_keys=False,
        )
    (out / "label_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"标签文件 {stats['files']} 个，保留目标 {stats['kept']} 个，丢弃目标 {stats['dropped']} 个")
    print(f"数据集配置已写入 {data_yaml}")


if __name__ == "__main__":
    main()
