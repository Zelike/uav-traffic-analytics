from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

import yaml
from PIL import Image
from ultralytics.utils import ASSETS_URL
from ultralytics.utils.downloads import download

NAMES = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"]
SPLITS = {"train": "VisDrone2019-DET-train", "val": "VisDrone2019-DET-val", "test": "VisDrone2019-DET-test-dev"}


def convert_split(root: Path, split: str, source_name: str) -> dict:
    source_dir = root / source_name
    images_dir = root / "images" / split
    labels_dir = root / "labels" / split
    labels_dir.mkdir(parents=True, exist_ok=True)
    if (source_dir / "images").exists():
        images_dir.mkdir(parents=True, exist_ok=True)
        for img in (source_dir / "images").glob("*.jpg"):
            img.replace(images_dir / img.name)
    kept = dropped = 0
    for f in sorted((source_dir / "annotations").glob("*.txt")):
        with Image.open(images_dir / f.with_suffix(".jpg").name) as im:
            w, h = im.size
        lines = []
        for row in [x.split(",") for x in f.read_text(encoding="utf-8").strip().splitlines()]:
            if row[4] == "0":  # score 为 0 的行是被忽略的区域
                dropped += 1
                continue
            x, y, bw, bh = map(int, row[:4])
            cls = int(row[5]) - 1
            lines.append(f"{cls} {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}\n")
            kept += 1
        (labels_dir / f.name).write_text("".join(lines), encoding="utf-8")
    shutil.rmtree(source_dir)
    return {"images": len(list(images_dir.glob("*.jpg"))), "kept": kept, "dropped": dropped}


def main() -> None:
    parser = argparse.ArgumentParser(description="本地准备 VisDrone2019-DET 数据集")
    parser.add_argument("--dir", default="data/VisDrone")
    parser.add_argument("--splits", nargs="+", default=["val"], choices=list(SPLITS))
    args = parser.parse_args()
    root = Path(args.dir)
    root.mkdir(parents=True, exist_ok=True)
    stats = {}
    for split in args.splits:
        zip_path = root / f"{SPLITS[split]}.zip"
        if not (root / "labels" / split).exists():
            if not zip_path.exists():
                download([f"{ASSETS_URL}/{SPLITS[split]}.zip"], dir=str(root), threads=1)
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(root)
            stats[split] = convert_split(root, split, SPLITS[split])
        else:
            stats[split] = "already converted"
    data = {"path": str(root.resolve()), "names": dict(enumerate(NAMES))}
    for split in args.splits:
        data[split if split != "test" else "test"] = f"images/{split}"
    (root / "VisDrone.yaml").write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(stats)
    print(f"数据集配置已写入 {root / 'VisDrone.yaml'}")


if __name__ == "__main__":
    main()
