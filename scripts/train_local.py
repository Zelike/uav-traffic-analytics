from __future__ import annotations

import argparse
import ctypes
import zipfile
from pathlib import Path

from PIL import Image
from ultralytics import YOLO
from ultralytics.utils import TQDM

root = Path(__file__).resolve().parents[1]
raw_dir = root / "data" / "visdrone_raw"
dataset = root / "data" / "VisDrone"
project = root / "outputs" / "local_train"
name = "yolo26n_visdrone"

TRAIN_KW = dict(imgsz=960, batch=16, workers=8, device="cpu", seed=0, cos_lr=True, patience=15, warmup_epochs=2,
                close_mosaic=4, epochs=24, save_period=1, cache=False, plots=True, project=str(project), name=name,
                exist_ok=True)


def visdrone2yolo(source_dir: Path, split: str) -> None:
    images_dir = dataset / "images" / split
    labels_dir = dataset / "labels" / split
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    for img in (source_dir / "images").glob("*.jpg"):
        target = images_dir / img.name
        if not target.exists():
            img.rename(target)
    for f in TQDM(sorted((source_dir / "annotations").glob("*.txt")), desc=f"Converting {split}"):
        w_img, h_img = Image.open(images_dir / f.with_suffix(".jpg").name).size
        lines = []
        for row in [x.split(",") for x in f.read_text().strip().splitlines()]:
            if row[4] != "0":
                x, y, w, h = map(int, row[:4])
                lines.append(f"{int(row[5]) - 1} {(x + w / 2) / w_img:.6f} {(y + h / 2) / h_img:.6f} {w / w_img:.6f} {h / h_img:.6f}\n")
        (labels_dir / f.name).write_text("".join(lines), encoding="utf-8")


def prepare_train_set() -> None:
    n_labels = len(list((dataset / "labels" / "train").glob("*.txt")))
    if n_labels >= 6471:
        return
    zpath = raw_dir / "VisDrone2019-DET-train.zip"
    if not zpath.exists():
        raise SystemExit(f"缺少 {zpath}，请先运行 scripts/resumable_download.py 下载训练集")
    with zipfile.ZipFile(zpath) as z:
        z.extractall(raw_dir)
    visdrone2yolo(raw_dir / "VisDrone2019-DET-train", "train")
    print(f"训练集 {len(list((dataset / 'images' / 'train').glob('*.jpg')))} 张")


def main() -> None:
    parser = argparse.ArgumentParser(description="本机 CPU 训练")
    parser.add_argument("--resume", action="store_true", help="从上次保存的权重继续")
    args = parser.parse_args()

    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # 运行期间阻止系统休眠
    prepare_train_set()
    yaml_path = dataset / "VisDrone.yaml"
    names = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"]
    yaml_path.write_text(f"path: {dataset}\ntrain: images/train\nval: images/val\nnames:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)), encoding="utf-8")

    last = project / name / "weights" / "last.pt"
    model = YOLO(str(last)) if args.resume and last.exists() else YOLO(str(root / "weights" / "yolo26n.pt"))
    model.train(resume=True) if args.resume and last.exists() else model.train(data=str(yaml_path), **TRAIN_KW)


if __name__ == "__main__":
    main()
