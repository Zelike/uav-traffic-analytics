from __future__ import annotations

import json
import sys
from pathlib import Path

PLATFORM = sys.argv[1] if len(sys.argv) > 1 else "kaggle"
OUT = Path(__file__).resolve().parents[1] / "notebooks" / ("kaggle_train.ipynb" if PLATFORM == "kaggle" else "aistudio_train.ipynb")

HEADERS = {
    "kaggle": """# 无人机视角道路交通流量分析系统：云端训练笔记本

本笔记本在 Kaggle 上完成一次性的模型微调，并把权重、训练日志和评估结果打包下载。

使用步骤：
1. 右侧设置中 Accelerator 选择 GPU（T4 或 P100 均可），Internet 打开。
2. 点右上角 Save Version，选择 Save & Run All，Kaggle 会在后台从头到尾运行全部单元格，期间可以关闭网页。
3. 在 Notebook 的 Output 标签页等待运行结束（约 3 到 5 小时），下载 visdrone_train_output.zip，解压后把 weights 文件夹中的 yolo26n-visdrone.pt 放到本地项目的 weights 目录。
""",
    "aistudio": """# 无人机视角道路交通流量分析系统：云端训练笔记本（百度 AI Studio 版）

本笔记本在百度 AI Studio 的 GPU 环境上完成一次性的模型微调，并把权重、训练日志和评估结果打包下载。

使用步骤：
1. 在 AI Studio 中新建项目，运行环境选择 GPU（V100 或 A100 均可），镜像选择 PyTorch。
2. 把本文件上传到项目中并打开，点击上方工具栏的“运行全部”，等待全部单元格运行结束（约 3 到 5 小时）。运行期间不要关闭环境；如果页面提示定时关机，请选择最长的时间。
3. 运行结束后，在左侧文件列表中找到 workdir/visdrone_train_output.zip 并下载，解压后把 weights 文件夹中的 yolo26n-visdrone.pt 放到本地项目的 weights 目录。
""",
}

PREFLIGHT = {
    "kaggle": """import shutil, urllib.request

def preflight():
    problems = []
    try:
        urllib.request.urlopen("https://pypi.org/simple/", timeout=10)
    except Exception:
        problems.append("无法联网：请在右侧 Settings 中把 Internet 设为 On")
    try:
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            print(f"检查通过：GPU {torch.cuda.get_device_name(0)}，显存 {total / 2**30:.0f} GB，可用磁盘 {shutil.disk_usage('/kaggle/working').free / 2**30:.0f} GB")
        else:
            problems.append("没有分配到 GPU：请在右侧 Settings 中把 Accelerator 设为 GPU T4 x2 或 P100，然后重新运行")
    except ImportError:
        problems.append("torch 未安装：先运行下面的安装单元格")
    if problems:
        raise SystemExit("；".join(problems))

preflight()
""",
    "aistudio": """import shutil, urllib.request

def preflight():
    problems = []
    ok = False
    for url in ("https://pypi.tuna.tsinghua.edu.cn/simple/", "https://github.com"):
        try:
            urllib.request.urlopen(url, timeout=10)
            ok = True
            break
        except Exception:
            pass
    if not ok:
        problems.append("无法联网：请确认项目环境的网络已开启")
    try:
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            print(f"检查通过：GPU {torch.cuda.get_device_name(0)}，显存 {total / 2**30:.0f} GB，可用磁盘 {shutil.disk_usage('/home/aistudio/workdir').free / 2**30:.0f} GB")
        else:
            problems.append("没有分配到 GPU：请在项目设置中把运行环境改为 GPU（V100 或 A100）后重新打开本笔记本")
    except ImportError:
        problems.append("当前环境没有可用的显卡版 PyTorch，下面的安装单元格会自动安装；安装后请重新运行本单元格确认")
    if problems:
        raise SystemExit("；".join(problems))

preflight()
""",
}

WORK = {"kaggle": "/kaggle/working", "aistudio": "/home/aistudio/workdir"}

PIP_INSTALL = {
    "kaggle": "%pip install -q ultralytics==8.4.254",
    "aistudio": """import subprocess, sys

try:
    import torch
    cuda_ok = torch.cuda.is_available()
except ImportError:
    cuda_ok = False
if not cuda_ok:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "torch", "torchvision"])
    print("已安装支持显卡的 PyTorch")
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ultralytics==8.4.254"])
""",
}
TIME_BUDGET = {"kaggle": "8.5   # 正式训练的时长上限（小时），Kaggle 单次会话最长 12 小时", "aistudio": "6.0   # 正式训练的时长上限（小时），给数据下载和验证留出余量"}

DATA_PREP_AI_STUDIO = """import shutil, zipfile
from pathlib import Path
from PIL import Image
from ultralytics.utils.downloads import download
from ultralytics.utils import ASSETS_URL, TQDM

DATASET = Path(WORK) / "datasets" / "VisDrone"

def visdrone2yolo(source_dir, split):
    # 与框架自带的 VisDrone 转换脚本一致：跳过忽略区域，类别编号减一，坐标归一化
    images_dir = DATASET / "images" / split
    labels_dir = DATASET / "labels" / split
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    for img in (source_dir / "images").glob("*.jpg"):
        img.rename(images_dir / img.name)
    for f in TQDM(sorted((source_dir / "annotations").glob("*.txt")), desc=f"Converting {split}"):
        w_img, h_img = Image.open(images_dir / f.with_suffix(".jpg").name).size
        lines = []
        for row in [x.split(",") for x in f.read_text().strip().splitlines()]:
            if row[4] != "0":
                x, y, w, h = map(int, row[:4])
                lines.append(f"{int(row[5]) - 1} {(x + w / 2) / w_img:.6f} {(y + h / 2) / h_img:.6f} {w / w_img:.6f} {h / h_img:.6f}\\n")
        (labels_dir / f.name).write_text("".join(lines), encoding="utf-8")

NAMES = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"]
yaml_path = DATASET / "VisDrone.yaml"
if not (DATASET / "labels" / "val").exists():
    DATASET.mkdir(parents=True, exist_ok=True)
    try:
        download([f"{ASSETS_URL}/VisDrone2019-DET-train.zip", f"{ASSETS_URL}/VisDrone2019-DET-val.zip"], dir=str(DATASET), threads=8)
        for split in ("train", "val"):
            visdrone2yolo(DATASET / f"VisDrone2019-DET-{split}", split)
    except Exception as e:
        print("官方下载失败，改用国内镜像：", e)
        download("https://hf-mirror.com/datasets/huseyincavus/visdrone2019-det-kaggle/resolve/main/visdrone2019-det.zip", dir=str(DATASET))
        for split in ("train", "val"):
            visdrone2yolo(DATASET / f"VisDrone2019-DET-{split}" / f"VisDrone2019-DET-{split}", split)
yaml_path.write_text(f"path: {DATASET}\\ntrain: images/train\\nval: images/val\\nnames:\\n" + "".join(f"  {i}: {n}\\n" for i, n in enumerate(NAMES)), encoding="utf-8")
print(f"训练集 {len(list((DATASET / 'images' / 'train').glob('*.jpg')))} 张，验证集 {len(list((DATASET / 'images' / 'val').glob('*.jpg')))} 张")
"""


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.splitlines(keepends=True)}


cells = [
    md(HEADERS[PLATFORM]),
    code(PREFLIGHT[PLATFORM]),
    code(PIP_INSTALL[PLATFORM]),
    md("## 训练参数\n\n计划书规定：整图训练，图像尺寸 1280，60 轮，自动批次大小，开启早停、余弦学习率和定期保存。先试跑少量数据，实测显存与单轮耗时，再按降档规则决定正式训练的参数。"),
    code(
        f"""WORK = "{WORK[PLATFORM]}"
PROJECT = f"{{WORK}}/runs"
DATA = {'"VisDrone.yaml"' if PLATFORM == "kaggle" else "f'{WORK}/datasets/VisDrone/VisDrone.yaml'"}
IMGSZ = 1280
EPOCHS = 60
PATIENCE = 15
TIME_BUDGET_H = {TIME_BUDGET[PLATFORM]}
FRACTION = 1.0
SEED = 0
"""
    ),
]
if PLATFORM == "aistudio":
    cells.append(md("## 数据集准备\n\n下载 VisDrone2019-DET 训练集和验证集并转换为 YOLO 标注格式。优先从官方地址下载，失败时改用国内镜像。"))
    cells.append(code(DATA_PREP_AI_STUDIO))
cells += [
    md("## 试跑\n\n用 10% 的训练数据试跑 1 轮，记录自动选择的批次大小和耗时。"),
    code(
        """import time
from ultralytics import YOLO

model = YOLO("yolo26n.pt")
t0 = time.time()
model.train(data=DATA, epochs=1, imgsz=IMGSZ, batch=-1, fraction=0.1, seed=SEED,
            project=PROJECT, name="trial", exist_ok=True, plots=False, val=False, verbose=False)
trial_minutes = (time.time() - t0) / 60
batch_size = model.trainer.batch_size
epoch_minutes_est = trial_minutes / 0.1
print(f"自动批次大小 {batch_size}，试跑耗时 {trial_minutes:.1f} 分钟，推算单轮约 {epoch_minutes_est:.1f} 分钟，{EPOCHS} 轮约 {epoch_minutes_est * EPOCHS / 60:.1f} 小时")
"""
    ),
    md("## 降档规则\n\n安全批次大小小于 4，或按单轮耗时推算跑不完设定轮数时，把图像尺寸降到 960；仍跑不完则改用时长上限配合早停（time 参数会覆盖 epochs，二者只设一个）。"),
    code(
        """train_kw = dict(data=DATA, batch=-1, seed=SEED, project=PROJECT, name="yolo26n_visdrone",
                 patience=PATIENCE, cos_lr=True, save_period=10, exist_ok=True)
if batch_size < 4:
    IMGSZ = 960
    print("安全批次大小小于 4，图像尺寸降为 960")
if epoch_minutes_est * EPOCHS / 60 > TIME_BUDGET_H:
    train_kw["time"] = TIME_BUDGET_H   # 只设时长上限，配合早停
    print(f"预计耗时超过 {TIME_BUDGET_H} 小时，改为限时训练")
else:
    train_kw["epochs"] = EPOCHS
train_kw["imgsz"] = IMGSZ
train_kw
"""
    ),
    md("## 正式训练\n\n训练过程中每个时段的指标会写入 results.csv，最优权重保存为 best.pt。如果会话意外中断，把下面单元格改为 resume=True 重新运行即可从上次保存处继续。"),
    code(
        """from pathlib import Path

resume = False
last = Path(PROJECT) / "yolo26n_visdrone" / "weights" / "last.pt"
if resume and last.exists():
    model = YOLO(str(last))
    model.train(resume=True)
else:
    model = YOLO("yolo26n.pt")
    model.train(**train_kw)
"""
    ),
    md("## 验证与导出\n\n在验证集上评估最优权重，并把权重、训练日志、验证曲线图和评估结果整理到输出目录。"),
    code(
        """import json
import shutil
from pathlib import Path
from ultralytics import YOLO

run_dir = Path(PROJECT) / "yolo26n_visdrone"
out = Path(WORK) / "visdrone_train_output"
(out / "weights").mkdir(parents=True, exist_ok=True)
(out / "plots").mkdir(exist_ok=True)
shutil.copy(run_dir / "weights" / "best.pt", out / "weights" / "yolo26n-visdrone.pt")
shutil.copy(run_dir / "results.csv", out / "results.csv")
for p in run_dir.glob("*.png"):
    shutil.copy(p, out / "plots" / p.name)

best = YOLO(str(run_dir / "weights" / "best.pt"))
metrics = best.val(data=DATA, imgsz=IMGSZ, split="val", plots=True, project=PROJECT, name="final_val", exist_ok=True)
summary = {
    "imgsz": IMGSZ,
    "epochs_run": int(best.ckpt.get("epoch", -1)) + 1 if best.ckpt else None,
    "map50": round(float(metrics.box.map50), 4),
    "map50_95": round(float(metrics.box.map), 4),
    "per_class": {metrics.names[int(c)]: round(float(metrics.box.ap50[i]), 4) for i, c in enumerate(metrics.box.ap_class_index)},
    "speed_ms_per_image": {k: round(float(v), 2) for k, v in metrics.speed.items()},
}
(out / "train_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
summary
"""
    ),
    md("## 实验二（GPU 上运行）\n\n用微调后的模型在验证集上比较整图 640、整图 1280、整图 1920 和官方切片 640 四档推理设置的精度与耗时，结果写入 exp2_inference.json。"),
    code(
        """SETTINGS = {
    "full640": {"imgsz": 640, "tile": False},
    "full1280": {"imgsz": 1280, "tile": False},
    "full1920": {"imgsz": 1920, "tile": False},
    "tile640": {"imgsz": 640, "tile": True},
}

exp2 = {"model": "yolo26n-visdrone.pt", "data": DATA, "device": "0", "settings": []}
for name, cfg in SETTINGS.items():
    m = YOLO(str(run_dir / "weights" / "best.pt")).val(data=DATA, batch=1, plots=False, device="0", **cfg)
    row = {"name": name, **cfg, "map50": round(float(m.box.map50), 4), "map50_95": round(float(m.box.map), 4),
           "speed_ms_per_image": {k: round(float(v), 2) for k, v in m.speed.items()},
           "total_ms_per_image": round(sum(float(v) for v in m.speed.values()), 2)}
    exp2["settings"].append(row)
    print(f"{name}: mAP50 {row['map50']:.4f}  mAP50-95 {row['map50_95']:.4f}  {row['total_ms_per_image']:.1f} ms/帧")
(out / "exp2_inference.json").write_text(json.dumps(exp2, ensure_ascii=False, indent=2), encoding="utf-8")
"""
    ),
    code(
        """import shutil
from pathlib import Path

archive = shutil.make_archive(str(Path(WORK) / "visdrone_train_output"), "zip", root_dir=str(out))
print(f"已生成 {archive}，请下载")
"""
    ),
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(OUT)
