from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ultralytics import YOLO

from ..config import resolve_path


@dataclass
class FrameTracks:

    frame_idx: int
    image: np.ndarray  # BGR 图像
    track_ids: np.ndarray  # 跟踪编号
    classes: np.ndarray  # 类别编号
    confs: np.ndarray  # 置信度
    boxes: np.ndarray  # 检测框 xyxy，像素坐标
    speed: dict  # 框架统计的各阶段耗时（毫秒）

    def detections(self) -> list[tuple[int, int, tuple]]:
        if len(self.track_ids) == 0:
            return []
        return [(int(i), int(c), (float(x1), float(y1), float(x2), float(y2))) for i, c, (x1, y1, x2, y2) in zip(self.track_ids, self.classes, self.boxes)]


def load_model(cfg: dict) -> YOLO:
    return YOLO(str(resolve_path(cfg, cfg["model"])))


class VideoTracker:

    def __init__(self, cfg: dict, model: YOLO | None = None):
        self.cfg = cfg
        self.model = model or load_model(cfg)
        self.model_names = self.model.names

    def kwargs(self) -> dict:
        return {
            "imgsz": int(self.cfg["imgsz"]),
            "tile": bool(self.cfg["tile"]),
            "conf": float(self.cfg["conf"]),
            "iou": float(self.cfg["iou"]),
            "classes": [int(c) for c in self.cfg["classes"]] or None,
            "tracker": self.cfg["tracker"],
            "device": self.cfg["device"],
            "verbose": False,
        }

    def run(self, source: str, max_frames: int | None = None):
        results = self.model.track(source=source, stream=True, persist=True, **self.kwargs())
        for frame_idx, r in enumerate(results):
            if max_frames is not None and frame_idx >= max_frames:
                break
            boxes = r.boxes
            ids = boxes.id.cpu().numpy() if boxes.id is not None else np.zeros(0, dtype=int)
            yield FrameTracks(
                frame_idx=frame_idx,
                image=r.orig_img,
                track_ids=ids,
                classes=boxes.cls.cpu().numpy().astype(int),
                confs=boxes.conf.cpu().numpy(),
                boxes=boxes.xyxy.cpu().numpy(),
                speed=dict(r.speed),
            )
