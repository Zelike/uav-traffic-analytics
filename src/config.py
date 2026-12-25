from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]  # 项目根目录

DEFAULTS = {
    "model": "weights/yolo26n-visdrone.pt",
    "imgsz": 1280,
    "tile": False,
    "conf": 0.25,
    "iou": 0.5,
    "device": "cpu",
    "tracker": "bytetrack.yaml",
    "classes": [1, 2, 3, 4, 5, 8, 9],
    "min_track_frames": 3,
    "unlock_dist": 20,
    "line_margin": 0.1,
    "dwell": {"threshold_s": 5.0, "max_lost_frames": 10},
    "lines": [],
    "zones": [],
    "flow": {"entries": [], "exits": []},
}


def deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path) -> dict:
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    base_path = raw.pop("extends", None)
    if base_path:
        base = load_config(Path(path).resolve().parent / base_path)
        return deep_merge(base, raw)
    cfg = deep_merge(DEFAULTS, raw)
    return cfg


def resolve_path(cfg: dict, p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def _to_point(p, w: int, h: int) -> tuple[float, float]:
    if len(p) != 2:
        raise ValueError(f"坐标需要两个数值: {p}")
    return (float(p[0]) * w, float(p[1]) * h)


@dataclass
class Line:
    name: str
    a: tuple[float, float]
    b: tuple[float, float]
    pos_name: str
    neg_name: str

    def validate(self, w: int, h: int, margin: float) -> None:
        for x, y in (self.a, self.b):
            if not (margin * w <= x <= (1 - margin) * w and margin * h <= y <= (1 - margin) * h):
                raise ValueError(f"计数线 {self.name} 的端点 ({x:.0f}, {y:.0f}) 距离画面边缘不足 {margin:.0%}")


@dataclass
class Zone:
    name: str
    points: list[tuple[float, float]]


@dataclass
class SceneGeometry:

    width: int
    height: int
    lines: list[Line] = field(default_factory=list)
    zones: list[Zone] = field(default_factory=list)
    entries: list[str] = field(default_factory=list)
    exits: list[str] = field(default_factory=list)

    @classmethod
    def from_config(cls, cfg: dict, width: int, height: int) -> "SceneGeometry":
        margin = float(cfg.get("line_margin", 0.1))
        zone_names = set()
        zones = []
        for z in cfg.get("zones") or []:
            if not z.get("name") or len(z.get("points") or []) < 3:
                raise ValueError(f"区域 {z.get('name')} 至少需要 3 个顶点")
            zone_names.add(str(z["name"]))
            zones.append(Zone(str(z["name"]), [_to_point(p, width, height) for p in z["points"]]))
        lines = []
        for ln in cfg.get("lines") or []:
            if len(ln.get("points") or []) != 2:
                raise ValueError(f"计数线 {ln.get('name')} 需要恰好 2 个端点")
            a = _to_point(ln["points"][0], width, height)
            b = _to_point(ln["points"][1], width, height)
            line = Line(str(ln["name"]), a, b, str(ln.get("pos", "A")), str(ln.get("neg", "B")))
            line.validate(width, height, margin)
            lines.append(line)
        flow = cfg.get("flow") or {}
        for name in list(flow.get("entries") or []) + list(flow.get("exits") or []):
            if name not in zone_names:
                raise ValueError(f"入口或出口区域 {name} 没有在 zones 中定义")
        return cls(width, height, lines, zones, list(flow.get("entries") or []), list(flow.get("exits") or []))

    def normalized_snapshot(self) -> dict:
        w, h = self.width, self.height
        return {
            "width": w,
            "height": h,
            "lines": [
                {
                    "name": ln.name,
                    "points": [[round(ln.a[0] / w, 4), round(ln.a[1] / h, 4)], [round(ln.b[0] / w, 4), round(ln.b[1] / h, 4)]],
                    "pos": ln.pos_name,
                    "neg": ln.neg_name,
                }
                for ln in self.lines
            ],
            "zones": [
                {"name": z.name, "points": [[round(x / w, 4), round(y / h, 4)] for x, y in z.points]} for z in self.zones
            ],
            "entries": self.entries,
            "exits": self.exits,
        }
