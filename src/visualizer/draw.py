from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..config import SceneGeometry
from ..events.engine import EventEngine
from ..tracker.tracker import FrameTracks

# 类别配色（BGR）
PALETTE = [
    (230, 159, 29),
    (86, 172, 46),
    (29, 114, 230),
    (170, 60, 60),
    (150, 80, 180),
    (60, 160, 170),
    (200, 120, 60),
    (90, 90, 200),
    (40, 140, 60),
    (180, 40, 120),
]


def _put_text(img, text, org, color=(255, 255, 255), scale=0.6, thick=1, bg=True):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), base = cv2.getTextSize(text, font, scale, thick)
    x, y = org
    if bg:
        cv2.rectangle(img, (x - 3, y - th - 6), (x + tw + 3, y + base + 3), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), font, scale, color, thick, cv2.LINE_AA)
    return tw, th + base + 9


class Visualizer:

    def __init__(self, geometry: SceneGeometry, class_names: dict, label_lifetime: int = 15):
        self.geometry = geometry
        self.class_names = class_names
        self.label_lifetime = label_lifetime
        self.labels: dict[tuple[int, str], int] = {}  # (跟踪编号, 文本) -> 失效帧号

    def add_event(self, event, track_id: int) -> None:
        if event.event_type == "cross":
            text = f"{event.name}: {event.direction}"
        elif event.event_type == "dwell":
            text = f"Dwell in {event.name}"
        else:
            text = f"Flow {event.direction}"
        self.labels.pop((track_id, text), None)
        # 同一编号只保留最新的提示
        for key in [k for k in self.labels if k[0] == track_id]:
            del self.labels[key]
        self.labels[(track_id, text)] = event.frame + self.label_lifetime

    def draw(self, frame: FrameTracks, engine: EventEngine, fps: float) -> np.ndarray:
        img = frame.image.copy()
        overlay = img.copy()
        for zone in self.geometry.zones:
            pts = np.array(zone.points, dtype=np.int32)
            cv2.polylines(overlay, [pts], True, (80, 200, 255), 2)
            cv2.fillPoly(overlay, [pts], (60, 120, 180))
        img = cv2.addWeighted(overlay, 0.25, img, 0.75, 0)
        for zone in self.geometry.zones:
            x, y = int(zone.points[0][0]), int(zone.points[0][1])
            _put_text(img, zone.name, (x + 4, y + 18), (80, 200, 255), 0.7, 2)

        for line, counter in zip(self.geometry.lines, engine.line_counters):
            cv2.line(img, tuple(map(int, line.a)), tuple(map(int, line.b)), (255, 120, 0), 3)
            mx, my = (line.a[0] + line.b[0]) / 2, (line.a[1] + line.b[1]) / 2
            # 在计数线中点附近写两个方向的计数
            _put_text(img, f"{line.name} {counter.dir_neg_to_pos}: {counter.counts[counter.dir_neg_to_pos]}", (int(mx) + 6, int(my) - 10), (255, 200, 0), 0.55)
            _put_text(img, f"{line.name} {counter.dir_pos_to_neg}: {counter.counts[counter.dir_pos_to_neg]}", (int(mx) + 6, int(my) + 22), (255, 200, 0), 0.55)

        # 当前帧仍有效的提示文字，同一编号只取最新一条
        self.labels = {k: v for k, v in self.labels.items() if v >= frame.frame_idx}
        active = {tid: text for (tid, text), until in self.labels.items()}

        for tid, cls, (x1, y1, x2, y2), conf in zip(frame.track_ids, frame.classes, frame.boxes, frame.confs):
            color = PALETTE[int(cls) % len(PALETTE)]
            p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
            cv2.rectangle(img, p1, p2, color, 2)
            name = self.class_names.get(int(cls), str(cls))
            _put_text(img, f"{int(tid)} {name}", (p1[0], p1[1] - 4), color, 0.5)
            if int(tid) in active:
                _put_text(img, active[int(tid)], (p1[0], max(p1[1] - 28, 14)), (0, 255, 255), 0.6, 2)

        hud = f"Frame {frame.frame_idx}  FPS {fps:.1f}  Tracks {len(frame.track_ids)}"
        _put_text(img, hud, (8, 22), (255, 255, 255), 0.7, 2)
        y = 48
        for line in self.geometry.lines:
            counter = next(c for c in engine.line_counters if c.name == line.name)
            text = f"{line.name}: " + "  ".join(f"{d} {n}" for d, n in counter.counts.items())
            _, h = _put_text(img, text, (8, y), (255, 200, 0), 0.6, 1)
            y += h
        dwell_text = f"Dwell events {engine.dwell.event_count} (>= {engine.dwell.threshold_s:.0f}s)"
        _, h = _put_text(img, dwell_text, (8, y), (0, 200, 255), 0.6, 1)
        y += h
        complete_flows = sum(1 for s in engine.flow.tracks.values() if s.flow is not None)
        _put_text(img, f"OD flows {complete_flows}", (8, y), (120, 255, 120), 0.6, 1)
        return img


def save_screenshot(img: np.ndarray, out_dir: Path, event, track_id: int) -> Path:
    d = Path(out_dir) / "dwell"
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"dwell_{event.name}_id{track_id}_f{event.frame:06d}.jpg"
    cv2.imwrite(str(path), img)
    return path
