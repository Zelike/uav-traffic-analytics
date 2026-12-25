from __future__ import annotations

from ..config import SceneGeometry
from .dwell import DwellMonitor
from .flow import FlowAnalyzer
from .geometry import point_in_polygon
from .line_counter import LineCounter
from .types import Event


def bottom_center(box) -> tuple[float, float]:
    x1, y1, x2, y2 = box[:4]
    return ((x1 + x2) / 2.0, float(y2))


class EventEngine:

    def __init__(self, geometry: SceneGeometry, fps: float, cfg: dict):
        self.geometry = geometry
        self.fps = fps
        self.min_track_frames = int(cfg.get("min_track_frames", 3))
        self.unlock_dist = float(cfg.get("unlock_dist", 20))
        dwell_cfg = cfg.get("dwell") or {}
        self.line_counters = [
            LineCounter(
                ln.name, ln.a, ln.b, ln.pos_name, ln.neg_name, self.min_track_frames, self.unlock_dist
            )
            for ln in geometry.lines
        ]
        self.dwell = DwellMonitor(
            [z.name for z in geometry.zones],
            fps,
            float(dwell_cfg.get("threshold_s", 5.0)),
            int(dwell_cfg.get("max_lost_frames", 10)),
        )
        self.flow = FlowAnalyzer(geometry.entries, geometry.exits, fps)
        self.events: list[Event] = []

    def process(self, frame_idx: int, detections: list[tuple[int, int, tuple]]) -> list[Event]:
        new_events: list[Event] = []
        for track_id, cls, box in detections:
            pt = bottom_center(box)
            # 按配置中的区域顺序生成所在区域列表，保证同一帧内多个区域的顺序稳定
            in_zones = [z.name for z in self.geometry.zones if point_in_polygon(pt, z.points)]
            for counter in self.line_counters:
                ev = counter.update(frame_idx, self.fps, track_id, cls, pt)
                if ev is not None:
                    new_events.append(ev)
            new_events.extend(self.dwell.update(frame_idx, track_id, cls, in_zones))
            ev = self.flow.update(frame_idx, track_id, cls, in_zones)
            if ev is not None:
                new_events.append(ev)
        self.events.extend(new_events)
        return new_events

    def summary(self) -> dict:
        lines = [c.summary() for c in self.line_counters]
        flow_summary = self.flow.summary()
        return {
            "lines": lines,
            "dwell_events": self.dwell.event_count,
            "dwell_threshold_s": self.dwell.threshold_s,
            "flow": flow_summary,
        }
