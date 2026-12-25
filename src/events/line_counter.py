from __future__ import annotations

from dataclasses import dataclass

from .geometry import point_line_distance, segment_intersection, side_of_line
from .types import Event


@dataclass
class TrackLineState:

    side: int | None = None  # 上一次有效侧状态，1 或 -1
    prev_pt: tuple[float, float] | None = None  # 上一次观测位置
    locked: bool = False  # 计数后锁定，防止重复计数
    obs: int = 0  # 该编号在这条计数线上被观测到的次数


class LineCounter:

    def __init__(
        self,
        name: str,
        a: tuple[float, float],
        b: tuple[float, float],
        pos_name: str,
        neg_name: str,
        min_track_frames: int = 3,
        unlock_dist: float = 20.0,
    ):
        self.name = name
        self.a = a
        self.b = b
        self.pos_name = pos_name
        self.neg_name = neg_name
        self.min_track_frames = min_track_frames
        self.unlock_dist = unlock_dist
        self.states: dict[int, TrackLineState] = {}
        self.dir_pos_to_neg = f"{pos_name}->{neg_name}"
        self.dir_neg_to_pos = f"{neg_name}->{pos_name}"
        self.counts = {self.dir_pos_to_neg: 0, self.dir_neg_to_pos: 0}

    def reset(self) -> None:
        self.states.clear()
        for k in self.counts:
            self.counts[k] = 0

    def update(self, frame_idx: int, fps: float, track_id: int, cls: int, pt: tuple[float, float]) -> Event | None:
        state = self.states.setdefault(track_id, TrackLineState())
        state.obs += 1

        # 计数后锁定，必须离开计数线足够远才解除
        if state.locked and point_line_distance(pt, self.a, self.b) > self.unlock_dist:
            state.locked = False

        side = side_of_line(pt, self.a, self.b)
        if side == 0:
            # 位置点落在计数线上，沿用上一次的有效状态
            side = state.side

        event = None
        if (
            side is not None
            and state.side is not None
            and side != state.side
            and not state.locked
            and state.obs >= self.min_track_frames
            and state.prev_pt is not None
            and segment_intersection(state.prev_pt, pt, self.a, self.b) is not None
        ):
            direction = self.dir_pos_to_neg if side < 0 else self.dir_neg_to_pos
            self.counts[direction] += 1
            state.locked = True
            event = Event(
                frame=frame_idx,
                time_s=frame_idx / fps,
                track_id=track_id,
                cls=cls,
                event_type="cross",
                name=self.name,
                direction=direction,
                zones=self.name,
            )

        if side is not None:
            state.side = side
        state.prev_pt = pt
        return event

    def summary(self) -> dict:
        return {"name": self.name, "counts": dict(self.counts)}
