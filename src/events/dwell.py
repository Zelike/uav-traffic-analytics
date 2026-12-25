from __future__ import annotations

from dataclasses import dataclass

from .types import Event


@dataclass
class ZoneTrackState:
    inside: bool = False
    start_frame: int = 0
    last_seen_frame: int = 0
    fired: bool = False


class DwellMonitor:

    def __init__(self, zone_names: list[str], fps: float, threshold_s: float = 5.0, max_lost_frames: int = 10):
        self.zone_names = list(zone_names)
        self.fps = fps
        self.threshold_s = threshold_s
        self.max_lost_frames = max_lost_frames
        self.states: dict[tuple[int, str], ZoneTrackState] = {}
        self.event_count = 0

    def reset(self) -> None:
        self.states.clear()
        self.event_count = 0

    def update(self, frame_idx: int, track_id: int, cls: int, in_zones) -> list[Event]:
        events: list[Event] = []
        for zone in self.zone_names:
            key = (track_id, zone)
            state = self.states.get(key)
            if zone in in_zones:
                if state is None or not state.inside or (frame_idx - state.last_seen_frame - 1 > self.max_lost_frames):
                    state = ZoneTrackState(inside=True, start_frame=frame_idx, last_seen_frame=frame_idx)
                    self.states[key] = state
                state.last_seen_frame = frame_idx
                if not state.fired and (state.last_seen_frame - state.start_frame + 1) / self.fps >= self.threshold_s:
                    state.fired = True
                    self.event_count += 1
                    events.append(
                        Event(
                            frame=frame_idx,
                            time_s=frame_idx / self.fps,
                            track_id=track_id,
                            cls=cls,
                            event_type="dwell",
                            name=zone,
                            direction="",
                            zones=zone,
                        )
                    )
            elif state is not None and state.inside:
                # 丢失帧数超过容忍范围才判定为离开
                if frame_idx - state.last_seen_frame > self.max_lost_frames:
                    state.inside = False
        return events
