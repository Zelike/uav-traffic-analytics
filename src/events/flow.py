from __future__ import annotations

from dataclasses import dataclass, field

from .types import Event


@dataclass
class TrackFlowState:
    first_frame: int
    last_frame: int
    first_in_zone: bool  # 第一次被观测到时是否已在某个区域内
    last_in_zone: bool  # 最后一次被观测到时是否仍在某个区域内
    zone_seq: list[tuple[str, int]] = field(default_factory=list)  # (区域名, 首次进入帧号)
    flow: tuple[str, str, float] | None = None  # (入口, 出口, 通行时间秒)


class FlowAnalyzer:

    def __init__(self, entries: list[str], exits: list[str], fps: float):
        self.entries = list(entries)
        self.exits = list(exits)
        self.fps = fps
        self.tracks: dict[int, TrackFlowState] = {}

    def reset(self) -> None:
        self.tracks.clear()

    def update(self, frame_idx: int, track_id: int, cls: int, in_zones) -> Event | None:
        state = self.tracks.get(track_id)
        if state is None:
            state = TrackFlowState(
                first_frame=frame_idx, last_frame=frame_idx, first_in_zone=bool(in_zones), last_in_zone=bool(in_zones)
            )
            self.tracks[track_id] = state
        state.last_frame = frame_idx
        state.last_in_zone = bool(in_zones)
        for zone in in_zones:
            if not state.zone_seq or state.zone_seq[-1][0] != zone:
                state.zone_seq.append((zone, frame_idx))
        if state.flow is not None:
            return None
        flow = self._find_flow(state.zone_seq)
        if flow is None:
            return None
        state.flow = flow
        return Event(
            frame=frame_idx,
            time_s=frame_idx / self.fps,
            track_id=track_id,
            cls=cls,
            event_type="flow",
            name=f"{flow[0]}->{flow[1]}",
            direction=f"{flow[0]}->{flow[1]}",
            zones=f"{flow[0]},{flow[1]}",
        )

    def _find_flow(self, zone_seq: list[tuple[str, int]]) -> tuple[str, str, float] | None:
        for i, (zone_i, frame_i) in enumerate(zone_seq):
            if zone_i not in self.entries:
                continue
            for zone_j, frame_j in zone_seq[i + 1 :]:
                if zone_j in self.exits and zone_j != zone_i:
                    return zone_i, zone_j, (frame_j - frame_i) / self.fps
        return None

    def _reason(self, state: TrackFlowState) -> str:
        if state.first_in_zone:
            return "start_inside"
        if state.last_in_zone:
            return "end_inside"
        if not any(z in self.entries for z, _ in state.zone_seq):
            return "no_entry"
        if not any(z in self.exits for z, _ in state.zone_seq):
            return "no_exit"
        return "wrong_order"

    def summary(self) -> dict:
        table: dict[tuple[str, str], list[float]] = {}
        incomplete = []
        for track_id, state in self.tracks.items():
            if state.flow is not None:
                entry, exit_, duration = state.flow
                table.setdefault((entry, exit_), []).append(duration)
            elif state.zone_seq:
                incomplete.append(
                    {
                        "track_id": track_id,
                        "reason": self._reason(state),
                        "zones": [z for z, _ in state.zone_seq],
                        "frames": [state.first_frame, state.last_frame],
                    }
                )
        flows = [
            {"entry": k[0], "exit": k[1], "count": len(v), "avg_time_s": round(sum(v) / len(v), 2)}
            for k, v in sorted(table.items())
        ]
        complete = sum(len(v) for v in table.values())
        return {"flows": flows, "complete_tracks": complete, "incomplete_tracks": incomplete}
