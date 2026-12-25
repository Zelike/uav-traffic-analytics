from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Event:

    frame: int  # 帧号，从 0 开始
    time_s: float  # 事件发生时间，单位秒，等于帧号除以帧率
    track_id: int  # 目标跟踪编号
    cls: int  # 类别编号
    event_type: str  # cross 表示越线，dwell 表示滞留，flow 表示完成一次区域间通行
    name: str  # 计数线名称或区域名称
    direction: str  # 越线方向，其他事件为空字符串
    zones: str  # 涉及的区域，用逗号连接

    def to_row(self) -> list:
        return [self.frame, f"{self.time_s:.2f}", self.track_id, self.cls, self.event_type, self.name, self.direction, self.zones]


EVENT_COLUMNS = ["frame", "time_s", "track_id", "class_id", "event_type", "name", "direction", "zones"]
