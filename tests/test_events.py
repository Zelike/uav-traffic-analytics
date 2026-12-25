from src.events.dwell import DwellMonitor
from src.events.flow import FlowAnalyzer
from src.events.geometry import point_in_polygon, segment_intersection, side_of_line
from src.events.line_counter import LineCounter

FPS = 10.0
A, B = (100.0, 100.0), (500.0, 100.0)  # 水平计数线，y 大于 100 为正侧


def make_counter(**kw):
    params = dict(name="L1", a=A, b=B, pos_name="south", neg_name="north", min_track_frames=3, unlock_dist=20.0)
    params.update(kw)
    return LineCounter(**params)


def move(counter, pts, track_id=1, cls=3, start_frame=0):
    events = []
    for i, p in enumerate(pts):
        ev = counter.update(start_frame + i, FPS, track_id, cls, p)
        if ev is not None:
            events.append(ev)
    return events


def test_side_of_line():
    assert side_of_line((300, 150), A, B) == 1
    assert side_of_line((300, 50), A, B) == -1
    assert side_of_line((300, 100.1), A, B) == 0


def test_segment_intersection():
    assert segment_intersection((300, 50), (300, 150), A, B) is not None
    assert segment_intersection((300, 50), (300, 90), A, B) is None
    assert segment_intersection((600, 50), (600, 150), A, B) is None


def test_point_in_polygon():
    square = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert point_in_polygon((5, 5), square)
    assert not point_in_polygon((15, 5), square)
    assert point_in_polygon((0, 5), square)  # 边界上的点视为在内部
    assert point_in_polygon((10, 10), square)


def test_cross_counted_once_in_each_direction():
    counter = make_counter()
    # 前 3 帧建立轨迹，再从负侧跨到正侧
    events = move(counter, [(300, 60), (300, 70), (300, 80), (300, 120), (300, 150)])
    assert [e.direction for e in events] == ["north->south"]
    assert counter.counts == {"south->north": 0, "north->south": 1}
    # 返回来再跨一次，应再计一次
    events = move(counter, [(300, 150), (300, 50), (300, 40)], start_frame=5)
    assert [e.direction for e in events] == ["south->north"]


def test_short_track_not_counted():
    counter = make_counter(min_track_frames=3)
    # 只有 2 帧轨迹，不计数
    events = move(counter, [(300, 80), (300, 120)])
    assert events == []
    assert sum(counter.counts.values()) == 0


def test_point_on_line_no_double_count():
    counter = make_counter()
    events = move(counter, [(300, 60), (300, 80), (300, 100), (300, 120)])
    assert [e.direction for e in events] == ["north->south"]
    assert sum(counter.counts.values()) == 1


def test_gap_frames_still_counted():
    counter = make_counter()
    # 相邻两次观测之间丢帧，但连线穿过计数线
    events = move(counter, [(300, 60), (300, 70), (300, 50), (300, 140)])
    assert [e.direction for e in events] == ["north->south"]


def test_jitter_around_line_counts_once():
    counter = make_counter(unlock_dist=20.0)
    pts = [(300, 80), (300, 85), (300, 90)]
    # 在计数线附近来回抖动，位移小于解锁距离
    pts += [(300, 110), (300, 90), (300, 115), (300, 95), (300, 110)]
    events = move(counter, pts)
    assert len(events) == 1
    assert sum(counter.counts.values()) == 1


def test_unlock_after_moving_away():
    counter = make_counter(unlock_dist=20.0)
    pts = [(300, 80), (300, 90), (300, 110), (300, 150), (300, 160)]
    events = move(counter, pts)
    assert len(events) == 1
    # 离开足够远后回到另一侧，应再次计数
    events = move(counter, [(300, 90)], start_frame=5)
    assert len(events) == 1


def test_separate_tracks_counted_separately():
    counter = make_counter()
    move(counter, [(300, 80), (300, 90), (300, 110)], track_id=1)
    move(counter, [(300, 80), (300, 90), (300, 110)], track_id=2)
    assert sum(counter.counts.values()) == 2


def test_dwell_event_and_lost_frames():
    monitor = DwellMonitor(["Z"], FPS, threshold_s=3.0, max_lost_frames=3)
    events = []
    for frame in range(30):
        # 第 10 到 12 帧丢失（3 帧在容忍范围内），滞留计时不中断
        in_zones = {"Z"} if not (10 <= frame <= 12) else set()
        events.extend(monitor.update(frame, 1, 3, in_zones))
    assert len(events) == 1
    assert events[0].frame == 29  # 第 29 帧达到 3 秒


def test_dwell_reset_after_long_loss():
    monitor = DwellMonitor(["Z"], FPS, threshold_s=2.0, max_lost_frames=3)
    for frame in range(10):
        monitor.update(frame, 1, 3, {"Z"})
    # 第 10 到 16 帧完全丢失（不调用 update），第 17 帧在区域内重现时应重置计时
    for frame in range(17, 25):
        monitor.update(frame, 1, 3, {"Z"})
    assert monitor.event_count == 0
    for frame in range(25, 37):
        monitor.update(frame, 1, 3, {"Z"})
    assert monitor.event_count == 1


def test_flow_counts_only_complete_tracks():
    flow = FlowAnalyzer(entries=["A"], exits=["B", "C"], fps=FPS)
    # 完整流向：A -> B
    flow_events = []
    for frame in range(20):
        zones = {"A"} if frame < 10 else {"B"}
        ev = flow.update(frame, 1, 3, zones)
        if ev is not None:
            flow_events.append(ev)
    # 通行时间：第 0 帧进入 A，第 10 帧进入 B，10 帧 / 10 fps = 1 秒
    assert [e.direction for e in flow_events] == ["A->B"]
    assert flow_events[0].frame == 10
    # 不完整：只经过入口
    for frame in range(20):
        flow.update(frame, 2, 3, {"A"})
    # 不完整：只经过出口
    for frame in range(20):
        flow.update(frame, 3, 3, {"B"})
    summary = flow.summary()
    assert summary["flows"] == [{"entry": "A", "exit": "B", "count": 1, "avg_time_s": 1.0}]
    assert len(summary["incomplete_tracks"]) == 2
    assert summary["complete_tracks"] == 1


def test_flow_requires_exit_after_entry():
    flow = FlowAnalyzer(entries=["A"], exits=["B"], fps=FPS)
    for frame in range(10):
        flow.update(frame, 1, 3, {"B"})
    for frame in range(10):
        ev = flow.update(10 + frame, 1, 3, {"A"})
    assert ev is None
    assert flow.summary()["complete_tracks"] == 0


def test_flow_same_zone_not_counted_as_pair():
    flow = FlowAnalyzer(entries=["A"], exits=["A"], fps=FPS)
    for frame in range(10):
        flow.update(frame, 1, 3, {"A"})
    assert flow.summary()["complete_tracks"] == 0
    # 轨迹从区域内开始并在区域内结束，开始原因优先
    assert flow.summary()["incomplete_tracks"][0]["reason"] == "start_inside"
