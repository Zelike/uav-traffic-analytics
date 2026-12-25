from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import cv2

from .config import SceneGeometry, load_config
from .events import EVENT_COLUMNS, EventEngine
from .tracker import VideoTracker, load_model
from .visualizer import H264VideoWriter, Visualizer, save_screenshot


def probe_video(path: str | Path) -> tuple[float, int, int, int]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"无法打开视频 {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return float(fps), w, h, n


def write_events_csv(events, path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(EVENT_COLUMNS)
        for e in events:
            writer.writerow(e.to_row())


def run_pipeline(
    cfg: dict,
    video_path: str | Path,
    out_dir: str | Path,
    max_frames: int | None = None,
    save_video: bool = True,
    progress_every: int = 50,
    progress=None,
) -> dict:
    video_path = Path(video_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fps, width, height, total = probe_video(video_path)
    geometry = SceneGeometry.from_config(cfg, width, height)
    engine = EventEngine(geometry, fps, cfg)
    tracker = VideoTracker(cfg, model=load_model(cfg))
    visualizer = Visualizer(geometry, tracker.model_names)
    writer = H264VideoWriter(out_dir / "result.mp4", fps, (width, height)) if save_video else None

    n_frames = 0
    total_ms = 0.0
    start = time.perf_counter()
    try:
        for frame in tracker.run(str(video_path), max_frames=max_frames):
            t0 = time.perf_counter()
            n_frames += 1
            dwell_events = []
            for event in engine.process(frame.frame_idx, frame.detections()):
                if event.event_type == "dwell":
                    dwell_events.append(event)
                visualizer.add_event(event, event.track_id)
            annotated = None
            if writer is not None or dwell_events:
                elapsed = time.perf_counter() - start
                annotated = visualizer.draw(frame, engine, n_frames / elapsed if elapsed > 0 else 0.0)
            for event in dwell_events:
                save_screenshot(annotated, out_dir, event, event.track_id)
            if writer is not None:
                writer.write(annotated)
            total_ms += (time.perf_counter() - t0) * 1000
            if progress and progress_every and n_frames % progress_every == 0:
                progress(n_frames, total)
    finally:
        if writer is not None:
            writer.close()

    elapsed = time.perf_counter() - start
    stats = {
        "video": str(video_path),
        "frames": n_frames,
        "video_fps": fps,
        "resolution": [width, height],
        "model": str(cfg["model"]),
        "imgsz": int(cfg["imgsz"]),
        "tile": bool(cfg["tile"]),
        "tracker": cfg["tracker"],
        "classes": [int(c) for c in cfg["classes"]],
        "speed": {
            "total_s": round(elapsed, 2),
            "fps": round(n_frames / elapsed, 3) if elapsed > 0 else 0.0,
            "event_ms_per_frame": round(total_ms / n_frames, 3) if n_frames else 0.0,
        },
        "events": engine.summary(),
        "scene": geometry.normalized_snapshot(),
    }
    write_events_csv(engine.events, out_dir / "events.csv")
    with open(out_dir / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    return stats


def run_from_config(config_path: str | Path, video_path: str | None = None, out_dir: str | None = None, **kw) -> dict:
    cfg = load_config(config_path)
    video = video_path or cfg.get("video")
    if not video:
        raise ValueError("配置文件中没有 video，也没有通过参数指定视频")
    out = Path(out_dir) if out_dir else Path(__file__).resolve().parents[1] / "outputs" / Path(video).stem
    return run_pipeline(cfg, Path(video), out, **kw)
