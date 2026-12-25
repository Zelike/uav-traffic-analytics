from __future__ import annotations

import argparse
import base64
import threading
import uuid
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template_string, request

from src.config import DEFAULTS, SceneGeometry
from src.pipeline import probe_video, run_pipeline
from src.visualizer import Visualizer

ROOT = Path(__file__).resolve().parent
UPLOAD_DIR = ROOT / "web_uploads"
RUN_DIR = ROOT / "web_runs"
for d in (UPLOAD_DIR, RUN_DIR):
    d.mkdir(exist_ok=True)

app = Flask(__name__)
RUNS: dict[str, dict] = {}
LOCK = threading.Lock()

PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>无人机视角道路交通流量分析系统</title>
<style>
body { font-family: "Microsoft YaHei", Arial, sans-serif; margin: 16px; background: #f5f6fa; color: #222; }
h1 { font-size: 20px; margin: 0 0 12px; }
.layout { display: grid; grid-template-columns: 380px 1fr; gap: 16px; }
.panel { background: #fff; border: 1px solid #ddd; border-radius: 6px; padding: 12px; margin-bottom: 12px; }
label { display: block; font-size: 13px; margin: 8px 0 2px; }
input[type=text], input[type=number], select, textarea { width: 100%; box-sizing: border-box; font-size: 13px; padding: 4px; }
textarea { font-family: Consolas, monospace; height: 110px; }
.row { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
button { padding: 6px 14px; font-size: 14px; margin: 8px 6px 0 0; cursor: pointer; }
#preview { max-width: 100%; border: 1px solid #ccc; cursor: crosshair; }
table { border-collapse: collapse; font-size: 13px; margin: 6px 0; }
td, th { border: 1px solid #ccc; padding: 4px 8px; }
th { background: #eef; }
#log { font-size: 12px; color: #555; white-space: pre-wrap; }
svg text { font-size: 12px; }
</style>
</head>
<body>
<h1>无人机视角道路交通流量分析系统</h1>
<div class="layout">
<div>
  <div class="panel">
    <b>1. 视频与模型</b>
    <label>视频文件</label><input type="file" id="video" accept="video/*">
    <div class="row">
      <div><label>模型权重（相对项目目录）</label><input type="text" id="model" value="weights/yolo26n-visdrone.pt"></div>
      <div><label>设备</label><select id="device"><option value="cpu">cpu</option><option value="0">cuda:0</option></select></div>
    </div>
    <div class="row">
      <div><label>推理尺寸 imgsz</label><input type="number" id="imgsz" value="1280"></div>
      <div><label>切片推理 tile</label><select id="tile"><option value="false">否</option><option value="true">是</option></select></div>
      <div><label>置信度阈值 conf</label><input type="number" id="conf" value="0.4" step="0.05"></div>
      <div><label>跟踪算法 tracker</label><select id="tracker"><option value="botsort.yaml">BoT-SORT</option><option value="bytetrack.yaml">ByteTrack</option></select></div>
    </div>
    <label>统计的类别编号（逗号分隔，VisDrone：2 bicycle 3 car 4 van 5 truck 6 tricycle 7 awning-tricycle 8 bus 9 motor）</label>
    <input type="text" id="classes" value="2,3,4,5,6,7,8,9">
    <div class="row">
      <div><label>轨迹最少帧数</label><input type="number" id="min_track_frames" value="3"></div>
      <div><label>解锁距离（像素）</label><input type="number" id="unlock_dist" value="20"></div>
      <div><label>滞留阈值（秒）</label><input type="number" id="dwell_threshold" value="2"></div>
      <div><label>滞留允许丢失帧数</label><input type="number" id="dwell_lost" value="10"></div>
    </div>
  </div>
  <div class="panel">
    <b>2. 计数线与区域（归一化坐标 0 到 1）</b>
    <label>计数线 lines：name 为名称，points 为两个端点，pos 为正侧方向名（沿起点到终点方向的右侧），neg 为负侧方向名</label>
    <textarea id="lines">[
  {"name": "N", "points": [[0.33, 0.15], [0.55, 0.15]], "pos": "south", "neg": "north"},
  {"name": "S", "points": [[0.33, 0.85], [0.55, 0.85]], "pos": "south", "neg": "north"},
  {"name": "W", "points": [[0.12, 0.25], [0.12, 0.6]], "pos": "west", "neg": "east"},
  {"name": "E", "points": [[0.88, 0.25], [0.88, 0.6]], "pos": "west", "neg": "east"}
]</textarea>
    <label>区域 zones：name 为名称，points 为多边形顶点</label>
    <textarea id="zones">[
  {"name": "north_arm", "points": [[0.34, 0.05], [0.53, 0.05], [0.53, 0.22], [0.34, 0.22]]},
  {"name": "south_arm", "points": [[0.34, 0.64], [0.53, 0.64], [0.53, 0.95], [0.34, 0.95]]},
  {"name": "west_arm", "points": [[0.02, 0.27], [0.30, 0.27], [0.30, 0.58], [0.02, 0.58]]},
  {"name": "east_arm", "points": [[0.66, 0.27], [0.98, 0.27], [0.98, 0.58], [0.66, 0.58]]},
  {"name": "center", "points": [[0.34, 0.25], [0.53, 0.25], [0.53, 0.6], [0.34, 0.6]]},
  {"name": "parking", "points": [[0.72, 0.6], [0.98, 0.6], [0.98, 0.76], [0.72, 0.76]]}
]</textarea>
    <label>入口区域（逗号分隔）</label><input type="text" id="entries" value="north_arm,south_arm,west_arm,east_arm">
    <label>出口区域（逗号分隔）</label><input type="text" id="exits" value="north_arm,south_arm,west_arm,east_arm">
    <button onclick="preview()">预览首帧</button>
    <div id="click_info" style="font-size:12px;color:#555">在预览图上点击可读取归一化坐标</div>
  </div>
  <div class="panel">
    <b>3. 运行</b>
    <label>最多处理帧数（0 表示全部）</label><input type="number" id="max_frames" value="0">
    <button onclick="runAnalysis()">开始分析</button>
    <div id="log"></div>
  </div>
</div>
<div>
  <div class="panel"><b>首帧预览</b><br><img id="preview" alt="预览"></div>
  <div class="panel" id="results" style="display:none">
    <b>统计结果</b>
    <div id="summary"></div>
    <div id="chart"></div>
    <video id="result_video" controls width="720" style="display:none"></video>
    <p><a id="events_link" href="#" style="display:none">下载事件表 events.csv</a></p>
  </div>
</div>
</div>
<script>
function params() {
  return {
    model: document.getElementById("model").value, device: document.getElementById("device").value,
    imgsz: parseInt(document.getElementById("imgsz").value), tile: document.getElementById("tile").value === "true",
    conf: parseFloat(document.getElementById("conf").value), iou: 0.5, tracker: document.getElementById("tracker").value,
    classes: document.getElementById("classes").value.split(",").map(function(s){return parseInt(s.trim());}),
    min_track_frames: parseInt(document.getElementById("min_track_frames").value), unlock_dist: parseFloat(document.getElementById("unlock_dist").value),
    dwell: {threshold_s: parseFloat(document.getElementById("dwell_threshold").value), max_lost_frames: parseInt(document.getElementById("dwell_lost").value)},
    lines: JSON.parse(document.getElementById("lines").value), zones: JSON.parse(document.getElementById("zones").value),
    flow: {entries: document.getElementById("entries").value.split(",").map(function(s){return s.trim();}).filter(Boolean),
           exits: document.getElementById("exits").value.split(",").map(function(s){return s.trim();}).filter(Boolean)}
  };
}
function log(msg) { document.getElementById("log").textContent += msg + "\\n"; }
async function uploadVideo() {
  const file = document.getElementById("video").files[0];
  if (!file) { alert("请先选择视频文件"); return null; }
  const fd = new FormData(); fd.append("video", file);
  const r = await fetch("/api/upload", {method: "POST", body: fd});
  return (await r.json()).video_id;
}
async function preview() {
  const videoId = await uploadVideo(); if (!videoId) return;
  const r = await fetch("/api/preview", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({video_id: videoId, params: params()})});
  const d = await r.json();
  if (d.error) { alert(d.error); return; }
  document.getElementById("preview").src = "data:image/jpeg;base64," + d.image;
}
document.getElementById("preview").addEventListener("click", function(e) {
  const rect = this.getBoundingClientRect();
  const x = ((e.clientX - rect.left) / rect.width).toFixed(4), y = ((e.clientY - rect.top) / rect.height).toFixed(4);
  document.getElementById("click_info").textContent = "点击位置归一化坐标：[" + x + ", " + y + "]";
});
async function runAnalysis() {
  const videoId = await uploadVideo(); if (!videoId) return;
  const r = await fetch("/api/run", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({video_id: videoId, params: params(), max_frames: parseInt(document.getElementById("max_frames").value)})});
  const d = await r.json(); if (d.error) { alert(d.error); return; }
  document.getElementById("results").style.display = "block";
  const timer = setInterval(async function() {
    const s = await (await fetch("/api/status/" + d.run_id)).json();
    document.getElementById("log").textContent = "已处理 " + s.frames + " 帧，状态：" + s.status;
    if (s.status === "done" || s.status === "error") {
      clearInterval(timer);
      if (s.status === "error") { alert(s.error); return; }
      render(s.stats, d.run_id);
    }
  }, 1500);
}
function render(stats, runId) {
  const lines = stats.events.lines;
  let html = "<table><tr><th>计数线</th><th>方向</th><th>车辆数</th></tr>";
  let bars = [];
  lines.forEach(function(l) { Object.keys(l.counts).forEach(function(d) { html += "<tr><td>" + l.name + "</td><td>" + d + "</td><td>" + l.counts[d] + "</td></tr>"; bars.push([l.name + " " + d, l.counts[d]]); }); });
  html += "</table>";
  html += "<p>滞留事件数：" + stats.events.dwell_events + "（阈值 " + stats.events.dwell_threshold_s + " 秒）</p>";
  const flows = stats.events.flow;
  html += "<table><tr><th>入口区域</th><th>出口区域</th><th>车辆数</th><th>平均通行时间（秒）</th></tr>";
  flows.flows.forEach(function(f) { html += "<tr><td>" + f.entry + "</td><td>" + f.exit + "</td><td>" + f.count + "</td><td>" + f.avg_time_s + "</td></tr>"; });
  html += "</table><p>轨迹完整的车辆：" + flows.complete_tracks + "，轨迹不完整的车辆：" + flows.incomplete_tracks.length + "</p>";
  html += "<p>处理帧数：" + stats.frames + "，处理速度：" + stats.speed.fps.toFixed(2) + " 帧每秒</p>";
  document.getElementById("summary").innerHTML = html;
  const maxV = Math.max(1, Math.max.apply(null, bars.map(function(b){return b[1];})));
  const w = 760, bh = 26, h = bars.length * (bh + 8) + 10;
  let svg = "<svg width='" + w + "' height='" + h + "'>";
  bars.forEach(function(b, i) {
    const y = i * (bh + 8) + 5, bw = Math.round(b[1] / maxV * 500);
    svg += "<text x='0' y='" + (y + 18) + "'>" + b[0] + "</text><rect x='160' y='" + y + "' width='" + Math.max(bw, 1) + "' height='" + bh + "' fill='#4a90d9'/><text x='" + (164 + bw) + "' y='" + (y + 18) + "'>" + b[1] + "</text>";
  });
  document.getElementById("chart").innerHTML = svg + "</svg>";
  const v = document.getElementById("result_video"); v.style.display = "block"; v.src = "/video/" + runId + "?t=" + Date.now();
  const a = document.getElementById("events_link"); a.style.display = "inline"; a.href = "/events/" + runId;
}
</script>
</body>
</html>
"""


def _params_to_cfg(p: dict) -> dict:
    cfg = {**DEFAULTS, **{k: v for k, v in p.items() if k in DEFAULTS}}
    return cfg


def _draw_geometry(image, cfg: dict) -> np.ndarray:
    h, w = image.shape[:2]
    geometry = SceneGeometry.from_config(cfg, w, h)
    names = {0: "pedestrian", 1: "people", 2: "bicycle", 3: "car", 4: "van", 5: "truck", 6: "tricycle", 7: "awning-tricycle", 8: "bus", 9: "motor"}

    from src.events.engine import EventEngine
    from src.tracker.tracker import FrameTracks

    engine = EventEngine(geometry, 30.0, cfg)
    empty = FrameTracks(frame_idx=0, image=image, track_ids=np.zeros(0, dtype=int), classes=np.zeros(0, dtype=int),
                        confs=np.zeros(0), boxes=np.zeros((0, 4)), speed={})
    return Visualizer(geometry, names).draw(empty, engine, 0.0)


def _encode_jpeg(image) -> str:
    ok, buf = cv2.imencode(".jpg", image)
    return base64.b64encode(buf.tobytes()).decode("ascii")


@app.route("/")
def index():
    return render_template_string(PAGE)


@app.post("/api/upload")
def upload():
    f = request.files.get("video")
    if f is None or f.filename == "":
        return jsonify({"error": "没有收到视频文件"}), 400
    video_id = f"{uuid.uuid4().hex[:12]}_{Path(f.filename).name}"
    f.save(UPLOAD_DIR / video_id)
    return jsonify({"video_id": video_id})


@app.post("/api/preview")
def preview():
    d = request.get_json(force=True)
    video = UPLOAD_DIR / d["video_id"]
    cfg = _params_to_cfg(d["params"])
    cap = cv2.VideoCapture(str(video))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return jsonify({"error": "无法读取视频画面"}), 400
    try:
        drawn = _draw_geometry(frame, cfg)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    return jsonify({"image": _encode_jpeg(drawn), "width": frame.shape[1], "height": frame.shape[0]})


def _worker(run_id: str, video: Path, cfg: dict, out_dir: Path, max_frames):
    try:
        stats = run_pipeline(cfg, video, out_dir, max_frames=max_frames, progress=lambda n, total: RUNS[run_id].update({"frames": n}))
        RUNS[run_id].update({"status": "done", "stats": stats})
    except Exception as e:  # noqa: BLE001
        RUNS[run_id].update({"status": "error", "error": str(e)})


@app.post("/api/run")
def run():
    d = request.get_json(force=True)
    video = UPLOAD_DIR / d["video_id"]
    cfg = _params_to_cfg(d["params"])
    try:
        SceneGeometry.from_config(cfg, *probe_video(video)[1:3])
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    run_id = uuid.uuid4().hex[:12]
    max_frames = int(d.get("max_frames") or 0) or None
    RUNS[run_id] = {"status": "running", "frames": 0}
    threading.Thread(target=_worker, args=(run_id, video, cfg, RUN_DIR / run_id, max_frames), daemon=True).start()
    return jsonify({"run_id": run_id})


@app.get("/api/status/<run_id>")
def status(run_id):
    if run_id not in RUNS:
        return jsonify({"error": "任务不存在"}), 404
    return jsonify(RUNS[run_id])


@app.get("/video/<run_id>")
def video(run_id):
    path = RUN_DIR / run_id / "result.mp4"
    if not path.exists():
        return Response("视频尚未生成", status=404)
    return Response(path.open("rb").read(), mimetype="video/mp4")


@app.get("/events/<run_id>")
def events(run_id):
    path = RUN_DIR / run_id / "events.csv"
    if not path.exists():
        return Response("事件表尚未生成", status=404)
    return Response(path.open("rb").read(), mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=events.csv"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="网页入口")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8501)
    args = parser.parse_args()
    print(f"请在浏览器打开 http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, threaded=True, debug=False)
