from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cv2


def _ffmpeg_exe() -> str | None:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


class H264VideoWriter:

    def __init__(self, path: str | Path, fps: float, size: tuple[int, int]):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = float(fps)
        self.size = tuple(int(s) for s in size)
        self.tmp = self.path.with_name(self.path.stem + ".tmp.mp4")
        self.writer = cv2.VideoWriter(str(self.tmp), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, self.size)
        if not self.writer.isOpened():
            raise RuntimeError(f"无法创建视频文件 {self.tmp}")

        self.frames = 0

    def write(self, frame) -> None:
        if frame.shape[1::-1] != self.size:
            frame = cv2.resize(frame, self.size)
        self.writer.write(frame)
        self.frames += 1

    def close(self) -> Path | None:
        self.writer.release()
        if self.frames == 0:
            self.tmp.unlink(missing_ok=True)
            return None
        ffmpeg = _ffmpeg_exe()
        if ffmpeg is None:
            # 没有 ffmpeg 时保留 mpeg4 编码的临时文件，文件名改为目标文件名
            self.tmp.replace(self.path)
            return self.path
        cmd = [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(self.tmp),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "23",
            "-preset",
            "veryfast",
            "-movflags",
            "+faststart",
            str(self.path),
        ]
        try:
            subprocess.run(cmd, check=True, capture_output=True)
        except subprocess.CalledProcessError:
            # 转码失败时保留临时文件，保证结果视频仍可播放
            self.tmp.replace(self.path)
            return self.path
        self.tmp.unlink(missing_ok=True)
        return self.path
