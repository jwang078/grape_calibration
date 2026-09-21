"""ffprobe helpers for reading video metadata."""

from __future__ import annotations

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from grape_calibration.config import FFPROBE, VIDEO_SUFFIXES


@dataclass
class VideoInfo:
    path: Path
    camera: str
    width: int
    height: int
    fps: float
    fps_str: str  # exact rational frame rate, e.g. "60000/1001"
    nb_frames: int
    duration: float  # seconds
    start_time: datetime | None  # container creation_time (camera wall clock)
    timecode: str | None  # embedded timecode track, e.g. GoPro TCD


def probe_video(path: Path, camera: str = "") -> VideoInfo:
    out = subprocess.run(
        [
            FFPROBE,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,nb_frames,duration"
            ":stream_tags=timecode:format_tags=creation_time",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    info = json.loads(out)
    s = info["streams"][0]
    num, den = map(int, s["r_frame_rate"].split("/"))
    fps = num / den
    duration = float(s["duration"])
    nb_frames = int(s["nb_frames"]) if "nb_frames" in s else round(duration * fps)

    start_time = None
    creation = info.get("format", {}).get("tags", {}).get("creation_time")
    if creation:
        start_time = datetime.fromisoformat(creation.replace("Z", "+00:00"))

    return VideoInfo(
        path=Path(path),
        camera=camera,
        width=int(s["width"]),
        height=int(s["height"]),
        fps=fps,
        fps_str=s["r_frame_rate"],
        nb_frames=nb_frames,
        duration=duration,
        start_time=start_time,
        timecode=s.get("tags", {}).get("timecode"),
    )


def probe_camera_dir(camera_dir: Path, camera: str | None = None) -> list[VideoInfo]:
    """Probe every source video in one camera folder, sorted by start time."""
    paths = [p for p in sorted(camera_dir.iterdir()) if p.suffix.lower() in VIDEO_SUFFIXES]
    with ThreadPoolExecutor(max_workers=8) as pool:
        videos = list(pool.map(lambda p: probe_video(p, camera=camera or camera_dir.name), paths))
    return sorted(videos, key=lambda v: (v.start_time is None, v.start_time))
