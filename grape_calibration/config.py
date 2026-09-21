"""Repo-wide constants for field-data locations and tools."""

import os
from pathlib import Path

DATA_ROOT = Path("/home/jennyw2/data/grape_calibration")

# Layout: VIDEOS_DIR/<experiment_name>/<camera_name>/*.MP4
VIDEOS_DIR = DATA_ROOT / "videos"

# Per-experiment folder (sibling of the camera folders) where merged videos
# and the grouping manifest are written.
MERGED_DIRNAME = "merged"

# Only these suffixes (case-insensitive) are treated as source videos;
# GoPro .LRV proxies and .THM thumbnails are ignored.
VIDEO_SUFFIXES = {".mp4"}

# ffmpeg/ffprobe binaries (override with the FFMPEG / FFPROBE env vars, e.g.
# to pick a build that has libx264 or the videotoolbox hardware encoder).
FFMPEG = os.environ.get("FFMPEG", "ffmpeg")
FFPROBE = os.environ.get("FFPROBE", "ffprobe")
