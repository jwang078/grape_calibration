#!/usr/bin/env python3
"""Build the self-contained HTML overview pages (open locally or publish).

  sessions  <organized_dir> [--out FILE] [--timezone TZ] [--title T]
      All days: every session with two preview frames per camera, task labels,
      camera counts, clock offsets, and a GPS map of clip positions (needs
      organize_sessions.py --build; GPS from extract_gps.py is optional).

  timeline  <experiment_dir> [--out FILE] [--timezone TZ] [--title T]
      One experiment (a folder of camera subfolders with merged/groups.json):
      per-camera clip timeline with the capture groups overlaid, clips that
      span several groups marked, and a contact sheet of the merged videos.

Preview frames are extracted with ffmpeg and embedded as JPEG data URIs; the
page has no external dependencies. Pages are capped at ~15 MB (thumbnail
size is reduced automatically to stay under it).

Examples:
  python scripts/make_pages.py sessions /data/grapes/organized --timezone America/Los_Angeles
  python scripts/make_pages.py timeline "/data/grapes/day 1" --out day1_timeline.html
"""

import argparse
import base64
import csv
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from grape_calibration.config import FFMPEG, MERGED_DIRNAME, VIDEO_SUFFIXES
from grape_calibration.video_metadata import probe_camera_dir

TEMPLATES = Path(__file__).resolve().parents[1] / "viewer" / "templates"
MAX_PAGE_BYTES = 15 * 1024 * 1024


def frame_b64(path: str, at_s: float, width: int, quality: int = 7) -> str:
    """One JPEG frame of `path` at `at_s` seconds, scaled to `width`, base64."""
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tf:
        out = tf.name
    try:
        subprocess.run([FFMPEG, "-y", "-v", "error", "-ss", f"{at_s:.3f}", "-i", path, "-frames:v", "1",
                        "-vf", f"scale={width}:-2", "-q:v", str(quality), out], check=True)
        return base64.b64encode(open(out, "rb").read()).decode()
    finally:
        os.unlink(out)


def write_page(head: str, data: dict, tail: str, out: Path, shrink=None) -> None:
    """Concatenate template + JSON data; call `shrink()` and retry if too big."""
    while True:
        html = head + json.dumps(data) + tail
        if len(html) <= MAX_PAGE_BYTES or shrink is None or not shrink(data):
            break
    out.write_text(html)
    print(f"wrote {out} ({len(html) / 1e6:.1f} MB)")


# ---------------------------------------------------------------- sessions
def build_sessions(args):
    org = Path(args.organized).resolve()
    sessions = json.load(open(org / "sessions.json"))
    gps_path = org / "gps_summary.csv"
    gps = {(r["day"], r["camera"], r["file"]): r for r in csv.DictReader(open(gps_path))} if gps_path.exists() else {}

    # Two preview frames per camera per session (clips 1/3 and 2/3 through).
    jobs = []
    for s in sessions:
        by_cam = defaultdict(list)
        for c in s["clips"]:
            by_cam[c["camera"]].append(c)
        for cam, clips in sorted(by_cam.items()):
            picks = {clips[len(clips) // 3]["file"]: clips[len(clips) // 3],
                     clips[2 * len(clips) // 3]["file"]: clips[2 * len(clips) // 3]}
            for c in sorted(picks.values(), key=lambda c: c["utc_start"]):
                jobs.append((s["id"], cam, c))

    def render(job):
        sid, cam, c = job
        try:
            b64 = frame_b64(c["source"], min(c["duration_s"] / 2, 60), args.thumb_width)
        except subprocess.CalledProcessError:
            return None
        return sid, dict(cam=cam, name=c["file"], dur=round(c["duration_s"]), b64=b64)

    print(f"extracting {len(jobs)} preview frames")
    thumbs = defaultdict(list)
    with ThreadPoolExecutor(6) as pool:
        for r in pool.map(render, jobs):
            if r:
                thumbs[r[0]].append(r[1])

    # GPS points (per-clip medians) and walkthrough tracks in local metres.
    pts, tracks = [], []
    fixed = [(float(g["lat"]), float(g["lon"])) for g in gps.values() if g.get("lat")]
    lat0 = lon0 = None
    if fixed:
        lat0 = statistics.median(f[0] for f in fixed)
        lon0 = statistics.median(f[1] for f in fixed)
        k = 111320.0
        kx = k * math.cos(math.radians(lat0))
        enu = lambda lat, lon: (round((lon - lon0) * kx, 1), round((lat - lat0) * k, 1))
        for s in sessions:
            for c in s["clips"]:
                g = gps.get((c["day"], c["camera"], c["file"]))
                if g and g.get("lat"):
                    x, y = enu(float(g["lat"]), float(g["lon"]))
                    pts.append(dict(x=x, y=y, day=c["day"], cam=c["camera"], file=c["file"], task=c["task"],
                                    sid=s["id"], t=c["utc_start"], dur=c["duration_s"], spread=float(g["gps_spread_m"] or 0)))
        walk = {(c["day"], c["camera"], c["file"]) for s in sessions for c in s["clips"] if c["task"] == "walkthrough"}
        samples_path = org / "gps_samples.csv"
        if walk and samples_path.exists():
            tr, last = defaultdict(list), {}
            for r in csv.DictReader(open(samples_path)):
                key = (r["day"], r["camera"], r["file"])
                if key not in walk or int(r["fix"]) < 3:
                    continue
                t = float(r["t_clip_s"])
                if key in last and t - last[key] < 1.0:
                    continue
                last[key] = t
                tr[key].append(enu(float(r["lat"]), float(r["lon"])))
            tracks = [dict(day=k[0], cam=k[1], file=k[2], pts=v) for k, v in tr.items()]

    data = dict(
        title=args.title, timezone=args.timezone, lat0=lat0, lon0=lon0, points=pts, tracks=tracks,
        sessions=[dict(id=s["id"], day=s["day"], start=s["start"], end=s["end"], n_by_cam=s["n_by_cam"],
                       labels=s["labels"], offsets=s["offsets"], note=s.get("note", ""), n=len(s["clips"]),
                       thumbs=thumbs.get(s["id"], [])) for s in sessions],
    )

    def shrink(d):
        for s in d["sessions"]:
            s["thumbs"] = s["thumbs"][::2]
        return any(s["thumbs"] for s in d["sessions"])

    out = Path(args.out or org / "sessions.html")
    write_page((TEMPLATES / "sessions_head.html").read_text(), data,
               (TEMPLATES / "sessions_tail.html").read_text(), out, shrink)


# ---------------------------------------------------------------- timeline
def build_timeline(args):
    exp = Path(args.experiment).resolve()
    manifest = json.load(open(exp / MERGED_DIRNAME / "groups.json"))
    offsets = manifest["clock_offsets_s"]
    # Camera folders, resolved from the video paths in the manifest.
    cam_dirs = {}
    for g in manifest["groups"]:
        for cam, p in g["videos"].items():
            cam_dirs.setdefault(cam, Path(p).parent)
    cameras = sorted(cam_dirs)
    clips = []
    for cam in cameras:
        d = cam_dirs[cam]
        for v in probe_camera_dir(d, camera=cam):
            if v.start_time:
                clips.append(dict(cam=cam, name=v.path.name, start=v.start_time.timestamp() + offsets[cam],
                                  dur=v.duration, fps=round(v.fps, 2)))
    clips.sort(key=lambda c: c["start"])
    # Drop stray clips far from the main run (e.g. old captures left on a card).
    main_day = statistics.median(c["start"] for c in clips)
    day = [c for c in clips if abs(c["start"] - main_day) < 2 * 86400]

    groups = [dict(id=g["group"], start=datetime.fromisoformat(g["start"]).timestamp(),
                   length=g.get("aligned_length_s", g["length_s"]), cams=sorted(g["videos"]),
                   members={c: os.path.basename(p) for c, p in g["videos"].items()},
                   seeks=g.get("aligned_seeks_s", g["seeks_s"]), status=g["status"],
                   rendered=bool(g.get("output")) and Path(g.get("output", "")).exists())
              for g in manifest["groups"]]
    use = defaultdict(int)
    for g in groups:
        if g["status"] == "merged":
            for c, n in g["members"].items():
                use[(c, n)] += 1
    for c in day:
        c["ngroups"] = use[(c["cam"], c["name"])]

    rendered = [(g, next(x for x in manifest["groups"] if x["group"] == g["id"])["output"]) for g in groups if g["rendered"]]
    print(f"extracting {len(rendered)} merged-video thumbnails")
    with ThreadPoolExecutor(6) as pool:
        thumbs = list(pool.map(lambda gr: dict(id=gr[0]["id"], b64=frame_b64(gr[1], gr[0]["length"] / 2, args.thumb_width, 9)), rendered))

    data = dict(title=args.title or f"{exp.name} capture timeline", timezone=args.timezone, cameras=cameras,
                t0=day[0]["start"] if day else 0, offsets=offsets, clips=day, groups=groups, thumbs=thumbs)

    def shrink(d):
        if not d["thumbs"]:
            return False
        d["thumbs"] = d["thumbs"][::2]
        return True

    out = Path(args.out or exp / MERGED_DIRNAME / "timeline.html")
    write_page((TEMPLATES / "timeline_head.html").read_text(), data,
               (TEMPLATES / "timeline_tail.html").read_text(), out, shrink)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, target, fn in (("sessions", "organized", build_sessions), ("timeline", "experiment", build_timeline)):
        p = sub.add_parser(name)
        p.add_argument(target)
        p.add_argument("--out", help="output HTML (default: next to the input)")
        p.add_argument("--timezone", help="IANA zone for local-time labels (default: viewer's)")
        p.add_argument("--title")
        p.add_argument("--thumb-width", type=int, default=480)
        p.set_defaults(fn=fn)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
