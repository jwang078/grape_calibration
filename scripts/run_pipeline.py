#!/usr/bin/env python3
"""Run the field-data pipeline end to end (or any subset of stages).

Stages, in order:
  organize  cluster every day's clips into sessions, label by task, build the
            organized/<task>/<day>/<camera>/ symlink tree + index.csv
  gps       extract per-clip GPS tracks (gopro_ros extractor) into organized/
  align     per task/day: group simultaneous captures and record the
            audio-aligned seeks in merged/groups.json (no rendering) — this is
            what the sync viewer plays from
  merge     render the side-by-side merged video for every group (slow: about
            real time with hardware decode; ~1 MB/s of output)
  split     cut recordings that span several captures into per-capture files
  proxies   small H.264 copies of every clip so the viewer plays in any browser
  tags      ArUco detection on every raw camera folder (check_for_tags.py
            --detections), then tag_layout.py learns the tag cube's rigid pair
            layout from all decoded frames and places undecoded partners
            (rows flagged inferred=1); the viewer overlays both
  pages     build sessions.html (all days + GPS map) and a timeline.html per
            task/day
  viewer    start the local sync viewer on organized/

Everything is driven by one config (see scripts/organize_sessions.py for the
format); stages are idempotent and skip work already done unless --overwrite.

Examples:
  python scripts/run_pipeline.py configs/grapes_field_2026-09.json --root /data/grapes
  python scripts/run_pipeline.py configs/grapes_field_2026-09.json --stages organize gps align pages
  python scripts/run_pipeline.py configs/grapes_field_2026-09.json --stages merge --tasks grasper --codec h264_videotoolbox --hwaccel
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
STAGES = ["organize", "gps", "align", "merge", "split", "proxies", "tags", "pages", "viewer"]
SYNCED_TASKS_EXCLUDE = {"walkthrough", "stray"}  # not time-synced captures


def run(cmd, **kw):
    print("\n$ " + " ".join(f'"{c}"' if " " in str(c) else str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def experiments(org: Path, tasks):
    """(task, day, dir) for every organized task/day with camera subfolders."""
    for task_dir in sorted(p for p in org.iterdir() if p.is_dir()):
        if task_dir.name in SYNCED_TASKS_EXCLUDE or (tasks and task_dir.name not in tasks):
            continue
        for day_dir in sorted(p for p in task_dir.iterdir() if p.is_dir()):
            if any(p.is_dir() and p.name != "merged" for p in day_dir.iterdir()):
                yield task_dir.name, day_dir.name, day_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--root", help="data root (overrides the config's)")
    ap.add_argument("--stages", nargs="+", choices=STAGES, default=["organize", "gps", "align", "proxies", "tags", "pages"])
    ap.add_argument("--tasks", nargs="+", help="restrict align/merge/split/pages to these tasks")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--codec", default="libx264", help="merge encoder (libx264, h264_videotoolbox, ...)")
    ap.add_argument("--crf", type=int, default=23)
    ap.add_argument("--hwaccel", nargs="?", const="videotoolbox", default=None, metavar="NAME",
                    help="ffmpeg hardware decoder for merge/split/proxies/tags: videotoolbox (given alone; macOS), cuda, vaapi")
    ap.add_argument("--workers", type=int, default=3, help="parallel proxy encodes")
    ap.add_argument("--timezone", help="local zone for page labels, e.g. America/Los_Angeles")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()

    cfg_path = Path(args.config).resolve()
    cfg = json.load(open(cfg_path))
    root = Path(args.root or cfg.get("root") or cfg_path.parent).expanduser()
    if not root.is_absolute():
        root = cfg_path.parent / root
    root = root.resolve()
    org = root / cfg.get("out", "organized")
    py = sys.executable
    ow = ["--overwrite"] if args.overwrite else []
    stages = [s for s in STAGES if s in args.stages]
    print(f"data root {root}\norganized {org}\nstages    {' '.join(stages)}")

    if "organize" in stages:
        run([py, SCRIPTS / "organize_sessions.py", cfg_path, "--root", root, "--build"])
    if "gps" in stages:
        run([py, SCRIPTS / "extract_gps.py", org] + ow)

    offsets_by_day = {}
    if (org / "sessions.json").exists():
        for s in json.load(open(org / "sessions.json")):
            offsets_by_day[s["day"]] = s["offsets"]

    def merge_cmd(day_dir, day, extra):
        offs = [f"{c}={v}" for c, v in offsets_by_day.get(day, {}).items()]
        return [py, SCRIPTS / "merge_experiment_videos.py", day_dir] + (["--clock-offsets"] + offs if offs else []) + extra

    if "align" in stages:
        for task, day, d in experiments(org, args.tasks):
            print(f"\n=== align {task}/{day}")
            run(merge_cmd(d, day, ["--align-only"] + ow))
    if "merge" in stages:
        for task, day, d in experiments(org, args.tasks):
            print(f"\n=== merge {task}/{day}")
            run(merge_cmd(d, day, ["--codec", args.codec, "--crf", args.crf] + (["--hwaccel", args.hwaccel] if args.hwaccel else []) + ow))
    if "split" in stages:
        for task, day, d in experiments(org, args.tasks):
            if (d / "merged" / "groups.json").exists():
                run([py, SCRIPTS / "split_spanning_recordings.py", d, "--run"] + (["--hwaccel", args.hwaccel] if args.hwaccel else []) + ow)
    if "proxies" in stages:
        run([py, SCRIPTS / "make_proxies.py", org, "--workers", args.workers] + (["--hwaccel", args.hwaccel] if args.hwaccel else [])
            + (["--tasks"] + args.tasks if args.tasks else []) + ow)
    if "tags" in stages:
        # Cameras that see the tags small (tripod views) are sampled denser so
        # brief motion-blur misses have good neighbours; the rest at 10/s.
        dense = set(cfg.get("dense_tag_cameras", []))
        cam_dirs = [(cam, root / rel) for d in cfg["days"].values() for cam, rel in d["cameras"].items()]
        for fps, dirs in ((30, [p for c, p in cam_dirs if c in dense]), (10, [p for c, p in cam_dirs if c not in dense])):
            if dirs:
                run([py, SCRIPTS / "check_for_tags.py", *dirs, "--no-recursive", "--detections", "--small-tags",
                     "--sample-fps", fps, "--workers", args.workers]
                    + (["--hwaccel", args.hwaccel] if args.hwaccel else []) + (["--force"] if args.overwrite else []))
        all_dirs = [p for _, p in cam_dirs]
        run([py, SCRIPTS / "tag_layout.py", "learn", *all_dirs, "--out", org / "tag_layout.json"])
        run([py, SCRIPTS / "tag_layout.py", "apply", *all_dirs, "--layout", org / "tag_layout.json"])
    if "pages" in stages:
        tz = ["--timezone", args.timezone] if args.timezone else []
        run([py, SCRIPTS / "make_pages.py", "sessions", org] + tz)
        for task, day, d in experiments(org, args.tasks):
            if (d / "merged" / "groups.json").exists():
                run([py, SCRIPTS / "make_pages.py", "timeline", d, "--title", f"{task} {day} capture timeline"] + tz)
    if "viewer" in stages:
        run([py, SCRIPTS / "serve_group_viewer.py", org, "--port", args.port, "--config", cfg_path])


if __name__ == "__main__":
    main()
