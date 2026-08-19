#!/usr/bin/env python3
"""Group multicam field recordings by timestamp and merge each group.

Scans VIDEOS_DIR/<experiment>/<camera>/*.MP4, estimates per-camera clock
offsets from the recording start times (camera wall clocks are not synced),
clusters simultaneous recordings into groups, and renders one side-by-side
merged video per multi-camera group into VIDEOS_DIR/<experiment>/merged/,
along with a groups.json manifest. Recordings with no counterpart on another
camera (accidental captures) are reported and skipped.

Examples:
  python scripts/merge_experiment_videos.py                     # all experiments
  python scripts/merge_experiment_videos.py 2026-08-18_prop_test
  python scripts/merge_experiment_videos.py 2026-08-18_prop_test --dry-run
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from grape_calibration.config import MERGED_DIRNAME, VIDEOS_DIR
from grape_calibration.grouping import DEFAULT_MATCH_TOL_S, group_videos
from grape_calibration.merging import merge_videos
from grape_calibration.video_metadata import probe_camera_dir


def process_experiment(exp_dir: Path, args) -> None:
    camera_dirs = sorted(
        d for d in exp_dir.iterdir() if d.is_dir() and d.name != MERGED_DIRNAME
    )
    videos_by_camera = {d.name: probe_camera_dir(d) for d in camera_dirs}
    videos_by_camera = {c: vs for c, vs in videos_by_camera.items() if vs}
    if not videos_by_camera:
        print(f"{exp_dir.name}: no videos found, skipping")
        return

    print(f"\n=== {exp_dir.name} ===")
    for cam, vs in videos_by_camera.items():
        print(f"{cam}: {len(vs)} videos")

    groups, offsets = group_videos(videos_by_camera, tol=args.tol)
    print("estimated clock offsets (s, added to each camera to align):")
    for cam, off in sorted(offsets.items()):
        print(f"  {cam}: {off:+.1f}")

    manifest = []
    merge_jobs = []
    for i, g in enumerate(groups, start=1):
        stamp = g.start.strftime("%H-%M-%S")
        members = ", ".join(f"{v.camera}/{v.path.name} ({v.duration:.1f}s)" for v in g.videos)
        if len(g.videos) < 2:
            print(f"group {i:02d} @ {stamp}: {members} — unmatched, skipping")
            status = "unmatched"
        else:
            print(f"group {i:02d} @ {stamp}: {members}")
            status = "merged"
        entry = {
            "group": i,
            "start": g.start.isoformat(),
            "videos": {v.camera: str(v.path) for v in g.videos},
            "status": status,
        }
        manifest.append(entry)
        if len(g.videos) >= 2:
            merge_jobs.append((entry, g, exp_dir / MERGED_DIRNAME / f"group{i:02d}_{stamp}.mp4"))

    if args.dry_run:
        return

    merged_dir = exp_dir / MERGED_DIRNAME
    merged_dir.mkdir(exist_ok=True)
    for entry, g, out in merge_jobs:
        entry["output"] = str(out)
        if out.exists() and not args.overwrite:
            print(f"\ngroup {entry['group']:02d}: {out.name} exists, skipping (use --overwrite)")
            continue
        print(f"\nmerging group {entry['group']:02d} -> {out.name}")
        try:
            merge_videos(
                g.videos,
                out,
                align=args.align,
                height=args.height,
                audio_sr=args.audio_sr,
                crf=args.crf,
                preset=args.preset,
                quiet=not args.verbose,
            )
        except Exception as e:
            print(f"  ERROR merging group {entry['group']:02d}: {e}")
            entry["status"] = f"error: {e}"

    with open(merged_dir / "groups.json", "w") as f:
        json.dump(
            {"experiment": exp_dir.name, "clock_offsets_s": offsets, "groups": manifest},
            f,
            indent=2,
        )
    print(f"\nwrote {merged_dir / 'groups.json'}")
    print(f"merged folder: {merged_dir}/")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "experiment",
        nargs="*",
        help=f"experiment folder name(s) under {VIDEOS_DIR} (default: all)",
    )
    ap.add_argument("--align", choices=["none", "timecode", "audio"], default="audio",
                    help="within-group frame alignment (default audio)")
    ap.add_argument("--tol", type=float, default=DEFAULT_MATCH_TOL_S,
                    help="max start-time difference (s) for same-group matching")
    ap.add_argument("--height", type=int, default=720, help="per-video scaled height in px")
    ap.add_argument("--audio_sr", type=int, default=16000,
                    help="resample rate for audio cross-correlation")
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--preset", default="fast")
    ap.add_argument("--dry-run", action="store_true", help="only report grouping, don't merge")
    ap.add_argument("--overwrite", action="store_true", help="re-render existing outputs")
    ap.add_argument("--verbose", action="store_true", help="show full ffmpeg commands/output")
    args = ap.parse_args()

    if args.experiment:
        exp_dirs = [VIDEOS_DIR / name for name in args.experiment]
        for d in exp_dirs:
            if not d.is_dir():
                sys.exit(f"no such experiment: {d}")
    else:
        exp_dirs = sorted(d for d in VIDEOS_DIR.iterdir() if d.is_dir())
        if not exp_dirs:
            sys.exit(f"no experiments found under {VIDEOS_DIR}")

    for d in exp_dirs:
        process_experiment(d, args)


if __name__ == "__main__":
    main()
