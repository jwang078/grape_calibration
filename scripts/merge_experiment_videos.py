#!/usr/bin/env python3
"""Group multicam field recordings by timestamp and merge each group.

Scans <experiment>/<camera>/*.MP4, estimates per-camera clock offsets from
the recording start times (camera wall clocks are not synced), clusters
simultaneous recordings into groups, and renders one side-by-side merged
video per multi-camera group into <experiment>/merged/, along with a
groups.json manifest. Recordings with no counterpart on another camera
(accidental captures) are reported and skipped.

A camera that missed a "GoPro stop capture" voice command keeps recording
through the following captures; its long clip is then seeked into and
trimmed for each group it spans, so every merged video is the shortest
common window of its members (see grape_calibration.grouping).

Examples:
  python scripts/merge_experiment_videos.py                     # all experiments under VIDEOS_DIR
  python scripts/merge_experiment_videos.py 2026-08-18_prop_test
  python scripts/merge_experiment_videos.py 2026-08-18_prop_test --dry-run
  # an experiment folder anywhere, with camera names mapped to subfolders:
  python scripts/merge_experiment_videos.py "/path/day 1" \\
      --cameras "B=data from gopro B" "E=data from gopro E" "G=data from gopro G"
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from grape_calibration.config import MERGED_DIRNAME, VIDEOS_DIR
from grape_calibration.grouping import DEFAULT_MATCH_TOL_S, group_videos
from grape_calibration.merging import align_window, merge_videos
from grape_calibration.video_metadata import probe_camera_dir


def process_experiment(exp_dir: Path, args) -> None:
    if args.cameras:
        camera_dirs = {}
        for spec in args.cameras:
            name, _, sub = spec.partition("=")
            camera_dirs[name] = exp_dir / (sub or name)
    else:
        camera_dirs = {
            d.name: d
            for d in sorted(exp_dir.iterdir())
            if d.is_dir() and d.name != MERGED_DIRNAME
        }
    for name, d in camera_dirs.items():
        if not d.is_dir():
            sys.exit(f"camera {name}: no such folder {d}")
    videos_by_camera = {name: probe_camera_dir(d, camera=name) for name, d in camera_dirs.items()}
    videos_by_camera = {c: vs for c, vs in videos_by_camera.items() if vs}
    if not videos_by_camera:
        print(f"{exp_dir.name}: no videos found, skipping")
        return

    print(f"\n=== {exp_dir.name} ===")
    for cam, vs in videos_by_camera.items():
        print(f"{cam}: {len(vs)} videos")

    given = dict(spec.split("=") for spec in (args.clock_offsets or []))
    given = {cam: float(v) for cam, v in given.items()}
    groups, offsets = group_videos(videos_by_camera, tol=args.tol, offsets=given or None)
    print("clock offsets (s, added to each camera to align; * = given):")
    for cam, off in sorted(offsets.items()):
        print(f"  {cam}: {off:+.1f}{' *' if cam in given else ''}")

    # Carry alignment/split records over from an earlier manifest (matched by members).
    previous = {}
    prev_path = exp_dir / MERGED_DIRNAME / "groups.json"
    if prev_path.exists():
        for e in json.load(open(prev_path)).get("groups", []):
            previous[tuple(sorted(e["videos"].items()))] = e
    manifest = []
    merge_jobs = []
    n_digits = max(2, len(str(len(groups))))
    for i, g in enumerate(groups, start=1):
        stamp = g.start.strftime("%H-%M-%S")
        members = ", ".join(
            f"{v.camera}/{v.path.name}"
            + (f"@{g.seeks[v.camera]:.0f}s" if g.seeks[v.camera] > 1 else "")
            for v in g.videos
        )
        if len(g.videos) < args.min_cameras:
            print(f"group {i:0{n_digits}d} @ {stamp}: {members} — unmatched, skipping")
            status = "unmatched"
        else:
            print(f"group {i:0{n_digits}d} @ {stamp}: {g.length:5.1f}s  {members}")
            status = "merged"
        entry = {
            "group": i,
            "start": g.start.isoformat(),
            "length_s": round(g.length, 3),
            "videos": {v.camera: str(v.path) for v in g.videos},
            "seeks_s": {cam: round(s, 3) for cam, s in g.seeks.items()},
            "status": status,
        }
        old = previous.get(tuple(sorted(entry["videos"].items())))
        if old:
            for k in ("aligned_seeks_s", "aligned_length_s", "split", "output", "tags", "note"):
                if k in old:
                    entry[k] = old[k]
        manifest.append(entry)
        if status == "merged":
            out = exp_dir / MERGED_DIRNAME / f"group{i:0{n_digits}d}_{stamp}.mp4"
            merge_jobs.append((entry, g, out))

    n_merge = len(merge_jobs)
    print(f"\n{n_merge} groups to merge, {len(groups) - n_merge} unmatched")
    if args.dry_run:
        return

    merged_dir = exp_dir / MERGED_DIRNAME
    merged_dir.mkdir(exist_ok=True)
    if args.groups:
        merge_jobs = [j for j in merge_jobs if j[0]["group"] in args.groups]

    def write_manifest():
        with open(merged_dir / "groups.json", "w") as f:
            json.dump(
                {"experiment": exp_dir.name, "clock_offsets_s": offsets, "groups": manifest},
                f,
                indent=2,
            )

    for entry, g, out in merge_jobs:
        entry["output"] = str(out)
    write_manifest()  # written up front so an interrupted run still has it
    def record_alignment(entry, g, offsets, w_start, w_end):
        # Seconds into each file where the aligned common window starts.
        entry["aligned_seeks_s"] = {
            v.camera: round(w_start - o, 4) for v, o in zip(g.videos, offsets)
        }
        entry["aligned_length_s"] = round(w_end - w_start, 4)

    for n_done, (entry, g, out) in enumerate(merge_jobs, start=1):
        seeks = [g.seeks[v.camera] for v in g.videos]
        if args.align_only:
            if "aligned_seeks_s" in entry and not args.overwrite:
                continue
            print(f"\naligning group {entry['group']} ({n_done}/{len(merge_jobs)})")
            try:
                record_alignment(entry, g, *align_window(g.videos, args.align, seeks, args.tol, args.audio_sr, args.extent))
            except Exception as e:
                print(f"  ERROR aligning group {entry['group']}: {e}")
                entry["status"] = f"error: {e}"
            if n_done % 25 == 0:
                write_manifest()
            continue
        if out.exists() and not args.overwrite:
            print(f"\ngroup {entry['group']}: {out.name} exists, skipping (use --overwrite)")
            continue
        print(f"\nmerging group {entry['group']} -> {out.name}")
        try:
            alignment = merge_videos(
                g.videos,
                out,
                align=args.align,
                extent=args.extent,
                seeks=seeks,
                search=args.tol,
                height=args.height,
                audio_sr=args.audio_sr,
                codec=args.codec,
                crf=args.crf,
                preset=args.preset,
                bitrate=args.bitrate,
                hwaccel=args.hwaccel,
                quiet=not args.verbose,
            )
            record_alignment(entry, g, *alignment)
        except Exception as e:
            print(f"  ERROR merging group {entry['group']}: {e}")
            entry["status"] = f"error: {e}"

    write_manifest()
    print(f"\nwrote {merged_dir / 'groups.json'}")
    print(f"merged folder: {merged_dir}/")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "experiment",
        nargs="*",
        help=f"experiment folder name(s) under {VIDEOS_DIR}, or path(s) to experiment folders (default: all)",
    )
    ap.add_argument("--cameras", nargs="+", metavar="NAME=SUBDIR",
                    help="camera subfolders to use (default: every subfolder); "
                         "NAME is the label in the merged video")
    ap.add_argument("--align", choices=["none", "timecode", "audio"], default="audio",
                    help="within-group frame alignment (default audio)")
    ap.add_argument("--extent", choices=["intersect", "pad"], default="intersect",
                    help="render the shortest common window (intersect, default) "
                         "or the union with black padding (pad)")
    ap.add_argument("--tol", type=float, default=DEFAULT_MATCH_TOL_S,
                    help="max start-time difference (s) for same-group matching; "
                         "also the audio-alignment search window around the metadata estimate")
    ap.add_argument("--clock-offsets", nargs="+", metavar="CAM=SECONDS",
                    help="known per-camera clock offsets (skip the estimate for these cameras)")
    ap.add_argument("--min-cameras", type=int, default=2,
                    help="only merge groups with at least this many cameras (default 2)")
    ap.add_argument("--groups", type=int, nargs="+", help="only merge these group numbers")
    ap.add_argument("--height", type=int, default=720, help="per-video scaled height in px")
    ap.add_argument("--audio_sr", type=int, default=16000,
                    help="resample rate for audio cross-correlation")
    ap.add_argument("--codec", default="libx264",
                    help="ffmpeg video encoder (libx264, h264_videotoolbox, ...)")
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--preset", default="fast")
    ap.add_argument("--bitrate", default="12M", help="target bitrate for non-libx264 encoders")
    ap.add_argument("--hwaccel", nargs="?", const="videotoolbox", default=None, metavar="NAME",
                    help="ffmpeg hardware decoder: videotoolbox (default when given alone; macOS), cuda, vaapi, ...")
    ap.add_argument("--dry-run", action="store_true", help="only report grouping, don't merge")
    ap.add_argument("--align-only", action="store_true",
                    help="compute and record the alignment in groups.json without rendering")
    ap.add_argument("--overwrite", action="store_true", help="re-render existing outputs")
    ap.add_argument("--verbose", action="store_true", help="show full ffmpeg commands/output")
    args = ap.parse_args()

    if args.experiment:
        exp_dirs = []
        for name in args.experiment:
            p = Path(name).expanduser()
            exp_dirs.append(p if p.is_dir() else VIDEOS_DIR / name)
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
