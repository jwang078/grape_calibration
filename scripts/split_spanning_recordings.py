#!/usr/bin/env python3
"""Cut recordings that span several captures into one file per capture.

Reads the groups.json manifest written by merge_experiment_videos.py, finds
every source clip that feeds two or more merged groups (a camera that missed
a "GoPro stop capture" and kept rolling), aligns each of those groups the same
way the merger does (audio cross-correlation around the metadata estimate) and
writes the clip's slice for that group to

    <experiment>/split/<camera>/<stem>_groupNNN.MP4

at source resolution and frame rate, audio copied, with creation_time set to
the slice start. Every camera then has exactly one recording per capture: the
originals for clips that already covered a single capture, and these slices
for the ones that didn't. The manifest is updated with a "split" entry per
group listing the slice paths.

Examples:
  python scripts/split_spanning_recordings.py "/path/day 1"                 # what would be cut
  python scripts/split_spanning_recordings.py "/path/day 1" --run --hwaccel --codec h264_videotoolbox
  python scripts/split_spanning_recordings.py "/path/day 1" --run --codec copy   # keyframe cuts, no re-encode
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from grape_calibration.config import MERGED_DIRNAME, VIDEOS_DIR
from grape_calibration.grouping import DEFAULT_MATCH_TOL_S
from grape_calibration.merging import align_window, cut_clip
from grape_calibration.video_metadata import probe_video

SPLIT_DIRNAME = "split"


def main():
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("experiment", help=f"experiment folder name under {VIDEOS_DIR}, or a path")
    ap.add_argument("--run", action="store_true", help="actually cut (default: report only)")
    ap.add_argument("--align", choices=["none", "timecode", "audio"], default="audio")
    ap.add_argument("--tol", type=float, default=DEFAULT_MATCH_TOL_S,
                    help="audio-alignment search window (s) around the metadata estimate")
    ap.add_argument("--audio_sr", type=int, default=16000)
    ap.add_argument("--codec", default="libx264",
                    help="video encoder for the slices (libx264; h264_videotoolbox / h264_nvenc are much faster), "
                         "or 'copy' for keyframe-accurate stream copy")
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--preset", default="fast")
    ap.add_argument("--bitrate", default="45M", help="target bitrate for non-libx26x encoders")
    ap.add_argument("--hwaccel", nargs="?", const="videotoolbox", default=None, metavar="NAME",
                    help="ffmpeg hardware decoder: videotoolbox (default when given alone; macOS), cuda, vaapi, ...")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    p = Path(args.experiment).expanduser()
    exp_dir = p if p.is_dir() else VIDEOS_DIR / args.experiment
    manifest_path = exp_dir / MERGED_DIRNAME / "groups.json"
    if not manifest_path.is_file():
        sys.exit(f"no manifest at {manifest_path}; run merge_experiment_videos.py first")
    manifest = json.load(open(manifest_path))
    groups = [g for g in manifest["groups"] if g["status"] == "merged"]

    uses = Counter(path for g in groups for path in g["videos"].values())
    spanning = {path for path, n in uses.items() if n >= 2}
    print(f"{len(spanning)} recordings span 2+ captures:")
    for path in sorted(spanning):
        gids = [g["group"] for g in groups if path in g["videos"].values()]
        print(f"  {Path(path).parent.name}/{Path(path).name}: groups {gids}")
    if not spanning:
        return

    jobs = [g for g in groups if spanning & set(g["videos"].values())]
    print(f"{len(jobs)} groups to cut")
    if not args.run:
        print("(dry run — pass --run to write the slices)")
        return

    split_dir = exp_dir / SPLIT_DIRNAME
    n_digits = max(2, len(str(len(manifest["groups"]))))
    for g in jobs:
        cams = sorted(g["videos"])
        videos = [probe_video(Path(g["videos"][c]), camera=c) for c in cams]
        seeks = [g["seeks_s"][c] for c in cams]
        print(f"\ngroup {g['group']:0{n_digits}d}")
        offsets, w_start, w_end = align_window(videos, args.align, seeks, args.tol, args.audio_sr)
        length = w_end - w_start
        g["split"] = {}
        for v, o in zip(videos, offsets):
            if str(v.path) not in spanning:
                continue
            out = split_dir / v.camera / f"{v.path.stem}_group{g['group']:0{n_digits}d}{v.path.suffix}"
            out.parent.mkdir(parents=True, exist_ok=True)
            g["split"][v.camera] = str(out)
            start = w_start - o
            print(f"  {v.camera}/{v.path.name} [{start:.3f}s +{length:.3f}s] -> {out.relative_to(exp_dir)}")
            if out.exists() and not args.overwrite:
                print("    exists, skipping (use --overwrite)")
                continue
            try:
                cut_clip(v, out, start, length, codec=args.codec, crf=args.crf, preset=args.preset,
                         bitrate=args.bitrate, hwaccel=args.hwaccel, quiet=not args.verbose)
            except Exception as e:
                print(f"    ERROR: {e}")
                g["split"][v.camera] = f"error: {e}"
        # Keep the manifest current after every group so an interrupted run is usable.
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)
    print(f"\nslices under {split_dir}/, manifest updated: {manifest_path}")


if __name__ == "__main__":
    main()
