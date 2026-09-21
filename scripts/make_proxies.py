#!/usr/bin/env python3
"""Make small H.264 proxies of every clip in organized/ for the sync viewer.

GoPro originals are 2.7K HEVC: Firefox cannot decode them at all and Chrome
struggles with several at once. Proxies are 640 px wide, 30 fps, H.264 with
mono AAC, keyframe every second (fast seeking) — ~1.3 Mbit/s — written to

    organized/proxies/<day>/<camera>/<file>.mp4

The viewer plays these by default and can switch to the originals. Clips are
processed shortest-session-first (demo captures before long walkthroughs);
existing proxies are skipped unless --overwrite. Hardware decode is used when
--hwaccel is given (videotoolbox on macOS, cuda/vaapi on Linux; the big cost is
decoding the HEVC source).

  python scripts/make_proxies.py /path/organized --hwaccel --workers 3
  python scripts/make_proxies.py /path/organized --tasks grasper cutter_rightsideup
"""

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from grape_calibration.config import FFMPEG


def encode(clip: dict, out: Path, width: int, fps: float, crf: int, hwaccel) -> str:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part.mp4")
    cmd = [FFMPEG, "-y", "-v", "error"]
    if hwaccel:
        cmd += ["-hwaccel", hwaccel]
    cmd += ["-i", clip["source"], "-map", "0:v:0", "-map", "0:a:0?",
            "-vf", f"fps={fps},scale={width}:-2", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
            "-g", str(round(fps)), "-pix_fmt", "yuv420p", "-c:a", "aac", "-ac", "1", "-b:a", "64k",
            "-movflags", "+faststart", str(tmp)]
    r = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    if r.returncode != 0:
        tmp.unlink(missing_ok=True)
        return f"ERROR {clip['day']}/{clip['camera']}/{clip['file']}: {r.stderr.strip().splitlines()[-1] if r.stderr.strip() else r.returncode}"
    tmp.rename(out)
    return ""


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("organized")
    ap.add_argument("--tasks", nargs="+", help="only these tasks (default: all but stray)")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--fps", type=float, default=30)
    ap.add_argument("--crf", type=int, default=26)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--hwaccel", nargs="?", const="videotoolbox", default=None, metavar="NAME",
                    help="ffmpeg hardware decoder: videotoolbox (default when given alone; macOS), cuda, vaapi, ...")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    org = Path(args.organized).resolve()
    sessions = json.load(open(org / "sessions.json"))
    clips = [c for s in sessions for c in s["clips"]
             if (args.tasks and c["task"] in args.tasks) or (not args.tasks and c["task"] != "stray")]
    clips.sort(key=lambda c: (c["task"] == "walkthrough", c["duration_s"] > 120, c["day"], c["utc_start"]))
    jobs = []
    for c in clips:
        out = org / "proxies" / c["day"] / c["camera"] / (Path(c["file"]).stem + ".mp4")
        if out.exists() and not args.overwrite:
            continue
        jobs.append((c, out))
    total_s = sum(c["duration_s"] for c, _ in jobs)
    print(f"{len(jobs)} clips to encode ({total_s / 60:.0f} min of footage), {len(clips) - len(jobs)} already done")
    t0 = time.time()
    done_s = 0.0
    with ThreadPoolExecutor(args.workers) as pool:
        for i, (msg, (c, _)) in enumerate(zip(pool.map(lambda j: encode(j[0], j[1], args.width, args.fps, args.crf, args.hwaccel), jobs), jobs), start=1):
            done_s += c["duration_s"]
            if msg:
                print(msg, flush=True)
            if i % 50 == 0 or i == len(jobs):
                el = time.time() - t0
                print(f"  {i}/{len(jobs)}  {done_s / 60:.0f} min encoded in {el / 60:.1f} min "
                      f"({done_s / max(el, 1):.1f}x realtime)", flush=True)
    print(f"proxies under {org / 'proxies'}")


if __name__ == "__main__":
    main()
