#!/usr/bin/env python3
"""Extract GoPro GPS tracks for every clip listed in organized/sessions.json.

Runs gopro_ros's ROS-free GPMF extractor (`gopro_to_asl_video`, built under
gopro_ros/build_noros/) on each clip and writes, next to sessions.json:

  gps_samples.csv  one row per GPS sample: day, camera, file, t_clip_s (seconds
                   into the clip), utc (corrected camera clock + t_clip_s),
                   lat, lon, alt, speed_2d, fix, dop, and the receiver's own
                   UTC when the camera provides it (GPS9: HERO11+)
  gps_summary.csv  one row per clip: sample counts, share with a 3D fix, median
                   lat/lon/alt of the fixed samples, and the horizontal spread

organize_sessions.py --build merges gps_summary.csv into the index files.
Clips without a GPS stream (e.g. camera E) get an empty summary row.

Examples:
  python scripts/extract_gps.py grapes/organized            # all clips, 4 workers
  python scripts/extract_gps.py grapes/organized --workers 6 --overwrite
"""

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

# gopro_ros checked out next to this repo, built with -DBUILD_WITHOUT_ROS=ON;
# override with --extractor or the GOPRO_EXTRACTOR env var.
DEFAULT_EXTRACTOR = Path(os.environ.get(
    "GOPRO_EXTRACTOR",
    Path(__file__).resolve().parents[2] / "gopro_ros" / "build_noros" / "gopro_to_asl_video",
))

SAMPLE_FIELDS = ["day", "camera", "file", "t_clip_s", "utc", "lat", "lon", "alt_m", "speed_2d",
                 "fix", "dop", "receiver_utc"]
SUMMARY_FIELDS = ["day", "camera", "file", "gps_samples", "gps_fix3_frac", "lat", "lon", "alt_m",
                  "gps_spread_m", "receiver_utc_start"]


def extract(exe: Path, clip: dict) -> tuple[list, dict]:
    """Run the extractor on one clip; return (sample rows, summary row)."""
    base = dict(day=clip["day"], camera=clip["camera"], file=clip["file"])
    utc0 = datetime.strptime(clip["utc_start"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    raw0 = datetime.fromisoformat(clip["raw_creation_time"]).timestamp()
    with tempfile.TemporaryDirectory() as td:
        r = subprocess.run([str(exe), "--video", clip["source"], "--asl_dir", td, "--no-symlinks"],
                           capture_output=True, text=True, errors="replace")
        gps_csv = Path(td) / "mav0" / "gps0" / "data.csv"
        if r.returncode != 0 or not gps_csv.exists():
            print(f"  {clip['day']}/{clip['camera']}/{clip['file']}: extractor failed: "
                  f"{r.stderr.strip().splitlines()[-1] if r.stderr.strip() else r.returncode}")
            return [], dict(base, gps_samples=0)
        rows = list(csv.reader(open(gps_csv)))[1:]
    samples, fixed = [], []
    for row in rows:
        ts_ns, lat, lon, alt, s2d, _s3d, fix, dop, udays, usecs = row
        t_clip = int(ts_ns) / 1e9 - raw0  # extractor stamps = creation_time + payload clock
        fix = int(fix)
        rec_utc = ""
        if int(udays) > 0:
            rec_utc = (datetime(2000, 1, 1, tzinfo=timezone.utc) + timedelta(days=int(udays), seconds=float(usecs))
                       ).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        samples.append(dict(base, t_clip_s=round(t_clip, 3),
                            utc=(utc0 + timedelta(seconds=t_clip)).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
                            lat=lat, lon=lon, alt_m=alt, speed_2d=s2d, fix=fix, dop=dop, receiver_utc=rec_utc))
        if fix >= 3:
            fixed.append((float(lat), float(lon), float(alt)))
    summary = dict(base, gps_samples=len(samples), gps_fix3_frac=round(len(fixed) / len(samples), 3) if samples else "")
    if fixed:
        lat = statistics.median(f[0] for f in fixed)
        lon = statistics.median(f[1] for f in fixed)
        # Horizontal spread: RMS distance from the median, in metres.
        import math
        k = 111_320.0
        d = [math.hypot((f[0] - lat) * k, (f[1] - lon) * k * math.cos(math.radians(lat))) for f in fixed]
        summary.update(lat=round(lat, 7), lon=round(lon, 7), alt_m=round(statistics.median(f[2] for f in fixed), 2),
                       gps_spread_m=round(math.sqrt(sum(x * x for x in d) / len(d)), 2))
    rec = next((s["receiver_utc"] for s in samples if s["receiver_utc"]), "")
    summary["receiver_utc_start"] = rec
    return samples, summary


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("organized", help="folder holding sessions.json (organize_sessions.py output)")
    ap.add_argument("--extractor", type=Path, default=DEFAULT_EXTRACTOR)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true", help="re-extract clips already in gps_summary.csv")
    args = ap.parse_args()

    out = Path(args.organized)
    if not args.extractor.is_file():
        sys.exit(f"extractor not found at {args.extractor}; build gopro_ros with -DBUILD_WITHOUT_ROS=ON "
                 f"(see README) or pass --extractor / set GOPRO_EXTRACTOR")
    clips = [c for s in json.load(open(out / "sessions.json")) for c in s["clips"]]
    done = set()
    summary_path, samples_path = out / "gps_summary.csv", out / "gps_samples.csv"
    if summary_path.exists() and not args.overwrite:
        done = {(r["day"], r["camera"], r["file"]) for r in csv.DictReader(open(summary_path))}
    todo = [c for c in clips if (c["day"], c["camera"], c["file"]) not in done]
    print(f"{len(todo)} clips to extract ({len(done)} already done)")

    new_header = not summary_path.exists() or args.overwrite
    mode = "w" if new_header else "a"
    with open(summary_path, mode, newline="") as fs, open(samples_path, mode, newline="") as fx:
        ws = csv.DictWriter(fs, fieldnames=SUMMARY_FIELDS)
        wx = csv.DictWriter(fx, fieldnames=SAMPLE_FIELDS)
        if new_header:
            ws.writeheader()
            wx.writeheader()
        with ThreadPoolExecutor(args.workers) as pool:
            for i, (samples, summary) in enumerate(pool.map(lambda c: extract(args.extractor, c), todo), start=1):
                ws.writerow(summary)
                wx.writerows(samples)
                if i % 100 == 0 or i == len(todo):
                    print(f"  {i}/{len(todo)}")
                    fs.flush()
                    fx.flush()
    print(f"wrote {summary_path} and {samples_path}")


if __name__ == "__main__":
    main()
