#!/usr/bin/env python3
"""Sort GoPro recordings from several days into task folders (symlinks).

Reads a JSON config naming, per day, the camera folders (one per GoPro id),
probes every clip (cached), estimates each camera's clock offset to the day's
reference camera (see grape_calibration.grouping), and splits each day into
*sessions*: runs of clips with no gap longer than `session_gap_s`. Each
session gets a task label — by rule, unless the config overrides it — and the
clips are linked into

    <out>/<task>/<day>/<camera>/<original name>   -> the original file

plus an `index.csv` per task/day and one for everything, giving each clip's
raw creation_time, its camera's clock offset and the corrected UTC start, so
recordings stay time-associated across GoPros. Original files are untouched.

Config (camera paths are relative to the data root: `--root`, else the
config's "root", else the config file's folder; "out" likewise):

  {
    "root": "/data/grapes",        # optional; --root overrides
    "out": "organized",
    "session_gap_s": 900,          # new session after this long a gap
    "long_video_s": 600,           # recordings this long are walkthroughs, not demos
    "reference_cameras": ["E", "G"],  # cameras whose clock is true UTC, in order of preference
    "days": {
      "day1": {"cameras": {"B": "day 1/data from gopro B", "E": "..."}},
      "day2": {"cameras": {...}}
    },
    "clock_offsets": {"day3": {"G": -25200}},     # manual overrides (s, added to that camera)
    "labels": {                                   # overrides, by session, camera, time range or file
      "day1/S3": "cutter_upsidedown",
      "day2/S1/D": "grasper",
      "day1/S9/2026-09-10T23:35:12Z..2026-09-11T00:05:40Z": "cutter_upsidedown",
      "day1/S9/E/GX010400.MP4": "stray"
    },
    "notes": {"day1/S6": "static cutter camera E upside down"}   # free text, kept in sessions.json/index.csv
  }

Default rules: a recording (GoPro chapters GX01xxxx, GX02xxxx, ... count as
one) longer than `long_video_s` -> "walkthrough"; a session with the grasper
camera (B) -> "grasper"; otherwise -> "cutter" (add the orientation via a
label override: cutter_rightsideup / cutter_upsidedown); a session more than
two days away from the day's main run -> "stray". Label overrides may name a
session, a session/camera, a session/<start>..<end> UTC time range (clips whose
corrected start falls inside it), or a session/camera/file; precedence is
file > time range > camera > session.

Examples:
  python scripts/organize_sessions.py grapes/organize.json            # report sessions
  python scripts/organize_sessions.py grapes/organize.json --build    # write the symlink tree
  python scripts/organize_sessions.py grapes/organize.json --rescan   # ignore the metadata cache
"""

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from grape_calibration.config import VIDEO_SUFFIXES
from grape_calibration.grouping import DEFAULT_MATCH_TOL_S, estimate_clock_offset
from grape_calibration.video_metadata import probe_video

GRASPER_CAMERA = "B"
MIN_OFFSET_MATCHES = 5  # fewer matched starts than this -> offset estimate is untrusted


def probe_all(cfg: dict, base: Path, cache: Path, rescan: bool) -> dict:
    """{day: {camera: [clip dict, ...]}} with a JSON cache keyed by path."""
    cached = {} if rescan or not cache.exists() else json.load(open(cache))
    out = {}
    for day, dcfg in cfg["days"].items():
        out[day] = {}
        for cam, rel in dcfg["cameras"].items():
            d = base / rel
            if not d.is_dir():
                sys.exit(f"{day}/{cam}: no such folder {d}")
            paths = sorted(p for p in d.iterdir() if p.suffix.lower() in VIDEO_SUFFIXES)
            todo = [p for p in paths if str(p) not in cached]
            if todo:
                print(f"probing {day}/{cam}: {len(todo)} clips")
                with ThreadPoolExecutor(8) as pool:
                    for v in pool.map(lambda p: probe_video(p, cam), todo):
                        cached[str(v.path)] = dict(
                            name=v.path.name, creation_time=v.start_time.isoformat() if v.start_time else None,
                            duration=v.duration, fps=v.fps, width=v.width, height=v.height,
                        )
            out[day][cam] = [dict(cached[str(p)], path=str(p), camera=cam) for p in paths]
    cache.parent.mkdir(parents=True, exist_ok=True)
    json.dump(cached, open(cache, "w"), indent=1)
    return out


def day_offsets(day: str, cams: dict, overrides: dict, tol: float, preferred: list) -> dict:
    """Clock offset per camera (seconds added to its creation_time). The
    reference (offset 0) is the first of `preferred` present, else the camera
    with the most clips."""
    starts = {
        c: [datetime.fromisoformat(v["creation_time"]).timestamp() for v in vs if v["creation_time"]]
        for c, vs in cams.items()
    }
    ref = next((c for c in preferred if c in starts), None) or max(starts, key=lambda c: len(starts[c]))
    offsets = {ref: 0.0}
    for cam in cams:
        if cam == ref:
            continue
        if cam in overrides:
            offsets[cam] = float(overrides[cam])
            continue
        off, n = estimate_clock_offset(starts[ref], starts[cam], tol)
        if n < MIN_OFFSET_MATCHES:
            print(f"WARNING {day}/{cam}: only {n} starts match {ref}; offset {off:+.0f}s untrusted, "
                  f"using 0 — set clock_offsets.{day}.{cam} in the config")
            off = 0.0
        offsets[cam] = off
    return offsets


def build_sessions(cfg: dict, data: dict, tol: float) -> list:
    gap = cfg.get("session_gap_s", 900)
    long_s = cfg.get("long_video_s", 600)
    labels = cfg.get("labels", {})
    notes = cfg.get("notes", {})
    # Time-range overrides: "<day>/<S>/<start>..<end>" with ISO-8601 UTC stamps.
    ranges = defaultdict(list)
    for key, label in labels.items():
        m = re.match(r"^([^/]+)/(S\d+)/(\S+)\.\.(\S+)$", key)
        if m:
            a, b = (datetime.fromisoformat(t.replace("Z", "+00:00")).timestamp() for t in m.group(3, 4))
            ranges[f"{m.group(1)}/{m.group(2)}"].append((a, b, label))
    sessions = []
    for day, cams in data.items():
        offsets = day_offsets(day, cams, cfg.get("clock_offsets", {}).get(day, {}), tol,
                              cfg.get("reference_cameras", []))
        # GoPro chapters GX01nnnn, GX02nnnn, ... are one recording split at
        # 4 GB; later chapters carry the first chapter's creation_time, so
        # their real start is shifted by the preceding chapters' durations.
        chapters = defaultdict(list)
        for cam, vs in cams.items():
            for v in vs:
                chapters[(cam, v["name"][4:8])].append(v)
        clips = []
        for (cam, _rec), vs in chapters.items():
            vs.sort(key=lambda v: v["name"])
            rec_s = sum(v["duration"] for v in vs)
            shift = 0.0
            for v in vs:
                if not v["creation_time"]:
                    print(f"WARNING {day}/{cam}/{v['name']}: no creation_time, skipped")
                    continue
                raw = datetime.fromisoformat(v["creation_time"]).timestamp()
                same_stamp = v is not vs[0] and v["creation_time"] == vs[0]["creation_time"]
                start = raw + offsets[cam] + (shift if same_stamp else 0.0)
                clips.append(dict(v, day=day, raw_start=raw, offset=offsets[cam], start=start,
                                  recording_s=rec_s, chapter_shift_s=shift if same_stamp else 0.0))
                shift += v["duration"]
        clips.sort(key=lambda c: c["start"])
        # Split at gaps; clips from long before the day's main run (stray
        # captures from earlier months) form their own small sessions.
        runs = []
        for c in clips:
            if not runs or c["start"] - runs[-1]["end"] > gap:
                runs.append(dict(start=c["start"], end=c["start"] + c["duration"], clips=[]))
            runs[-1]["clips"].append(c)
            runs[-1]["end"] = max(runs[-1]["end"], c["start"] + c["duration"])
        main_start = max(runs, key=lambda r: len(r["clips"]))["start"]
        for i, r in enumerate(runs, start=1):
            sid = f"{day}/S{i}"
            by_cam = defaultdict(list)
            for c in r["clips"]:
                by_cam[c["camera"]].append(c)
            n_by_cam = {cam: len(v) for cam, v in sorted(by_cam.items())}
            # Rule-based label per session, refined per camera and per recording.
            if abs(r["start"] - main_start) > 2 * 86400:
                auto = "stray"
            elif GRASPER_CAMERA in by_cam and len(by_cam[GRASPER_CAMERA]) >= 5:
                auto = "grasper"
            else:
                auto = "cutter"
            session_label = labels.get(sid, auto)
            cam_labels = {}
            for cam, v in by_cam.items():
                cam_labels[cam] = labels.get(f"{sid}/{cam}", session_label)
                for c in v:
                    task = cam_labels[cam]
                    if session_label != "stray" and c["recording_s"] > long_s and f"{sid}/{cam}" not in labels:
                        task = "walkthrough"
                    for a, b, label in ranges.get(sid, []):
                        if a <= c["start"] <= b:
                            task = label
                    c["session"] = sid
                    c["task"] = labels.get(f"{sid}/{cam}/{c['name']}", task)
                    c["note"] = notes.get(sid, "")
            task_summary = {cam: sorted({c["task"] for c in v}) for cam, v in sorted(by_cam.items())}
            sessions.append(dict(id=sid, day=day, start=r["start"], end=r["end"], offsets=offsets,
                                 n_by_cam=n_by_cam, labels=task_summary, note=notes.get(sid, ""),
                                 clips=r["clips"]))
    return sessions


def utc(t: float) -> str:
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


FIELDS = ["task", "day", "session", "camera", "file", "utc_start", "duration_s", "raw_creation_time",
          "clock_offset_s", "fps", "width", "height", "session_note", "source"]
GPS_FIELDS = ["gps_samples", "gps_fix3_frac", "lat", "lon", "alt_m", "gps_spread_m"]


def row(c: dict) -> dict:
    return dict(task=c["task"], day=c["day"], session=c["session"].split("/")[1], camera=c["camera"],
                file=c["name"], utc_start=utc(c["start"]), duration_s=round(c["duration"], 3),
                raw_creation_time=c["creation_time"], clock_offset_s=round(c["offset"], 1),
                fps=round(c["fps"], 3), width=c["width"], height=c["height"], session_note=c.get("note", ""),
                source=c["path"])


def write_csv(path: Path, rows: list, fields: list = FIELDS) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="JSON config (see module docstring)")
    ap.add_argument("--root", help="data root the config's camera paths are relative to")
    ap.add_argument("--build", action="store_true", help="write the symlink tree and index files")
    ap.add_argument("--rescan", action="store_true", help="ignore the cached metadata")
    ap.add_argument("--tol", type=float, default=DEFAULT_MATCH_TOL_S)
    args = ap.parse_args()

    cfg_path = Path(args.config).expanduser().resolve()
    cfg = json.load(open(cfg_path))
    base = Path(args.root or cfg.get("root") or cfg_path.parent).expanduser()
    if not base.is_absolute():
        base = cfg_path.parent / base
    base = base.resolve()
    out = base / cfg.get("out", "organized")
    print(f"data root: {base}\noutput:    {out}")
    data = probe_all(cfg, base, out / "metadata_cache.json", args.rescan)
    sessions = build_sessions(cfg, data, args.tol)

    print("\nsessions (times in UTC after clock correction):")
    for s in sessions:
        offs = ", ".join(f"{c}{o:+.0f}" for c, o in sorted(s["offsets"].items()) if o)
        mins = (s["end"] - s["start"]) / 60
        lab = ", ".join(f"{c}:{'/'.join(t)}" for c, t in s["labels"].items())
        print(f"  {s['id']:9s} {utc(s['start'])} – {utc(s['end'])[11:]}  ({mins:5.1f} min)  "
              f"{s['n_by_cam']}  -> {lab}" + (f"   offsets: {offs}" if offs else "")
              + (f"\n            note: {s['note']}" if s["note"] else ""))
    all_clips = [c for s in sessions for c in s["clips"]]
    by_task = defaultdict(int)
    for c in all_clips:
        by_task[c["task"]] += 1
    print("\nclips per task:", dict(sorted(by_task.items())))

    json.dump(
        [dict(s, clips=[row(c) for c in s["clips"]]) for s in sessions],
        open(out / "sessions.json", "w"), indent=1, default=str,
    )
    print(f"wrote {out / 'sessions.json'}")
    if not args.build:
        print("(pass --build to write the symlink tree)")
        return

    # Rebuild the tree from scratch: only symlinks and index files live here.
    for task_dir in [d for d in out.iterdir() if d.is_dir()]:
        for p in sorted(task_dir.rglob("*"), reverse=True):
            if p.is_symlink() or p.name == "index.csv":
                p.unlink()
            elif p.is_dir() and not any(p.iterdir()):
                p.rmdir()
        if not any(task_dir.iterdir()):
            task_dir.rmdir()
    # Per-clip GPS summary from extract_gps.py, if it has been run.
    gps = {}
    fields = FIELDS
    if (out / "gps_summary.csv").exists():
        gps = {(g["day"], g["camera"], g["file"]): g for g in csv.DictReader(open(out / "gps_summary.csv"))}
        fields = FIELDS + GPS_FIELDS
        print(f"GPS summary found for {len(gps)} clips")
    rows = []
    per_dir = defaultdict(list)
    for c in all_clips:
        d = out / c["task"] / c["day"] / c["camera"]
        d.mkdir(parents=True, exist_ok=True)
        link = d / c["name"]
        link.symlink_to(Path(c["path"]))
        r = row(c)
        r.update({k: v for k, v in gps.get((c["day"], c["camera"], c["name"]), {}).items() if k in GPS_FIELDS})
        rows.append(r)
        per_dir[out / c["task"] / c["day"]].append(r)
    for d, rs in per_dir.items():
        write_csv(d / "index.csv", sorted(rs, key=lambda r: (r["utc_start"], r["camera"])), fields)
    write_csv(out / "index.csv", sorted(rows, key=lambda r: (r["task"], r["day"], r["utc_start"], r["camera"])), fields)
    print(f"linked {len(rows)} clips under {out}/  (index.csv per task/day and at the root)")


if __name__ == "__main__":
    main()
