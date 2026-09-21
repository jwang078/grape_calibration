#!/usr/bin/env python
"""
Scan folders of videos for ArUco tags and record detection statistics.

Give it one or more folders; every subfolder containing videos is found automatically.
Videos are grouped by the folder they sit in (e.g. "day 2/E"). For each folder the script
prints a summary (dominant tag, mismatching videos, best/worst videos) and writes an
aruco_stats/ subfolder into that folder containing aruco_tags.json (per-video and
per-tag statistics) and PNG plots:
    tag_prevalence.png           how many videos each tag is present in
    presence_heatmap.png         videos x tags, % of frames each tag was detected
  and, for every "prominent" tag N (present in more than --prominent of the folder's
  analyzed videos, default 30%; at least the dominant tag):
    tag_percent_per_video_tagN.png  detection % per video (bars, below-threshold in orange)
    timeline_tagN.png               when tag N was detected in each video (x = % of video length)
    size_vs_percent_tagN.png        tag N size in the frame vs detection %
    dropouts_tagN.png               tag N dropouts per minute per video
  plus report.html: a clickable page with links to the best / worst / mismatched videos,
  the plots, and a table of every video (open it in a browser).
  Browsers (Chrome especially) often cannot play GoPro HEVC video, so to make the report's
  links open videos in QuickTime Player instead, leave this running in a terminal:
      python check_for_tags.py --serve
  and then click links in report.html (the page shows "opener connected" at the top).
Use --replot to regenerate the plots and report from existing JSON without rescanning.

Re-running is incremental: a video whose stats are already in aruco_tags.json is not
decoded again unless the file changed (size/mtime) or the detection settings changed.
New videos are analyzed, removed videos are dropped from the stats. --force rescans all.

Videos longer than --max-duration seconds (default 120) are skipped: those are the
walk-around imaging videos that don't need tag tracking. Skipped videos are printed and
listed in the JSON.

By default only keyframes are decoded (GoPro HEVC has one keyframe per second), which
is ~5x faster than decoding every frame, and several videos are processed in parallel.
Frame skipping is pointless with full decoding: decoding, not detection, is the cost.

Examples:
    # scan all of day 1 and day 2
    /Users/himty/miniconda3/envs/jupyter/bin/python check_for_tags.py \\
        "/Users/himty/Desktop/Serious_Stuff/CMU/Year 4/grapes/day 1" \\
        "/Users/himty/Desktop/Serious_Stuff/CMU/Year 4/grapes/day 2"

    # PASS/FAIL each video on whether tag 0 is present
    /Users/himty/miniconda3/envs/jupyter/bin/python check_for_tags.py \\
        "/Users/himty/Desktop/Serious_Stuff/CMU/Year 4/grapes/day 2/E" --tag-id 0

    # denser sampling: decode everything and test 5 frames per second (slow)
    /Users/himty/miniconda3/envs/jupyter/bin/python check_for_tags.py \\
        "/Users/himty/Desktop/Serious_Stuff/CMU/Year 4/grapes/day 2/D" --sample-fps 5

Options:
    --tag-id        ArUco marker ID that should be present (optional; omit to auto-detect)
    --dict          ArUco dictionary name (default DICT_4X4_50)
    --max-duration  Skip videos longer than this many seconds (default 120; 0 = no limit)
    --sample-fps    Decode all frames and test this many per second instead of keyframes only
    --threshold     Fraction of sampled frames an ID must appear in to count as "present" (default 0.5)
    --scale         Downscale factor before detection (default 0.5, or 1.0 with --small-tags)
    --small-tags    Full resolution + detector parameters tuned for small (25-45 px) tags.
                    ~3x slower than the default; reads 10-20% more tags in far/small-tag videos.
    --workers       Videos processed in parallel (default 4)
    --top           How many best/worst videos to list per folder (default 5)
    --prominent     A tag gets its own plots if present in more than this fraction of videos (default 0.3)
    --ext           Video extensions to include (default mp4 mov avi)
    --no-recursive  Only look at videos directly inside the given folder(s)
    --stats-dir     Name of the stats subfolder written into each video folder (default aruco_stats)
    --json-name     Name of the JSON inside the stats folder (default aruco_tags.json)
    --no-json       Don't write any stats folders (JSON or plots)
    --no-plots      Write the JSON only
    --replot        Only regenerate plots + report from existing JSON files (no video decoding)
    --force         Ignore cached per-video results and re-analyze every video
    --serve         Run the local "video opener" so report.html links open videos in QuickTime
    --port          Port for --serve (default 8765)
    --ffmpeg        Path to ffmpeg (default: the one next to this python, else on PATH)
    --hwaccel [NAME] ffmpeg hardware decoder (videotoolbox when given alone; cuda, vaapi, ...);
                    the 2.7K HEVC decode is the bottleneck
    --detections    Also write aruco_stats/detections.csv: one row per detected marker per
                    sampled frame (file, t_s, tag_id, normalized corners x0,y0..x3,y3,
                    side_px, stable = also seen in an adjacent sample), for overlays (the
                    group viewer draws them). Implies --sample-fps 10 unless given, so
                    timestamps are exact (t = k / fps). Tags that are small in the frame
                    (< ~50 px at 2.7K, e.g. a tag cube seen from a tripod) need
                    --small-tags: full resolution + tuned thresholds finds ~5x more.

Per-video stats recorded in the JSON:
    frames_sampled, total_frames, duration_s, fps, width, height, sample_interval_s
    frames_with_any_tag_pct, mean_tags_per_frame, max_tags_in_frame, distinct_tags
    per tag: percent, frames, first_s, last_s, longest_run_s, longest_gap_s,
             appearances (absent->present transitions), dropouts (present->absent
             transitions), dropouts_per_min, mean_side_px (full-res), mean_side_frac
             (side / frame width), mean_center (normalized x, y), presence (one char per
             sampled frame: 1 = detected, 0 = not)
Per-folder: dominant_tag, prominent_tags, prominent_tag_stats (per tag: videos_present,
            mean_percent, total_dropouts, videos_missing), tag_prevalence (videos each tag is present in),
            best_videos / worst_videos by dominant-tag percent, mismatched_videos,
            skipped_videos (too long), unreadable_videos.
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np


# ----------------------------------------------------------------------------- detection
_DETECTOR = None


def tune_for_small_tags(params):
    """Detector parameters that read small (25-45 px) tags noticeably better; ~10-20% more detections."""
    params.adaptiveThreshWinSizeMin = 3
    params.adaptiveThreshWinSizeMax = 53
    params.adaptiveThreshWinSizeStep = 4
    params.minMarkerPerimeterRate = 0.005
    params.perspectiveRemovePixelPerCell = 8
    return params


def get_detector(dict_name, small_tags=False):
    """Return detect(gray) -> (corners, ids); works on old (<4.7) and new OpenCV ArUco APIs."""
    global _DETECTOR
    if _DETECTOR is not None:
        return _DETECTOR
    if not hasattr(cv2, "aruco"):
        sys.exit(
            "cv2.aruco not found. Install OpenCV with contrib modules:\n"
            "  /Users/himty/miniconda3/envs/jupyter/bin/pip install opencv-contrib-python"
        )
    dict_id = getattr(cv2.aruco, dict_name, None)
    if dict_id is None:
        sys.exit(f"Unknown ArUco dictionary {dict_name!r}")

    if hasattr(cv2.aruco, "ArucoDetector"):  # OpenCV >= 4.7
        params = cv2.aruco.DetectorParameters()
        if small_tags:
            tune_for_small_tags(params)
        detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(dict_id), params)

        def detect(gray):
            corners, ids, _ = detector.detectMarkers(gray)
            return corners, ids
    else:  # OpenCV < 4.7 (e.g. 4.4.0 in the jupyter env)
        dictionary = cv2.aruco.Dictionary_get(dict_id)
        params = cv2.aruco.DetectorParameters_create()
        if small_tags:
            tune_for_small_tags(params)

        def detect(gray):
            corners, ids, _ = cv2.aruco.detectMarkers(gray, dictionary, parameters=params)
            return corners, ids

    _DETECTOR = detect
    return detect


# ----------------------------------------------------------------------------- frame sources
def probe(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    info = {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": round(float(cap.get(cv2.CAP_PROP_FPS)) or 0.0, 3),
        "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    cap.release()
    if info["width"] <= 0 or info["height"] <= 0:
        return None
    info["duration_s"] = round(info["total_frames"] / info["fps"], 2) if info["fps"] else 0.0
    return info


def iter_frames_ffmpeg(path, info, scale, sample_fps, ffmpeg, threads, hwaccel=False):
    """Yield grayscale frames. sample_fps=None -> keyframes only (fast); else decode all and pick N/s."""
    w = max(2, int(info["width"] * scale)) // 2 * 2
    h = max(2, int(info["height"] * scale)) // 2 * 2
    vf = f"scale={w}:{h}" if sample_fps is None else f"fps={sample_fps},scale={w}:{h}"
    cmd = [ffmpeg, "-v", "error", "-nostdin", "-threads", str(threads)]
    if hwaccel:
        cmd += ["-hwaccel", hwaccel]
    if sample_fps is None:
        cmd += ["-skip_frame", "nokey"]
    cmd += ["-i", str(path), "-vsync", "vfr", "-vf", vf, "-pix_fmt", "gray", "-f", "rawvideo", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    n = w * h
    try:
        while True:
            buf = proc.stdout.read(n)
            if len(buf) < n:
                break
            yield np.frombuffer(buf, np.uint8).reshape(h, w)
    finally:
        proc.stdout.close()
        proc.wait()


def iter_frames_cv2(path, info, scale, sample_fps):
    """Fallback without ffmpeg: decode everything with OpenCV (slow), keep ~sample_fps per second."""
    step = max(1, int(round(info["fps"] / (sample_fps or 1.0)))) if info["fps"] else 1
    cap = cv2.VideoCapture(str(path))
    i = 0
    while cap.grab():
        if i % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            if scale != 1.0:
                frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        i += 1
    cap.release()


# ----------------------------------------------------------------------------- per-video analysis
def runs_of(flags):
    """Longest run of True and longest run of False (in samples) for a list of bools."""
    best_true = best_false = cur = 0
    prev = None
    for f in flags:
        cur = cur + 1 if f == prev else 1
        prev = f
        if f:
            best_true = max(best_true, cur)
        else:
            best_false = max(best_false, cur)
    return best_true, best_false


def analyze_video(job):
    """Runs in a worker process. Returns (path, info_or_None, stats_or_None)."""
    path, cfg = job
    t0 = time.time()
    info = probe(path)
    if info is None:
        return str(path), None, None
    if cfg["max_duration"] and info["duration_s"] > cfg["max_duration"]:
        return str(path), info, "SKIPPED"
    detect = get_detector(cfg["dict"], cfg["small_tags"])

    if cfg["ffmpeg"]:
        frames = iter_frames_ffmpeg(path, info, cfg["scale"], cfg["sample_fps"], cfg["ffmpeg"], cfg["threads"],
                                    cfg.get("hwaccel", False))
    else:
        frames = iter_frames_cv2(path, info, cfg["scale"], cfg["sample_fps"])

    per_frame = []  # list of {id: (side_px_fullres, cx_norm, cy_norm)}
    detections = []  # (t_s, id, x0, y0, ..., x3, y3, side_px) when cfg["detections"]
    for k, gray in enumerate(frames):
        corners, ids = detect(gray)
        seen = {}
        if ids is not None:
            gh, gw = gray.shape
            for c, i in zip(corners, ids.flatten()):
                pts = c.reshape(4, 2)
                side = float(np.mean(np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)))
                cx, cy = pts.mean(axis=0)
                seen[int(i)] = (side / cfg["scale"], float(cx / gw), float(cy / gh))
                if cfg.get("detections") and cfg["sample_fps"]:
                    detections.append((round(k / cfg["sample_fps"], 3), int(i),
                                       *(round(float(v), 4) for xy in pts for v in (xy[0] / gw, xy[1] / gh)),
                                       round(side / cfg["scale"], 1)))
        per_frame.append(seen)

    n = len(per_frame)
    if n == 0:
        return str(path), info, None
    interval = info["duration_s"] / n if info["duration_s"] else 0.0
    minutes = info["duration_s"] / 60.0 if info["duration_s"] else 0.0

    tags = {}
    all_ids = sorted({i for f in per_frame for i in f})
    for tid in all_ids:
        flags = [tid in f for f in per_frame]
        count = sum(flags)
        idx = [k for k, f in enumerate(flags) if f]
        longest_run, longest_gap = runs_of(flags)
        appearances = sum(1 for k in range(n) if flags[k] and (k == 0 or not flags[k - 1]))
        dropouts = sum(1 for k in range(1, n) if flags[k - 1] and not flags[k])
        sides = [f[tid][0] for f in per_frame if tid in f]
        cxs = [f[tid][1] for f in per_frame if tid in f]
        cys = [f[tid][2] for f in per_frame if tid in f]
        tags[str(tid)] = {
            "percent": round(100.0 * count / n, 1),
            "frames": count,
            "first_s": round(idx[0] * interval, 1),
            "last_s": round(idx[-1] * interval, 1),
            "longest_run_s": round(longest_run * interval, 1),
            "longest_gap_s": round(longest_gap * interval, 1),
            "appearances": appearances,
            "dropouts": dropouts,
            "dropouts_per_min": round(dropouts / minutes, 2) if minutes else None,
            "mean_side_px": round(float(np.mean(sides)), 1),
            "mean_side_frac": round(float(np.mean(sides)) / info["width"], 4),
            "mean_center": [round(float(np.mean(cxs)), 3), round(float(np.mean(cys)), 3)],
            "presence": "".join("1" if f else "0" for f in flags),
        }

    present = [int(t) for t, s in tags.items() if s["percent"] >= 100.0 * cfg["threshold"]]
    counts_per_frame = [len(f) for f in per_frame]
    stats = {
        "frames_sampled": n,
        "sample_interval_s": round(interval, 3),
        "frames_with_any_tag_pct": round(100.0 * sum(1 for c in counts_per_frame if c) / n, 1),
        "mean_tags_per_frame": round(float(np.mean(counts_per_frame)), 2),
        "max_tags_in_frame": int(max(counts_per_frame)),
        "distinct_tags": all_ids,
        "present_tags": sorted(present),
        "tags": tags,
        "analysis_s": round(time.time() - t0, 1),
    }
    if cfg.get("detections"):
        # stable = the same id was also seen in the previous or next sample
        # (one-off detections in foliage are usually false positives).
        ids_at = [set(f) for f in per_frame]
        stats["_detections"] = [
            d + (int((k > 0 and d[1] in ids_at[k - 1]) or (k + 1 < n and d[1] in ids_at[k + 1])),)
            for d in detections
            for k in (int(round(d[0] * cfg["sample_fps"])),)
        ]
    return str(path), info, stats



# ----------------------------------------------------------------------------- plots
BLUE, ORANGE, GRAY, INK, INK2, GRID = "#2a78d6", "#eb6834", "#c3c2b7", "#0b0b0b", "#52514e", "#e1e0d9"
BLUE_RAMP = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def _style(ax, grid_axis="x"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRAY)
    ax.tick_params(colors=INK2, labelsize=8)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    ax.set_facecolor("#fcfcfb")


def make_plots(report, out_dir):
    """Write PNG plots for one folder's report dict into out_dir. Returns list of files written."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap
    except ImportError:
        print("      matplotlib not installed; skipping plots "
              "(pip install matplotlib)", file=sys.stderr)
        return []
    plt.rcParams.update({"font.family": "sans-serif", "text.color": INK, "axes.labelcolor": INK2,
                         "axes.titlecolor": INK, "axes.titlesize": 11, "axes.labelsize": 9,
                         "figure.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb"})
    cmap = LinearSegmentedColormap.from_list("blues", BLUE_RAMP)

    folder_name = Path(report["folder"]).name
    dominant = report["dominant_tag"]
    thr = 100.0 * report["settings"]["threshold"]
    videos = {k: v for k, v in report["videos"].items() if v["status"] not in ("UNREADABLE", "SKIPPED")}
    names = sorted(videos)
    written = []
    if not names:
        return written

    # per-tag plots are made for every prominent tag (falls back to the dominant tag)
    plot_tags = report.get("prominent_tags") or ([dominant] if dominant is not None else [])

    def tag_pct(v, tag):
        return v["tags"].get(str(tag), {}).get("percent", 0.0)

    def save(fig, fname):
        path = out_dir / fname
        fig.savefig(path, dpi=130, bbox_inches="tight")
        plt.close(fig)
        written.append(path)

    row_h = 0.22
    # 2. tag prevalence (videos each tag is present in)
    prev = report["tag_prevalence"]
    if prev:
        tags_sorted = sorted(prev, key=lambda t: (-prev[t], int(t)))[:30]
        fig, ax = plt.subplots(figsize=(max(5, 0.35 * len(tags_sorted) + 2), 3.5))
        ax.bar([str(t) for t in tags_sorted], [prev[t] for t in tags_sorted],
               color=[BLUE if int(t) == dominant else "#9ec5f4" for t in tags_sorted], width=0.7)
        ax.set_ylabel("videos where tag is present")
        ax.set_xlabel("tag id")
        ax.set_title(f"{folder_name}: how many of {len(names)} videos each tag is present in "
                     f"(>= {thr:.0f}% of frames)")
        _style(ax, "y")
        save(fig, "tag_prevalence.png")

    # 3. presence heatmap: videos x tags
    all_tags = sorted({int(t) for v in videos.values() for t in v["tags"]})
    if all_tags:
        mat = np.zeros((len(names), len(all_tags)))
        for i, k in enumerate(names):
            for j, t in enumerate(all_tags):
                mat[i, j] = videos[k]["tags"].get(str(t), {}).get("percent", 0.0)
        fig, ax = plt.subplots(figsize=(max(5, 0.32 * len(all_tags) + 2.5), max(2.5, row_h * len(names) + 1.5)))
        im = ax.imshow(mat, cmap=cmap, vmin=0, vmax=100, aspect="auto", interpolation="nearest")
        ax.set_xticks(range(len(all_tags)))
        ax.set_xticklabels([str(t) for t in all_tags], fontsize=8)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=7)
        ax.set_xlabel("tag id")
        ax.set_title(f"{folder_name}: % of sampled frames each tag was detected in")
        for side in ax.spines.values():
            side.set_visible(False)
        ax.tick_params(colors=INK2, length=0)
        cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
        cb.set_label("% of frames", color=INK2)
        cb.ax.tick_params(colors=INK2, labelsize=8)
        cb.outline.set_visible(False)
        save(fig, "presence_heatmap.png")

    # ---- per-tag plots, one set per prominent tag
    for tag in plot_tags:
        # 1. tag percent per video (sorted, horizontal bars)
        order = sorted(names, key=lambda k: (tag_pct(videos[k], tag), k))
        vals = [tag_pct(videos[k], tag) for k in order]
        colors = [BLUE if v >= thr else ORANGE for v in vals]
        fig, ax = plt.subplots(figsize=(8, max(2.5, row_h * len(order) + 1.2)))
        ax.barh(order, vals, color=colors, height=0.7)
        ax.axvline(thr, color=INK2, linewidth=1, linestyle="--")
        ax.text(thr, len(order) - 0.3, f" threshold {thr:.0f}%", color=INK2, fontsize=8, va="bottom")
        ax.set_xlim(0, 100)
        ax.set_xlabel(f"% of sampled frames with tag {tag}")
        ax.set_title(f"{folder_name}: tag {tag} detection per video "
                     f"(orange = below threshold)")
        _style(ax, "x")
        save(fig, f"tag_percent_per_video_tag{tag}.png")

        # 4. timeline of tag detection per video, normalized to % of each video's length
        fig, ax = plt.subplots(figsize=(9, max(2.5, row_h * len(names) + 1.2)))
        for i, k in enumerate(names):
            v = videos[k]
            n = v["frames_sampled"] or 1
            step = 100.0 / n  # each sampled frame covers this % of the video
            ax.broken_barh([(0, 100)], (i - 0.35, 0.7), color=GRID)
            pres = v["tags"].get(str(tag), {}).get("presence", "")
            segs = []
            start = None
            for j, ch in enumerate(pres + "0"):
                if ch == "1" and start is None:
                    start = j
                elif ch != "1" and start is not None:
                    segs.append((start * step, (j - start) * step))
                    start = None
            if segs:
                ax.broken_barh(segs, (i - 0.35, 0.7), color=BLUE)
            ax.text(101, i, f"{v['duration_s']:.0f}s", fontsize=6, color=INK2, va="center")
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=7)
        ax.set_ylim(-0.7, len(names) - 0.3)
        ax.invert_yaxis()
        ax.set_xlim(0, 108)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
        ax.set_xlabel("position in video (% of its length); video length shown at right")
        ax.set_title(f"{folder_name}: when tag {tag} was detected (blue) in each video "
                     f"(gray = sampled but not detected)")
        _style(ax, "x")
        save(fig, f"timeline_tag{tag}.png")

        # 5. tag size vs detection percent
        pts = [(videos[k]["tags"][str(tag)]["mean_side_px"], tag_pct(videos[k], tag), k)
               for k in names if str(tag) in videos[k]["tags"]]
        if pts:
            fig, ax = plt.subplots(figsize=(6, 4))
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            ax.scatter(xs, ys, s=28, color=[BLUE if y >= thr else ORANGE for y in ys],
                       edgecolors="#fcfcfb", linewidths=1)
            for x, y, k in pts:
                if y < thr:
                    ax.annotate(k.replace(".MP4", ""), (x, y), fontsize=6, color=INK2,
                                xytext=(4, 2), textcoords="offset points")
            ax.axhline(thr, color=INK2, linewidth=1, linestyle="--")
            ax.set_ylim(-3, 103)
            ax.set_xlabel(f"mean side length of tag {tag} (px, full resolution)")
            ax.set_ylabel(f"% of frames with tag {tag}")
            ax.set_title(f"{folder_name}: tag size vs detection rate (one dot per video)")
            _style(ax, "both")
            save(fig, f"size_vs_percent_tag{tag}.png")


        # 6. dropouts per minute per video
        rows = [(k, videos[k]["tags"].get(str(tag), {}).get("dropouts_per_min") or 0.0) for k in names]
        rows.sort(key=lambda r: (-r[1], r[0]))
        fig, ax = plt.subplots(figsize=(8, max(2.5, row_h * len(rows) + 1.2)))
        ax.barh([r[0] for r in rows], [r[1] for r in rows], color=BLUE, height=0.7)
        ax.invert_yaxis()
        ax.set_xlabel(f"tag {tag} dropouts per minute (detected -> not detected transitions)")
        ax.set_title(f"{folder_name}: tag {tag} tracking dropouts per video")
        _style(ax, "x")
        save(fig, f"dropouts_tag{tag}.png")

    return written


def write_stats(report, folder, args):
    """Write JSON and plots for one folder into folder/<stats-dir>/."""
    out_dir = folder / args.stats_dir
    out_dir.mkdir(exist_ok=True)
    if not args.no_plots:
        for old in out_dir.glob("*.png"):  # stale plots from earlier runs (e.g. other tag ids)
            old.unlink()
    out = out_dir / args.json_name
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"      wrote {out}", flush=True)
    files = sorted(out_dir.glob("*.png"))  # existing plots (kept when --no-plots)
    if not args.no_plots:
        files = make_plots(report, out_dir)
        if files:
            print(f"      wrote {len(files)} plots to {out_dir}/", flush=True)
    html_path = write_report_html(report, out_dir, files)
    print(f"      report: {file_url(html_path)}", flush=True)


def serve_opener(port):
    """Tiny localhost HTTP server: GET /open?p=<path> opens that video with the macOS default player."""
    import urllib.parse
    from http.server import BaseHTTPRequestHandler, HTTPServer

    video_exts = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}

    class Handler(BaseHTTPRequestHandler):
        def _reply(self, code, text):
            body = text.encode()
            self.send_response(code)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            q = urllib.parse.parse_qs(u.query)
            if u.path == "/ping":
                return self._reply(200, "ok")
            if u.path == "/open" and q.get("p"):
                path = Path(q["p"][0])
                if path.is_file() and path.suffix.lower() in video_exts:
                    opener = "open" if sys.platform == "darwin" else "xdg-open"
                    subprocess.Popen([opener, str(path)])
                    print(f"opened {path}", flush=True)
                    return self._reply(200, "opened")
                return self._reply(404, "not a video file")
            return self._reply(404, "unknown")

        def log_message(self, *a):  # quiet
            pass

    print(f"Video opener running on http://127.0.0.1:{port}  (Ctrl+C to stop)\n"
          f"Open any aruco_stats/report.html in a browser; its video links now open in QuickTime Player.")
    try:
        HTTPServer(("127.0.0.1", port), Handler).serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


# ----------------------------------------------------------------------------- main
def fmt_tag_list(tags, keys):
    return ", ".join(f"{k} ({tags[str(k)]['percent']:.0f}%)" for k in keys) or "none"

def file_url(path):
    import urllib.parse
    return "file://" + urllib.parse.quote(str(Path(path).resolve()))


def classify(entry, args):
    """(Re)compute present_tags and status of an analyzed entry for the current threshold / tag-id."""
    tags = entry["tags"]
    present = sorted(int(t) for t, st in tags.items() if st["percent"] >= 100.0 * args.threshold)
    entry["present_tags"] = present
    if args.tag_id is not None:
        pct = tags.get(str(args.tag_id), {}).get("percent", 0.0)
        entry["status"] = "PASS" if pct >= 100.0 * args.threshold else "FAIL"
    else:
        entry["status"] = "OK" if present else "NO_TAG"
    return entry


def describe(entry, args):
    """One-line terminal description of an analyzed entry."""
    tags = entry["tags"]
    present = entry["present_tags"]
    occasional = [int(t) for t in tags if int(t) not in present]
    if args.tag_id is not None:
        pct = tags.get(str(args.tag_id), {}).get("percent", 0.0)
        head = f"{entry['status']}  tag {args.tag_id} {pct:.0f}%  |"
    else:
        head = f"{entry['frames_sampled']:4d} frames |"
    drop = ""
    if present:
        drop = "  | dropouts: " + ", ".join(f"{k}:{tags[str(k)]['dropouts']}" for k in present)
    return (f"{head} present: {fmt_tag_list(tags, present)}"
            f"  | occasional: {fmt_tag_list(tags, occasional)}{drop}")


def write_report_html(report, out_dir, plot_files, port=8765):
    """Write a self-contained HTML page with clickable video links, plots, and a per-video table."""
    import html
    folder = Path(report["folder"])
    st = report["settings"]
    vids = report["videos"]
    dominant = report["dominant_tag"]
    prominent = report.get("prominent_tags") or ([dominant] if dominant is not None else [])
    esc = html.escape
    port = report.get("settings", {}).get("opener_port", port)

    def link(name, text=None):
        return (f'<a class=vid href="{file_url(folder / name)}" data-path="{esc(str((folder / name).resolve()))}" '
                f'target="_blank" rel="noopener">{esc(text or name)}</a>')

    def vlist(items, fmt):
        if not items:
            return "<p class=muted>none</p>"
        return "<ul>" + "".join(f"<li>{fmt(x)}</li>" for x in items) + "</ul>"

    parts = [f"""<!doctype html><html><head><meta charset="utf-8">
<title>ArUco stats: {esc(folder.name)}</title>
<style>
 body{{font-family:system-ui,-apple-system,sans-serif;color:#0b0b0b;background:#fcfcfb;margin:24px;max-width:1200px}}
 h1{{font-size:20px}} h2{{font-size:16px;margin-top:28px;border-bottom:1px solid #e1e0d9;padding-bottom:4px}}
 a{{color:#2a78d6}} .muted{{color:#898781}} code{{background:#f0efec;padding:1px 4px;border-radius:3px}}
 table{{border-collapse:collapse;font-size:12px}} th,td{{padding:3px 8px;border-bottom:1px solid #e1e0d9;text-align:left}}
 th{{position:sticky;top:0;background:#fcfcfb}} td.num{{text-align:right;font-variant-numeric:tabular-nums}}
 .bad{{color:#c2410c}} .ok{{color:#0b0b0b}} img{{max-width:100%;border:1px solid #e1e0d9;margin:8px 0}}
 .cols{{display:flex;gap:40px;flex-wrap:wrap}} .cols>div{{min-width:260px}}
</style></head><body>
<h1>ArUco tag stats: {esc(str(folder))}</h1>
<p class=muted>generated {esc(st.get('generated_at',''))} | dict {esc(st['dict'])} | sampling {esc(st['sampling'])} |
 scale {st['scale']}{' | small-tags' if st.get('small_tags') else ''} | present if &ge; {100*st['threshold']:.0f}% of frames | skip videos &gt; {st.get('max_duration_s',0):g}s
 | <a href="{esc(report.get('json_name','aruco_tags.json'))}" target="_blank">json</a></p>
<p id=opener class=muted><b>Video opener not running:</b> links open in a new browser tab, and browsers (Chrome
 especially) often show a black picture for GoPro HEVC video. To make links open in QuickTime Player instead, run
 <code>python check_for_tags.py --serve</code> in a terminal and reload this page.</p>
<script>
const OPENER = "http://127.0.0.1:{port}";
fetch(OPENER + "/ping").then(r => {{ if (r.ok) enableOpener(); }}).catch(() => {{}});
function enableOpener() {{
  const el = document.getElementById("opener");
  el.innerHTML = "<b>Video opener connected:</b> clicking a video link opens it in QuickTime Player.";
  el.style.color = "#006300";
  document.querySelectorAll("a.vid").forEach(a => a.addEventListener("click", e => {{
    e.preventDefault();
    fetch(OPENER + "/open?p=" + encodeURIComponent(a.dataset.path))
      .then(r => {{ if (!r.ok) window.open(a.href, "_blank"); }})
      .catch(() => window.open(a.href, "_blank"));
  }}));
}}
</script>
<p><b>{report['videos_analyzed']}</b> analyzed, <b>{report['videos_skipped']}</b> skipped, <b>{report['videos_unreadable']}</b> unreadable
 of {report['videos_total']} videos ({report['analyzed_duration_min']:.1f} min analyzed).
 Dominant tag: <b>{dominant if dominant is not None else 'none'}</b>
 (present in {report['dominant_tag_video_count']}/{report['videos_analyzed']} videos, mean {report['dominant_tag_mean_percent']:.0f}% of frames).
 Prominent tags: <b>{esc(', '.join(map(str, prominent)) or 'none')}</b>.
 Click a video name to open it in a new tab.</p>
<div class=cols>
<div><h2>Best videos (tag {dominant})</h2>{vlist(report['best_videos'], lambda b: link(b['video']) + f" &mdash; {b['percent']:.0f}%")}</div>
<div><h2>Worst videos (tag {dominant})</h2>{vlist(report['worst_videos'], lambda w: link(w['video']) + f" &mdash; {w['percent']:.0f}%")}</div>
<div><h2>Mismatched ({len(report['mismatched_videos'])})</h2>{vlist(report['mismatched_videos'], lambda k: link(k) + f" &mdash; present: {esc(str(vids[k]['present_tags']) if vids[k].get('present_tags') else 'none')}")}</div>
<div><h2>Skipped ({len(report['skipped_videos'])})</h2>{vlist(report['skipped_videos'], lambda x: link(x['video']) + f" &mdash; {x['duration_s']:.0f}s")}</div>
<div><h2>Unreadable ({len(report['unreadable_videos'])})</h2>{vlist(report['unreadable_videos'], lambda k: link(k))}</div>
</div>
<h2>Plots</h2>
"""]
    for pf in plot_files:
        parts.append(f'<p><b>{esc(Path(pf).stem)}</b></p><img src="{esc(Path(pf).name)}" loading="lazy">\n')
    cols = "".join(f"<th>tag {t} %</th>" for t in prominent)
    parts.append(f"<h2>All videos</h2><table><tr><th>video</th><th>status</th><th>length</th><th>frames</th>"
                 f"<th>present tags</th>{cols}<th>other tags seen</th></tr>\n")
    for name in sorted(vids):
        v = vids[name]
        status = v["status"]
        cls = "bad" if status in ("FAIL", "NO_TAG", "UNREADABLE") else "ok"
        dur = f"{v['duration_s']:.0f}s" if "duration_s" in v else ""
        if status in ("SKIPPED", "UNREADABLE"):
            parts.append(f"<tr><td>{link(name)}</td><td class={cls}>{status}</td><td class=num>{dur}</td>"
                         f"<td></td><td></td>{'<td></td>' * len(prominent)}<td></td></tr>\n")
            continue
        pcts = "".join(f"<td class=num>{v['tags'].get(str(t), {}).get('percent', 0):.0f}</td>" for t in prominent)
        present = v["present_tags"]
        others = ", ".join(f"{t}:{v['tags'][t]['percent']:.0f}%" for t in sorted(v["tags"], key=int)
                           if int(t) not in present)
        parts.append(f"<tr><td>{link(name)}</td><td class={cls}>{status}</td><td class=num>{dur}</td>"
                     f"<td class=num>{v['frames_sampled']}</td><td>{esc(', '.join(map(str, present)) or '-')}</td>"
                     f"{pcts}<td class=muted>{esc(others)}</td></tr>\n")
    parts.append("</table></body></html>\n")
    out = out_dir / "report.html"
    out.write_text("".join(parts))
    return out




def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", type=Path, nargs="*")
    ap.add_argument("--tag-id", type=int, default=None)
    ap.add_argument("--dict", default="DICT_4X4_50")
    ap.add_argument("--max-duration", type=float, default=120.0)
    ap.add_argument("--sample-fps", type=float, default=None)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--scale", type=float, default=None)
    ap.add_argument("--small-tags", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--prominent", type=float, default=0.3)
    ap.add_argument("--ext", nargs="+", default=["mp4", "mov", "avi"])
    ap.add_argument("--no-recursive", action="store_true")
    ap.add_argument("--stats-dir", default="aruco_stats")
    ap.add_argument("--json-name", default="aruco_tags.json")
    ap.add_argument("--no-json", action="store_true")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--replot", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--ffmpeg", default=None)
    ap.add_argument("--hwaccel", nargs="?", const="videotoolbox", default=None, metavar="NAME",
                    help="ffmpeg hardware decoder: videotoolbox (default when given alone; macOS), cuda, vaapi, ...")
    ap.add_argument("--detections", action="store_true")
    ap.add_argument("--detections-name", default="detections.csv")
    args = ap.parse_args()

    if args.serve:
        serve_opener(args.port)
        return
    if not args.folders:
        ap.error("give at least one folder (or use --serve)")

    if args.replot:
        n = 0
        for folder in args.folders:
            it = [folder] if args.no_recursive else [folder, *sorted(p for p in folder.rglob("*") if p.is_dir())]
            for d in it:
                jp = d / args.stats_dir / args.json_name
                if jp.is_file():
                    report = json.load(open(jp))
                    for old in jp.parent.glob("*.png"):
                        old.unlink()
                    files = make_plots(report, jp.parent)
                    html_path = write_report_html(report, jp.parent, files)
                    print(f"{jp.parent}: {len(files)} plots, report {file_url(html_path)}")
                    n += 1
        sys.exit(0 if n else f"No {args.stats_dir}/{args.json_name} found under {[str(f) for f in args.folders]}")

    ffmpeg = args.ffmpeg
    if ffmpeg is None:
        cand = Path(sys.executable).parent / "ffmpeg"
        ffmpeg = str(cand) if cand.exists() else shutil.which("ffmpeg")
    if ffmpeg is None:
        print("WARNING: ffmpeg not found; falling back to slow OpenCV decoding of every frame. "
              "Install with: conda install -c conda-forge ffmpeg", file=sys.stderr)
        if args.sample_fps is None:
            args.sample_fps = 1.0

    exts = {"." + e.lower().lstrip(".") for e in args.ext}
    videos = []
    for folder in args.folders:
        if not folder.is_dir():
            sys.exit(f"Not a folder: {folder}")
        it = folder.iterdir() if args.no_recursive else folder.rglob("*")
        videos.extend(p for p in it if p.is_file() and p.suffix.lower() in exts)
    videos = sorted(set(videos))
    if not videos:
        sys.exit(f"No videos with extensions {sorted(exts)} in {[str(f) for f in args.folders]}")
    groups = {}
    for v in videos:
        groups.setdefault(v.parent, []).append(v)

    if args.scale is None:
        args.scale = 1.0 if args.small_tags else 0.5
    if args.detections and args.sample_fps is None:
        args.sample_fps = 10.0
    get_detector(args.dict, args.small_tags)  # validate dictionary name early
    cpu = os.cpu_count() or 4
    cfg = {
        "dict": args.dict, "scale": args.scale, "sample_fps": args.sample_fps, "small_tags": args.small_tags,
        "threshold": args.threshold, "ffmpeg": ffmpeg, "max_duration": args.max_duration,
        "threads": max(1, cpu // max(1, args.workers)),
        "hwaccel": args.hwaccel, "detections": args.detections,
    }
    settings = {
        "dict": args.dict, "scale": args.scale, "small_tags": args.small_tags,
        "threshold": args.threshold, "tag_id": args.tag_id,
        "max_duration_s": args.max_duration,
        "sampling": "keyframes only" if (ffmpeg and args.sample_fps is None) else f"{args.sample_fps} frames/s",
        "decoder": "ffmpeg" if ffmpeg else "opencv", "opencv": cv2.__version__,
        "opener_port": args.port,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    tag_str = f"tag id={args.tag_id}" if args.tag_id is not None else "tag id=auto-detect"
    print(f"OpenCV {cv2.__version__} | dict={args.dict} | {tag_str} | sampling={settings['sampling']} | "
          f"scale={args.scale}{' | small-tags' if args.small_tags else ''} | workers={args.workers} | present if in >= {args.threshold:.0%} of frames | "
          f"skip videos > {args.max_duration:g}s")
    print(f"Checking {len(videos)} video(s) in {len(groups)} folder(s)")

    detect_sig = (f"{args.dict}|scale={args.scale}|{settings['sampling']}|{settings['decoder']}"
                  + ("|small-tags" if args.small_tags else "") + ("|detections" if args.detections else ""))
    DET_HEADER = ["file", "t_s", "tag_id", "x0", "y0", "x1", "y1", "x2", "y2", "x3", "y3", "side_px", "stable"]

    def cached_entry(cache, v):
        """Return the cached entry for video v if the file and detection settings are unchanged."""
        c = cache.get(v.name)
        if not c or c.get("detect_sig") != detect_sig or c.get("status") == "UNREADABLE":
            return None
        try:
            st = v.stat()
        except OSError:
            return None
        if c.get("file_size") != st.st_size or abs(c.get("file_mtime", -1) - st.st_mtime) > 1:
            return None
        too_long = bool(args.max_duration) and c.get("duration_s", 0) > args.max_duration
        if c["status"] == "SKIPPED":
            return c if too_long else None  # no longer over the limit -> must analyze
        if too_long:  # limit was lowered: turn the analyzed entry into a skipped one
            keep = {k: c[k] for k in ("width", "height", "fps", "total_frames", "duration_s",
                                      "file_size", "file_mtime", "detect_sig") if k in c}
            return {"status": "SKIPPED", "reason": f"longer than {args.max_duration:g}s", **keep}
        return classify(c, args)

    folder_reports = []
    any_problem = False
    done = 0
    t_start = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for folder, vids in groups.items():
            print(f"\n### {folder}  ({len(vids)} videos)", flush=True)
            results = {}
            cache = {}
            cache_path = folder / args.stats_dir / args.json_name
            if not args.force and cache_path.is_file():
                try:
                    cache = json.load(open(cache_path)).get("videos", {})
                except (OSError, ValueError):
                    cache = {}
            to_run = []
            for v in vids:
                c = cached_entry(cache, v)
                if c is not None:
                    results[v.name] = c
                else:
                    to_run.append(v)
            removed = sorted(set(cache) - {v.name for v in vids})
            if cache:
                print(f"      {len(results)} unchanged since last run (cached), {len(to_run)} new/changed to analyze"
                      + (f", {len(removed)} removed from folder: {', '.join(removed)}" if removed else ""), flush=True)
            done += len(results)

            det_rows = {}  # video name -> list of detection rows (kept for cached videos)
            det_path = folder / args.stats_dir / args.detections_name
            if args.detections and det_path.is_file():
                with open(det_path, newline="") as f:
                    for row in csv.DictReader(f):
                        if row["file"] in results:
                            det_rows.setdefault(row["file"], []).append([row[h] for h in DET_HEADER])

            futures = {pool.submit(analyze_video, (v, cfg)): v for v in to_run}
            for fut in as_completed(futures):
                path_s, info, stats = fut.result()
                path = Path(path_s)
                name = path.name
                done += 1
                if isinstance(stats, dict) and "_detections" in stats:
                    det_rows[name] = [[name, *d] for d in stats.pop("_detections")]
                try:
                    st = path.stat()
                    fmeta = {"file_size": st.st_size, "file_mtime": st.st_mtime, "detect_sig": detect_sig}
                except OSError:
                    fmeta = {}
                if info is None or stats is None:
                    results[name] = {"status": "UNREADABLE", **fmeta}
                    print(f"[{done:4d}/{len(videos)}] {name:<20} UNREADABLE", flush=True)
                    continue
                if stats == "SKIPPED":
                    results[name] = {"status": "SKIPPED", "reason": f"longer than {args.max_duration:g}s", **info, **fmeta}
                    print(f"[{done:4d}/{len(videos)}] {name:<20} SKIPPED  ({info['duration_s']:.0f}s long)", flush=True)
                    continue
                entry = classify({**info, **stats, **fmeta}, args)
                results[name] = entry
                print(f"[{done:4d}/{len(videos)}] {name:<20} {describe(entry, args)}", flush=True)

            if args.detections and not args.no_json:
                det_path.parent.mkdir(parents=True, exist_ok=True)
                with open(det_path, "w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(DET_HEADER)
                    for name in sorted(det_rows):
                        w.writerows(det_rows[name])
                print(f"      wrote {det_path} ({sum(len(r) for r in det_rows.values())} detections, "
                      f"{args.sample_fps:g} samples/s)", flush=True)

            # ---- folder summary
            readable = {k: v for k, v in results.items() if v["status"] not in ("UNREADABLE", "SKIPPED")}
            unreadable = sorted(k for k, v in results.items() if v["status"] == "UNREADABLE")
            skipped = sorted(k for k, v in results.items() if v["status"] == "SKIPPED")
            prevalence = Counter(t for v in readable.values() for t in v["present_tags"])
            if args.tag_id is not None:
                dominant = args.tag_id
            else:
                dominant = prevalence.most_common(1)[0][0] if prevalence else None

            # prominent tags: present in more than --prominent of the analyzed videos (per-tag plots)
            prominent = sorted(t for t, c in prevalence.items() if readable and c / len(readable) > args.prominent)
            if dominant is not None and dominant not in prominent:
                prominent = [dominant] + prominent

            def dom_pct(v):
                return v["tags"].get(str(dominant), {}).get("percent", 0.0) if dominant is not None else 0.0

            ranked = sorted(readable, key=lambda k: (dom_pct(readable[k]), k))
            worst = [{"video": k, "percent": dom_pct(readable[k])} for k in ranked[:args.top]]
            best = [{"video": k, "percent": dom_pct(readable[k])} for k in ranked[::-1][:args.top]]
            mismatches = [k for k in sorted(readable) if dominant is None or dominant not in readable[k]["present_tags"]]
            total_min = sum(v["duration_s"] for v in readable.values()) / 60.0
            mean_pct = float(np.mean([dom_pct(v) for v in readable.values()])) if readable and dominant is not None else 0.0
            total_drop = sum(v["tags"].get(str(dominant), {}).get("dropouts", 0) for v in readable.values()) if dominant is not None else 0

            ok = len(readable) - len(mismatches)
            if dominant is None:
                print(f"--- {folder.name}: no tag consistently present in any analyzed video")
            else:
                print(f"--- {folder.name}: tag {dominant} present in {ok}/{len(readable)} analyzed videos "
                      f"(mean {mean_pct:.0f}% of frames, {total_drop} dropouts over {total_min:.1f} min)")
                if len(prominent) > 1:
                    print(f"      prominent tags (present in > {args.prominent:.0%} of videos): {prominent}")
                if len(prevalence) > 1:
                    print("      tags present per video count: " + ", ".join(f"{t}:{c}" for t, c in prevalence.most_common()))
                print("      best :")
                for b in best:
                    print(f"        {b['percent']:5.1f}%  {file_url(folder / b['video'])}")
                print("      worst:")
                for w in worst:
                    print(f"        {w['percent']:5.1f}%  {file_url(folder / w['video'])}")
            for k in mismatches:
                print(f"      mismatch {k}: present = {readable[k]['present_tags'] or 'none'}")
            if skipped:
                print(f"      skipped {len(skipped)} video(s) longer than {args.max_duration:g}s: "
                      + ", ".join(f"{k} ({results[k]['duration_s']:.0f}s)" for k in skipped))
            for k in unreadable:
                print(f"      unreadable {k}")
            # per prominent tag: how many analyzed videos have it, mean % of frames, videos missing it
            tag_stats = []
            for t in prominent:
                have = [k for k in readable if t in readable[k]["present_tags"]]
                pcts = [readable[k]["tags"].get(str(t), {}).get("percent", 0.0) for k in readable]
                tag_stats.append({
                    "tag": t,
                    "videos_present": len(have),
                    "mean_percent": round(float(np.mean(pcts)), 1) if pcts else 0.0,
                    "total_dropouts": sum(readable[k]["tags"].get(str(t), {}).get("dropouts", 0) for k in readable),
                    "videos_missing": sorted(k for k in readable if t not in readable[k]["present_tags"]),
                })
            folder_reports.append((folder, dominant, len(readable), mismatches, skipped, unreadable, tag_stats))
            if mismatches or unreadable or dominant is None:
                any_problem = True

            if not args.no_json:
                report = {
                    "folder": str(folder),
                    "settings": settings,
                    "videos_total": len(vids),
                    "videos_analyzed": len(readable),
                    "videos_skipped": len(skipped),
                    "videos_unreadable": len(unreadable),
                    "analyzed_duration_min": round(total_min, 2),
                    "dominant_tag": dominant,
                    "dominant_tag_video_count": ok,
                    "dominant_tag_mean_percent": round(mean_pct, 1),
                    "dominant_tag_total_dropouts": total_drop,
                    "prominent_tags": prominent,
                    "prominent_tag_stats": tag_stats,
                    "tag_prevalence": {str(t): c for t, c in prevalence.most_common()},
                    "best_videos": best,
                    "worst_videos": worst,
                    "mismatched_videos": mismatches,
                    "skipped_videos": [{"video": k, "duration_s": results[k]["duration_s"],
                                        "reason": results[k]["reason"]} for k in skipped],
                    "unreadable_videos": unreadable,
                    "json_name": args.json_name,
                    "videos": {k: results[k] for k in sorted(results)},
                }
                write_stats(report, folder, args)

    print(f"\n=== Summary ({(time.time() - t_start) / 60:.1f} min) ===")
    print("per folder: analyzed / skipped / unreadable, then one line per prominent tag "
          f"(present in > {args.prominent:.0%} of the folder's videos)")
    for folder, dominant, n, mismatches, skipped, unreadable, tag_stats in folder_reports:
        flag = "" if not (mismatches or unreadable) else "  <-- check"
        print(f"{folder}  |  {n} analyzed, {len(skipped)} skipped, {len(unreadable)} unreadable{flag}")
        if not tag_stats:
            print("    no tag consistently present in any video")
        for ts in tag_stats:
            dom = "  (dominant)" if ts["tag"] == dominant else ""
            print(f"    tag {ts['tag']:>2}: present in {ts['videos_present']:>3}/{n} videos, "
                  f"missing in {len(ts['videos_missing']):>3}, mean {ts['mean_percent']:5.1f}% of frames, "
                  f"{ts['total_dropouts']} dropouts{dom}")
    sys.exit(1 if any_problem else 0)


if __name__ == "__main__":
    main()
