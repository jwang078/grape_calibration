#!/usr/bin/env python3
"""Recover undecoded ArUco tags from the ones that did decode, using the
rigid layout of the tag cube learned from the data itself.

  learn  <detections.csv or folders...> --out tag_layout.json
      For every ordered pair of ids seen decoded together, express b's four
      corners in a's unit-square frame (a homography from a's corners); keep
      pairs whose layout is consistent across many frames (same rigid face:
      std < --max-sd marker sides over >= --min-n frames). Motion between
      separately moving objects (gripper fingers, different cubes) is rejected
      by the consistency test, so learning over the whole dataset is safe.

  apply  <detections.csv or folders...> --layout tag_layout.json
      In every sampled frame, place each partner of a decoded tag that was not
      itself decoded, writing rows with inferred=1 (existing inferred rows are
      replaced). Decoded rows are never changed. Only same-face partners can
      be recovered — a frame where nothing decodes stays empty.

Folders are searched for aruco_stats/detections.csv. Typical use, after
check_for_tags.py --detections:

  python scripts/tag_layout.py learn "/data/day 2/uploaded/C" "/data/day 1/data from gopro C" --out organized/tag_layout.json
  python scripts/tag_layout.py apply "/data/day 1" "/data/day 2" "/data/day 3" --layout organized/tag_layout.json
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

UNIT = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
CORNER_KEYS = ["x0", "y0", "x1", "y1", "x2", "y2", "x3", "y3"]


def find_csvs(paths) -> list:
    out = []
    for p in paths:
        p = Path(p)
        if p.is_file():
            out.append(p)
        else:
            out += sorted(p.rglob("aruco_stats/detections.csv"))
    return out


def frames_of(rows, width, height):
    """{(file, t): {id: corners(4,2) px}} from decoded rows only."""
    by = defaultdict(dict)
    for r in rows:
        if r.get("inferred", "0") == "1":
            continue
        pts = np.array([[float(r[f"x{i}"]) * width, float(r[f"y{i}"]) * height] for i in range(4)], np.float32)
        by[(r["file"], r["t_s"])][int(r["tag_id"])] = pts
    return by


def frame_size(csv_path: Path) -> tuple:
    """Video size from the folder's aruco_tags.json (normalized corners need it)."""
    j = csv_path.parent / "aruco_tags.json"
    if j.exists():
        for v in json.load(open(j)).get("videos", {}).values():
            if v.get("width"):
                return v["width"], v["height"]
    return 2704, 2028


def learn(args):
    import cv2
    samples = defaultdict(list)
    for p in find_csvs(args.inputs):
        w, h = frame_size(p)
        n = 0
        for d in frames_of(list(csv.DictReader(open(p))), w, h).values():
            if len(d) < 2:
                continue
            n += 1
            for a, pa in d.items():
                Hm = cv2.getPerspectiveTransform(pa, UNIT)
                for b, pb in d.items():
                    if a != b:
                        samples[(a, b)].append(cv2.perspectiveTransform(pb.reshape(-1, 1, 2), Hm).reshape(4, 2))
        print(f"{p}: {n} multi-tag frames")
    layout = {}
    for (a, b), v in samples.items():
        v = np.array(v)
        v = v[np.abs(v).max(axis=(1, 2)) < 8]  # drop wild outliers before the consistency test
        if len(v) < args.min_n:
            continue
        med = np.median(v, 0)
        sd = float(np.std(v, 0).max())
        if sd < args.max_sd:
            layout[f"{a}>{b}"] = dict(corners=np.round(med, 4).tolist(), n=int(len(v)), sd=round(sd, 3))
    Path(args.out).write_text(json.dumps(layout, indent=1))
    ids = sorted({int(k.split(">")[0]) for k in layout})
    print(f"wrote {args.out}: {len(layout)} rigid pairs among ids {ids}")


def apply(args):
    import cv2
    layout = {tuple(map(int, k.split(">"))): np.array(v["corners"], np.float32) for k, v in json.load(open(args.layout)).items()}
    partners = defaultdict(list)
    for (a, b), c in layout.items():
        partners[a].append((b, c))
    for p in find_csvs(args.inputs):
        rows = list(csv.DictReader(open(p)))
        header = list(rows[0].keys()) if rows else ["file", "t_s", "tag_id", *CORNER_KEYS, "side_px", "stable"]
        if "inferred" not in header:
            header.append("inferred")
        w, h = frame_size(p)
        decoded = [dict(r, inferred=r.get("inferred", "0")) for r in rows if r.get("inferred", "0") != "1"]
        new = []
        for (fname, t), d in frames_of(decoded, w, h).items():
            got = {}
            for a, pa in d.items():
                Hi = cv2.getPerspectiveTransform(UNIT, pa)
                for b, c in partners.get(a, []):
                    if b in d or b in got:
                        continue
                    got[b] = cv2.perspectiveTransform(c.reshape(-1, 1, 2), Hi).reshape(4, 2)
            for b, pts in got.items():
                side = float(np.mean(np.linalg.norm(np.roll(pts, -1, 0) - pts, axis=1)))
                if not (0 <= pts[:, 0].min() and pts[:, 0].max() <= w and 0 <= pts[:, 1].min() and pts[:, 1].max() <= h):
                    continue
                row = dict(file=fname, t_s=t, tag_id=str(b), side_px=f"{side:.1f}", stable="1", inferred="1")
                for i in range(4):
                    row[f"x{i}"], row[f"y{i}"] = f"{pts[i, 0] / w:.4f}", f"{pts[i, 1] / h:.4f}"
                new.append(row)
        out = decoded + new
        out.sort(key=lambda r: (r["file"], float(r["t_s"]), int(r["inferred"]), int(r["tag_id"])))
        with open(p, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=header, extrasaction="ignore")
            wr.writeheader()
            wr.writerows(out)
        print(f"{p}: {len(decoded)} decoded + {len(new)} inferred")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    l = sub.add_parser("learn")
    l.add_argument("inputs", nargs="+")
    l.add_argument("--out", required=True)
    l.add_argument("--min-n", type=int, default=15)
    l.add_argument("--max-sd", type=float, default=0.25, help="max corner std (marker sides) for a rigid pair")
    l.set_defaults(fn=learn)
    a = sub.add_parser("apply")
    a.add_argument("inputs", nargs="+")
    a.add_argument("--layout", required=True)
    a.set_defaults(fn=apply)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
