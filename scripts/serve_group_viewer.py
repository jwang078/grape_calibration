#!/usr/bin/env python3
"""Local web viewer: browse capture groups by task/day and play them in sync.

Serves the `organized/` tree (see organize_sessions.py) on localhost together
with a single-page viewer (viewer/index.html). The page lists every
<task>/<day>/merged/groups.json — written by
`merge_experiment_videos.py --align-only` or a full merge — and, for a chosen
group, plays each camera's ORIGINAL file seeked to the audio-aligned offset,
keeping them locked together (drift is corrected continuously and shown per
camera). By default it plays the small H.264 proxies from make_proxies.py
(any browser, fast); "original" switches to the 2.7K HEVC files, which only
Safari (and sometimes Chrome) can decode.

  python scripts/serve_group_viewer.py /path/to/organized            # opens the browser
  python scripts/serve_group_viewer.py /path/to/organized --port 9000 --no-browser
"""

import argparse
import csv
import json
import threading
import mimetypes
import os
import re
import sys
import webbrowser
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

VIEWER_HTML = Path(__file__).resolve().parents[1] / "viewer" / "index.html"


def scan_experiments(root: Path) -> list:
    """One entry per <task>/<day> that has a merged/groups.json."""
    exps = []
    for manifest in sorted(root.glob("*/*/merged/groups.json")):
        day_dir = manifest.parent.parent
        task, day = day_dir.parent.name, day_dir.name
        data = json.load(open(manifest))
        notes = {}
        index = day_dir / "index.csv"
        if index.exists():
            import csv
            for r in csv.DictReader(open(index)):
                if r.get("session_note"):
                    notes[r["camera"] + "/" + r["file"]] = r["session_note"]
        groups = []
        for g in data["groups"]:
            if g["status"] != "merged":
                continue
            seeks = g.get("aligned_seeks_s") or g["seeks_s"]
            videos = {}
            for cam, p in sorted(g["videos"].items()):
                rel = os.path.relpath(p, root)
                proxy = root / "proxies" / day / cam / (Path(p).stem + ".mp4")
                videos[cam] = dict(url="/files/" + rel.replace(os.sep, "/"), file=Path(p).name,
                                   seek=seeks.get(cam, 0.0),
                                   proxy=f"/files/proxies/{day}/{cam}/{proxy.name}" if proxy.exists() else None)
            groups.append(dict(
                id=g["group"], start=g["start"], length=g.get("aligned_length_s", g["length_s"]),
                aligned="aligned_seeks_s" in g, videos=videos,
                note=next((notes[k] for k in (f"{c}/{v['file']}" for c, v in videos.items()) if k in notes), ""),
            ))
        exps.append(dict(task=task, day=day, offsets=data.get("clock_offsets_s", {}), groups=groups))
    return exps


_det_cache: dict = {}
_det_lock = threading.Lock()


def detections_for(video: Path) -> dict:
    """ArUco detections for one clip from its folder's aruco_stats/detections.csv
    (written by check_for_tags.py --detections). Symlinks are resolved so the
    organized tree finds the raw folder's stats. {} when there are none."""
    real = video.resolve()
    det_path = real.parent / "aruco_stats" / "detections.csv"
    if not det_path.is_file():
        return {}
    with _det_lock:
        entry = _det_cache.get(det_path)
        if entry is None or entry["mtime"] != det_path.stat().st_mtime:
            by_file: dict = {}
            with open(det_path, newline="") as f:
                for r in csv.DictReader(f):
                    by_file.setdefault(r["file"], []).append(
                        [float(r["t_s"]), int(r["tag_id"])] + [float(r[k]) for k in ("x0", "y0", "x1", "y1", "x2", "y2", "x3", "y3")])
            ts = sorted({d[0] for rows in by_file.values() for d in rows})
            step = min((b - a for a, b in zip(ts, ts[1:]) if b > a), default=0.1)
            entry = dict(mtime=det_path.stat().st_mtime, by_file=by_file, step=round(step, 4))
            _det_cache[det_path] = entry
    return dict(step=entry["step"], dets=entry["by_file"].get(real.name, []))


class Handler(SimpleHTTPRequestHandler):
    root: Path = Path(".")

    def log_message(self, fmt, *args):  # quieter: only non-200/206
        if args and str(args[1]) not in ("200", "206", "304"):
            super().log_message(fmt, *args)

    def do_GET(self):
        path = unquote(urlsplit(self.path).path)
        if path == "/":
            return self._send_bytes(VIEWER_HTML.read_bytes(), "text/html; charset=utf-8")
        if path == "/api/experiments":
            return self._send_bytes(json.dumps(scan_experiments(self.root)).encode(), "application/json")
        if path == "/api/detections":
            from urllib.parse import parse_qs
            q = parse_qs(urlsplit(self.path).query)
            rel = unquote(q.get("path", [""])[0])
            if not rel.startswith("/files/"):
                return self.send_error(HTTPStatus.BAD_REQUEST)
            target = self.root / rel[len("/files/"):]
            return self._send_bytes(json.dumps(detections_for(target)).encode(), "application/json")
        if path.startswith("/files/"):
            target = (self.root / path[len("/files/"):]).resolve()
            if not str(target).startswith(str(self.root.resolve())) and not target.exists():
                return self.send_error(HTTPStatus.NOT_FOUND)
            return self._send_file(target)
        self.send_error(HTTPStatus.NOT_FOUND)

    def _send_bytes(self, body: bytes, ctype: str):
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, target: Path):
        """Static file with HTTP Range support (needed for video seeking)."""
        if not target.is_file():
            return self.send_error(HTTPStatus.NOT_FOUND)
        size = target.stat().st_size
        ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        if target.suffix.lower() == ".mp4":
            ctype = "video/mp4"
        start, end = 0, size - 1
        rng = self.headers.get("Range")
        m = re.match(r"bytes=(\d*)-(\d*)$", rng or "")
        partial = bool(m)
        if partial:
            if m.group(1):
                start = int(m.group(1))
                if m.group(2):
                    end = min(int(m.group(2)), size - 1)
            elif m.group(2):
                start = max(0, size - int(m.group(2)))
            if start > end or start >= size:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
        self.send_response(HTTPStatus.PARTIAL_CONTENT if partial else HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if partial:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with open(target, "rb") as f:
            f.seek(start)
            remaining = end - start + 1
            try:
                while remaining > 0:
                    chunk = f.read(min(1 << 20, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass  # the browser abandoned this range (normal while seeking)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("organized", help="the organized/ folder (task/day/camera symlink tree)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    root = Path(args.organized).expanduser().resolve()
    if not root.is_dir():
        sys.exit(f"no such folder: {root}")
    exps = scan_experiments(root)
    n = sum(len(e["groups"]) for e in exps)
    n_proxy = sum(all(v["proxy"] for v in g["videos"].values()) for e in exps for g in e["groups"])
    print(f"{len(exps)} task/day experiments, {n} groups "
          f"({sum(g['aligned'] for e in exps for g in e['groups'])} audio-aligned, {n_proxy} with proxies)")
    if n_proxy < n:
        print("  run scripts/make_proxies.py for fast playback in any browser")
    Handler.root = root
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"serving {root}\n  {url}   (Ctrl-C to stop)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
