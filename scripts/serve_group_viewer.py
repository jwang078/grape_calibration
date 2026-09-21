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
  python scripts/serve_group_viewer.py /path/to/organized --config configs/grapes_field_2026-09.json

With --config the page can relabel a group: the task dropdown writes one
per-file label override per member clip into the config's "labels", rebuilds
the organized/ tree (organize_sessions.py --build) and re-runs grouping +
alignment for the source and destination task/day folders, so the change is
reproducible from the config and immediately reflected in the viewer.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import subprocess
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
SCRIPTS = Path(__file__).resolve().parent
DEFAULT_TASKS = ["grasper", "cutter_rightsideup", "cutter_upsidedown", "walkthrough", "stray"]
DEFAULT_GROUP_TAGS = ["failed", "info", "cool"]
GROUP_TAGS_FILE = "group_tags.json"
UNSYNCED_TASKS = {"walkthrough", "stray"}


def group_key(day: str, files: dict, start_iso: str) -> str:
    """Identity of a capture group that survives relabeling and renumbering:
    day, member files and the metadata start time (whole seconds, UTC)."""
    from datetime import datetime
    t = int(datetime.fromisoformat(start_iso).timestamp())
    return f"{day}|{','.join(f'{c}={files[c]}' for c in sorted(files))}|{t}"


_tags_lock = threading.Lock()


def load_group_tags(root: Path) -> dict:
    p = root / GROUP_TAGS_FILE
    return json.load(open(p)) if p.exists() else {}


def save_group_tags(root: Path, store: dict) -> None:
    p = root / GROUP_TAGS_FILE
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(store, indent=1, sort_keys=True) + "\n")
    tmp.replace(p)
    # flat CSV export next to it
    import csv as _csv
    with open(root / "group_tags.csv", "w", newline="") as f:
        w = _csv.writer(f)
        w.writerow(["day", "start", "task", "group", "tags", "note", "files"])
        for e in sorted(store.values(), key=lambda e: (e["day"], e["start"])):
            w.writerow([e["day"], e["start"], e.get("task", ""), e.get("group", ""), " ".join(e["tags"]), e.get("note", ""),
                        " ".join(f"{c}={n}" for c, n in sorted(e["files"].items()))])


def set_group_tags(root: Path, body: dict) -> dict:
    """Store tags/note for one group and mirror them into its groups.json."""
    day, files, start = body["day"], body["files"], body["start"]
    tags = sorted({str(t).strip().lower().replace(" ", "-") for t in body.get("tags", []) if str(t).strip()})
    note = str(body.get("note", "")).strip()
    key = group_key(day, files, start)
    with _tags_lock:
        store = load_group_tags(root)
        if tags or note:
            store[key] = dict(day=day, start=start, files=files, tags=tags, note=note,
                              task=body.get("task", ""), group=body.get("group", ""))
        else:
            store.pop(key, None)
        save_group_tags(root, store)
        manifest = root / body.get("task", "") / day / "merged" / "groups.json"
        if manifest.is_file():
            data = json.load(open(manifest))
            for g in data["groups"]:
                if {c: Path(p).name for c, p in g["videos"].items()} == files and g["start"] == start:
                    g["tags"], g["note"] = tags, note
                    if not tags and not note:
                        g.pop("tags", None), g.pop("note", None)
            json.dump(data, open(manifest, "w"), indent=2)
    return dict(ok=True, tags=tags, note=note)


def scan_experiments(root: Path) -> list:
    """One entry per <task>/<day> that has a merged/groups.json."""
    exps = []
    store = load_group_tags(root)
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
            files = {c: v["file"] for c, v in videos.items()}
            tg = store.get(group_key(day, files, g["start"]), {})
            groups.append(dict(
                id=g["group"], start=g["start"], length=g.get("aligned_length_s", g["length_s"]),
                aligned="aligned_seeks_s" in g, videos=videos,
                note=next((notes[k] for k in (f"{c}/{v['file']}" for c, v in videos.items()) if k in notes), ""),
                tags=tg.get("tags", []), user_note=tg.get("note", ""),
            ))
        exps.append(dict(task=task, day=day, offsets=data.get("clock_offsets_s", {}), groups=groups))
    return exps


def known_tasks(root: Path, config: Path | None) -> list:
    tasks = list(DEFAULT_TASKS)
    tasks += [p.name for p in sorted(root.iterdir()) if p.is_dir() and p.name not in tasks and p.name != "proxies"]
    if config and config.is_file():
        tasks += [v for v in json.load(open(config)).get("labels", {}).values() if v not in tasks]
    return tasks


_relabel_lock = threading.Lock()


def relabel(root: Path, config: Path, task: str, day: str, groups: list, new_task: str) -> dict:
    """Move capture groups (each {camera: filename}) to `new_task`. One group
    -> per-file overrides; several -> one time-range override spanning their
    clips (their corrected UTC starts). Then rebuild the tree and regroup +
    realign the affected task/day folders. Returns a log of what ran."""
    log = io.StringIO()
    sessions = json.load(open(root / "sessions.json"))
    clip_info = {(c["day"], c["camera"], c["file"]): c for s in sessions for c in s["clips"]}
    cfg = json.load(open(config))
    labels = cfg.setdefault("labels", {})
    members = []
    for files in groups:
        for cam, name in files.items():
            c = clip_info.get((day, cam, name))
            if c is None:
                raise ValueError(f"{day}/{cam}/{name} is not in sessions.json")
            members.append(c)
    sids = sorted({c["session"] for c in members})
    if len(groups) == 1 or len(sids) != 1:
        for c in members:
            key = f"{day}/{c['session']}/{c['camera']}/{c['file']}"
            inherited = labels.get(f"{day}/{c['session']}/{c['camera']}", labels.get(f"{day}/{c['session']}"))
            if inherited == new_task:  # the session/camera override already says so
                labels.pop(key, None)
                print(f"label {key}: back to session label {new_task}", file=log)
            else:
                labels[key] = new_task
                print(f"label {key} -> {new_task}", file=log)
    else:
        starts = sorted(c["utc_start"] for c in members)
        a = starts[0].replace(" ", "T") + "Z"
        b = starts[-1].replace(" ", "T") + "Z"
        key = f"{day}/{sids[0]}/{a}..{b}"
        # drop per-file overrides inside the range so the range rules them
        for c in members:
            labels.pop(f"{day}/{c['session']}/{c['camera']}/{c['file']}", None)
        labels[key] = new_task
        print(f"label {key} -> {new_task}  ({len(groups)} groups, {len(members)} clips)", file=log)
    tmp = config.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cfg, indent=2) + "\n")
    tmp.replace(config)

    py = sys.executable
    data_root = root.parent
    subprocess.run([py, str(SCRIPTS / "organize_sessions.py"), str(config), "--root", str(data_root), "--build"],
                   check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print("rebuilt organized/ tree", file=log)
    offsets = {}
    for s in json.load(open(root / "sessions.json")):
        offsets[s["day"]] = s["offsets"]
    for t in dict.fromkeys([task, new_task]):
        d = root / t / day
        if t in UNSYNCED_TASKS or not d.is_dir():
            continue
        cmd = [py, str(SCRIPTS / "merge_experiment_videos.py"), str(d), "--align-only"]
        if offsets.get(day):
            cmd += ["--clock-offsets"] + [f"{c}={v}" for c, v in offsets[day].items()]
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        n = sum(1 for line in r.stdout.splitlines() if line.startswith("aligning group"))
        print(f"regrouped {t}/{day}" + (f", aligned {n} new group(s)" if n else "") + ("" if r.returncode == 0 else f" (exit {r.returncode})"), file=log)
    return dict(ok=True, log=log.getvalue())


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
                        [float(r["t_s"]), int(r["tag_id"])] + [float(r[k]) for k in ("x0", "y0", "x1", "y1", "x2", "y2", "x3", "y3")]
                        + [int(r.get("stable", 1) or 1), int(r.get("inferred", 0) or 0)])
            ts = sorted({d[0] for rows in by_file.values() for d in rows})
            step = min((b - a for a, b in zip(ts, ts[1:]) if b > a), default=0.1)
            entry = dict(mtime=det_path.stat().st_mtime, by_file=by_file, step=round(step, 4))
            _det_cache[det_path] = entry
    return dict(step=entry["step"], dets=entry["by_file"].get(real.name, []))


class Handler(SimpleHTTPRequestHandler):
    root: Path = Path(".")
    config: Path | None = None

    def do_POST(self):
        path = urlsplit(self.path).path
        if path == "/api/group_tags":
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)) or 0) or b"{}")
            try:
                return self._send_json(set_group_tags(self.root, body))
            except Exception as e:
                return self._send_json(dict(ok=False, error=f"{type(e).__name__}: {e}"), HTTPStatus.INTERNAL_SERVER_ERROR)
        if path != "/api/relabel":
            return self.send_error(HTTPStatus.NOT_FOUND)
        if self.config is None:
            return self._send_json(dict(ok=False, error="server started without --config; relabeling disabled"), HTTPStatus.BAD_REQUEST)
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)) or 0) or b"{}")
        new_task = str(body.get("new_task", "")).strip().replace(" ", "_")
        if not new_task or "/" in new_task or new_task.startswith("."):
            return self._send_json(dict(ok=False, error="bad task name"), HTTPStatus.BAD_REQUEST)
        if not _relabel_lock.acquire(blocking=False):
            return self._send_json(dict(ok=False, error="another relabel is still running"), HTTPStatus.CONFLICT)
        try:
            groups = body.get("groups") or [body["files"]]
            res = relabel(self.root, self.config, body["task"], body["day"], groups, new_task)
        except Exception as e:  # report to the page rather than dropping the connection
            res = dict(ok=False, error=f"{type(e).__name__}: {e}")
        finally:
            _relabel_lock.release()
        self._send_json(res, HTTPStatus.OK if res.get("ok") else HTTPStatus.INTERNAL_SERVER_ERROR)

    def _send_json(self, obj, status=HTTPStatus.OK):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):  # quieter: only non-200/206
        if args and str(args[1]) not in ("200", "206", "304"):
            super().log_message(fmt, *args)

    def do_GET(self):
        path = unquote(urlsplit(self.path).path)
        if path == "/":
            return self._send_bytes(VIEWER_HTML.read_bytes(), "text/html; charset=utf-8")
        if path == "/api/experiments":
            store = load_group_tags(self.root)
            tag_names = list(DEFAULT_GROUP_TAGS) + sorted({t for e in store.values() for t in e["tags"]} - set(DEFAULT_GROUP_TAGS))
            payload = dict(experiments=scan_experiments(self.root), tasks=known_tasks(self.root, self.config),
                           editable=self.config is not None, tag_names=tag_names)
            return self._send_bytes(json.dumps(payload).encode(), "application/json")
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
    ap.add_argument("--config", type=Path, help="organize config; enables relabeling groups from the page")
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
    if args.config:
        Handler.config = args.config.expanduser().resolve()
        if not Handler.config.is_file():
            sys.exit(f"no such config: {Handler.config}")
        print(f"relabeling enabled, writes to {Handler.config}")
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
