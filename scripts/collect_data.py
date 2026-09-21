"""Record Intel RealSense D455 streams to per-modality files for later training.

Run (on macOS the camera needs root, and sudo must get the full conda python path):
    sudo /Users/himty/miniconda3/envs/jupyter/bin/python collect_data.py

Each run creates a new session folder named by its start time
(YYYYMMDD_HHMMSS.milliseconds, local time):
    data/20260911_174205.318/
        color.mp4          BGR video, H.264
        ir1.mp4, ir2.mp4   grayscale video, H.264 (left / right stereo IR)
        depth/000000.png   16-bit PNG per frame; multiply by meta.json depth_scale
                           to get metres. 0 = no depth. Values are millimetres, so
                           the PNGs look black in image viewers (0..65535 range);
                           the data is fine, use depth_preview.mp4 to eyeball it.
        depth_preview.mp4  colour-mapped depth (0-4 m), FOR VIEWING ONLY - not data
        timestamps.csv     one row per saved frameset (hardware + wall-clock times)
        meta.json          intrinsics, extrinsics, depth scale, device info, run stats
        imu.csv            only if ENABLE_IMU

The camera starts streaming immediately but nothing is saved until you press
"Start recording" (buttons in the preview window, or keys):
    space  start a session
    s      stop the session (finalise files); the camera keeps running and the
           next "Start recording" opens a new session folder
    q      quit (finalises any open session). Ctrl+C in the terminal also quits.
With SHOW_PREVIEW = False there are no buttons: recording starts at once and
Ctrl+C stops it.

Capture runs on the main thread; encoding/writing runs on a background thread
fed by a queue. If the writer falls behind, a warning is printed with the
backlog size; stop the session and it drains before the next one can start.

The script keeps macOS from idle-sleeping while it runs (caffeinate). It cannot
stop lid-close sleep; for that run `sudo pmset -a disablesleep 1` before and
`sudo pmset -a disablesleep 0` after (see notes at the end of the chat/README).
"""
import csv
import datetime
import json
import os
import platform
import queue
import shutil
import socket
import subprocess
import sys
import threading
import time

import cv2
import numpy as np
import pyrealsense2 as rs

# ================= CONFIGURATION =================
DATA_DIR = "data"
WIDTH, HEIGHT, FPS = 640, 480, 15
SHOW_PREVIEW = True
# The D455 IMU segfaults inside pyrealsense2 2.54 on macOS. Enable on Linux only.
ENABLE_IMU = False
PNG_COMPRESSION = 1  # 0-9; 1 is ~10 ms/frame and nearly as small as higher levels
QUEUE_MAX = 30 * FPS  # framesets buffered in RAM before dropping (~2 MB each)
WARN_BACKLOG = 3 * FPS  # warn when the writer is more than this many frames behind
STATUS_EVERY_S = 5
START_ATTEMPTS = 4
# ===================================================

FRAME_TIMEOUT_MS = 5000
MAX_CONSECUTIVE_TIMEOUTS = 3


# ---------------------------------------------------------------- helpers
def new_session_dir():
    """data/YYYYMMDD_HHMMSS.mmm (local time); sorts chronologically."""
    os.makedirs(DATA_DIR, exist_ok=True)
    while True:
        now = datetime.datetime.now()
        name = now.strftime("%Y%m%d_%H%M%S") + f".{now.microsecond // 1000:03d}"
        path = os.path.abspath(os.path.join(DATA_DIR, name))
        if not os.path.exists(path):
            break
        time.sleep(0.001)
    os.makedirs(os.path.join(path, "depth"))
    return path


def chown_to_invoking_user(path):
    """Under sudo, files are created as root; hand them back to the real user.
    Returns True if ownership was changed, False if not running under sudo."""
    uid, gid = os.environ.get("SUDO_UID"), os.environ.get("SUDO_GID")
    if uid is None or gid is None:
        return False
    uid, gid = int(uid), int(gid)
    for root, dirs, files in os.walk(path):
        os.chown(root, uid, gid)
        for f in files:
            os.chown(os.path.join(root, f), uid, gid)
    return True


def chown_command(path):
    """The command to run by hand if files are left root-owned (e.g. after a crash).
    $USER is expanded by the caller's shell before sudo runs, so it names them."""
    return 'sudo chown -R $USER "{}"'.format(os.path.abspath(path))


def stream_meta(profile):
    vp = profile.as_video_stream_profile()
    i = vp.get_intrinsics()
    return {
        "stream": profile.stream_name(),
        "width": i.width,
        "height": i.height,
        "fps": vp.fps(),
        "format": str(profile.format()),
        "fx": i.fx,
        "fy": i.fy,
        "ppx": i.ppx,
        "ppy": i.ppy,
        "distortion_model": str(i.model),
        "distortion_coeffs": list(i.coeffs),
    }


def extrinsics_meta(src, dst):
    e = src.get_extrinsics_to(dst)
    return {"rotation_3x3_row_major": list(e.rotation), "translation_m": list(e.translation)}


def depth_to_vis(depth):
    """Colour-map raw depth (0-4 m) for humans. Never use this for training."""
    vis = cv2.convertScaleAbs(depth, alpha=255.0 / 4000.0)
    return cv2.applyColorMap(vis, cv2.COLORMAP_JET)


def _enum_name(v):
    return str(v).split(".")[-1]


def device_info_meta(dev):
    """Every camera_info field the device reports."""
    out = {}
    for name in dir(rs.camera_info):
        if name.startswith("_"):
            continue
        key = getattr(rs.camera_info, name)
        if isinstance(key, rs.camera_info) and dev.supports(key):
            try:
                out[name] = dev.get_info(key)
            except RuntimeError:
                pass
    return out


def sensor_options_meta(sensor):
    """Current value + range of every option a sensor exposes (exposure, gain,
    emitter, laser power, presets, ...). This is what you cannot recover later."""
    out = {}
    for opt in sensor.get_supported_options():
        try:
            entry = {"value": sensor.get_option(opt)}
            r = sensor.get_option_range(opt)
            entry.update({"min": r.min, "max": r.max, "default": r.default, "step": r.step})
            if sensor.is_option_read_only(opt):
                entry["read_only"] = True
            out[_enum_name(opt)] = entry
        except RuntimeError:
            pass
    return out


def advanced_mode_meta(dev):
    """Full depth-processing preset (the JSON realsense-viewer exports)."""
    try:
        am = rs.rs400_advanced_mode(dev)
        if not am.is_enabled():
            return {"error": "advanced mode not enabled on device"}
        return json.loads(am.serialize_json())
    except Exception as e:  # not fatal; some backends/firmwares refuse this
        return {"error": repr(e)}


def software_meta():
    versions = {}
    try:
        from importlib.metadata import version
        for pkg in ("pyrealsense2", "pyrealsense2-macosx"):
            try:
                versions[pkg] = version(pkg)
            except Exception:
                pass
    except ImportError:
        pass
    versions["opencv"] = cv2.__version__
    versions["numpy"] = np.__version__
    versions["python"] = sys.version.split()[0]
    return {
        "packages": versions,
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "script": os.path.abspath(__file__),
    }


REPLUG_MSG = (
    "\n"
    "The camera is stuck (this happens on macOS after any crash or unclean stop).\n"
    "  1. Unplug the RealSense.\n"
    "  2. Wait a few seconds.\n"
    "  3. Plug it back in (if it does not enumerate, flip the USB-C plug 180 degrees).\n"
    "  4. Wait ~10 s, then run this script again.\n"
)



def open_video_writer(path, size, is_color):
    """H.264 if this OpenCV build supports it, else MPEG-4 part 2."""
    for fourcc in ("avc1", "mp4v"):
        w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*fourcc), FPS, size, is_color)
        if w.isOpened():
            return w, fourcc
    raise RuntimeError(f"could not open a video writer for {path}")


# ---------------------------------------------------------------- writer thread
class Writer(threading.Thread):
    def __init__(self, session_dir, q):
        super().__init__(daemon=True)
        self.session_dir = session_dir
        self.q = q
        self.stop_event = threading.Event()  # set when no more items will be queued
        self.written = 0
        self.codec = None
        self.error = None

    def run(self):
        try:
            self._run()
        except Exception as e:  # surface writer failures to the main loop
            self.error = e

    def _run(self):
        size = (WIDTH, HEIGHT)
        color_w, self.codec = open_video_writer(os.path.join(self.session_dir, "color.mp4"), size, True)
        ir1_w, _ = open_video_writer(os.path.join(self.session_dir, "ir1.mp4"), size, False)
        ir2_w, _ = open_video_writer(os.path.join(self.session_dir, "ir2.mp4"), size, False)
        depth_prev_w, _ = open_video_writer(os.path.join(self.session_dir, "depth_preview.mp4"), size, True)
        depth_dir = os.path.join(self.session_dir, "depth")
        png_params = [cv2.IMWRITE_PNG_COMPRESSION, PNG_COMPRESSION]

        ts_file = open(os.path.join(self.session_dir, "timestamps.csv"), "w", newline="")
        ts_csv = csv.writer(ts_file)
        ts_csv.writerow(
            [
                "frame_idx", "wall_time_unix_s",
                "color_ts_ms", "depth_ts_ms", "ir1_ts_ms", "ir2_ts_ms",
                "color_frame_number", "depth_frame_number",
            ]
        )
        try:
            while True:
                try:
                    item = self.q.get(timeout=0.2)
                except queue.Empty:
                    if self.stop_event.is_set():
                        break
                    continue
                color_w.write(item["color"])
                ir1_w.write(item["ir1"])
                ir2_w.write(item["ir2"])
                cv2.imwrite(os.path.join(depth_dir, f"{item['idx']:06d}.png"), item["depth"], png_params)
                depth_prev_w.write(depth_to_vis(item["depth"]))
                ts_csv.writerow(
                    [
                        item["idx"], f"{item['wall']:.6f}",
                        item["ts"]["color"], item["ts"]["depth"], item["ts"]["ir1"], item["ts"]["ir2"],
                        item["fnum"]["color"], item["fnum"]["depth"],
                    ]
                )
                self.written += 1
                if self.written % (5 * FPS) == 0:
                    ts_file.flush()
        finally:
            color_w.release()
            ir1_w.release()
            ir2_w.release()
            depth_prev_w.release()
            ts_file.close()


# ---------------------------------------------------------------- session
def build_meta(profile, frames, session_dir):
    """Everything needed to interpret the files later, even without the camera."""
    dev = profile.get_device()
    color_p = profile.get_stream(rs.stream.color)
    depth_p = profile.get_stream(rs.stream.depth)
    ir1_p = profile.get_stream(rs.stream.infrared, 1)
    ir2_p = profile.get_stream(rs.stream.infrared, 2)
    sensors = {}
    for sensor in dev.query_sensors():
        sname = sensor.get_info(rs.camera_info.name)
        sensors[sname] = {
            "options": sensor_options_meta(sensor),
            "active_streams": [_enum_name(sp.stream_type()) + (f"_{sp.stream_index()}" if sp.stream_index() else "")
                               for sp in sensor.get_active_streams()],
        }
    color_f = frames.get_color_frame()
    depth_f = frames.get_depth_frame()
    return {
        "session_dir": session_dir,
        "start_time_iso": datetime.datetime.now().isoformat(timespec="seconds"),
        "start_time_unix_s": time.time(),
        "device": device_info_meta(dev),
        "sensors": sensors,
        "software": software_meta(),
        "config": {
            "width": WIDTH, "height": HEIGHT, "fps": FPS,
            "png_compression": PNG_COMPRESSION, "imu_enabled": ENABLE_IMU,
        },
        "timestamp_domain": {
            "color": _enum_name(color_f.get_frame_timestamp_domain()) if color_f else None,
            "depth": _enum_name(depth_f.get_frame_timestamp_domain()) if depth_f else None,
        },
        "depth_scale_m_per_unit": dev.first_depth_sensor().get_depth_scale(),
        "stereo_baseline_m": float(abs(ir1_p.get_extrinsics_to(ir2_p).translation[0])),
        "streams": {
            "color": stream_meta(color_p),
            "depth": stream_meta(depth_p),
            "ir1": stream_meta(ir1_p),
            "ir2": stream_meta(ir2_p),
        },
        "extrinsics": {
            "depth_to_color": extrinsics_meta(depth_p, color_p),
            "ir1_to_color": extrinsics_meta(ir1_p, color_p),
            "ir2_to_color": extrinsics_meta(ir2_p, color_p),
            "ir1_to_ir2": extrinsics_meta(ir1_p, ir2_p),
        },
        "notes": {
            "depth_png": "16-bit unsigned; metres = value * depth_scale_m_per_unit; 0 = invalid. "
                         "Looks black in image viewers because values are mm in a 0..65535 range.",
            "depth_preview_mp4": "colour-mapped 0-4 m for viewing only; not usable as data",
            "timestamps": "*_ts_ms are librealsense frame timestamps (ms); frame_number is the "
                          "sensor's own counter, gaps in it mean the camera dropped frames",
            "imu": "enabled" if ENABLE_IMU else "disabled (segfaults on macOS)",
            "sensors": "options are the live values at start of recording (exposure, gain, "
                       "emitter_enabled/laser_power decide whether IR frames show the dot pattern)",
            "timestamp_domain": "hardware_clock = camera clock, ms; system_time/global_time = host clock",
            "advanced_mode_preset": "depth-processing tuning; load in realsense-viewer or "
                                    "rs400_advanced_mode.load_json() to replicate on another unit",
        },
        "advanced_mode_preset": advanced_mode_meta(dev),
    }


class Session:
    """One recording folder: meta.json, the writer thread, and its counters.
    The camera pipeline lives outside; sessions can be opened and closed freely."""

    def __init__(self, profile, frames):
        self.dir = new_session_dir()
        self.name = os.path.basename(self.dir)
        self.meta = build_meta(profile, frames, self.dir)
        self._write_meta()
        self.imu_file = self.imu_csv = None
        if ENABLE_IMU:
            self.imu_file = open(os.path.join(self.dir, "imu.csv"), "w", newline="")
            self.imu_csv = csv.writer(self.imu_file)
            self.imu_csv.writerow(["timestamp_ms", "sensor_type", "x", "y", "z"])
        self.q = queue.Queue(maxsize=QUEUE_MAX)
        self.writer = Writer(self.dir, self.q)
        self.writer.start()
        self.idx = 0
        self.dropped_full = 0
        self.incomplete = 0
        self.backlog_warned = False
        self.t_start = time.time()
        print(f"Session started: {self.dir}")

    def _write_meta(self):
        with open(os.path.join(self.dir, "meta.json"), "w") as f:
            json.dump(self.meta, f, indent=2)

    @property
    def backlog(self):
        return self.q.qsize()

    def log_imu(self, frames):
        if not self.imu_csv:
            return
        for stream, name in ((rs.stream.accel, "accel"), (rs.stream.gyro, "gyro")):
            mf = frames.first_or_default(stream)
            if mf:
                d = mf.as_motion_frame().get_motion_data()
                self.imu_csv.writerow([mf.get_timestamp(), name, d.x, d.y, d.z])

    def enqueue(self, item):
        item["idx"] = self.idx
        try:
            self.q.put_nowait(item)
            self.idx += 1
        except queue.Full:
            self.dropped_full += 1

    def check_backlog(self):
        backlog = self.backlog
        if backlog > WARN_BACKLOG and not self.backlog_warned:
            print(f"WARNING: writer is {backlog} frames ({backlog / FPS:.1f} s) behind. "
                  "Stop the session and let it catch up.")
            self.backlog_warned = True
        elif backlog <= WARN_BACKLOG // 2 and self.backlog_warned:
            print(f"Writer caught up (backlog {backlog}).")
            self.backlog_warned = False

    def finalize(self):
        """Drain the writer, write final stats, hand files back to the user."""
        if self.imu_file:
            self.imu_file.close()
        self.writer.stop_event.set()
        while self.writer.is_alive():
            remaining = self.q.qsize()
            if remaining:
                print(f"Draining writer backlog: {remaining} frames left...")
            self.writer.join(timeout=2.0)
        if self.writer.error:
            print(f"ERROR: writer thread failed: {self.writer.error!r}")

        duration = time.time() - self.t_start
        self.meta["stats"] = {
            "duration_s": round(duration, 2),
            "frames_captured": self.idx,
            "frames_written": self.writer.written,
            "dropped_queue_full": self.dropped_full,
            "incomplete_framesets": self.incomplete,
            "video_codec": self.writer.codec,
        }
        self._write_meta()
        try:
            chown_to_invoking_user(DATA_DIR)
        except OSError as e:
            print(f"WARNING: could not change file ownership: {e}")

        print(f"Session saved: {self.writer.written} frames ({duration:.1f} s) -> {self.dir}")
        if self.dropped_full:
            print(f"NOTE: {self.dropped_full} frames were dropped because the writer queue was full.")


# ---------------------------------------------------------------- GUI
BAR_H = 56
BTN_COLORS = {"start": (60, 160, 60), "stop": (50, 50, 200), "quit": (90, 90, 90)}


class ButtonBar:
    """Clickable buttons drawn under the preview; OpenCV has no native widgets."""

    def __init__(self, width):
        self.width = width
        self.buttons = []  # (x0, x1, action)
        self.clicked = None

    def on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.clicked = (x, y)

    def layout(self, state):
        if state == "idle":
            return [("start", "Start recording  [space]"), ("quit", "Quit  [q]")]
        return [("stop", "Stop session  [s]"), ("quit", "Quit  [q]")]

    def draw(self, state):
        bar = np.full((BAR_H, self.width, 3), 30, np.uint8)
        items = self.layout(state)
        gap, n = 8, len(items)
        w = (self.width - gap * (n + 1)) // n
        self.buttons = []
        for i, (action, label) in enumerate(items):
            x0 = gap + i * (w + gap)
            x1 = x0 + w
            cv2.rectangle(bar, (x0, 8), (x1, BAR_H - 8), BTN_COLORS[action], -1)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.putText(bar, label, (x0 + (w - tw) // 2, (BAR_H + th) // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            self.buttons.append((x0, x1, action))
        return bar

    def poll(self, bar_top):
        """Return the action whose button was clicked since the last poll, if any."""
        if self.clicked is None:
            return None
        x, y = self.clicked
        self.clicked = None
        if y < bar_top:
            return None
        for x0, x1, action in self.buttons:
            if x0 <= x <= x1:
                return action
        return None


def key_action(key):
    return {ord(" "): "start", ord("s"): "stop", ord("q"): "quit"}.get(key)


def keep_awake():
    """Stop macOS idle sleep (this Mac is set to sleep after 3 min idle) for as
    long as this process lives. Does NOT prevent lid-close sleep; see README."""
    if sys.platform == "darwin" and shutil.which("caffeinate"):
        return subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    return None


# ---------------------------------------------------------------- main
def main():
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, FPS)
    config.enable_stream(rs.stream.depth, WIDTH, HEIGHT, rs.format.z16, FPS)
    config.enable_stream(rs.stream.infrared, 1, WIDTH, HEIGHT, rs.format.y8, FPS)
    config.enable_stream(rs.stream.infrared, 2, WIDTH, HEIGHT, rs.format.y8, FPS)
    if ENABLE_IMU:
        config.enable_stream(rs.stream.accel)
        config.enable_stream(rs.stream.gyro)

    # The macOS backend often starts but never delivers a frame on the first
    # attempt after the camera is plugged in; stop + restart usually fixes it.
    for attempt in range(1, START_ATTEMPTS + 1):
        try:
            profile = pipeline.start(config)
        except RuntimeError as e:
            if "power state" in str(e):
                raise SystemExit(f"Could not open the camera: failed to set power state.{REPLUG_MSG}")
            if "No device connected" in str(e) or "no device" in str(e).lower():
                raise SystemExit(
                    "No RealSense camera found. Is it plugged in? It can take ~10 s to show up "
                    "after plugging in; if it never appears, flip the USB-C plug 180 degrees."
                )
            raise
        ok, _ = pipeline.try_wait_for_frames(FRAME_TIMEOUT_MS)
        if ok:
            break
        print(f"No frames after start (attempt {attempt}/{START_ATTEMPTS}), restarting pipeline...")
        pipeline.stop()
        time.sleep(1.0)
    else:
        raise SystemExit(f"Camera started but never delivered frames.{REPLUG_MSG}")

    caffeinate = keep_awake()
    print(f"Camera live: {WIDTH}x{HEIGHT} @ {FPS} fps | preview: {SHOW_PREVIEW} | IMU: {ENABLE_IMU}")
    print(f"Sessions will be saved under: {os.path.abspath(DATA_DIR)}")
    if SHOW_PREVIEW:
        print("Use the buttons in the preview window, or keys: space = start session, "
              "s = stop session, q = quit. Ctrl+C in the terminal also quits.")
    else:
        print("Headless: recording starts now; Ctrl+C stops and saves.")

    win = "D455 collect_data"
    bar = ButtonBar(WIDTH)  # preview grid is 2 x (WIDTH/2) wide
    if SHOW_PREVIEW:
        cv2.namedWindow(win)
        cv2.setMouseCallback(win, bar.on_mouse)

    session = None
    timeouts = 0
    frames_shown = 0
    t_status = time.time()

    def state():
        return "idle" if session is None else "recording"

    try:
        while True:
            if session and session.writer.error:
                raise RuntimeError(f"writer thread failed: {session.writer.error!r}")

            ok, frames = pipeline.try_wait_for_frames(FRAME_TIMEOUT_MS)
            if not ok:
                timeouts += 1
                print(f"WARNING: no frame for {FRAME_TIMEOUT_MS} ms ({timeouts}/{MAX_CONSECUTIVE_TIMEOUTS})")
                if timeouts >= MAX_CONSECUTIVE_TIMEOUTS:
                    print("Camera stopped delivering frames; stopping.")
                    break
                continue
            timeouts = 0

            if session is None and not SHOW_PREVIEW:
                session = Session(profile, frames)

            if session:
                session.log_imu(frames)

            color_f = frames.get_color_frame()
            depth_f = frames.get_depth_frame()
            ir1_f = frames.get_infrared_frame(1)
            ir2_f = frames.get_infrared_frame(2)
            if not (color_f and depth_f and ir1_f and ir2_f):
                if session:
                    session.incomplete += 1
                continue

            # Copy: the numpy views point into librealsense's frame pool, which is
            # recycled once this frameset goes out of scope.
            color = np.asanyarray(color_f.get_data()).copy()
            depth = np.asanyarray(depth_f.get_data()).copy()
            ir1 = np.asanyarray(ir1_f.get_data()).copy()
            ir2 = np.asanyarray(ir2_f.get_data()).copy()

            if session:
                session.enqueue({
                    "wall": time.time(),
                    "color": color, "depth": depth, "ir1": ir1, "ir2": ir2,
                    "ts": {
                        "color": color_f.get_timestamp(), "depth": depth_f.get_timestamp(),
                        "ir1": ir1_f.get_timestamp(), "ir2": ir2_f.get_timestamp(),
                    },
                    "fnum": {"color": color_f.get_frame_number(), "depth": depth_f.get_frame_number()},
                })
            if session:
                session.check_backlog()

            now = time.time()
            if now - t_status >= STATUS_EVERY_S:
                t_status = now
                if session:
                    print(f"[{session.name} {now - session.t_start:7.1f}s] {state()} | captured {session.idx} | "
                          f"written {session.writer.written} | backlog {session.backlog} | "
                          f"dropped(queue full) {session.dropped_full} | incomplete {session.incomplete}")
                else:
                    print("[idle] camera live, nothing being saved - press Start recording")

            action = None
            if SHOW_PREVIEW:
                small = lambda im: cv2.resize(im, (WIDTH // 2, HEIGHT // 2))  # noqa: E731
                top = np.hstack((small(color), small(depth_to_vis(depth))))
                bottom = np.hstack((small(cv2.cvtColor(ir1, cv2.COLOR_GRAY2BGR)),
                                    small(cv2.cvtColor(ir2, cv2.COLOR_GRAY2BGR))))
                grid = np.vstack((top, bottom))
                if session:
                    label = f"REC  {session.name}  frames {session.idx}  backlog {session.backlog}"
                    color_txt = (0, 0, 255) if session.backlog > WARN_BACKLOG else (0, 255, 0)
                else:
                    label = "IDLE - not saving. Press Start recording."
                    color_txt = (0, 200, 255)
                cv2.putText(grid, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_txt, 2)
                cv2.imshow(win, np.vstack((grid, bar.draw(state()))))
                key = cv2.waitKey(1) & 0xFF

                # Bring the window to the front once, then release "always on top".
                frames_shown += 1
                if frames_shown == 1:
                    cv2.setWindowProperty(win, cv2.WND_PROP_TOPMOST, 1)
                elif frames_shown == FPS:
                    cv2.setWindowProperty(win, cv2.WND_PROP_TOPMOST, 0)

                action = bar.poll(grid.shape[0]) or key_action(key)

            if action == "quit":
                break
            elif action == "start" and session is None:
                session = Session(profile, frames)
            elif action == "stop" and session:
                session.finalize()
                session = None
    except KeyboardInterrupt:
        print("\nCtrl+C received, stopping...")
    finally:
        pipeline.stop()
        if SHOW_PREVIEW:
            cv2.destroyAllWindows()
        if session:
            session.finalize()
        if caffeinate:
            caffeinate.terminate()
        if os.geteuid() == 0:
            print("File ownership is handed back to you after each session. "
                  "If anything is ever left owned by root (e.g. after a crash), run:")
            print(f"  {chown_command(DATA_DIR)}")


if __name__ == "__main__":
    main()
