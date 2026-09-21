"""Merge time-aligned multicam videos into one stacked-grid video.

Ported from lerobot/my_scripts/merge_multicam_videos.py. Each row is a
horizontal strip of videos scaled to a common height; narrower rows are
centered on black; rows are stacked vertically. Inputs with different frame
rates are resampled to the lowest one.

Extent modes:
  intersect  (default) render only the window where every video is
             recording: the shortest common segment. Long clips from a camera
             that missed a "GoPro stop capture" voice command are seeked into
             and trimmed, so the same source file can feed several merged
             videos.
  pad        render the union: videos that start late get black lead-in
             frames and videos that end early get black tail frames.

Alignment modes:
  none      trust the metadata start times (or start all videos together
            when no seeks are given).
  timecode  use the embedded MP4 timecode track (e.g. GoPro TCD stream).
            WARNING: GoPro Labs QR clock sync is only good to ~1-2 s and has
            model/firmware-dependent latency — treat as a coarse first pass.
  audio     cross-correlate the audio tracks (ground truth to ~a frame when
            all cameras heard the same scene). When metadata seeks are given
            the correlation peak is only searched within `search` seconds of
            the metadata estimate, so a long clip containing several voice
            commands cannot lock onto the wrong one. Requires numpy + scipy.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

from grape_calibration.config import FFMPEG
from grape_calibration.video_metadata import VideoInfo


def timecode_to_seconds(tc: str, fps: float) -> float:
    """HH:MM:SS:FF (or ';' drop-frame separator) -> seconds.

    Relative offsets between clips shot minutes apart make drop-frame
    compensation negligible, so it is ignored.
    """
    parts = tc.replace(";", ":").split(":")
    if len(parts) != 4:
        raise ValueError(f"unparsable timecode {tc!r}")
    hh, mm, ss, ff = map(int, parts)
    return hh * 3600 + mm * 60 + ss + ff / round(fps)


def timecode_offsets(videos: list[VideoInfo]) -> list[float]:
    """Seconds each clip started after clip 0, from the timecode tracks."""
    for v in videos:
        if not v.timecode:
            raise ValueError(f"{v.path} has no timecode tag; use align=audio/none")
    starts = [timecode_to_seconds(v.timecode, v.fps) for v in videos]
    return [s - starts[0] for s in starts]


def audio_offsets(
    videos: list[VideoInfo],
    sr: int = 16000,
    priors: list[float] | None = None,
    search: float | None = None,
    band: tuple[float, float] | None = (300.0, 3400.0),
) -> list[float]:
    """Seconds each clip started after clip 0, by audio cross-correlation.

    `priors` are prior estimates of the same quantity (e.g. from metadata);
    with `search` set, only lags within +-search seconds of the prior are
    considered. Audio is band-passed to `band` Hz first (the voice band by
    default), which sharpens the peak a lot for wind-noisy outdoor tracks.
    """
    import numpy as np
    from scipy.io import wavfile
    from scipy.signal import butter, fftconvolve, sosfiltfilt

    sos = butter(4, band, btype="band", fs=sr, output="sos") if band else None

    def extract(path, wav):
        subprocess.run(
            [FFMPEG, "-y", "-v", "error", "-i", str(path),
             "-map", "0:a:0", "-ac", "1", "-ar", str(sr), "-f", "wav", wav],
            check=True,
        )
        _, x = wavfile.read(wav)
        x = x.astype(np.float64)
        x -= x.mean()
        return sosfiltfilt(sos, x) if sos is not None else x

    with tempfile.TemporaryDirectory() as td:
        sigs = [extract(v.path, os.path.join(td, f"{i}.wav")) for i, v in enumerate(videos)]

    ref = sigs[0]
    offsets_sec = [0.0]
    for i, sig in enumerate(sigs[1:], start=1):
        # c[lag] = sum_j sig[j]*ref[j-lag]; peak at L means sig(t) = ref(t-L),
        # i.e. this clip started (-L) seconds after the reference clip.
        corr = fftconvolve(sig, ref[::-1], mode="full")
        lags = np.arange(-len(ref) + 1, len(sig))
        starts = -lags / sr
        allowed = np.ones(len(corr), dtype=bool)
        if priors is not None and search is not None:
            allowed = np.abs(starts - priors[i]) <= search
            if not allowed.any():
                allowed[:] = True
        masked = np.where(allowed, corr, -np.inf)
        peak = int(np.argmax(masked))
        d = 0.0
        if 0 < peak < len(corr) - 1:
            y0, y1, y2 = corr[peak - 1], corr[peak], corr[peak + 1]
            denom = y0 - 2 * y1 + y2
            d = 0.5 * (y0 - y2) / denom if denom else 0.0
        # Confidence: peak height vs the best competing peak >= 0.2 s away.
        rival = np.where(allowed & (np.abs(starts - starts[peak]) > 0.2), corr, -np.inf)
        ratio = corr[peak] / max(float(rival.max()), 1e-9)
        offsets_sec.append(-(lags[peak] + d) / sr)
        msg = f"  {videos[i].path.name} vs {videos[0].path.name}: started {offsets_sec[-1]:+.4f}s"
        if priors is not None:
            msg += f" (metadata {priors[i]:+.1f}s)"
        print(msg + f" (peak/runner-up {ratio:.2f})")
        if ratio < 1.5:
            print("  WARNING: ambiguous correlation peak — alignment may be bogus")
    return offsets_sec


def layout_rows(n: int, max_per_row: int = 3) -> list[list[int]]:
    """Split video indices 0..n-1 into rows of at most max_per_row."""
    n_rows = -(-n // max_per_row)
    per_row = -(-n // n_rows)
    return [list(range(i, min(i + per_row, n))) for i in range(0, n, per_row)]


def align_window(
    videos: list[VideoInfo],
    align: str = "audio",
    seeks: list[float] | None = None,
    search: float = 8.0,
    audio_sr: int = 16000,
    extent: str = "intersect",
) -> tuple[list[float], float, float]:
    """Align the clips and pick the render window.

    Returns (offsets, w_start, w_end): `offsets[i]` is the seconds clip i
    started after clip 0, and the window is in clip-0 time — the intersection
    of all clips for extent="intersect", their union for "pad". The seconds
    into clip i where the window starts is `w_start - offsets[i]`.
    """
    # Prior: seconds each clip started after clip 0.
    priors = [seeks[0] - s for s in seeks] if seeks is not None else [0.0] * len(videos)

    if align == "timecode":
        offsets = timecode_offsets(videos)
    elif align == "audio":
        offsets = audio_offsets(videos, audio_sr, priors, search if seeks is not None else None)
    else:
        offsets = priors

    # Clip i covers [offsets[i], offsets[i] + duration] on clip 0's timeline.
    ends = [o + v.duration for o, v in zip(offsets, videos)]
    if extent == "intersect":
        w_start, w_end = max(offsets), min(ends)
    else:
        w_start, w_end = min(offsets), max(ends)
    if w_end <= w_start:
        raise ValueError(f"videos do not overlap (window {w_start:.2f}..{w_end:.2f}s)")
    return offsets, w_start, w_end


def cut_clip(
    video: VideoInfo,
    output: Path,
    start: float,
    length: float,
    codec: str = "libx264",
    crf: int = 18,
    preset: str = "fast",
    bitrate: str = "45M",
    hwaccel: str | None = None,
    quiet: bool = False,
) -> None:
    """Write `output` = seconds [start, start+length) of `video`, at source
    resolution and frame rate, with the audio track copied and creation_time
    advanced by `start` so the piece still sorts and groups by metadata.

    codec="copy" cuts on keyframes without re-encoding (fast, but the piece
    starts up to one GOP early); any other encoder gives frame-accurate cuts.
    """
    cmd = [FFMPEG, "-y"]
    if quiet:
        cmd += ["-v", "error", "-stats"]
    if hwaccel and codec != "copy":
        cmd += ["-hwaccel", hwaccel]  # e.g. videotoolbox (macOS), cuda, vaapi
    cmd += ["-ss", f"{start:.6f}", "-t", f"{length:.6f}", "-i", str(video.path),
            "-map", "0:v:0", "-map", "0:a:0?", "-c:a", "copy", "-c:v", codec]
    if codec.startswith("libx26"):
        cmd += ["-crf", str(crf), "-preset", preset]
    elif codec != "copy":
        cmd += ["-b:v", bitrate]
    if codec == "copy":
        cmd += ["-avoid_negative_ts", "make_zero"]
    else:
        cmd += ["-pix_fmt", "yuv420p"]
    if video.start_time is not None:
        from datetime import timedelta

        t = video.start_time + timedelta(seconds=start)
        cmd += ["-metadata", "creation_time=" + t.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"]
    cmd += ["-movflags", "+faststart", str(output)]
    if not quiet:
        print(" ".join(cmd))
    subprocess.run(cmd, check=True, stdout=sys.stdout, stderr=sys.stderr)


def merge_videos(
    videos: list[VideoInfo],
    output: Path,
    align: str = "audio",
    extent: str = "intersect",
    seeks: list[float] | None = None,
    search: float = 8.0,
    height: int = 720,
    audio_sr: int = 16000,
    codec: str = "libx264",
    crf: int = 18,
    preset: str = "fast",
    bitrate: str = "12M",
    hwaccel: str | None = None,
    rows: list[list[int]] | None = None,
    quiet: bool = False,
) -> tuple[list[float], float, float]:
    """Merge the given videos into one grid video at `output`. Returns the
    alignment used, as `align_window` does.

    `seeks[i]` is the metadata estimate of the seconds into video i at which
    the common segment starts (see grouping.VideoGroup.seeks); it is the prior
    for audio alignment and the alignment itself for `align="none"`.
    `rows` gives the grid as lists of indices into `videos`; by default the
    videos are laid out with at most 3 per row.
    """
    offsets, w_start, w_end = align_window(videos, align, seeks, search, audio_sr, extent)
    length = w_end - w_start

    # Output frame rate = the lowest input rate (exact rational string).
    slowest = min(videos, key=lambda v: v.fps)
    fps, fps_str = slowest.fps, slowest.fps_str

    if rows is None:
        rows = layout_rows(len(videos))
    H = height
    widths = [2 * round(v.width * H / v.height / 2) for v in videos]
    row_widths = [sum(widths[i] for i in row) for row in rows]
    max_w = max(row_widths)

    cmd = [FFMPEG, "-y"]
    if quiet:
        cmd += ["-v", "error", "-stats"]
    parts = []
    total = round(length * fps)
    for i, (v, o) in enumerate(zip(videos, offsets)):
        ss = max(0.0, w_start - o)  # seconds into file i where the window starts
        lead = max(0, round((o - w_start) * fps))  # black lead-in (pad mode only)
        n_frames = round(min(v.duration - ss, length) * fps)
        tail = max(0, total - lead - n_frames)
        print(
            f"  {v.path.name}: seek {ss:.3f}s, {n_frames} frames"
            + (f", lead-in {lead}, tail {tail}" if extent != "intersect" else "")
        )
        if hwaccel:
            cmd += ["-hwaccel", hwaccel]
        cmd += ["-ss", f"{ss:.6f}", "-t", f"{length:.6f}", "-i", str(v.path)]
        # Camera-name label in the top-left corner (drawn after tpad so it
        # also shows during the black lead-in/tail padding).
        label = (v.camera or v.path.stem).replace("\\", "\\\\").replace("'", "\\'").replace(":", "\\:")
        chain = f"[{i}:v]fps={fps_str},scale={widths[i]}:{H},setsar=1,"
        if extent != "intersect":
            chain += f"tpad=start={lead}:stop={tail}:start_mode=add:stop_mode=add:color=black,"
        chain += (
            f"drawtext=text='{label}':x={H // 36}:y={H // 36}:fontsize={H // 12}:"
            f"fontcolor=white:borderw={max(1, H // 240)}:bordercolor=black[s{i}]"
        )
        parts.append(chain)
    row_labels = []
    for j, row in enumerate(rows):
        label = f"s{row[0]}"
        if len(row) > 1:
            parts.append("".join(f"[s{i}]" for i in row) + f"hstack=inputs={len(row)}:shortest=1[h{j}]")
            label = f"h{j}"
        if row_widths[j] < max_w:
            parts.append(f"[{label}]pad={max_w}:{H}:(ow-iw)/2:0:black[r{j}]")
            label = f"r{j}"
        row_labels.append(label)
    if len(row_labels) > 1:
        parts.append(
            "".join(f"[{lb}]" for lb in row_labels) + f"vstack=inputs={len(row_labels)}:shortest=1[v]"
        )
        out_label = "v"
    else:
        out_label = row_labels[0]

    cmd += ["-filter_complex", ";".join(parts), "-map", f"[{out_label}]", "-c:v", codec]
    if codec.startswith("libx264"):
        cmd += ["-crf", str(crf), "-preset", preset]
    else:
        # Hardware encoders (e.g. h264_videotoolbox) take a target bitrate.
        cmd += ["-b:v", bitrate]
    cmd += ["-pix_fmt", "yuv420p", "-an", str(output)]
    if not quiet:
        print(" ".join(cmd))
    subprocess.run(cmd, check=True, stdout=sys.stdout, stderr=sys.stderr)
    print(
        f"  wrote {output}: {max_w}x{H * len(rows)}, "
        f"~{total} frames ({length:.2f}s @ {fps:.2f}fps)"
    )
    return offsets, w_start, w_end
