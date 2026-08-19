"""Merge time-aligned multicam videos into one stacked-grid video.

Ported from lerobot/my_scripts/merge_multicam_videos.py. Each row is a
horizontal strip of videos scaled to a common height; narrower rows are
centered on black; rows are stacked vertically. Videos that start late (per
the chosen alignment) get black lead-in frames and videos that end early get
black tail frames (e.g. when one camera missed the "GoPro stop capture" voice
command), so every stream spans the same total frame range.

Alignment modes:
  none      all videos start together at their first frame.
  timecode  use the embedded MP4 timecode track (e.g. GoPro TCD stream).
            WARNING: GoPro Labs QR clock sync is only good to ~1-2 s and has
            model/firmware-dependent latency — treat as a coarse first pass.
  audio     cross-correlate the audio tracks (ground truth to ~a frame when
            all cameras heard the same scene). Requires numpy + scipy.
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

from grape_calibration.video_metadata import VideoInfo


def timecode_to_frames(tc: str, fps: float) -> int:
    """HH:MM:SS:FF (or ';' drop-frame separator) -> absolute frame count.

    Relative offsets between clips shot minutes apart make drop-frame
    compensation negligible, so it is ignored.
    """
    parts = tc.replace(";", ":").split(":")
    if len(parts) != 4:
        raise ValueError(f"unparsable timecode {tc!r}")
    hh, mm, ss, ff = map(int, parts)
    return (hh * 3600 + mm * 60 + ss) * round(fps) + ff


def timecode_offsets(videos: list[VideoInfo]) -> list[int]:
    for v in videos:
        if not v.timecode:
            raise ValueError(f"{v.path} has no timecode tag; use align=audio/none")
    starts = [timecode_to_frames(v.timecode, v.fps) for v in videos]
    return [s - min(starts) for s in starts]


def audio_offsets(videos: list[VideoInfo], sr: int = 16000) -> list[int]:
    import numpy as np
    from scipy.io import wavfile
    from scipy.signal import fftconvolve

    def extract(path, wav):
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(path),
             "-map", "0:a:0", "-ac", "1", "-ar", str(sr), "-f", "wav", wav],
            check=True,
        )
        _, x = wavfile.read(wav)
        x = x.astype(np.float64)
        return x - x.mean()

    with tempfile.TemporaryDirectory() as td:
        sigs = [extract(v.path, os.path.join(td, f"{i}.wav")) for i, v in enumerate(videos)]

    ref = sigs[0]
    offsets_sec = [0.0]
    for i, sig in enumerate(sigs[1:], start=1):
        # c[lag] = sum_j sig[j]*ref[j-lag]; peak at L means sig(t) = ref(t-L),
        # i.e. this clip started (-L) seconds after the reference clip.
        corr = fftconvolve(sig, ref[::-1], mode="full")
        lags = np.arange(-len(ref) + 1, len(sig))
        peak = int(np.argmax(corr))
        d = 0.0
        if 0 < peak < len(corr) - 1:
            y0, y1, y2 = corr[peak - 1], corr[peak], corr[peak + 1]
            d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
        strength = corr[peak] / (np.linalg.norm(ref) * np.linalg.norm(sigs[i]))
        offsets_sec.append(-(lags[peak] + d) / sr)
        print(
            f"  {videos[i].path.name} vs {videos[0].path.name}: "
            f"started {offsets_sec[-1]:+.4f}s (peak corr {strength:.3f})"
        )
        if strength < 0.1:
            print("  WARNING: weak correlation peak — alignment may be bogus")

    fps = videos[0].fps
    frames = [round(o * fps) for o in offsets_sec]
    return [f - min(frames) for f in frames]


def layout_rows(n: int, max_per_row: int = 3) -> list[list[int]]:
    """Split video indices 0..n-1 into rows of at most max_per_row."""
    n_rows = -(-n // max_per_row)
    per_row = -(-n // n_rows)
    return [list(range(i, min(i + per_row, n))) for i in range(0, n, per_row)]


def merge_videos(
    videos: list[VideoInfo],
    output: Path,
    align: str = "audio",
    height: int = 720,
    audio_sr: int = 16000,
    crf: int = 18,
    preset: str = "fast",
    rows: list[list[int]] | None = None,
    quiet: bool = False,
) -> None:
    """Merge the given videos into one grid video at `output`.

    `rows` gives the grid as lists of indices into `videos`; by default the
    videos are laid out with at most 3 per row.
    """
    fps = videos[0].fps
    for v in videos[1:]:
        if abs(v.fps - fps) > 1e-6:
            raise ValueError(
                f"fps mismatch: {v.path} is {v.fps:.3f}, {videos[0].path} is {fps:.3f}"
            )

    if align == "timecode":
        start_pads = timecode_offsets(videos)
    elif align == "audio":
        start_pads = audio_offsets(videos, audio_sr)
    else:
        start_pads = [0] * len(videos)

    total = max(sp + v.nb_frames for sp, v in zip(start_pads, videos))
    for v, sp in zip(videos, start_pads):
        print(f"  {v.path.name}: lead-in {sp} frames, tail {total - sp - v.nb_frames} frames")

    if rows is None:
        rows = layout_rows(len(videos))
    H = height
    widths = [2 * round(v.width * H / v.height / 2) for v in videos]
    row_widths = [sum(widths[i] for i in row) for row in rows]
    max_w = max(row_widths)

    parts = []
    for i, (v, sp) in enumerate(zip(videos, start_pads)):
        ep = total - sp - v.nb_frames
        # Camera-name label in the top-left corner (drawn after tpad so it
        # also shows during the black lead-in/tail padding).
        label = (v.camera or v.path.stem).replace("\\", "\\\\").replace("'", "\\'").replace(":", "\\:")
        parts.append(
            f"[{i}:v]scale={widths[i]}:{H},setsar=1,"
            f"tpad=start={sp}:stop={ep}:start_mode=add:stop_mode=add:color=black,"
            f"drawtext=text='{label}':x={H // 36}:y={H // 36}:fontsize={H // 12}:"
            f"fontcolor=white:borderw={max(1, H // 240)}:bordercolor=black[s{i}]"
        )
    row_labels = []
    for j, row in enumerate(rows):
        label = f"s{row[0]}"
        if len(row) > 1:
            parts.append("".join(f"[s{i}]" for i in row) + f"hstack=inputs={len(row)}[h{j}]")
            label = f"h{j}"
        if row_widths[j] < max_w:
            parts.append(f"[{label}]pad={max_w}:{H}:(ow-iw)/2:0:black[r{j}]")
            label = f"r{j}"
        row_labels.append(label)
    if len(row_labels) > 1:
        parts.append("".join(f"[{lb}]" for lb in row_labels) + f"vstack=inputs={len(row_labels)}[v]")
        out_label = "v"
    else:
        out_label = row_labels[0]

    cmd = ["ffmpeg", "-y"]
    if quiet:
        cmd += ["-v", "error", "-stats"]
    for v in videos:
        cmd += ["-i", str(v.path)]
    cmd += [
        "-filter_complex",
        ";".join(parts),
        "-map",
        f"[{out_label}]",
        "-c:v",
        "libx264",
        "-crf",
        str(crf),
        "-preset",
        preset,
        "-an",
        str(output),
    ]
    if not quiet:
        print(" ".join(cmd))
    subprocess.run(cmd, check=True, stdout=sys.stdout, stderr=sys.stderr)
    print(
        f"  wrote {output}: {max_w}x{H * len(rows)}, "
        f"{total} frames ({total / fps:.2f}s @ {fps:.2f}fps)"
    )
