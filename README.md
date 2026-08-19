# grape_calibration

Processing scripts for grape-calibration field data.

## Data layout

Data lives outside this repo at `/home/jennyw2/data/grape_calibration` (see
`grape_calibration/config.py`):

```
/home/jennyw2/data/grape_calibration/
  videos/
    <experiment_name>/          e.g. 2026-08-18_prop_test
      <camera_name>/            e.g. cam1, cam2, cam3 — GoPro GX*.MP4 files
      merged/                   output: merged videos + groups.json manifest
```

GoPro `.LRV` proxies and `.THM` thumbnails are ignored.

## Repo layout

- `grape_calibration/config.py` — data-root constants
- `grape_calibration/video_metadata.py` — ffprobe helpers (`VideoInfo`, `probe_video`)
- `grape_calibration/grouping.py` — cluster simultaneous recordings across cameras,
  estimating each camera's clock offset from the start-time sequence (camera wall
  clocks are NOT synced — offsets of ~80 s to ~4 h have been observed)
- `grape_calibration/merging.py` — render a group into one side-by-side grid video,
  frame-aligned via audio cross-correlation (ported from
  `lerobot/my_scripts/merge_multicam_videos.py`)
- `scripts/merge_experiment_videos.py` — CLI tying it together

## Usage

```bash
# preview grouping only (no rendering)
python scripts/merge_experiment_videos.py 2026-08-18_prop_test --dry-run

# group + merge one experiment (writes to <experiment>/merged/)
python scripts/merge_experiment_videos.py 2026-08-18_prop_test

# all experiments
python scripts/merge_experiment_videos.py
```

Notes:

- Recordings that have no counterpart on another camera (accidental captures)
  are reported as `unmatched` and skipped.
- Within a group, videos can have different lengths (a camera that missed the
  "GoPro stop capture" voice command); shorter streams get black tail padding.
- `--align audio` (default) cross-correlates the audio tracks for ~frame-level
  alignment; `--align timecode` uses the embedded timecode track (coarse,
  ~1-2 s); `--align none` starts all videos together.

Requires `ffmpeg`/`ffprobe` on PATH, and `numpy` + `scipy` for audio alignment.
