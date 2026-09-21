# grape_calibration

Processing scripts for grape-calibration field data: multi-GoPro recordings of grasper /
cutter demonstrations, grouped by capture, time-aligned, organized by task, GPS-tagged,
merged into side-by-side videos and reviewed in a sync viewer.

## Reproducing the processing on another machine

```bash
git clone <this repo> grape_calibration
git clone <gopro_ros fork> gopro_ros            # sibling folder; only needed for GPS
pip install -r grape_calibration/requirements.txt   # numpy, scipy; Python >= 3.9
# ffmpeg + ffprobe on PATH (libx264 build for merged renders); on Apple silicon the
# hardware encoder/decoder is available via --codec h264_videotoolbox / --hwaccel

# GPS extractor (ROS-free build of gopro_ros; needs cmake, a C++17 compiler, Eigen headers)
cd gopro_ros && mkdir build_noros && cd build_noros
cmake -DBUILD_WITHOUT_ROS=ON -DCMAKE_BUILD_TYPE=Release \
      -DEIGEN3_INCLUDE_DIR=/usr/local/include/eigen3 ..     # macOS: add -DCMAKE_OSX_ARCHITECTURES=x86_64|arm64 to match your cmake
make
cd ../../grape_calibration

# copy the raw day folders (see "Data layout") somewhere, then:
python scripts/run_pipeline.py configs/grapes_field_2026-09.json --root /path/to/grapes \
       --timezone America/Los_Angeles --hwaccel cuda --workers 6
#   -> organizes, extracts GPS, computes per-group alignment, encodes viewer proxies,
#      detects ArUco tags (+ layout inference), builds the overview pages.
#      --hwaccel: cuda / vaapi on Linux, videotoolbox (or just --hwaccel) on a Mac; omit
#      for software decode. --workers = parallel encodes/detections (CPU cores / 2).
python scripts/run_pipeline.py configs/grapes_field_2026-09.json --root /path/to/grapes --stages viewer
#   -> http://127.0.0.1:8765/  (any browser with proxies; "original" source needs Safari)
python scripts/run_pipeline.py configs/grapes_field_2026-09.json --root /path/to/grapes \
       --stages merge split --tasks grasper --hwaccel cuda --codec h264_nvenc
#   -> renders merged videos + cuts recordings that span several captures (slow, large)
```

What to carry over from a machine that already ran the pipeline (everything else is
regenerated): the raw day folders, `organized/group_tags.json` (tags/notes set in the
viewer) and, optionally, `organized/tag_layout.json` and the raw folders' `aruco_stats/`
to skip re-detection. Group relabels live in the config, so they come with the repo.

Rough cost on an M1 Pro for the 5.8 h of footage here: organize + GPS 5 min, alignment
20 min, proxies 70 min, tag detection 3 h (full-res; the tripod camera at 30 samples/s),
merged renders ~1 h per hour of footage (libx264). A CUDA box with nvdec/nvenc is
several times faster on the decode-bound stages.

Set `FFMPEG` / `FFPROBE` env vars to pick specific ffmpeg binaries, `GOPRO_EXTRACTOR` to
point at the extractor if it is not at `../gopro_ros/build_noros/gopro_to_asl_video`.

`configs/grapes_field_2026-09.json` records everything data-specific: camera folders per
day, known clock offsets, the session→task labels and notes. Change the labels there and
re-run `--stages organize` to re-sort (symlinks only, seconds).

## Data layout

Raw data: one folder per day, one subfolder per GoPro id holding `GX*.MP4` files
(`.LRV`/`.THM` are ignored). The config maps `<day>/<camera>` to those folders; they can
be anywhere under the data root. Everything the pipeline writes goes to
`<root>/organized/` (plus `merged/` and `split/` folders next to whatever experiment
folder you render):

```
organized/
  <task>/<day>/<camera>/GX01nnnn.MP4     symlinks to the originals (metadata untouched)
  <task>/<day>/index.csv                 utc_start, duration, raw creation_time, clock offset,
                                         fps, size, session note, GPS lat/lon/alt per clip
  <task>/<day>/merged/groups.json        capture groups with audio-aligned seeks (align/merge)
  <task>/<day>/merged/groupNNN_*.mp4     merged side-by-side videos (merge stage)
  <task>/<day>/split/<camera>/*.MP4      per-capture slices of spanning recordings (split stage)
  proxies/<day>/<camera>/*.mp4           640 px H.264 copies for the viewer (proxies stage)
  <raw camera folder>/aruco_stats/       tag stats + detections.csv (tags stage), next to the originals
  group_tags.json · group_tags.csv        tags/notes set per group in the viewer
  index.csv · sessions.json · gps_summary.csv · gps_samples.csv · sessions.html
```

Tasks are folder names: `grasper`, `cutter_rightsideup`, `cutter_upsidedown`,
`walkthrough` (long handheld recordings, not time-synced), `stray` (clips from other days
left on a card). The older single-experiment layout (`VIDEOS_DIR/<experiment>/<camera>/`
from `grape_calibration/config.py`) still works with `merge_experiment_videos.py`.

## How it works

- **Clocks.** GoPro wall clocks are not synced (some store local time as UTC — 7 h off).
  Per camera, one constant offset to a reference camera is estimated from the sequence
  of recording start times (`grouping.estimate_clock_offset`); the organize config can
  pin known offsets. GPS receiver time (HERO11+) confirms the result.
- **Capture groups.** Recordings are started/stopped by voice command, and cameras miss
  commands. Clips are treated as intervals: one group per start event, and a camera
  whose clip is still running joins with that clip and a seek. The group's window is the
  intersection (shortest common segment). `groups.json` lists members, metadata seeks
  and, after alignment, `aligned_seeks_s` / `aligned_length_s`.
- **Alignment.** Voice-band audio cross-correlation, searched only within `--tol` seconds
  of the metadata estimate so a long clip with several voice commands can't lock onto
  the wrong one; peak/runner-up ratio is reported and < 1.5 is flagged.
- **Merged videos.** Inputs are seeked (`-ss`/`-t`) to the common window, resampled to the
  lowest frame rate, labelled and stacked ≤ 3 per row (`--extent pad` keeps the old
  union-with-black-padding behaviour).
- **Sessions & tasks.** Per day, clips are clustered into sessions at gaps > 15 min.
  Rules label them (grasper camera present → grasper; recordings > 10 min → walkthrough;
  far-off dates → stray); the config overrides per session, camera or file.

## Repo layout

- `grape_calibration/config.py` — data-root constants, ffmpeg binaries
- `grape_calibration/video_metadata.py` — ffprobe helpers (`VideoInfo`, `probe_video`)
- `grape_calibration/grouping.py` — clock offsets + interval-based capture grouping
- `grape_calibration/merging.py` — audio/timecode alignment (`align_window`), grid merge
  (`merge_videos`), frame-accurate slice cutting (`cut_clip`)
- `scripts/run_pipeline.py` — runs the stages below from one config
- `scripts/organize_sessions.py` — sessions, task labels, `organized/` symlink tree
- `scripts/extract_gps.py` — per-clip GPS via gopro_ros's `gopro_to_asl_video`
- `scripts/merge_experiment_videos.py` — group + align (`--align-only`) + merge one experiment
- `scripts/split_spanning_recordings.py` — per-capture slices of spanning recordings
- `scripts/make_proxies.py` — 640 px / 30 fps H.264 proxies of every clip for the viewer
- `scripts/make_pages.py` — `sessions.html` (all days + GPS map) and `timeline.html` per experiment
- `scripts/serve_group_viewer.py` + `viewer/index.html` — local sync viewer
- `viewer/templates/` — HTML templates for the overview pages
- `scripts/check_for_tags.py` — scan folders of videos for ArUco tags; writes
  `aruco_stats/` (JSON + plots + `report.html`) into each folder; `--detections` adds
  `detections.csv` (per sampled frame: tag id + normalized corners) that the viewer overlays
- `scripts/tag_layout.py` — learn the tag cube's rigid pair layout from decoded frames and
  place undecoded partners (`inferred=1` rows in `detections.csv`)
- `scripts/collect_data.py` — record Intel RealSense D455 streams into a session folder
- `scripts/umi_plan_to_lerobot.py`, `scripts/visualize_eef_positions.py` — UMI plan tooling

## Individual commands

```bash
# grouping preview / merge / alignment only, for any experiment folder
python scripts/merge_experiment_videos.py "/path/day 1" --cameras "B=data from gopro B" "E=data from gopro E" --dry-run
python scripts/merge_experiment_videos.py "/path/day 1" --cameras ... --codec libx264 --crf 23 --hwaccel
python scripts/merge_experiment_videos.py organized/grasper/day1 --align-only --clock-offsets B=25200 C=25201 E=0 G=0
python scripts/merge_experiment_videos.py organized/grasper/day1 --groups 6 8 --overwrite   # re-render a few

# per-capture slices of recordings that ran through several captures
python scripts/split_spanning_recordings.py "/path/day 1"            # report
python scripts/split_spanning_recordings.py "/path/day 1" --run --hwaccel   # --codec copy: keyframe cuts, no re-encode

# sessions / GPS / pages / viewer
python scripts/organize_sessions.py configs/grapes_field_2026-09.json --root /path/grapes          # report
python scripts/organize_sessions.py configs/grapes_field_2026-09.json --root /path/grapes --build  # symlink tree
python scripts/extract_gps.py /path/grapes/organized
python scripts/make_proxies.py /path/grapes/organized --hwaccel --workers 3
python scripts/check_for_tags.py "/path/day 1/data from gopro B" ... --no-recursive --detections --small-tags --hwaccel
python scripts/tag_layout.py learn "/path/day 1" "/path/day 2" --out /path/grapes/organized/tag_layout.json
python scripts/tag_layout.py apply "/path/day 1" "/path/day 2" --layout /path/grapes/organized/tag_layout.json
python scripts/make_pages.py sessions /path/grapes/organized --timezone America/Los_Angeles
python scripts/make_pages.py timeline "/path/day 1"
python scripts/serve_group_viewer.py /path/grapes/organized
```

Notes:

- Recordings with no counterpart on another camera are reported as `unmatched` and
  skipped (`--min-cameras`).
- A clip that spans several groups shows as `B/GX010030.MP4@29s` in the log and gets a
  `split` entry in `groups.json` once sliced.
- `--align audio` (default), `--align timecode` (embedded timecode, ~1-2 s), `--align none`
  (metadata start times).
- Merged renders: `--codec libx264` (needs an ffmpeg built with it) or any ffmpeg encoder
  such as `h264_videotoolbox` (`--bitrate` applies). Expect ~1 MB/s of output at the
  default 720 px panel height.
- The sync viewer plays the proxies by default (works in Firefox/Chrome/Safari); the
  "original" source plays the 2.7K HEVC files, which only Safari decodes reliably. With
  `detections.csv` present it draws the ArUco corners on each camera (10 samples/s; 30/s
  for cameras listed in the config's `dense_tag_cameras`, where tags are small and motion
  blur causes brief misses — the overlay holds the nearest detection within 70 ms, dashed).
  Tags that failed to decode but sit on the same rigid face as a decoded one are placed
  from the learned layout (`tag_layout.py`, dotted in the viewer, `inferred=1` in the CSV).
  Started with `--config` (the pipeline's `viewer` stage does this), the task dropdown
  relabels the current group: per-file overrides go into the config's `labels`, the tree
  is rebuilt and both task/day folders are regrouped + realigned — so corrections are
  reproducible and show up in the viewer right away. Shift-click selects a range of
  groups; relabeling a range writes one `<day>/<session>/<start>..<end>` time-range
  override instead of per-file ones. A recording that ran through several captures moves
  as a whole file (the page warns). Groups can also be tagged (`failed`, `info`, `cool`,
  or any new name; several per group) with a free-text note: stored in
  `organized/group_tags.json` (+ `group_tags.csv`), keyed by day + member files + start so
  they survive relabeling, and mirrored into the group's `groups.json` entry. Keys 1/2/3
  toggle the first three tags; the sidebar filter matches `#tag` and note text.
