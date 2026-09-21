"""Group simultaneous recordings from multiple cameras by metadata timestamp.

The camera wall clocks are not synchronized (different timezone settings and
drift of tens of seconds to hours have been observed in the field), so raw
creation_time values cannot be compared across cameras directly. Recordings
were started/stopped together by voice command, though, so the *sequence of
start times* on each camera has the same shape. For each camera we therefore
estimate one constant clock offset to a reference camera as the mode of all
pairwise start-time differences, and cluster recordings on the corrected
timeline.

Cameras also miss voice commands. A camera that missed a "stop capture" keeps
recording through the next "start capture" (and possibly several more), so one
long clip on that camera overlaps two or more short clips on the others. We
therefore treat every clip as an interval on the corrected timeline and build
one group per *start event* (a cluster of near-simultaneous clip starts); any
camera whose clip is still running at that event joins the group with that
running clip. Each group's segment is the intersection of its members' clips,
i.e. the shortest common window, with a per-camera seek into each file.

Recordings with no counterpart within the tolerance on any other camera
(accidental captures) end up as single-video groups.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime

from grape_calibration.video_metadata import VideoInfo

# Two recordings belong to the same capture if their offset-corrected start
# times are within this many seconds. Voice-commanded starts land within a few
# seconds of each other; distinct captures are >15 s apart in practice.
DEFAULT_MATCH_TOL_S = 8.0

# A clip that is still running at a start event only joins the group if it
# keeps going for at least this long past the segment start.
DEFAULT_MIN_OVERLAP_S = 1.0


@dataclass
class VideoGroup:
    start: datetime  # segment start, on the reference camera clock
    length: float  # segment length (s): intersection of the member clips
    videos: list[VideoInfo] = field(default_factory=list)
    # Per-camera seconds into that camera's file where the segment starts
    # (metadata estimate; refined by audio alignment when merging).
    seeks: dict[str, float] = field(default_factory=dict)

    @property
    def cameras(self) -> list[str]:
        return [v.camera for v in self.videos]


def _starts(videos: list[VideoInfo]) -> list[float]:
    return [v.start_time.timestamp() for v in videos]


def _match(
    ref_sorted: list[float], cam_starts: list[float], offset: float, tol: float
) -> list[float]:
    """Greedy one-to-one matching of cam_starts + offset to ref_sorted; returns
    the signed errors (ref - corrected cam start) of the matches within tol."""
    used: set[int] = set()
    errs = []
    for c in cam_starts:
        t = c + offset
        j = bisect_left(ref_sorted, t)
        cands = [
            (abs(ref_sorted[k] - t), k)
            for k in (j - 1, j)
            if 0 <= k < len(ref_sorted) and k not in used
        ]
        if cands and min(cands)[0] <= tol:
            k = min(cands)[1]
            used.add(k)
            errs.append(ref_sorted[k] - t)
    return errs


def estimate_clock_offset(
    ref_starts: list[float],
    cam_starts: list[float],
    tol: float = DEFAULT_MATCH_TOL_S,
    n_candidates: int = 50,
) -> tuple[float, int]:
    """Estimate the constant clock offset to add to cam_starts so they line up
    with ref_starts.

    Candidate offsets are the most populated 1 s bins of all pairwise
    start-time differences. Each is scored by its one-to-one matches within
    tol, weighted by a Gaussian kernel (sigma 1.5 s) on the residual so that
    tightly aligned matches win over loose coincidental ones in a dense run of
    recordings; the best candidate is refined to the median residual. Returns
    (offset, n_matches); n_matches == 0 means the cameras share no capture.
    """
    if not ref_starts or not cam_starts:
        return 0.0, 0
    ref_sorted = sorted(ref_starts)
    bins = Counter(round(r - c) for r in ref_starts for c in cam_starts)
    best = (0.0, -1.0, 0)  # offset, score, n_matches
    for cand, _ in bins.most_common(n_candidates):
        errs = _match(ref_sorted, cam_starts, float(cand), tol)
        if not errs:
            continue
        errs.sort()
        offset = cand + errs[len(errs) // 2]
        errs = _match(ref_sorted, cam_starts, offset, tol)
        score = sum(math.exp(-0.5 * (e / 1.5) ** 2) for e in errs)
        if score > best[1]:
            best = (offset, score, len(errs))
    return best[0], best[2]


def estimate_offsets(
    videos_by_camera: dict[str, list[VideoInfo]], tol: float = DEFAULT_MATCH_TOL_S
) -> dict[str, float]:
    """Per-camera clock offsets (seconds added to that camera's creation_time
    to land on the reference camera's clock). The reference camera is the one
    with the most recordings."""
    for cam, videos in videos_by_camera.items():
        missing = [v.path.name for v in videos if v.start_time is None]
        if missing:
            raise ValueError(f"{cam}: no creation_time metadata in {missing}")

    ref_cam = max(videos_by_camera, key=lambda c: len(videos_by_camera[c]))
    offsets = {ref_cam: 0.0}
    for cam, videos in videos_by_camera.items():
        if cam == ref_cam:
            continue
        offset, n = estimate_clock_offset(
            _starts(videos_by_camera[ref_cam]), _starts(videos), tol
        )
        if n == 0:
            print(
                f"WARNING: {cam} shares no capture with {ref_cam} within "
                f"{tol:.0f}s; assuming synced clocks (offset 0)"
            )
        offsets[cam] = offset
    return offsets


def group_videos(
    videos_by_camera: dict[str, list[VideoInfo]],
    tol: float = DEFAULT_MATCH_TOL_S,
    min_overlap: float = DEFAULT_MIN_OVERLAP_S,
    offsets: dict[str, float] | None = None,
) -> tuple[list[VideoGroup], dict[str, float]]:
    """Cluster recordings from all cameras into simultaneous-capture groups.

    Returns the groups sorted by start time (single-video groups included)
    and the per-camera clock offsets (estimated unless `offsets` gives them
    all). A clip that spans several start events (its camera missed a "stop
    capture") appears in each of those groups with a different seek.
    """
    if offsets is None or any(cam not in offsets for cam in videos_by_camera):
        estimated = estimate_offsets(videos_by_camera, tol)
        offsets = {cam: (offsets or {}).get(cam, estimated[cam]) for cam in videos_by_camera}
    else:
        offsets = {cam: offsets[cam] for cam in videos_by_camera}

    # (corrected start, corrected end, video), sorted by start.
    clips = sorted(
        (
            (v.start_time.timestamp() + offsets[cam], v.start_time.timestamp() + offsets[cam] + v.duration, v)
            for cam, videos in videos_by_camera.items()
            for v in videos
        ),
        key=lambda t: t[0],
    )
    by_camera = {cam: [c for c in clips if c[2].camera == cam] for cam in videos_by_camera}

    # Start events: clusters of clip starts within tol, one clip per camera.
    events: list[list[tuple[float, float, VideoInfo]]] = []
    for clip in clips:
        if (
            not events
            or clip[0] - events[-1][0][0] > tol
            or any(c[2].camera == clip[2].camera for c in events[-1])
        ):
            events.append([])
        events[-1].append(clip)

    groups: list[VideoGroup] = []
    for event in events:
        t_event = event[0][0]
        members = {c[2].camera: c for c in event}
        # Cameras without a clip starting at this event: take the clip that
        # is still running from an earlier start, if any.
        for cam, cam_clips in by_camera.items():
            if cam in members:
                continue
            running = [c for c in cam_clips if c[0] < t_event and c[1] > t_event + min_overlap]
            if running:
                members[cam] = max(running, key=lambda c: c[1])
        # Segment = intersection; drop members that end (almost) before it starts.
        while True:
            seg_start = max(c[0] for c in members.values())
            short = [cam for cam, c in members.items() if c[1] - seg_start < min_overlap]
            if not short or len(members) - len(short) < 1:
                break
            for cam in short:
                del members[cam]
        seg_end = min(c[1] for c in members.values())
        videos = sorted((c[2] for c in members.values()), key=lambda v: v.camera)
        groups.append(
            VideoGroup(
                start=datetime.fromtimestamp(seg_start).astimezone(),
                length=max(0.0, seg_end - seg_start),
                videos=videos,
                seeks={cam: seg_start - c[0] for cam, c in members.items()},
            )
        )
    return groups, offsets
