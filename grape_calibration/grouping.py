"""Group simultaneous recordings from multiple cameras by metadata timestamp.

The camera wall clocks are not synchronized (different timezone settings and
drift of tens of seconds to hours have been observed in the field), so raw
creation_time values cannot be compared across cameras directly. Recordings
were started/stopped together by voice command, though, so the *sequence of
start times* on each camera has the same shape. For each camera we therefore
estimate one constant clock offset to a reference camera by trying every
pairwise start-time difference as a candidate offset and keeping the one that
matches the most recordings; groups are then clustered on the corrected
timeline.

Recordings with no counterpart within the tolerance on any other camera
(accidental captures) end up as single-video groups.
"""

from dataclasses import dataclass, field
from datetime import datetime

from grape_calibration.video_metadata import VideoInfo

# Two recordings belong to the same capture if their offset-corrected start
# times are within this many seconds. Voice-commanded starts land within a few
# seconds of each other; distinct captures are >15 s apart in practice.
DEFAULT_MATCH_TOL_S = 8.0


@dataclass
class VideoGroup:
    start: datetime  # earliest corrected start, on the reference camera clock
    videos: list[VideoInfo] = field(default_factory=list)

    @property
    def cameras(self) -> list[str]:
        return [v.camera for v in self.videos]


def _starts(videos: list[VideoInfo]) -> list[float]:
    return [v.start_time.timestamp() for v in videos]


def estimate_clock_offset(
    ref_starts: list[float], cam_starts: list[float], tol: float = DEFAULT_MATCH_TOL_S
) -> tuple[float, int]:
    """Estimate the constant clock offset to add to cam_starts so they line up
    with ref_starts.

    Tries every pairwise difference as a candidate offset, greedily counts
    one-to-one matches within tol, and returns (offset, n_matches) for the
    best candidate, refining the offset to the median of its matched
    differences. n_matches == 0 means the cameras share no capture.
    """
    best_offset, best_matches, best_err = 0.0, 0, float("inf")
    for r in ref_starts:
        for c in cam_starts:
            cand = r - c
            diffs = []
            used = set()
            for cs in cam_starts:
                errs = [
                    (abs(rs - (cs + cand)), j)
                    for j, rs in enumerate(ref_starts)
                    if j not in used
                ]
                if not errs:
                    break
                err, j = min(errs)
                if err <= tol:
                    used.add(j)
                    diffs.append(ref_starts[j] - cs)
            if not diffs:
                continue
            diffs.sort()
            refined = diffs[len(diffs) // 2]
            mean_err = sum(abs(d - refined) for d in diffs) / len(diffs)
            if len(diffs) > best_matches or (
                len(diffs) == best_matches and mean_err < best_err
            ):
                best_offset, best_matches, best_err = refined, len(diffs), mean_err
    return best_offset, best_matches


def group_videos(
    videos_by_camera: dict[str, list[VideoInfo]], tol: float = DEFAULT_MATCH_TOL_S
) -> tuple[list[VideoGroup], dict[str, float]]:
    """Cluster recordings from all cameras into simultaneous-capture groups.

    Returns the groups sorted by start time (single-video groups included)
    and the per-camera clock offsets (seconds added to that camera's
    creation_time to land on the reference camera's clock).
    """
    for cam, videos in videos_by_camera.items():
        missing = [v.path.name for v in videos if v.start_time is None]
        if missing:
            raise ValueError(f"{cam}: no creation_time metadata in {missing}")

    # Reference camera = the one with the most recordings (most anchors).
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

    corrected = sorted(
        ((v.start_time.timestamp() + offsets[v.camera], v)
         for videos in videos_by_camera.values() for v in videos),
        key=lambda t: t[0],
    )

    groups: list[VideoGroup] = []
    group_start = None
    for start, video in corrected:
        # New group when past tolerance or this camera already contributed.
        if (
            not groups
            or start - group_start > tol
            or video.camera in groups[-1].cameras
        ):
            groups.append(
                VideoGroup(start=datetime.fromtimestamp(start).astimezone())
            )
            group_start = start
        groups[-1].videos.append(video)
    for g in groups:
        g.videos.sort(key=lambda v: v.camera)
    return groups, offsets
