"""Convert a UMI/roboharvest dataset_plan.pkl into a LeRobot dataset that
SplatSim can replay with the `floating_gripper` robot in eval-benchmark mode.

Output schema (matches SplatSim's build_lerobot_features with num_dofs=6, no
images): per frame
    observation.state = action = [x, y, z, rx, ry, rz, gripper]  (float32)
where (x, y, z) is the UMI TCP position (metres, tag/EKF frame, z-up),
(rx, ry, rz) are INTRINSIC XYZ Euler angles of the TCP orientation (matching
floating_gripper.urdf's prismatic+revolute joint chain), and gripper is the
CLOSURE FRACTION: 0 = fully open .. 1 = fully closed. UMI's grasper_inverse
mode (analog since 2026-08-20) and SplatSim use the same convention — the
value passes through unchanged, and SplatSim's replay maps it to Robotiq
finger width via open_length = (1 - g) * 0.085 m, so partial closures render
as partially closed fingers. Binary pruner-mode plans (0/1 only) remain valid
as the degenerate case. Values are clipped to [0, 1] defensively.

Each episode also gets the `splatsim_robot_config` / `splatsim_object_configs`
/ `splatsim_background_config` metadata fields that SplatSim's
restore_episode_scenario() requires (robot teleported to the first frame).

Run this in an environment with SplatSim's lerobot fork installed (the
`splatsim` conda env), then visualize with:
    python scripts/launch_nodes.py --robot sim_pybullet_floating_gripper \
        --eval_benchmark_repo_id <repo_id>
and use the GUI's Eval Benchmark tab -> Replay Episode.

Example:
    python umi_plan_to_lerobot.py \
        -p ~/johnkim/roboharvest/2026-08-19-jenny-test/dataset_plan.pkl \
        -r local/umi_eef_jenny_test
"""
import json
import os
import pathlib
import pickle

import click
import numpy as np
from scipy.spatial.transform import Rotation


def episode_states(ep) -> np.ndarray:
    """(N, 7) [x, y, z, rx, ry, rz, gripper] for one plan episode."""
    g = ep['grippers'][0]
    tcp = np.asarray(g['tcp_pose'], dtype=np.float64)        # (N, 6) pos + rotvec
    # Analog closure fraction, 0 = open .. 1 = closed (same convention in
    # SplatSim). Clip defensively: calibration extrapolation can exceed [0, 1].
    width = np.clip(np.asarray(g['gripper_width'], dtype=np.float64), 0.0, 1.0)
    eul = Rotation.from_rotvec(tcp[:, 3:6]).as_euler('XYZ')
    # Unwrap each Euler channel over time so the PD-tracked virtual joints
    # never chase a 2*pi jump between consecutive frames.
    eul = np.unwrap(eul, axis=0)
    return np.column_stack([tcp[:, :3], eul, width]).astype(np.float32)


def build_features(state_dim: int = 7, num_dofs: int = 6) -> dict:
    """Same layout as SplatSim's build_lerobot_features (no image keys)."""
    names = [f"joint_{i+1}" for i in range(num_dofs)] + ["gripper"]
    return {
        "observation.state": {"dtype": "float32", "shape": (state_dim,), "names": names},
        "action": {"dtype": "float32", "shape": (state_dim,), "names": names},
    }


def import_lerobot():
    try:  # SplatSim's fork layout
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        return LeRobotDataset
    except ImportError:
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
        return LeRobotDataset


@click.command()
@click.option('-p', '--plan_path', required=True, help='Path to dataset_plan.pkl')
@click.option('-r', '--repo_id', required=True, help="LeRobot repo id, e.g. local/umi_eef_jenny_test")
@click.option('-f', '--fps', type=int, default=30, help='Output rate; source frames (~60Hz) are strided down to this')
@click.option('-e', '--episodes', default=None, help='Comma-separated episode indices (default: all)')
@click.option('-t', '--task', default='UMI grape demo replay', help='Task description string')
@click.option('--dry_run', is_flag=True, help='Print per-episode stats without writing anything')
def main(plan_path, repo_id, fps, episodes, task, dry_run):
    plan_path = pathlib.Path(os.path.expanduser(plan_path)).absolute()
    plan = pickle.load(open(plan_path, 'rb'))
    idxs = list(range(len(plan))) if episodes is None else [int(x) for x in episodes.split(',')]

    src_dt = np.median(np.diff(plan[idxs[0]]['episode_timestamps']))
    stride = max(1, round(1.0 / (src_dt * fps)))
    print(f'{len(plan)} episodes in plan; converting {len(idxs)}; '
          f'source rate {1/src_dt:.1f}Hz, stride {stride} -> {fps}fps')

    all_states = {}
    for i in idxs:
        s = episode_states(plan[i])[::stride]
        all_states[i] = s
        pos_span = s[:, :3].max(axis=0) - s[:, :3].min(axis=0)
        w = s[:, 6]
        analog = ((w > 0.05) & (w < 0.95)).mean()
        print(f'  ep {i:2d}: {len(s):4d} frames | pos span {np.round(pos_span, 2)} m | '
              f'gripper range [{w.min():.2f}, {w.max():.2f}], '
              f'{analog*100:.0f}% partial closure')
    if dry_run:
        return

    LeRobotDataset = import_lerobot()
    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        fps=fps,
        robot_type='lerobot_splatsim',
        use_videos=False,
        features=build_features(),
    )

    for i in idxs:
        states = all_states[i]
        for state in states:
            dataset.add_frame({
                'observation.state': state,
                'action': state.copy(),
                'task': task,
            })
        # restore_episode_scenario() requires a robot config; teleport target =
        # first frame of the episode. No scene objects, no background.
        metadata = {
            'splatsim_robot_config': json.dumps(
                {'articulation_config': {'initial_joint_positions': states[0].tolist()}}),
            'splatsim_object_configs': json.dumps([]),
            'splatsim_background_config': json.dumps(None),
        }
        try:
            dataset.save_episode(episode_metadata=metadata)
        except TypeError:
            print('WARNING: this lerobot version does not accept episode_metadata; '
                  'eval-benchmark scenario restore will fail. Use the SplatSim lerobot fork.')
            dataset.save_episode()
        print(f'saved episode {i} ({len(states)} frames)')

    try:
        dataset.finalize()
    except AttributeError:
        pass
    print(f"Done. Dataset '{repo_id}' written under the lerobot home "
          f"(default ~/.cache/huggingface/lerobot).")


if __name__ == '__main__':
    main()
