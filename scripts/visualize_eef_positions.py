"""Visualize detected end-effector (TCP) positions for episodes in a UMI/roboharvest
dataset_plan.pkl (produced by 06_generate_dataset_plan).

Examples:
    python visualize_eef_positions.py -p ~/johnkim/roboharvest/2026-08-19-jenny-test/dataset_plan.pkl --list
    python visualize_eef_positions.py -p ~/johnkim/roboharvest/2026-08-19-jenny-test/dataset_plan.pkl -e 6
    python visualize_eef_positions.py -p .../dataset_plan.pkl -e 6 -o eef_ep6.png --show
"""
import os
import pathlib
import pickle

import click
import matplotlib
import matplotlib.pyplot as plt
import numpy as np


def summarize(plan):
    print(f'{len(plan)} episodes:')
    for i, ep in enumerate(plan):
        g = ep['grippers'][0]
        c = ep['cameras'][0]
        n = len(g['tcp_pose'])
        dur = ep['episode_timestamps'][-1] - ep['episode_timestamps'][0]
        print(f'  ep {i:2d}: {n:4d} frames  {dur:5.1f}s  {c["video_path"]}')


def plot_episode(plan, episode, out_path, show):
    ep = plan[episode]
    g = ep['grippers'][0]
    tcp = np.asarray(g['tcp_pose'])          # (N, 6): x y z + rotvec
    width = np.asarray(g['gripper_width'])   # (N,)  1=closed, 0=open (grasper/pruner modes)
    t = np.asarray(ep['episode_timestamps'])
    t = t - t[0]
    pos = tcp[:, :3]

    fig = plt.figure(figsize=(14, 7))
    fig.suptitle(f'Episode {episode}: {ep["cameras"][0]["video_path"]}  '
                 f'({len(pos)} frames, {t[-1]:.1f}s)')

    # 3D trajectory, colored by time, gripper-closed frames marked
    ax = fig.add_subplot(1, 2, 1, projection='3d')
    sc = ax.scatter(pos[:, 0], pos[:, 1], pos[:, 2], c=t, cmap='viridis', s=8)
    closed = width > 0.5
    if closed.any():
        ax.scatter(pos[closed, 0], pos[closed, 1], pos[closed, 2],
                   facecolors='none', edgecolors='red', s=40, linewidths=0.8,
                   label='gripper closed')
    ax.scatter(*pos[0], color='green', marker='^', s=90, label='start')
    ax.scatter(*pos[-1], color='black', marker='s', s=90, label='end')
    ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)'); ax.set_zlabel('z (m)')
    ax.set_title('TCP trajectory (color = time)')
    ax.legend(loc='upper left', fontsize=8)
    fig.colorbar(sc, ax=ax, shrink=0.6, label='t (s)')
    # equal-ish aspect
    span = (pos.max(axis=0) - pos.min(axis=0)).max() / 2
    mid = (pos.max(axis=0) + pos.min(axis=0)) / 2
    ax.set_xlim(mid[0] - span, mid[0] + span)
    ax.set_ylim(mid[1] - span, mid[1] + span)
    ax.set_zlim(mid[2] - span, mid[2] + span)

    # per-axis position + gripper width vs time
    axes = [fig.add_subplot(4, 2, 2 * r + 2) for r in range(4)]
    for r, name in enumerate('xyz'):
        axes[r].plot(t, pos[:, r])
        axes[r].set_ylabel(f'{name} (m)')
        axes[r].grid(alpha=0.3)
    axes[3].plot(t, width, color='red')
    axes[3].set_ylabel('gripper\n(1=closed)')
    axes[3].set_xlabel('t (s)')
    axes[3].grid(alpha=0.3)
    for a in axes[:3]:
        a.tick_params(labelbottom=False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    print(f'saved {out_path}')
    if show:
        plt.show()


@click.command()
@click.option('-p', '--plan_path', required=True, help='Path to dataset_plan.pkl')
@click.option('-e', '--episode', type=int, default=None, help='Episode index to plot')
@click.option('-o', '--output', default=None, help='Output image path (default: <repo>/output/<session>_eef_ep<N>.png)')
@click.option('--list', 'list_only', is_flag=True, help='List episodes and exit')
@click.option('--show', is_flag=True, help='Open an interactive window as well')
def main(plan_path, episode, output, list_only, show):
    if not show:
        matplotlib.use('Agg')
    plan_path = pathlib.Path(os.path.expanduser(plan_path)).absolute()
    plan = pickle.load(open(plan_path, 'rb'))
    summarize(plan)
    if list_only:
        return
    if episode is None:
        raise click.UsageError('pass -e/--episode (see list above), or --list')
    if output is None:
        out_dir = pathlib.Path(__file__).resolve().parent.parent.joinpath('output')
        out_dir.mkdir(exist_ok=True)
        output = out_dir.joinpath(f'{plan_path.parent.name}_eef_ep{episode}.png')
    plot_episode(plan, episode, output, show)


if __name__ == '__main__':
    main()
