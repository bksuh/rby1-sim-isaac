"""Render saved route data with system Python (no Pinocchio/NumPy ABI mixing)."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / 'runs/calibration_route_study'


def main():
    report = json.loads((ROOT / 'report.json').read_text())
    samples = np.load(ROOT / 'route_samples.npz')
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), constrained_layout=True)
    for cam, index, color in (('left', 1, '#d58b00'), ('right', 2, '#0084a5')):
        for key, style, alpha in (('baseline_camera_xyz', ':', .45), ('camera_xyz', '-', 1)):
            xyz = samples[key][:, index]
            for ax, dim in zip(axes, (1, 2)):
                ax.plot(xyz[:, 0], xyz[:, dim], style, color=color, alpha=alpha,
                        label=cam+' wrist' if style == '-' else None)
        xyz = np.array([w['cameras'][cam]['xyz_m'] for w in report['waypoint_observations'][:-1]])
        for ax, dim in zip(axes, (1, 2)):
            groups = []
            for i, point in enumerate(xyz[:, [0, dim]]):
                group = next((g for g in groups if np.linalg.norm(g[0]-point) < .008), None)
                if group is None:
                    groups.append([point, [str(i) if i else 'S']])
                else:
                    group[1].append(str(i))
            for point, labels in groups:
                ax.scatter(*point, color=color, s=22)
                ax.annotate('/'.join(labels), point, xytext=(7, 8 if cam == 'left' else -15),
                            textcoords='offset points', color=color, fontsize=9)
    for label, y in (('pegs', -.37), ('sockets', .04)):
        axes[0].add_patch(Rectangle((.28, y), .30, .33, facecolor='#aaaaaa', alpha=.2))
        axes[0].text(.43, y+.165, label, ha='center')
    axes[1].add_patch(Rectangle((.28, .78), .30, .12, facecolor='#b06060', alpha=.2))
    axes[1].text(.43, .84, 'Pickup keepout', ha='center')
    axes[0].set(title='Top view', ylabel='Left +Y / right -Y [m]', ylim=(-.7,.7))
    axes[1].set(title='Side view', ylabel='Height Z [m]', ylim=(.72,1.44))
    for ax in axes:
        ax.set_xlabel('Forward X [m]'); ax.set_aspect('equal'); ax.grid(alpha=.2)
    axes[0].legend(loc='upper right')
    fig.suptitle('Offline candidate: S -> 1 -> 2 -> 3 -> 4 -> S\nSolid = candidate; dotted = previous nominal route. No robot motion executed.', fontsize=13)
    fig.savefig(ROOT/'candidate_route.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    main()
