#!/usr/bin/env python3
"""Animate a dual-arm pinch grasp from a rosbag, in the body-frame yz and xy planes.

  source /opt/ros/jazzy/setup.bash
  python3 animate_grasp.py <bag_dir>                          # interactive; space = pause, arrows = step
  python3 animate_grasp.py <bag_dir> --speed 0.25 --start 8 --end 16
  python3 animate_grasp.py <bag_dir> --save grasp.mp4         # .mp4 (ffmpeg) or .gif

Drawn per arm, at its sensor tip:
  thick line    arm links and sensor (top view: last link only)
  thin arrow    sensor direction (-z of the sensor frame: the way the tip points)
  bold arrow    estimated inward contact normal (from the TacTip angles)
  long line     estimated contact plane, cut by the drawn plane through the contact point.
                Dashed when Fz < --min-force, where the angle estimate is unreliable.
  black line    contact line between the two contact points (both arms in contact)

Arrows are 3D unit vectors projected onto the view, so a short arrow points out of the plane.
Times are relative to the first non-wait state (--start/--end too).
"""
import argparse
import sys

import matplotlib
import numpy as np

ARM_COLORS = ['#eb6834', '#2a78d6']
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e1e0d9'
STATES = {0: 'entrypoint', 1: 'wait', 18: 'hold_grasp', 24: 'pre_grasp', 25: 'approach_grasp',
          26: 'approach_follow', 30: 'control_grasp'}
VIEWS = [('y', 'z', 1, 2), ('y', 'x', 1, 0)]


# --- Kinematics: same convention as TactileMissionDirector ----------------------------------
def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def arm_points(q, lengths):
    """Joint points [base, shoulder, elbow, tip] and sensor rotation R_BS."""
    R1 = rot_x(q[0])
    R2 = R1 @ rot_y(q[1])
    R3 = R2 @ rot_x(q[2])
    down = np.array([0., 0., -1.])
    shoulder = R1 @ down * lengths[0]
    elbow = shoulder + R2 @ down * lengths[1]
    tip = elbow + R3 @ down * lengths[2]
    return np.array([np.zeros(3), shoulder, elbow, tip]), R3


def contact(tip, R_BS, pose):
    """Contact point and inward unit normal from a TacTip pose [x y z mm, Rx Ry Rz deg]."""
    R_SC = (rot_y(np.deg2rad(pose[4])) @ rot_x(np.deg2rad(pose[3]))).T
    R_BC = R_BS @ R_SC
    return tip - R_BC @ (np.array(pose[:3]) / 1000.), -R_BC[:, 2]


# --- Rosbag ----------------------------------------------------------------------------------
def load_bag(path, n_arms=2):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    info = rosbag2_py.Info().read_metadata(path, '')
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=path, storage_id=info.storage_identifier),
                rosbag2_py.ConverterOptions('', ''))
    extract = {'/servo/out/state': lambda m: list(m.position), '/md/state': lambda m: m.data}
    for i in range(n_arms):
        extract[f'/tactip_{i}/pose'] = lambda m: [m.twist.linear.x, m.twist.linear.y, m.twist.linear.z,
                                                  m.twist.angular.x, m.twist.angular.y, m.twist.angular.z]
        extract[f'/tactip_{i}/contact'] = lambda m: m.data
        extract[f'/tactip_{i}/wrench'] = lambda m: m.wrench.force.z
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    missing = [t for t in extract if t not in types]
    if missing:
        sys.exit(f'Topics not in bag: {missing}')
    reader.set_filter(rosbag2_py.StorageFilter(topics=list(extract)))
    raw = {t: ([], []) for t in extract}
    while reader.has_next():
        topic, data, stamp = reader.read_next()
        raw[topic][0].append(stamp * 1e-9)
        raw[topic][1].append(extract[topic](deserialize_message(data, get_message(types[topic]))))
    empty = [t for t, v in raw.items() if not v[0]]
    if empty:
        sys.exit(f'No messages on: {empty}')
    return {t: (np.array(ts), np.array(v)) for t, (ts, v) in raw.items()}


class Bag:
    """Zero-order hold lookup: the newest message at time t, as the mission node sees it."""

    def __init__(self, path):
        self.data = load_bag(path)
        ts, st = self.data['/md/state']
        active = np.flatnonzero(~np.isin(st, [0, 1, 24]))
        self.t0 = ts[active[0]] if len(active) else ts[0]
        self.t_end = max(v[0][-1] for v in self.data.values()) - self.t0

    def at(self, topic, t):
        ts, v = self.data[topic]
        return v[np.clip(np.searchsorted(ts, t + self.t0, side='right') - 1, 0, len(v) - 1)]


def angle(a, b):
    return np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1)))


def compute_frame(bag, t, lengths):
    arms = []
    q = bag.at('/servo/out/state', t)
    for i in range(2):
        pts, R = arm_points(q[3*i:3*i+3], lengths)
        arm = dict(pts=pts, sensor=-R[:, 2], touch=bool(bag.at(f'/tactip_{i}/contact', t)),
                   fz=float(bag.at(f'/tactip_{i}/wrench', t)), pose=bag.at(f'/tactip_{i}/pose', t))
        if arm['touch']:
            arm['c'], arm['n'] = contact(pts[3], R, arm['pose'])
        arms.append(arm)
    return arms


# --- Drawing ---------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('bag')
    ap.add_argument('--start', type=float, default=0.0)
    ap.add_argument('--end', type=float, default=None)
    ap.add_argument('--speed', type=float, default=0.5, help='playback speed (default 0.5)')
    ap.add_argument('--fps', type=float, default=25.0)
    ap.add_argument('--min-force', type=float, default=0.5, help='[N] below this the plane is dashed')
    ap.add_argument('--full', action='store_true', help='show the whole arms instead of the grasp region')
    ap.add_argument('--arm-lengths', type=float, nargs=3, default=[0.12025, 0.336, 0.255])
    ap.add_argument('--save', help='write .mp4 or .gif instead of opening a window')
    args = ap.parse_args()
    if args.save:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    bag = Bag(args.bag)
    end = bag.t_end if args.end is None else min(args.end, bag.t_end)
    times = np.arange(args.start, end, args.speed / args.fps)
    if len(times) == 0:
        sys.exit('Empty time range')

    plt.rcParams.update({'font.size': 10, 'text.color': INK, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                         'ytick.color': INK2, 'axes.edgecolor': GRID})
    for key in ('keymap.back', 'keymap.forward'):  # free the arrow keys
        plt.rcParams[key] = [k for k in plt.rcParams[key] if k not in ('left', 'right')]
    fig = plt.figure(figsize=(14, 9), facecolor='#fcfcfb')
    gs = fig.add_gridspec(2, 2, height_ratios=[3, 1], left=.06, right=.98, top=.87, bottom=.07, hspace=.25, wspace=.16)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
    axf = fig.add_subplot(gs[1, :])
    title = fig.text(.06, .955, '', fontsize=13, fontweight='bold')
    info = fig.text(.06, .905, '', fontsize=10, color=INK2, family='monospace')

    # fixed limits from the tip paths, so the view does not jump
    tips = np.array([[a['pts'][3] for a in compute_frame(bag, t, args.arm_lengths)] for t in times[::5]]).reshape(-1, 3)
    grasp = [a['pts'][3] for t in times[::5] for a in compute_frame(bag, t, args.arm_lengths) if a['touch']]
    focus = np.array(grasp) if grasp and not args.full else tips
    if args.full:
        focus = np.vstack([focus, np.zeros(3), [0, .4, -.1], [0, -.4, -.1]])
    ctr = (focus.min(0) + focus.max(0)) / 2
    half = max(.06, (focus.max(0) - focus.min(0)).max() / 2) + (.1 if args.full else .04)

    art = []
    for ax, (h, v, ih, iv) in zip(axes, VIEWS):
        ax.set(xlabel=f'{h} [mm]', ylabel=f'{v} [mm]', aspect='equal',
               xlim=((ctr[ih] - half) * 1e3, (ctr[ih] + half) * 1e3), ylim=((ctr[iv] - half) * 1e3, (ctr[iv] + half) * 1e3))
        ax.set_title('Top view: xy plane (body frame)' if v == 'x' else 'Front view: yz plane (body frame)',
                     loc='left', fontsize=11)
        if v == 'z':
            ax.invert_yaxis()  # positive z points down
        ax.grid(color=GRID, lw=.7)
        ax.set_axisbelow(True)
        line = ax.plot([], [], color=INK, lw=1.5, ls=(0, (4, 3)), zorder=4)[0]
        per = []
        for i, c in enumerate(ARM_COLORS):
            per.append(dict(
                links=ax.plot([], [], color=c, lw=5, alpha=.35, solid_capstyle='round', marker='o', ms=6, zorder=2)[0],
                tip=ax.plot([], [], 'o', color=c, ms=9, mec='#fcfcfb', mew=1.5, zorder=5)[0],
                trail=ax.plot([], [], color=c, lw=1, alpha=.6, zorder=1)[0],
                plane=ax.plot([], [], color=c, lw=2, zorder=3)[0],
                sensor=ax.quiver([0], [0], [0], [0], color=INK2, angles='xy', scale_units='xy', scale=1, width=.0035, zorder=6),
                normal=ax.quiver([0], [0], [0], [0], color=c, angles='xy', scale_units='xy', scale=1, width=.008, zorder=7)))
        art.append((line, per))
    axes[0].plot([], [], color=ARM_COLORS[0], lw=5, alpha=.5, label='arm 0')
    axes[0].plot([], [], color=ARM_COLORS[1], lw=5, alpha=.5, label='arm 1')
    axes[0].plot([], [], color=INK2, lw=1.2, label='sensor direction (thin arrow)')
    axes[0].plot([], [], color=INK2, lw=3.5, label='contact normal (bold arrow)')
    axes[0].plot([], [], color=INK2, lw=2, label='contact plane')
    axes[0].plot([], [], color=INK, lw=1.5, ls=(0, (4, 3)), label='contact line')
    axes[0].legend(loc='lower left', fontsize=8, framealpha=.9, ncol=2)

    full_t = np.linspace(times[0], times[-1], 1500)
    for i, c in enumerate(ARM_COLORS):
        f = [bag.at(f'/tactip_{i}/wrench', t) if bag.at(f'/tactip_{i}/contact', t) else np.nan for t in full_t]
        axf.plot(full_t, f, color=c, lw=2)
    axf.axhline(args.min_force, color=INK2, lw=.9, ls=':')
    axf.set(xlabel='time since first active state [s]', ylabel='Fz [N]', xlim=(times[0], max(times[-1], times[0] + 1e-3)))
    axf.grid(color=GRID, lw=.7)
    prev = None
    for t in full_t:  # state boundaries
        s = int(bag.at('/md/state', t))
        if prev is not None and s != prev:
            axf.axvline(t, color=GRID, lw=1.2)
        prev = s
    cursor = axf.axvline(times[0], color=INK, lw=1.2)
    for ax in (*axes, axf):
        for k in ('top', 'right'):
            ax.spines[k].set_visible(False)

    L_ARROW, L_PLANE = .25 * half * 1e3, .45 * half * 1e3

    def draw(k):
        t = times[k]
        arms = compute_frame(bag, t, args.arm_lengths)
        both = all(a['touch'] for a in arms)
        u = arms[0]['c'] - arms[1]['c'] if both else None  # arm 1 -> arm 0
        for (line, per), (_, _, ih, iv) in zip(art, VIEWS):
            pick = lambda p: (p[ih] * 1e3, p[iv] * 1e3)
            if both:
                line.set_data(*zip(pick(arms[0]['c']), pick(arms[1]['c'])))
            else:
                line.set_data([], [])
            for i, (a, g) in enumerate(zip(arms, per)):
                tip = pick(a['pts'][3])
                links = a['pts'][2:] if iv == 0 else a['pts']  # top view: last link only
                g['links'].set_data(links[:, ih] * 1e3, links[:, iv] * 1e3)
                g['tip'].set_data([tip[0]], [tip[1]])
                path = np.array([compute_tip(tt, i) for tt in times[max(0, k-75):k+1:3]]) * 1e3
                g['trail'].set_data(path[:, ih], path[:, iv])
                g['sensor'].set_offsets([tip])
                g['sensor'].set_UVC([a['sensor'][ih] * L_ARROW], [a['sensor'][iv] * L_ARROW])
                on = a['touch']
                g['normal'].set_visible(on)
                g['plane'].set_visible(on)
                if on:
                    c, n = np.array(pick(a['c'])), a['n']
                    g['normal'].set_offsets([c])
                    g['normal'].set_UVC([n[ih] * L_ARROW], [n[iv] * L_ARROW])
                    d = np.array([-n[iv], n[ih]])  # plane cut by the view plane: perpendicular to the projected normal
                    d /= max(np.linalg.norm(d), 1e-9)
                    g['plane'].set_data(*zip(c - d * L_PLANE, c + d * L_PLANE))
                    g['plane'].set_linestyle('-' if a['fz'] >= args.min_force else (0, (3, 3)))
        cursor.set_xdata([t, t])
        s = int(bag.at('/md/state', t))
        title.set_text(f't = {t:6.2f} s    state {s}: {STATES.get(s, "?")}')
        rows = [f"arm {i}: {'contact' if a['touch'] else '  -    '}  Fz {a['fz']:5.2f} N  Rx {a['pose'][3]:6.1f}  Ry {a['pose'][4]:6.1f} deg"
                for i, a in enumerate(arms)]
        if both:
            rows[0] += f"     normals: {angle(arms[0]['n'], -arms[1]['n']):5.1f} deg from opposing"
            rows[1] += f"     contact line to normal: arm 0 {angle(u, -arms[0]['n']):5.1f}, arm 1 {angle(u, arms[1]['n']):5.1f} deg"
        info.set_text('\n'.join(rows))

    def compute_tip(t, i):
        return arm_points(bag.at('/servo/out/state', t)[3*i:3*i+3], args.arm_lengths)[0][3]

    if args.save:
        anim = FuncAnimation(fig, draw, frames=len(times), interval=1000 / args.fps)
        anim.save(args.save, fps=args.fps, dpi=100, writer='pillow' if args.save.endswith('.gif') else 'ffmpeg')
        print(f'Saved {args.save} ({len(times)} frames)')
        return

    state = dict(k=0, run=True)

    def tick(_):
        draw(state['k'])
        if state['run']:
            state['k'] = (state['k'] + 1) % len(times)

    def on_key(ev):
        if ev.key == ' ':
            state['run'] = not state['run']
        elif ev.key in ('left', 'right'):
            state['run'] = False
            state['k'] = int(np.clip(state['k'] + (1 if ev.key == 'right' else -1), 0, len(times) - 1))

    fig.canvas.mpl_connect('key_press_event', on_key)
    anim = FuncAnimation(fig, tick, interval=1000 / args.fps, cache_frame_data=False)  # noqa: F841 (keep reference)
    plt.show()


if __name__ == '__main__':
    main()
