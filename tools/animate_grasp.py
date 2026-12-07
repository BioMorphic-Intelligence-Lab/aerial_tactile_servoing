#!/usr/bin/env python3
"""Animate a dual-arm pinch grasp from a rosbag, in the body-frame yz and xy planes.

  source /opt/ros/jazzy/setup.bash
  python3 animate_grasp.py                                    # pick a bag from a menu (arrow keys, enter)
  python3 animate_grasp.py <bag_dir>                          # interactive, see the controls below
  python3 animate_grasp.py <bag_dir> --speed 0.25 --start 8 --end 16
  python3 animate_grasp.py <bag_dir> --save grasp.mp4         # .mp4 (ffmpeg) or .gif

Controls in the window:
  click or drag in the force plot   go to that time (playback is held while dragging)
  scroll wheel                      0.1 s forward (up) / backward (down), pauses
  left / right                      one frame, pauses; with shift: 1 s
  home / end                        first / last frame, pauses
  space                             pause / play

Drawn per arm, at its sensor tip:
  thick line    arm links and sensor (top view: last link only)
  thin arrow    sensor direction (-z of the sensor frame: the way the tip points)
  bold arrow    estimated inward contact normal (from the TacTip angles)
  green arrow   sensed force the tip applies to the object, at the contact point; length is proportional
                to the force (scale in the legend). Faded when Fz < --min-force.
  long line     estimated contact plane, cut by the drawn plane through the contact point.
                Dashed when Fz < --min-force, where the angle estimate is unreliable.
  black line    contact line between the two contact points (both arms in contact)

Drawn at the midpoint of the contact points during control_grasp, recomputed from the bag as the controller does it:
  purple arrow, filled     reference normal: the averaged normal latched when both tips first loaded
  purple arrow, outlined   squeeze direction: the low-passed averaged normal; its angle to the reference is the
                           object rotation the orientation hold corrects

Arrows are 3D vectors projected onto the view, so a short direction arrow (a unit vector) points out of the plane.
Times are relative to the first non-wait state (--start/--end too).
"""
import argparse
import curses
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np

BAG_DIR = Path(__file__).resolve().parents[1] / 'data' / 'rosbags'
TOPICS = ['/servo/out/state', '/md/state'] + [f'/tactip_{i}/{n}' for i in range(2) for n in ('pose', 'contact', 'wrench')]
ARM_COLORS = ['#eb6834', '#2a78d6']
FORCE_COLOR = '#0a8f5b'
GRASP_COLOR = '#8a4fd8'
# Controller constants (pinch_grasp_dry_test.py), for recomputing its reference normal and squeeze direction
CONTROL_GRASP, CONTROL_RATE, MIN_LINE_FORCE, LINE_ALPHA = 30, 100.0, 0.5, 0.1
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
    """Contact point, inward unit normal and R_BC from a TacTip pose [x y z mm, Rx Ry Rz deg]."""
    R_SC = (rot_y(np.deg2rad(pose[4])) @ rot_x(np.deg2rad(pose[3]))).T
    R_BC = R_BS @ R_SC
    return tip - R_BC @ (np.array(pose[:3]) / 1000.), -R_BC[:, 2], R_BC


def object_force(R_BC, f):
    """Body-frame force of the tip on the object, from the raw /tactip_N/wrench force.

    The driver publishes the model output unchanged: the force on the plate, in the training contact frame
    (z into the plate). The contact frame used here (z out of the object) is that frame turned 180 deg about x.
    """
    return R_BC @ (np.array(f) * [1, -1, -1])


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
        extract[f'/tactip_{i}/wrench'] = lambda m: [m.wrench.force.x, m.wrench.force.y, m.wrench.force.z]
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
                   f=bag.at(f'/tactip_{i}/wrench', t), pose=bag.at(f'/tactip_{i}/pose', t))
        if arm['touch']:
            arm['c'], arm['n'], R_BC = contact(pts[3], R, arm['pose'])
            arm['F'] = object_force(R_BC, arm['f'])
        arm['fz'] = float(arm['f'][2])
        arms.append(arm)
    return arms


def grasp_normals(bag, lengths):
    """Replay the controller's control_grasp normal estimate at its loop rate.

    Returns (times, reference normal, squeeze direction), NaN outside control_grasp and before the latch. Each entry
    into control_grasp starts over: squeeze along the tip line, latch the averaged normal on the first tick with both
    forces above MIN_LINE_FORCE, then low-pass the averaged normal while loaded.
    """
    ts = np.arange(0., bag.t_end, 1. / CONTROL_RATE)
    ref, gn = np.full((len(ts), 3), np.nan), np.full((len(ts), 3), np.nan)
    active, n_ref, n_lp = False, None, None
    for k, t in enumerate(ts):
        if int(bag.at('/md/state', t)) != CONTROL_GRASP:
            active = False
            continue
        q = bag.at('/servo/out/state', t)
        cn = []
        for i in range(2):  # as contact_line(): no contact check
            pts, R = arm_points(q[3*i:3*i+3], lengths)
            cn.append(contact(pts[3], R, bag.at(f'/tactip_{i}/pose', t))[:2])
        (c0, n0), (c1, n1) = cn
        if not active:  # first tick of the state
            active, n_ref, n_lp = True, None, (c1 - c0) / np.linalg.norm(c1 - c0)
        if bag.at('/tactip_0/wrench', t)[2] > MIN_LINE_FORCE and bag.at('/tactip_1/wrench', t)[2] > MIN_LINE_FORCE:
            n = (n0 - n1) / np.linalg.norm(n0 - n1)
            if n_ref is None:
                n_ref, n_lp = n.copy(), n.copy()
            n_lp = n_lp + LINE_ALPHA * (n - n_lp)
            n_lp /= np.linalg.norm(n_lp)
        if n_ref is not None:
            ref[k], gn[k] = n_ref, n_lp
    return ts, ref, gn


# --- Bag menu --------------------------------------------------------------------------------
def find_bags(root):
    """All bags below root, newest first: dicts with path, label, and the required topics without messages."""
    import yaml
    loader = getattr(yaml, 'CSafeLoader', yaml.SafeLoader)
    bags = []
    for meta in root.rglob('metadata.yaml'):
        try:
            m = yaml.load(meta.read_text(), loader)['rosbag2_bagfile_information']
            counts = {t['topic_metadata']['name']: t['message_count'] for t in m['topics_with_message_count']}
            start, dur = m['starting_time']['nanoseconds_since_epoch'] * 1e-9, m['duration']['nanoseconds'] * 1e-9
            stamp = datetime.fromtimestamp(start).strftime('%Y-%m-%d %H:%M')
        except (yaml.YAMLError, KeyError, TypeError, ValueError, OverflowError, OSError):
            continue  # unreadable metadata
        bags.append(dict(path=meta.parent, start=start, missing=[t for t in TOPICS if not counts.get(t)],
                         label=f'{stamp}  {dur:6.1f} s  {meta.parent.relative_to(root)}'))
    return sorted(bags, key=lambda b: b['start'], reverse=True)


def menu(scr, bags):
    """Arrow-key list; returns the chosen path, or None on quit."""
    try:
        curses.curs_set(0)
    except curses.error:
        pass  # terminal cannot hide the cursor
    show_all, sel, top, note = False, 0, 0, ''
    while True:
        items = bags if show_all else [b for b in bags if not b['missing']]
        sel = max(0, min(sel, len(items) - 1))
        h, w = scr.getmaxyx()
        rows = max(1, h - 3)
        top = max(0, min(max(top, sel - rows + 1), sel))

        def put(y, text, attr=curses.A_NORMAL):
            if y < h:
                try:
                    scr.addnstr(y, 0, text, max(0, w - 1), attr)
                except curses.error:
                    pass  # window too small
        scr.erase()
        put(0, f'Select a rosbag ({sel + 1 if items else 0}/{len(items)})', curses.A_BOLD)
        for k, b in enumerate(items[top:top + rows]):
            put(1 + k, f'  {b["label"]}' + ('  [incomplete]' if b['missing'] else ''),
                curses.A_REVERSE if top + k == sel else curses.A_DIM if b['missing'] else curses.A_NORMAL)
        put(h - 1, note or f'up/down, pgup/pgdn, home/end   enter: open   a: {"hide" if show_all else "show"} incomplete   q: quit',
            curses.A_DIM)
        scr.refresh()
        key, note = scr.getch(), ''
        moves = {curses.KEY_UP: -1, curses.KEY_DOWN: 1, curses.KEY_PPAGE: -rows, curses.KEY_NPAGE: rows,
                 curses.KEY_HOME: -len(items), curses.KEY_END: len(items)}
        if key in moves:
            sel += moves[key]
        elif key == ord('a'):
            current = items[sel] if items else None
            show_all = not show_all
            new = bags if show_all else [b for b in bags if not b['missing']]
            sel = new.index(current) if current in new else 0
        elif key in (ord('q'), 27):
            return None
        elif key in (10, 13, curses.KEY_ENTER) and items:
            if not items[sel]['missing']:
                return items[sel]['path']
            note = 'No messages on: ' + ', '.join(items[sel]['missing'])


def select_bag(root):
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        sys.exit('The bag menu needs a terminal; pass a bag directory instead')
    bags = find_bags(root)
    if not bags:
        sys.exit(f'No bags found in {root}')
    curses.set_escdelay(25)
    try:
        path = curses.wrapper(menu, bags)
    except KeyboardInterrupt:
        path = None
    if path is None:
        sys.exit(0)
    print(f'Opening {path}')
    return str(path)


# --- Drawing ---------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('bag', nargs='?', help='bag directory; omit to pick one from a menu')
    ap.add_argument('--bag-dir', type=Path, default=BAG_DIR, help='where the menu looks (default <repo>/data/rosbags)')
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

    bag = Bag(args.bag or select_bag(args.bag_dir))
    g_ts, g_ref, g_gn = grasp_normals(bag, args.arm_lengths)
    end = bag.t_end if args.end is None else min(args.end, bag.t_end)
    times = np.arange(args.start, end, args.speed / args.fps)
    if len(times) == 0:
        sys.exit('Empty time range')

    plt.rcParams.update({'font.size': 10, 'text.color': INK, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                         'ytick.color': INK2, 'axes.edgecolor': GRID})
    for key in ('keymap.back', 'keymap.forward', 'keymap.home'):  # free the navigation keys
        plt.rcParams[key] = [k for k in plt.rcParams[key] if k not in ('left', 'right', 'home')]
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
                normal=ax.quiver([0], [0], [0], [0], color=c, angles='xy', scale_units='xy', scale=1, width=.008, zorder=7),
                force=ax.quiver([0], [0], [0], [0], color=FORCE_COLOR, angles='xy', scale_units='xy', scale=1, width=.005, zorder=8)))
        ref_q = ax.quiver([0], [0], [0], [0], color=GRASP_COLOR, angles='xy', scale_units='xy', scale=1, width=.008, zorder=9)
        gn_q = ax.quiver([0], [0], [0], [0], facecolor='none', edgecolor=GRASP_COLOR, linewidth=1.5, angles='xy',
                         scale_units='xy', scale=1, width=.008, zorder=10)
        art.append((line, per, ref_q, gn_q))
    full_t = np.linspace(times[0], times[-1], 1500)
    forces = [np.array([bag.at(f'/tactip_{i}/wrench', t) if bag.at(f'/tactip_{i}/contact', t) else [np.nan] * 3
                        for t in full_t]) for i in range(2)]
    norms = np.linalg.norm(np.vstack(forces), axis=1)
    f_max = max(1., np.nanmax(norms)) if np.isfinite(norms).any() else 1.
    mm_per_n = .5 * half * 1e3 / f_max  # one scale for both arms and the whole time range
    axes[0].plot([], [], color=ARM_COLORS[0], lw=5, alpha=.5, label='arm 0')
    axes[0].plot([], [], color=ARM_COLORS[1], lw=5, alpha=.5, label='arm 1')
    axes[0].plot([], [], color=INK2, lw=1.2, label='sensor direction (thin arrow)')
    axes[0].plot([], [], color=INK2, lw=3.5, label='contact normal (bold arrow)')
    axes[0].plot([], [], color=FORCE_COLOR, lw=2.5, label=f'force on object ({mm_per_n:.0f} mm/N)')
    axes[0].plot([], [], color=INK2, lw=2, label='contact plane')
    axes[0].plot([], [], color=INK, lw=1.5, ls=(0, (4, 3)), label='contact line')
    axes[0].plot([], [], color=GRASP_COLOR, lw=3.5, label='reference normal (filled)')
    axes[0].plot([], [], color=GRASP_COLOR, lw=1.2, label='squeeze direction (outlined)')
    axes[0].legend(loc='lower left', fontsize=8, framealpha=.9, ncol=2)

    for i, c in enumerate(ARM_COLORS):
        axf.plot(full_t, forces[i][:, 2], color=c, lw=2)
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
        kg = np.clip(np.searchsorted(g_ts, t, side='right') - 1, 0, len(g_ts) - 1)
        n_ref, n_gn = g_ref[kg], g_gn[kg]
        show_g = both and not np.isnan(n_ref[0])
        for (line, per, ref_q, gn_q), (_, _, ih, iv) in zip(art, VIEWS):
            pick = lambda p: (p[ih] * 1e3, p[iv] * 1e3)
            if both:
                line.set_data(*zip(pick(arms[0]['c']), pick(arms[1]['c'])))
            else:
                line.set_data([], [])
            ref_q.set_visible(show_g)
            gn_q.set_visible(show_g)
            if show_g:
                mid = pick((arms[0]['c'] + arms[1]['c']) / 2)
                for q, n in ((ref_q, n_ref), (gn_q, n_gn)):
                    q.set_offsets([mid])
                    q.set_UVC([n[ih] * L_ARROW * 1.4], [n[iv] * L_ARROW * 1.4])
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
                g['force'].set_visible(on)
                if on:
                    c, n = np.array(pick(a['c'])), a['n']
                    g['normal'].set_offsets([c])
                    g['normal'].set_UVC([n[ih] * L_ARROW], [n[iv] * L_ARROW])
                    g['force'].set_offsets([c])
                    g['force'].set_UVC([a['F'][ih] * mm_per_n], [a['F'][iv] * mm_per_n])
                    g['force'].set_alpha(1. if a['fz'] >= args.min_force else .4)
                    d = np.array([-n[iv], n[ih]])  # plane cut by the view plane: perpendicular to the projected normal
                    d /= max(np.linalg.norm(d), 1e-9)
                    g['plane'].set_data(*zip(c - d * L_PLANE, c + d * L_PLANE))
                    g['plane'].set_linestyle('-' if a['fz'] >= args.min_force else (0, (3, 3)))
        cursor.set_xdata([t, t])
        s = int(bag.at('/md/state', t))
        title.set_text(f't = {t:6.2f} s    state {s}: {STATES.get(s, "?")}')
        rows = [f"arm {i}: {'contact' if a['touch'] else '  -    '}  Fz {a['fz']:5.2f} N  "
                + (f"|F| {np.linalg.norm(a['F']):5.2f} N, {angle(a['F'], a['n']):4.1f} deg off normal  "
                   if a['touch'] and np.any(a['F']) else ' ' * 33)
                + f"Rx {a['pose'][3]:6.1f}  Ry {a['pose'][4]:6.1f} deg"
                for i, a in enumerate(arms)]
        if both:
            rows[0] += f"     normals: {angle(arms[0]['n'], -arms[1]['n']):5.1f} deg from opposing"
            rows[1] += f"     contact line to normal: arm 0 {angle(u, -arms[0]['n']):5.1f}, arm 1 {angle(u, arms[1]['n']):5.1f} deg"
        if not np.isnan(n_ref[0]):
            rows.append(f"object rotation (squeeze direction to reference): {angle(n_gn, n_ref):5.1f} deg")
        info.set_text('\n'.join(rows))

    def compute_tip(t, i):
        return arm_points(bag.at('/servo/out/state', t)[3*i:3*i+3], args.arm_lengths)[0][3]

    if args.save:
        anim = FuncAnimation(fig, draw, frames=len(times), interval=1000 / args.fps)
        anim.save(args.save, fps=args.fps, dpi=100, writer='pillow' if args.save.endswith('.gif') else 'ffmpeg')
        print(f'Saved {args.save} ({len(times)} frames)')
        return

    state = dict(k=0, run=True, drag=False)
    dt = args.speed / args.fps  # bag time per frame

    def tick(_):
        draw(state['k'])
        if state['run'] and not state['drag']:
            state['k'] = (state['k'] + 1) % len(times)

    def go_to(k):
        state['k'] = int(np.clip(k, 0, len(times) - 1))

    def step(frames):
        state['run'] = False
        go_to(state['k'] + frames)

    def seek(ev):  # from pixels, so a drag may leave the axes
        t = axf.transData.inverted().transform((ev.x, ev.y))[0]
        go_to(round((t - times[0]) / dt))

    def on_key(ev):
        second = max(1, round(1. / dt))
        steps = {'left': -1, 'right': 1, 'shift+left': -second, 'shift+right': second,
                 'home': -len(times), 'end': len(times)}
        if ev.key == ' ':
            state['run'] = not state['run']
        elif ev.key in steps:
            step(steps[ev.key])

    def on_press(ev):
        toolbar = fig.canvas.toolbar
        if ev.inaxes is axf and ev.button == 1 and not (toolbar and toolbar.mode):  # not while zooming/panning
            state['drag'] = True
            seek(ev)

    def on_move(ev):
        if state['drag']:
            seek(ev)

    def on_release(ev):
        if ev.button == 1:
            state['drag'] = False

    def on_scroll(ev):
        step((1 if ev.step > 0 else -1) * max(1, round(.1 / dt)))

    for name, func in (('key_press_event', on_key), ('button_press_event', on_press), ('motion_notify_event', on_move),
                       ('button_release_event', on_release), ('scroll_event', on_scroll)):
        fig.canvas.mpl_connect(name, func)
    anim = FuncAnimation(fig, tick, interval=1000 / args.fps, cache_frame_data=False)  # noqa: F841 (keep reference)
    plt.show()


if __name__ == '__main__':
    main()
