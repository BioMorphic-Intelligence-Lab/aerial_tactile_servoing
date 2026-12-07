#!/usr/bin/env python3
"""Animated explainer of the control_grasp state (pinch_grasp_dry_test.py), on a toy model.

  python3 explain_control_grasp.py                     # window; space: pause/play, left/right: step
  python3 explain_control_grasp.py --save explain.mp4  # .mp4 (ffmpeg) or .gif

Top view of a box pinched between two round fingertips, side by side:
  left   squeeze only: push the tips together to a fixed 4 N
  right  control_grasp: squeeze, plus the latch, the orientation hold and the force ramp

The toy model, top view only (rotation about the vertical axis):
  - The fingertips do not push exactly at each other: their contacts are offset along the faces by an amount the
    controller cannot know (arm model errors: lengths, flex, backlash). The offset also grows a little while the
    force rises (the arms bend), and nothing in the squeeze corrects it.
  - The offset makes the two pushes a twist (force x offset). The soft fingertips let the box turn in proportion
    to that twist, so the box turns further the harder it is squeezed.
  - If the box turns too far, the tips slide off the faces and the grasp is lost.
  - The orientation hold slides the tips along the faces in opposite directions, which shrinks the offset; the box
    then turns back by itself.
The numbers are illustrative, chosen to look like the hardware runs; this is not a simulation of the robot.
"""
import argparse

import matplotlib
import numpy as np

# --- Toy model and controller constants ------------------------------------------------------
DT, T_END, T_CONTACT = 0.01, 8.0, 0.8   # [s]
WIDTH, DEPTH, TIP_R = 0.046, 0.060, 0.010  # [m] box size across the grasp / along the faces, fingertip radius
OFFSET0 = 0.002          # [m] initial offset between the contacts along the faces (unknown to the controller)
OFFSET_PER_N = 0.0012    # [m/N] extra offset while the force rises (arm bending)
K_TWIST = 0.0229         # [Nm/rad] how stiffly the soft fingertips resist the box turning
TAU_TURN, TAU_FORCE = 0.25, 0.25  # [s] lag of the box rotation and of the force behind its target
SLIP_ANGLE = np.deg2rad(25)       # turned further than this: the tips slide off the faces
# controller (same meaning as in pinch_grasp_dry_test.py)
SQUEEZE_FORCE, ENGAGE_FORCE, MIN_FORCE = 4.0, 1.0, 0.5   # [N]
RAMP_RATE = 1.0                   # [N/s]
RAMP_GATE, DEADBAND = np.deg2rad(5), np.deg2rad(2)
K_ROT, V_ROT_MAX = 1.0, 0.01      # [1/s], [m/s]

ARM_COLORS = ['#eb6834', '#2a78d6']
FORCE_COLOR, GRASP_COLOR, TWIST_COLOR = '#0a8f5b', '#8a4fd8', '#d03b3b'
INK, INK2, GRID, BOX = '#0b0b0b', '#52514e', '#e1e0d9', '#f1e6cf'


def simulate(full_control):
    """Time series of the toy grasp: dict of arrays."""
    keys = ('t', 'force', 'target', 'angle', 'offset', 'gap', 'latched', 'paused', 'holding', 'slide', 'lost')
    out = {k: [] for k in keys}
    angle, offset, force, target, latched, lost = 0., OFFSET0, 0., 0., False, False
    for t in np.arange(0., T_END, DT):
        paused = holding = False
        slide = 0.
        gap = max(0., (T_CONTACT - t) / T_CONTACT) * 0.06  # free space between tip and face during the approach
        if t >= T_CONTACT and not lost:
            if full_control:
                if not latched and force > MIN_FORCE:  # both tips pressing: take the snapshot
                    latched, target = True, max(ENGAGE_FORCE, force)
                if not latched:
                    target = ENGAGE_FORCE
                else:
                    paused = abs(angle) > RAMP_GATE
                    if not paused:
                        target = min(SQUEEZE_FORCE, target + RAMP_RATE * DT)
                if force > MIN_FORCE and abs(angle) > DEADBAND:
                    holding = True
                    slide = min(K_ROT * (abs(angle) - DEADBAND) * WIDTH / 2, V_ROT_MAX) * np.sign(angle)
                    offset -= 2 * slide * DT  # the tips slide in opposite directions: the offset shrinks
            else:
                target = SQUEEZE_FORCE
            d_force = (target - force) / TAU_FORCE * DT
            force += d_force
            offset += OFFSET_PER_N * max(d_force, 0.)
            angle += (force * offset / K_TWIST - angle) / TAU_TURN * DT
            lost = abs(angle) > SLIP_ANGLE
        elif lost:  # the box escapes: it keeps turning and slides out, the force is gone
            force *= 0.9
            angle = min(angle + np.deg2rad(60) * DT, np.deg2rad(55))
        for k, v in zip(keys, (t, force, target, angle, offset, gap, latched, paused, holding, slide, lost)):
            out[k].append(v)
    return {k: np.array(v) for k, v in out.items()}


def phase_text(s, k):
    """What control_grasp is doing at sample k, in words."""
    t = s['t'][k]
    if t < T_CONTACT:
        return ('Approach', 'The tips move in towards the box.')
    if not s['latched'][k]:
        return ('Touching, not yet loaded', f'Both tips touch, but press less than {MIN_FORCE} N: the TacTip angles are\n'
                'unreliable, so nothing that needs the face direction runs yet. Target: 1 N.')
    first = np.argmax(s['latched'])
    if k - first < 40:
        return ('Latch: the snapshot', 'Both tips now press on the box ("loaded"). The face direction at this moment\n'
                'is saved as the reference (filled arrow): the orientation the box should keep.')
    if s['paused'][k]:
        return ('Ramp paused, hold correcting', f'The box turned more than {np.rad2deg(RAMP_GATE):.0f} deg: the force stops rising.\n'
                'The tips slide along the faces in opposite directions (small arrows),\n'
                'shrinking the offset that causes the twist. The box turns back by itself.')
    if s['target'][k] < SQUEEZE_FORCE - 1e-6:
        return ('Loading while aligned', 'The box holds still, so the force target rises (1 N/s). Rising force grows\n'
                'the twist and bends the arms, so the hold keeps nudging the tips as it goes.')
    if s['holding'][k]:
        return ('Full force, settling', f'At {SQUEEZE_FORCE:.0f} N; the hold removes what is left of the rotation.')
    return ('Holding', f'Stable at {SQUEEZE_FORCE:.0f} N, rotation within the {np.rad2deg(DEADBAND):.0f} deg deadband.\n'
            'The tips ended up where the pushes line up: found by watching\n'
            'the box turn, not by knowing the arm errors.')


def rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--speed', type=float, default=0.5, help='playback speed (default 0.5)')
    ap.add_argument('--fps', type=float, default=25.0)
    ap.add_argument('--save', help='write .mp4 or .gif instead of opening a window')
    args = ap.parse_args()
    if args.save:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.patches import FancyArrowPatch, Polygon, Circle

    sims = [simulate(False), simulate(True)]
    step = max(1, round(args.speed / args.fps / DT))
    frames = range(0, len(sims[0]['t']), step)

    plt.rcParams.update({'font.size': 10, 'text.color': INK, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                         'ytick.color': INK2, 'axes.edgecolor': GRID})
    fig = plt.figure(figsize=(14, 9.5), facecolor='#fcfcfb')
    gs = fig.add_gridspec(4, 2, height_ratios=[3.2, .75, 1, 1], left=.06, right=.98, top=.93, bottom=.06, hspace=.4, wspace=.12)
    views = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
    strip = [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
    for ax in strip:
        ax.axis('off')
    ax_f, ax_a = fig.add_subplot(gs[2, :]), fig.add_subplot(gs[3, :])
    fig.text(.06, .965, 'control_grasp, explained on a toy model (top view, rotation about the vertical axis)',
             fontsize=13, fontweight='bold')
    titles = ['Squeeze only: push together to 4 N', 'control_grasp: squeeze + latch + orientation hold + force ramp']
    status = [v.text(.02, .97, '', transform=v.transAxes, va='top', fontsize=10, family='monospace') for v in views]
    phase = strip[1].text(0, 1, '', transform=strip[1].transAxes, va='top', fontsize=9.5,
                          bbox=dict(boxstyle='round,pad=.5', fc='#ffffff', ec=GRID))
    lost_txt = views[0].text(.5, .03, '', transform=views[0].transAxes, ha='center', va='bottom', fontsize=11,
                             color=TWIST_COLOR, fontweight='bold')

    lim = 75
    art = []
    for v, title in zip(views, titles):
        v.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect='equal', xlabel='y [mm]', ylabel='x [mm]')
        v.set_title(title, loc='left', fontsize=11)
        v.grid(color=GRID, lw=.6)
        v.set_axisbelow(True)
        box = v.add_patch(Polygon(np.zeros((4, 2)), closed=True, fc=BOX, ec=INK2, lw=1.2, zorder=2))
        tips = [v.add_patch(Circle((0, 0), TIP_R * 1e3, fc=c, ec='#fcfcfb', lw=1.5, zorder=4)) for c in ARM_COLORS]
        stems = [v.plot([], [], color=c, lw=8, alpha=.35, solid_capstyle='butt', zorder=3)[0] for c in ARM_COLORS]
        mk = lambda **kw: v.add_patch(FancyArrowPatch((0, 0), (0, 0), **kw))
        forces = [mk(arrowstyle='-|>,head_length=6,head_width=4', color=FORCE_COLOR, lw=2.5, zorder=6) for _ in range(2)]
        slides = [mk(arrowstyle='-|>,head_length=5,head_width=3', color=c, lw=2, zorder=7) for c in ARM_COLORS]
        twist = mk(arrowstyle='-|>,head_length=7,head_width=5', color=TWIST_COLOR, lw=2.5, zorder=6,
                   connectionstyle='arc3,rad=.6')
        ref = mk(arrowstyle='-|>,head_length=9,head_width=6', color=GRASP_COLOR, lw=3, zorder=8)
        cur = mk(arrowstyle='-|>,head_length=9,head_width=6', fc='none', ec=GRASP_COLOR, lw=1.5, zorder=9)
        art.append(dict(box=box, tips=tips, stems=stems, forces=forces, slides=slides, twist=twist, ref=ref, cur=cur))
    leg = strip[0]
    for color, lw, label in ((FORCE_COLOR, 2.5, 'push of each tip (length ~ force)'), (TWIST_COLOR, 2.5, 'twist on the box'),
                             (GRASP_COLOR, 3, 'reference normal (latched, filled)'),
                             (GRASP_COLOR, 1.2, 'current face normal (outlined)'), (INK2, 2, 'tip sliding (orientation hold)')):
        leg.plot([], [], color=color, lw=lw, label=label)
    leg.legend(loc='upper left', fontsize=8.5, framealpha=.9, ncol=2)

    t_all = sims[0]['t']
    for s, ls, name in zip(sims, (':', '-'), ('squeeze only', 'control_grasp')):
        ax_f.plot(t_all, s['force'], color=INK if ls == '-' else INK2, lw=2, ls=ls, label=f'force, {name}')
        ax_a.plot(t_all, np.degrees(np.abs(s['angle'])), color=INK if ls == '-' else INK2, lw=2, ls=ls, label=name)
    ax_f.plot(t_all, sims[1]['target'], color=GRASP_COLOR, lw=1.2, ls='--', label='force target, control_grasp')
    paused = sims[1]['paused']
    ax_f.fill_between(t_all, 0, 4.6, where=paused, color=GRASP_COLOR, alpha=.12, lw=0, label='ramp paused')
    ax_f.set(ylabel='force [N]', ylim=(0, 4.6), xlim=(0, T_END))
    for y, text in ((np.rad2deg(SLIP_ANGLE), 'tips slide off'), (np.rad2deg(RAMP_GATE), 'ramp pauses above'),
                    (np.rad2deg(DEADBAND), 'deadband')):
        ax_a.axhline(y, color=GRID if y < 20 else TWIST_COLOR, lw=1, ls='--')
        ax_a.text(T_END - .05, y + .6, text, ha='right', fontsize=8, color=INK2)
    ax_a.set(xlabel='time [s]', ylabel='box rotation [deg]', ylim=(0, 32), xlim=(0, T_END))
    for ax in (ax_f, ax_a):
        ax.grid(color=GRID, lw=.6)
        ax.legend(loc='upper left', fontsize=8, ncol=4, framealpha=.9)
        for k in ('top', 'right'):
            ax.spines[k].set_visible(False)
    cursors = [ax.axvline(0, color=INK, lw=1.2) for ax in (ax_f, ax_a)]

    def arrow(a, p0, p1, visible=True):
        a.set_positions(tuple(p0), tuple(p1))
        a.set_visible(visible)

    def draw(k):
        for i, (s, g) in enumerate(zip(sims, art)):
            a, off, f = s['angle'][k], s['offset'][k], s['force'][k]
            R = rot(a)
            shift = np.array([0., 0.]) if not s['lost'][k] else np.array([0., min((s['t'][k] - s['t'][np.argmax(s['lost'])]) * 40, 30)])
            # drawing coordinates: horizontal = body y, vertical = body x; the box faces are at +-WIDTH/2 in y
            to_draw = lambda p: (R @ p) * 1e3 + shift
            corners = np.array([[-WIDTH / 2, -DEPTH / 2], [WIDTH / 2, -DEPTH / 2], [WIDTH / 2, DEPTH / 2], [-WIDTH / 2, DEPTH / 2]])
            g['box'].set_xy([to_draw(c) for c in corners])
            n_face = R @ np.array([1., 0.])  # outward normal of the +y face
            for j, sign in enumerate((1, -1)):  # tip 0 on the +y face, tip 1 on the -y face
                c_box = np.array([sign * WIDTH / 2, sign * off / 2])  # contacts offset along the faces
                if s['lost'][k]:
                    centre = g['tips'][j].center  # the tips stay where they were; the box leaves
                else:
                    centre = to_draw(c_box) + sign * n_face * (TIP_R + s['gap'][k]) * 1e3
                    g['tips'][j].center = tuple(centre)
                g['stems'][j].set_data([centre[0], centre[0] + sign * 60], [centre[1], centre[1]])
                contact = np.array(centre) - sign * n_face * TIP_R * 1e3
                arrow(g['forces'][j], contact + sign * n_face * f * 6, contact, f > .05 and not s['lost'][k])
                slide = s['slide'][k]
                along = R @ np.array([0., 1.])
                base = np.array(centre) + sign * n_face * (TIP_R * 1e3 + 5)  # just outside the tip, so it is not hidden
                arrow(g['slides'][j], base, base - sign * along * max(abs(slide) * 1e3 * 4, 12) * np.sign(slide),
                      abs(slide) > 1e-5)
            twist = f * off  # [Nm]
            r = 18
            th = np.clip(twist / 0.012, -1, 1) * 2.2
            arrow(g['twist'], shift + r * np.array([np.cos(-th / 2 + np.pi / 2), np.sin(-th / 2 + np.pi / 2)]),
                  shift + r * np.array([np.cos(th / 2 + np.pi / 2), np.sin(th / 2 + np.pi / 2)]),
                  abs(twist) > 2e-4 and not s['lost'][k])
            lat = s['latched'][k]
            arrow(g['ref'], shift, shift + np.array([-45., 0.]), lat and not s['lost'][k])
            arrow(g['cur'], shift, shift - n_face * 45, lat and not s['lost'][k])
            status[i].set_text(f"t = {s['t'][k]:4.2f} s\nforce    {f:4.2f} N\nrotation {np.degrees(abs(a)):4.1f} deg\n"
                               f"offset   {off * 1e3:4.2f} mm")
        lost_txt.set_text('Grasp lost: the box turned until the tips slid off' if sims[0]['lost'][k] else '')
        head, body = phase_text(sims[1], k)
        phase.set_text(f'{head}\n{body}')
        phase.get_bbox_patch().set_edgecolor(GRASP_COLOR)
        for c in cursors:
            c.set_xdata([t_all[k]] * 2)

    frames = list(frames)
    if args.save:
        anim = FuncAnimation(fig, lambda i: draw(frames[i]), frames=len(frames), interval=1000 / args.fps)
        anim.save(args.save, fps=args.fps, dpi=100, writer='pillow' if args.save.endswith('.gif') else 'ffmpeg')
        print(f'Saved {args.save} ({len(frames)} frames)')
        return

    for key in ('keymap.back', 'keymap.forward'):
        plt.rcParams[key] = [k for k in plt.rcParams[key] if k not in ('left', 'right')]
    state = dict(i=0, run=True)

    def tick(_):
        draw(frames[state['i']])
        if state['run']:
            state['i'] = (state['i'] + 1) % len(frames)

    def on_key(ev):
        if ev.key == ' ':
            state['run'] = not state['run']
        elif ev.key in ('left', 'right'):
            state['run'] = False
            state['i'] = int(np.clip(state['i'] + (1 if ev.key == 'right' else -1), 0, len(frames) - 1))

    fig.canvas.mpl_connect('key_press_event', on_key)
    anim = FuncAnimation(fig, tick, interval=1000 / args.fps, cache_frame_data=False)  # noqa: F841 (keep reference)
    plt.show()


if __name__ == '__main__':
    main()
