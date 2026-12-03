"""The robot side of the policy as generators: self.obs is the latest observation (set by the policy before every step), each generator yields one command dict per simulation step.
Commands are encoder targets: the physical target plus the estimated zero offset, plus an integral term on the encoder error (the drive settles short of its target)."""
import json
import os

import numpy as np

import calib
import ik
import kin
import viz
from rig import HOME

KI = 0.12
I_MAX = np.radians(3.0)      # integral clamp: unclamped, a lagging torso wound it up 50 deg past its target and then slammed down at 700 deg/s
FINGERS = {"right": ("gripper_finger_r1", "gripper_finger_r2"), "left": ("gripper_finger_l1", "gripper_finger_l2")}
FINGER_OPEN, FINGER_CLOSED = 0.05, 0.0          # each finger travels 0..50 mm (URDF: r1/l1 in [-0.05, 0] along -x, r2/l2 in [0, 0.05] along +x): about 100 mm between them when open
PAD = 0.108                                      # [m] ee origin to the middle of the finger's gripping face along the tool (-z of the ee): URDF joint at 73 mm + EE_FINGER mesh, face 83..133 mm
FACE = 0.050                                     # [m] length of that face (the fingertip is FACE / 2 beyond PAD)
R_DOWN = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float)      # tool (-z of the ee frame) pointing down, fingers closing along the base y axis
R_SIDE = {"right": R_DOWN, "left": R_DOWN @ np.diag([-1.0, -1.0, 1.0])}       # the mirrored left arm reaches the same grasp turned 180 degrees about the tool axis
SQ = 0.85


def smooth(s):
    s = min(1.0, max(0.0, s))
    return s * s * (3 - 2 * s)


def pose_with(base, side, pos, R=None, w_rot=1.0):
    """base posture dict with the `side` arm solved to put the ee at pos (tool down); None when IK fails."""
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = (R_SIDE[side] if R is None else R), pos
    sol = ik.solve(side, T, base, w_rot=w_rot)
    return None if sol is None else {**base, **sol}


LEAN = 0.2                                       # torso_3 pitched this much further forward: the far third of the zones (x > 0.5) comes into reach (study: 41 -> 53 of 56 grid points)


def working_posture(arm_targets=((0.40, 0.22, 1.05),), squat=SQ, lean=LEAN):
    q = {**{n: 0.0 for n in kin.ROTARY}, **HOME, "torso_1": squat, "torso_2": -2 * squat, "torso_3": squat + lean}      # every joint named: the ones left out keep whatever the last command made them
    x, y, z = arm_targets[0]
    for side, sy in (("right", -1), ("left", 1)):
        q = pose_with(q, side, (x, sy * y, z)) or q
    return q


WORK = working_posture()
# scan from the upright torso: the camera 1.44 m up sees both zones whole (65 px margin) and more from above (fewer parts overlapping in the image); squatted, the zone edges
# fall outside the image. Arms out to the sides, out of the view.
SCAN = working_posture(((0.05, 0.45, 1.15),), squat=0.0, lean=0.0)
SCAN["head_1"] = float(os.environ.get("SCAN_PITCH", "0.45"))


class Robot:
    def __init__(self):
        self.obs = None
        self.off = {n: 0.0 for n in kin.ROTARY}
        self.views = []

    @property
    def obs(self):
        return self._obs

    @obs.setter
    def obs(self, obs):
        """The head pair renders 1280x960 for stereo depth; "head" is kept a 640x480 view (2x2 average, K scaled) for the code tuned on it, the full left eye is
        "head_full"."""
        if obs is not None and obs["rgb"]["head"].shape[0] == 960:
            rgb, K = obs["rgb"]["head"], np.array(obs["K"]["head"], float)
            obs["rgb"]["head_full"], obs["K"]["head_full"] = rgb, K
            obs["rgb"]["head"] = rgb.reshape(480, 2, 640, 2, 3).mean(axis=(1, 3)).astype(np.uint8)
            Kh = K.copy()
            Kh[:2] /= 2
            Kh[:2, 2] = (K[:2, 2] + 0.5) / 2 - 0.5
            obs["K"]["head"] = Kh
        self._obs = obs

    def q_est(self):
        return {n: v - self.off.get(n, 0.0) for n, v in self.obs["q"].items()}

    def move(self, target, steps=None, vmax=1.3, settle=10):           # average; the smooth ramp peaks ~1.5x: arms are limited to 2.09 rad/s (URDF)
        """Ramp from the current (estimated) joints to `target` (physical values), then hold `settle` steps with the integral action."""
        q0 = self.q_est()
        names = list(target)
        # never faster than vmax (torso: 0.6 rad/s): a fixed `steps` used to squat the torso 1.7 rad in 1.5 s, and the body visibly slammed down (traced at 420-520 deg/s)
        need = int(max(abs(target[n] - q0[n]) / (0.8 if n.startswith("torso") else vmax) for n in names) * 30)
        steps = max(steps or 15, need)
        integ = {n: 0.0 for n in names}
        for k in range(steps + settle):
            a = smooth((k + 1) / steps)
            goal = {n: q0[n] + a * (target[n] - q0[n]) for n in names}
            qe = self.q_est()
            for n in names:
                integ[n] = float(np.clip(integ[n] + KI * (goal[n] - qe[n]), -I_MAX, I_MAX))
            yield {n: goal[n] + integ[n] + self.off.get(n, 0.0) for n in names}

    def path(self, waypoints, steps_per=6, settle=15):
        """Through a list of joint dicts (e.g. IK of points along a straight line), piecewise linear, same integral action as move(); the first point starts from where the
        joints are now."""
        names = list(waypoints[0])
        q0 = self.q_est()
        pts = [{n: q0[n] for n in names}] + [{n: w[n] for n in names} for w in waypoints]
        integ = {n: 0.0 for n in names}
        # each segment gets at least steps_per ticks, more if a joint would go faster than 1.9 rad/s (arm limit 2.09; torso 0.8): an IK flip of the wrist between two waypoints
        # used to be crossed in a few ticks (480-690 deg/s jerks)
        seg = [max(steps_per, int(np.ceil(max(abs(b[n] - a[n]) / ((0.8 if n.startswith("torso") else 1.9) / 30) for n in names))))
               for a, b in zip(pts, pts[1:])]
        ends = np.cumsum(seg)
        total = int(ends[-1])
        for k in range(total + settle):
            kk = min(k + 1, total)
            i = int(np.searchsorted(ends, kk))
            i = min(i, len(seg) - 1)
            start = ends[i] - seg[i]
            a = (kk - start) / seg[i]
            goal = {n: pts[i][n] + a * (pts[i + 1][n] - pts[i][n]) for n in names}
            qe = self.q_est()
            for n in names:
                integ[n] = float(np.clip(integ[n] + KI * (goal[n] - qe[n]), -I_MAX, I_MAX))
            yield {n: goal[n] + integ[n] + self.off.get(n, 0.0) for n in names}

    def line(self, targets, step=0.01, steps_per=3, settle=8, base=None):
        """Every hand in `targets` ({side: 4x4}) along a straight line (positions interpolated, orientations held at the targets'), together: IK of a point every `step` m,
        each seeded by the previous one. Returns False when a point does not solve (nothing moved)."""
        q = {**self.q_est(), **(base or {})}
        start = {s: ik.ee_pose(s, q) for s in targets}
        n = max(1, int(max(np.linalg.norm(T[:3, 3] - start[s][:3, 3]) for s, T in targets.items()) / step))
        wps = []
        for k in range(1, n + 1):
            for s, T in targets.items():
                Tk = T.copy()
                Tk[:3, 3] = start[s][:3, 3] + (T[:3, 3] - start[s][:3, 3]) * k / n
                sol = ik.solve(s, Tk, q)
                if sol is None:
                    return False
                q = {**q, **sol}
            wps.append({n_: q[n_] for s in targets for n_ in ik.ARM[s]})
        yield from self.path(wps, steps_per=steps_per, settle=settle)
        return True

    def grip(self, side, opening, steps=25):
        """Fingers of `side` to `opening` (0 closed .. 0.05 per finger, in metres); closing onto a part leaves them pressing (the drive caps the force at 28 N)."""
        a, b = FINGERS[side]
        for _ in range(steps):
            yield {a: -opening, b: opening}

    def reach(self, side, T, steps=None, settle=10, w_rot=1.0, seed=None):
        """The ee frame of `side` to the 4x4 pose T (IK from the current estimated joints, or from `seed` joints when given, then a joint move). Returns False (StopIteration
        value) when IK fails."""
        sol = ik.solve(side, T, {**self.q_est(), **(seed or {})}, w_rot=w_rot)
        if sol is None:
            return False
        yield from self.move(sol, steps=steps, settle=settle)
        return True

    def wait(self, n):
        for _ in range(n):
            yield {}

    def calibrate(self, poses=12, seed=5, move_steps=24, settle=8):
        """Visit `poses` random poses around the working posture, look at the bench markers with the three cameras, fit the joint zero offsets (calib.py).
        Dev runs (RT758_CALIB_CACHE set by dev_run.py: one file per scene seed, whose offsets are fixed) reuse the offsets fitted on an earlier run of the same seed.
        The course draws new offsets every attempt (seed None), so the real policy always calibrates."""
        if os.environ.get("RT758_NO_CALIB"):                # dev test runs: the bench has no hidden offsets
            viz.event("test run: no offsets, calibration skipped")
            return
        cache = os.environ.get("RT758_CALIB_CACHE")
        if cache and os.path.exists(cache):
            with open(cache) as f:
                self.off = json.load(f)
            viz.event(f"offsets from {os.path.basename(cache)} (calibration skipped)")
            viz.calib_marks(None, None)
            yield {}
            return
        rng = np.random.default_rng(seed)
        ranges = {**{f"torso_{i}": 0.10 for i in (1, 2, 3, 4, 5)}, "torso_0": 0.05, "head_0": 0.35, "head_1": 0.20,
                  **{f"{s}_arm_{i}": r for s in ("left", "right") for i, r in enumerate((0.15, 0.15, 0.20, 0.20, 0.25, 0.20, 0.30))}}
        designed = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calib_poses.json")
        if os.path.exists(designed):                   # study_calib.py: every wrist camera aimed at a marker (random poses rarely showed the wrists any)
            targets = [dict(WORK)] + json.load(open(designed))
        else:
            targets = [dict(WORK)] + [{n: WORK.get(n, 0.0) + rng.uniform(-r, r) for n, r in ranges.items()} for _ in range(poses)]
        poses = len(targets) - 1
        self.views = []
        for k, target in enumerate(targets):
            yield from self.move(target, steps=None if os.path.exists(designed) else move_steps, settle=settle)
            q = dict(self.obs["q"])
            pics = []
            for key in ("head", "left", "right"):
                found = calib.detect(self.obs["rgb"][key])
                viz.calib_marks(key, found)
                if found:
                    self.views.append((key, self.obs["K"][key], q, found))
                pics.append(viz.markers(self.obs["rgb"][key], found, self.obs["K"][key], kin.camera_pose(key, self.q_est())) if viz.LIVE else None)
            if viz.LIVE:
                viz.show("calibration", np.hstack(pics), f"pose {k}/{poses}: markers found (green), predicted with no offsets (red)")
        viz.calib_marks(None, None)
        self.off, before, after = calib.estimate(self.views)
        viz.event(f"calibrated: {len(self.views)} views, marker rms {before:.1f} -> {after:.1f} px")
        if cache:
            with open(cache, "w") as f:
                json.dump(self.off, f)
        yield {}


def together(*gens):
    """Run generators side by side (e.g. one per arm): each step merges their commands, a finished one drops out (its joints hold their last target). Returns their return values."""
    gens, out = list(gens), [None] * len(gens)
    live = list(range(len(gens)))
    while live:
        cmd = {}
        for i in list(live):
            try:
                cmd.update(next(gens[i]))
            except StopIteration as e:
                out[i] = e.value
                live.remove(i)
        if live or cmd:
            yield cmd
    return out
