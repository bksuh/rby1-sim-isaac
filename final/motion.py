"""Motion planning for the bin assembly, pure (no simulator): IK (ik.py, Pinocchio when it loads), collision checks (collide.py), straight legs with the tool
vertical where the turn is free, and the scheduling of two parts onto the two arms (both at once when one torso pose serves both and the merged motion is
collision free). Runs in its own process (motion_server.py): inside Isaac Sim, hpp-fcl clashes with the Assimp Kit has loaded."""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

import collide
import grasp
import ik
import skills

inv = np.linalg.inv
TORSOS = [(sq, lean) for lean in (0.5, 0.65, 0.35) for sq in (0.6, 0.75, 0.85)]
LIFT = 0.15
SLOT = {"left": (0.665, 0.085), "right": (0.665, -0.085)}        # the slot on each arm's side of the bin
TORSO = ["torso_1", "torso_2", "torso_3"]


def line(A, B, step=0.015, turn=np.radians(5)):
    n = max(1, int(np.ceil(max(np.linalg.norm(B[:3, 3] - A[:3, 3]) / step, Rotation.from_matrix(A[:3, :3].T @ B[:3, :3]).magnitude() / turn))))
    sl = Slerp([0, 1], Rotation.from_matrix([A[:3, :3], B[:3, :3]]))
    out = []
    for u in np.linspace(0, 1, n + 1)[1:]:
        E = np.eye(4)
        E[:3, :3] = sl(u).as_matrix()
        E[:3, 3] = A[:3, 3] + u * (B[:3, 3] - A[:3, 3])
        out.append(E)
    return out


def plan_legs(side, q0, first, poses, box=None):
    """IK along straight legs first -> poses...; an item {"E"} keeps only the tool axis (turn free). Collision checked at every step (the held box from the
    second leg on). (start q, [path per leg]) or None."""
    s0 = ik.solve(side, first, q0)
    if s0 is None:
        return None
    qe = {**q0, **s0}                                                   # every leg's end first: most candidates fail there
    for E_ in poses:
        free = isinstance(E_, dict)
        if free and E_.get("torso"):
            qe = _with_torso(qe, E_["torso"])
        se = ik.solve(side, E_["E"] if free else E_, qe, free_yaw=free)
        if se is None:
            return None
        qe = {**qe, **se}
    qq, legs, prev = {**q0, **s0}, [], first
    start = dict(qq)
    for E_ in poses:
        free = isinstance(E_, dict)
        tor = E_.get("torso") if free else None                         # {"E", "torso": (squat, lean)}: the torso moves there along this leg
        E_ = E_["E"] if free else E_
        path = []
        seg = line(prev, E_)
        t0 = {k: qq[k] for k in TORSO}
        t1 = None if tor is None else {k: v for k, v in _with_torso({}, tor).items() if k in TORSO}
        for i_, E in enumerate(seg):
            if t1:
                qq = {**qq, **{k: t0[k] + (i_ + 1) / len(seg) * (t1[k] - t0[k]) for k in TORSO}}
            s_ = ik.solve(side, E, qq, free_yaw=free)
            if s_ is None or max(abs(s_[k] - qq[k]) for k in s_) > 0.35:
                return None
            qq = {**qq, **s_}
            if collide.hits(qq, {side: box} if box and legs else None, first=True):
                return None
            path.append(dict(qq))
        legs.append(path)
        prev = ik.ee_pose(side, qq) if free else E_
    return start, legs


def _with_torso(q, torso):
    sq, lean = torso
    return {**q, "torso_1": sq, "torso_2": -2 * sq, "torso_3": sq + lean}


def _offset(z):
    T = np.eye(4)
    T[2, 3] = z
    return T


def socket_plan(side, q, T0, slot, torso, torso2=None):
    qt = _with_torso(q, torso)
    cands = grasp.top_grasp("socket", T0)[0]
    pres = grasp.top_grasp("socket", T0, standoff=0.08)[0]
    for Tg, Tp in zip(cands, pres):
        held = inv(Tg) @ T0
        for yaw in (0.0, np.pi):
            T_slot = np.eye(4)
            T_slot[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
            T_slot[:3, 3] = [slot[0], slot[1], skills.BIN_FLOOR + 0.004]
            E_place = T_slot @ inv(held)
            E_lift = Tg.copy()
            E_lift[2, 3] += LIFT
            E_pre = E_place.copy()
            E_pre[2, 3] = E_lift[2, 3]
            box = (held @ _offset(0.0195), (0.084, 0.066, 0.039))
            r = plan_legs(side, qt, Tp, [Tg, E_lift, {"E": E_pre, "torso": torso2 or torso}, E_pre, E_place], box)
            if r:
                return r, held, T_slot, box
    return None


def over(Ts, gap, turn):
    M = np.eye(4)
    M[:3, :3] = np.diag([1.0, -1.0, -1.0])
    M[2, 3] = skills.SOCKET_DEPTH + skills.PLATE + gap
    Rt = np.eye(4)
    Rt[:3, :3] = Rotation.from_euler("z", turn).as_matrix()
    return Ts @ M @ Rt


def peg_plan(side, q, T0, Ts, torso, turns, torso2=None):
    qt = _with_torso(q, torso)
    cands = grasp.grasps("peg", T0, deep=True)[0]
    pres = grasp.grasps("peg", T0, standoff=0.08, deep=True)[0]
    for turn in turns:
        for Tg, Tp in zip(cands, pres):
            held = inv(Tg) @ T0
            E_over = over(Ts, 0.045, turn) @ inv(held)
            E_lift = Tg.copy()
            E_lift[2, 3] += LIFT
            E_high = E_over.copy()
            E_high[2, 3] = max(E_lift[2, 3], E_over[2, 3])
            box = (held @ _offset(0.0255), (0.072, 0.054, 0.051))
            r = plan_legs(side, qt, Tp, [Tg, E_lift, {"E": E_high, "torso": torso2 or torso}, E_high, E_over], box)
            if r:
                return r, held, turn, box
    return None


def pair_free(q, plans):
    """Both arms along their plans at once, stepped as the executor steps them (resampled to the longer path per leg): no contact at any step."""
    base = dict(q)
    for s, p in plans.items():
        base.update({k: p[0][0][k] for k in ik.ARM[s] + TORSO})
    if collide.hits(base, first=True):
        return False
    for i in range(len(next(iter(plans.values()))[0][1])):
        legs_i = {s: p[0][1][i] for s, p in plans.items()}
        n = max(len(p_) for p_ in legs_i.values())
        held = {s: p[-1] for s, p in plans.items()} if i >= 1 else None
        qq = base
        for j in range(n):
            qq = dict(base)
            for s, p_ in legs_i.items():
                qq.update({k: p_[min(len(p_) - 1, int((j + 1) * len(p_) / n) - 1)][k] for k in ik.ARM[s] + TORSO})
            if collide.hits(qq, held, first=True):
                return False
        base = qq
    return True


def schedule(kind, q, est, placed=None, only=None, taken=()):
    """Phases [[(side, part, plan)]] for the two target parts of `kind`: both at once (either assignment) if possible, else one after the other. Sockets go to
    the slot on their arm's side (the second one, alone, to the free slot); pegs onto their shape's socket in `placed`."""
    shapes = ("round", "keyed")
    if kind == "socket":
        items = [f"{sh}_socket" for sh in shapes if only is None or f"{sh}_socket" in only]
        planner = lambda s, n, t, slot=None: socket_plan(s, q, est[n], slot or SLOT[s], t[0], t[1])     # noqa: E731
    else:
        items = [f"{sh}_peg" for sh in shapes if f"{sh}_socket" in (placed or {})]

        def planner(s, n, t, slot=None):
            sh = n.split("_")[0]
            return peg_plan(s, q, est[n], placed[f"{sh}_socket"], t[0], (0.0, np.pi) if sh == "keyed" else tuple(np.radians(range(0, 360, 30))), t[1])
    def ends(s, n, slot=None):
        """Torso poses from which the hand reaches the part (pick) and its target (place), by end-pose IK only: cheap pruning before any path."""
        T0 = est[n]
        if kind == "socket":
            cands = grasp.top_grasp("socket", T0)[0]
            pres = grasp.top_grasp("socket", T0, standoff=0.08)[0]
        else:
            cands = grasp.grasps("peg", T0, deep=True)[0]
            pres = grasp.grasps("peg", T0, standoff=0.08, deep=True)[0]
        pick = [t for t in TORSOS if any(ik.solve(s, Tp, _with_torso(q, t)) and ik.solve(s, Tg, _with_torso(q, t)) for Tg, Tp in zip(cands, pres))]
        goals = []
        for Tg in cands:
            held = inv(Tg) @ T0
            if kind == "socket":
                sl = slot or SLOT[s]
                for yaw in (0.0, np.pi):
                    Ts = np.eye(4)
                    Ts[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
                    Ts[:3, 3] = [sl[0], sl[1], skills.BIN_FLOOR + 0.004]
                    goals.append(Ts @ inv(held))
            else:
                sh = n.split("_")[0]
                for turn in ((0.0, np.pi) if sh == "keyed" else np.radians(range(0, 360, 60))):
                    goals.append(over(placed[f"{sh}_socket"], 0.045, turn) @ inv(held))
        place = [t for t in TORSOS if any(ik.solve(s, E, _with_torso(q, t)) for E in goals)]
        return sorted(((a, b) for a in pick for b in place), key=lambda ab: abs(ab[0][1] - ab[1][1]) + abs(ab[0][0] - ab[1][0]))

    memo, ends_memo = {}, {}

    def cached(s, n, t, slot=None):
        k = (s, n, t, slot)
        if k not in memo:
            memo[k] = planner(s, n, t, slot)
        return memo[k]

    def pairs_of(s, n, slot=None):
        k = (s, n, slot)
        if k not in ends_memo:
            ends_memo[k] = ends(s, n, slot)
        return ends_memo[k]

    import time
    if len(items) == 2 and not taken:                                   # both at once: one torso pair that serves both arms, at most ~2 s of search
        t0 = time.time()
        for sides in (("left", "right"), ("right", "left")):
            common = [t for t in pairs_of(sides[0], items[0]) if t in set(pairs_of(sides[1], items[1]))]
            for torso in common:
                if time.time() - t0 > 2.0:
                    break
                plans = [cached(s, it, torso) for s, it in zip(sides, items)]
                if all(plans) and pair_free(q, dict(zip(sides, plans))):
                    return [[(s, it, p) for s, it, p in zip(sides, items, plans)]]
    phases, taken = [], set(map(tuple, taken))
    for it in items:
        job = None
        for s in ("left", "right"):
            slot = None
            if kind == "socket":
                slot = SLOT[s] if SLOT[s] not in taken else next(v for v in SLOT.values() if v not in taken)
            for torso in pairs_of(s, it, slot if kind == "socket" and slot != SLOT[s] else None):
                p = cached(s, it, torso, slot if kind == "socket" and slot != SLOT[s] else None)
                if p:
                    job = (s, it, p)
                    taken.add(slot)
                    break
            if job:
                break
        phases.append([job or (None, it, None)])
    return phases


def peg_tail(side, q, held, Ts, turns, box):
    """From where the peg hand is now (peg held as `held`, measured after the lift), the rest: carry with the tool vertical, turn, down to just over the
    socket. Keyed: the other turn must be reachable from there too (the retry). (plan, held, turn, box) in schedule()'s format, or None."""
    E_cur = ik.ee_pose(side, q)
    fallback = None
    for turn in turns:
        E_over = over(Ts, 0.045, turn) @ inv(held)
        E_high = E_over.copy()
        E_high[2, 3] = max(E_cur[2, 3], E_over[2, 3])
        r = None
        for t2 in [None] + TORSOS:                                       # the torso may lean on towards the socket while carrying
            r = plan_legs(side, q, E_cur, [{"E": E_high, "torso": t2}, E_high, E_over], box)
            if r:
                break
        if r is None:
            continue
        if len(turns) == 2 and ik.solve(side, over(Ts, 0.045, turn + np.pi) @ inv(held), r[1][-1][-1], margin=0.01) is None:
            fallback = fallback or (r, held, turn, box)                 # no retry possible from there: kept in case nothing better turns up
            continue
        return r, held, turn, box
    return fallback


def straight(side, q, A, B, step=0.015):
    """Joint path along the straight line A -> B for one arm (others as in q), or None."""
    path, qq = [], dict(q)
    for E in line(A, B, step=step):
        s = ik.solve(side, E, qq, margin=0.01, iters=400)
        if s is None:
            return None
        qq = {**qq, **s}
        path.append(qq)
    return path
