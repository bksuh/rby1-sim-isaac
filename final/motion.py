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
SLOTS4 = [(0.665, 0.04), (0.665, -0.04), (0.665, 0.12), (0.665, -0.12)]   # four sockets side by side (66 mm wide, 14 mm apart; the fingers close along x)
STATIONS = {"left": [(0.46, 0.20), (0.42, 0.16), (0.48, 0.14), (0.44, 0.26)], "right": [(0.46, -0.20), (0.42, -0.16), (0.48, -0.14), (0.44, -0.26)]}
import robot as _RB                                                  # noqa: E402
PARK = {sd: {k: v for k, v in _RB.SCAN.items() if k.startswith(sd + "_arm")} for sd in ("left", "right")}   # an arm out to its side, as for the scan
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


COARSE, FINE = (0.04, np.radians(10)), (0.01, np.radians(5))      # waypoint spacing: travel legs (the spline joins them) / straight descents


_SCENE = {}
IGNORE = set()                                                      # parts the current call may touch (the one grasped, the socket filled)


def set_obstacles(poses, ignore=()):
    """Every part where it lies now (collide.set_obstacles) and the parts the next plans may touch."""
    _SCENE.clear()
    _SCENE.update({n:np.array(T,copy=True) for n,T in poses.items()})
    IGNORE.clear()
    IGNORE.update(ignore)
    return collide.set_obstacles(poses)


def placement_preview(side,start,candidates,held,poses,ignore=()):
    """Use the real placement load/above-goal/mesh gates before closing jaws."""
    import sys
    import placement_targets
    previous=dict(_SCENE);ignored=set(IGNORE);tight=get_tight()
    try:
        set_obstacles(poses,ignore)
        set_tight(False)
        return placement_targets.prepare(sys.modules[__name__],side,start,candidates,held)
    finally:
        set_obstacles(previous,ignored)
        set_tight(tight)


def placement_precheck(side,start,candidates,held,poses,ignore=()):
    return bool(placement_preview(side,start,candidates,held,poses,ignore))


def placement_endpoints(side, start, candidates, held, other_fixed=False):
    import sys
    import placement_targets
    return placement_targets.prepare(sys.modules[__name__], side, start, candidates, held, other_fixed)


def slot_transport(start, goal, held, vmax=4.5, amax=14.):
    import sys
    import placement_transport
    return placement_transport.route(sys.modules[__name__],start,goal,held,vmax,amax)


def turnover_body(candidates, torsos=None):
    import sys
    import turnover_body as fallback
    return fallback.plan(sys.modules[__name__],candidates,torsos)


def set_tight(on):
    return collide.set_tight(on)


def get_tight():
    return collide._TIGHT[0]


def check(samples, held=None):
    """Every sample of a given joint trajectory collision checked (this call's ignore list); False and LAST_HIT set at the first hit."""
    for i, smp in enumerate(samples):
        h = collide.hits(smp, held, first=True, ignore=set(IGNORE))
        if h:
            LAST_HIT[:] = [f"sample {i}/{len(samples)}: {h[0]}"]
            return False
    return True


def set_ignore(ignore=()):
    IGNORE.clear()
    IGNORE.update(ignore)
    return True


PL_WHY = []


def plan_legs(side, q0, first, poses, box=None, steps=None):
    """IK along straight legs first -> poses...; an item {"E"} keeps only the tool axis (turn free). Collision checked at every step (the held box from the
    second leg on). (start q, [path per leg]) or None."""
    s0 = ik.solve(side, first, q0)
    if s0 is None:
        PL_WHY[:] = ["no IK at the first pose"]
        return None
    qe = {**q0, **s0}                                                   # every leg's end first: most candidates fail there
    for j_, E_ in enumerate(poses):
        free = isinstance(E_, dict)
        if free and E_.get("torso"):
            qe = _with_torso(qe, E_["torso"])
        se = ik.solve(side, E_["E"] if free else E_, qe, free_yaw=free)
        if se is None:
            PL_WHY[:] = [f"no IK at leg end {j_}"]
            return None
        qe = {**qe, **se}
    qq, legs, prev = {**q0, **s0}, [], first
    start = dict(qq)
    for E_ in poses:
        free = isinstance(E_, dict)
        tor = E_.get("torso") if free else None                         # {"E", "torso": (squat, lean)}: the torso moves there along this leg
        E_ = E_["E"] if free else E_
        path = []
        st = steps[len(legs)] if steps else (0.015, np.radians(5))
        seg = line(prev, E_, *st)
        jump = 0.35 * max(1.0, st[0] / 0.015, st[1] / np.radians(5))      # a joint may move this much between waypoints (more on coarse legs)
        t0 = {k: qq[k] for k in TORSO}
        t1 = None if tor is None else {k: v for k, v in _with_torso({}, tor).items() if k in TORSO}
        for i_, E in enumerate(seg):
            if t1:
                qq = {**qq, **{k: t0[k] + (i_ + 1) / len(seg) * (t1[k] - t0[k]) for k in TORSO}}
            s_ = ik.solve(side, E, qq, free_yaw=free)
            if s_ is None or max(abs(s_[k] - qq[k]) for k in s_) > jump:
                PL_WHY[:] = [f"leg {len(legs)} step {i_}: {'no IK' if s_ is None else 'joint jump'}"]
                return None
            qq = {**qq, **s_}
            h_ = collide.hits(qq, {side: box} if box and legs else None, first=True, ignore=IGNORE)
            if h_:
                PL_WHY[:] = [f"leg {len(legs)} step {i_}: {h_[0]}"]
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
            r = plan_legs(side, qt, Tp, [Tg, E_lift, {"E": E_pre, "torso": torso2 or torso}, E_pre, E_place], box, [FINE, COARSE, COARSE, COARSE, FINE])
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
            r = plan_legs(side, qt, Tp, [Tg, E_lift, {"E": E_high, "torso": torso2 or torso}, E_high, E_over], box, [FINE, COARSE, COARSE, COARSE, FINE])
            if r:
                return r, held, turn, box
    return None


def peg_pick(side, q, T0):
    """A pin-down peg's back grasp and lift only (its socket not known yet): the first torso / grasp that works, as peg_plan's (plan, held, turn, box)."""
    cands = grasp.grasps("peg", T0, deep=True)[0]
    pres = grasp.grasps("peg", T0, standoff=0.08, deep=True)[0]
    for torso in TORSOS + [(sq, lean) for lean in (0.2, 0.05) for sq in (0.6, 0.75, 0.85)]:   # nearly upright too (a peg close to the robot)
        qt = _with_torso(q, torso)
        for Tg, Tp in zip(cands, pres):
            held = inv(Tg) @ T0
            box = (held @ _offset(0.0255), (0.072, 0.054, 0.051))
            for lift in (0.18, LIFT, 0.10, 0.06):                      # as high as this torso reaches (high: the held peg clears its neighbours)
                E_lift = Tg.copy()
                E_lift[2, 3] += lift
                r = plan_legs(side, qt, Tp, [Tg, E_lift], box, [FINE, COARSE])
                if r:
                    return r, held, 0.0, box
    return None


def pair_free(q, plans):
    """Both arms along their plans at once, stepped as the executor steps them (resampled to the longer path per leg): no contact at any step."""
    base = dict(q)
    for s, p in plans.items():
        base.update({k: p[0][0][k] for k in ik.ARM[s] + TORSO})
    if collide.hits(base, first=True, ignore=IGNORE):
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
            if collide.hits(qq, held, first=True, ignore=IGNORE):
                return False
        base = qq
    return True


def turns_of(shape, key_known):
    """Turns of the peg about its axis that fit the socket: any for round (30 deg steps), every 90 deg for square, the known one (or both when the key side is
    a guess) for keyed / d_flat."""
    if shape == "round":
        return tuple(np.radians(range(0, 360, 30)))
    if shape == "square":
        return tuple(np.radians((0, 90, 180, 270)))
    return (0.0,) if key_known else (0.0, np.pi)


def schedule(kind, q, est, placed=None, only=None, taken=(), key_known=False, shapes=("round", "keyed"), slots=None):
    """Phases [[(side, part, plan)]] for the two target parts of `kind`: both at once (either assignment) if possible, else one after the other. Sockets go to
    the slot on their arm's side (the second one, alone, to the free slot); pegs onto their shape's socket in `placed`."""
    taken = set(map(tuple, taken))
    pool = [tuple(v) for v in (slots or (SLOT["left"], SLOT["right"]))]

    def slot_for(side, extra=()):
        """The free slot on this arm's side: the leftmost free one for the left arm, the rightmost for the right."""
        free = [v for v in pool if v not in taken and v not in extra]
        if not free:
            return None
        return max(free, key=lambda v: v[1]) if side == "left" else min(free, key=lambda v: v[1])

    SLOTMAP = {s_: slot_for(s_) for s_ in ("left", "right")}
    if kind == "socket":
        items = [f"{sh}_socket" for sh in shapes if only is None or f"{sh}_socket" in only]
        planner = lambda s, n, t, slot=None: socket_plan(s, q, est[n], slot or SLOTMAP[s], t[0], t[1])     # noqa: E731
    else:
        items = [f"{sh}_peg" for sh in shapes if f"{sh}_socket" in (placed or {})]

        def planner(s, n, t, slot=None):
            sh = n.rsplit("_", 1)[0]
            return peg_plan(s, q, est[n], placed[f"{sh}_socket"], t[0], turns_of(sh, key_known), t[1])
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
                sl = slot or SLOTMAP[s]
                for yaw in (0.0, np.pi):
                    Ts = np.eye(4)
                    Ts[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
                    Ts[:3, 3] = [sl[0], sl[1], skills.BIN_FLOOR + 0.004]
                    goals.append(Ts @ inv(held))
            else:
                sh = n.rsplit("_", 1)[0]
                for turn in turns_of(sh, key_known)[::2 if sh in ("round", "square") else 1]:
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
    if len(items) == 2 and SLOTMAP["left"] != SLOTMAP["right"] and None not in SLOTMAP.values():   # both at once: one torso pair that serves both arms, at most ~2 s of search
        t0 = time.time()
        for sides in (("left", "right"), ("right", "left")):
            common = [t for t in pairs_of(sides[0], items[0]) if t in set(pairs_of(sides[1], items[1]))]
            for torso in common:
                if time.time() - t0 > 1.0:
                    break
                plans = [cached(s, it, torso) for s, it in zip(sides, items)]
                if all(plans) and pair_free(q, dict(zip(sides, plans))):
                    return [[(s, it, p) for s, it, p in zip(sides, items, plans)]]
    phases = []
    for it in items:
        job = None
        for s in ("left", "right"):
            slot = None
            if kind == "socket":
                slot = slot_for(s)
                if slot is None:
                    continue
            for torso in pairs_of(s, it, slot):
                p = cached(s, it, torso, slot)
                if p:
                    job = (s, it, p)
                    taken.add(slot)
                    break
            if job:
                break
        phases.append([job or (None, it, None)])
    return phases


PT_WHY = []


def pt_why():
    """Why the last peg_tail found nothing: the distinct reasons, most common first."""
    from collections import Counter
    return [f"{n}x {w.split(': ', 1)[1]}" for w, n in Counter(PT_WHY).most_common(4)] if PT_WHY else []


def peg_tail(side, q, held, Ts, turns, box):
    """From where the peg hand is now (peg held as `held`, measured after the lift), the rest: carry with the tool vertical, turn, down to just over the
    socket. Keyed: the other turn must be reachable from there too (the retry). (plan, held, turn, box) in schedule()'s format, or None."""
    E_cur = ik.ee_pose(side, q)
    fallback = None
    PT_WHY.clear()
    for turn in turns:
        E_over = over(Ts, 0.045, turn) @ inv(held)
        r = None
        for dz in (0.15, 0.08, 0.0):                                     # carried at most 15 cm over the socket (from a handover high at the chest the hand comes down)
            E_high = E_over.copy()
            E_high[2, 3] = E_over[2, 3] + min(dz, max(0.0, E_cur[2, 3] - E_over[2, 3]))
            for t2 in [None] + TORSOS:                                   # the torso may lean on towards the socket while carrying
                r = plan_legs(side, q, E_cur, [{"E": E_high, "torso": t2}, E_high, E_over], box, [COARSE, COARSE, FINE])
                if r:
                    break
                PT_WHY.append(f"turn {np.degrees(turn):.0f} dz {dz} torso {t2}: {PL_WHY[0] if PL_WHY else '?'}")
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


LAST_HIT = []


def _sample_path(q, segs, vmax, dt, tmin, amax, continuous=False, arc_length=False):
    """Sample paired arms; continuous mode re-evaluates the source spline when slowing."""
    from scipy.interpolate import PchipInterpolator
    import motion_profile as profile
    plans, T = {}, max(0.06, tmin)
    for s, path in segs.items():
        keys = ik.ARM[s] + TORSO
        W = np.array([[q[k] for k in keys]] + [[p[k] for k in keys] for p in path])
        curve = PchipInterpolator(np.linspace(0.,1.,len(W)),W,axis=0) if len(W)>1 else None
        plans[s] = (keys,W,curve)
        T = max(T,profile.duration(W,keys,vmax,amax))
    clock = None
    if arc_length and plans:
        # Reparameterize the existing curve, not its geometric path. Equal IK
        # waypoint spacing in Cartesian space can have wildly unequal joint
        # distances near a singularity. A uniform waypoint clock magnifies that
        # corner, then the global limiter slows the whole descent/return.
        grid = np.linspace(0.,1.,max(1001,8*max(len(W) for _,W,_ in plans.values())))
        columns = {}
        for keys,W,curve in plans.values():
            values = curve(grid) if curve is not None else np.repeat(W[-1:],len(grid),axis=0)
            columns.update({key:values[:,i] for i,key in enumerate(keys)})
        names = sorted(columns)
        values = np.column_stack([columns[n] for n in names])
        velocity,_ = profile.limits(names,vmax,amax)
        distance = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(values,axis=0)/velocity,axis=1))]
        if distance[-1] > 1e-10:
            distance /= distance[-1]
            keep = np.r_[True,np.diff(distance)>1e-12]
            clock = PchipInterpolator(distance[keep],grid[keep])
    for _ in range(12):
        n = max(2,int(np.ceil(T/dt)))
        ease = profile.smooth(np.linspace(0.,1.,n+1)[1:])
        if clock is not None:
            ease = np.clip(clock(ease),0.,1.)
            ease[-1] = 1.       # keep the exact endpoint, including a stationary tail
        out = [dict() for _ in range(n)]
        for keys,W,curve in plans.values():
            vals = curve(ease) if curve is not None else np.repeat(W[-1:],n,axis=0)
            for row,value in zip(out,vals):
                row.update(zip(keys,value))
        if not continuous:
            return profile.limit_samples(q,out,dt,vmax,amax)
        names = sorted(out[0])
        points = np.array([[q[k] for k in names]]+[[row[k] for k in names] for row in out])
        scale = profile.sampled_scale(points,names,dt,vmax,amax)
        if scale <= 1.001:
            return out
        # Stretch the smooth spline itself. Linear resampling of an earlier
        # coarse sample freezes little corners and over-stretches the motion.
        T = n*dt*scale*1.02
    raise ValueError('Cannot retime spline within Turbo motion limits')


def _socket_path(q, segs, vmax, dt, tmin, amax):
    """One socket timing policy for every leg, with unchanged geometric curves.

    Arc length helps uneven IK steps; an inverse arc clock can be worse at a
    near-stationary corner. Compare the two smooth clocks under the same caps
    and use the shorter valid sampling. Never stretch frozen linear samples.
    """
    if segs and all(len(path)==1 for path in segs.values()):
        import joint_point_clock
        names=set().union(*(set(ik.ARM[s]+TORSO) for s in segs))
        goals=[{n:path[0].get(n,q[n]) for n in ik.ARM[s]+TORSO} for s,path in segs.items()]
        # A shared torso is legal only when every arm names the same endpoint.
        if all(len({goal[n] for goal in goals if n in goal})<=1 for n in TORSO):
            direct=joint_point_clock.sample(q,goals,names,dt,vmax,amax)
            if direct is not None:return direct
    uniform = _sample_path(q,segs,vmax,dt,tmin,amax,continuous=True)
    arc = _sample_path(q,segs,vmax,dt,tmin,amax,continuous=True,arc_length=True)
    return min((uniform,arc),key=len)


def trajectory(q, segs, held=None, vmax=4.5, dt=1.0 / 60, tmin=0.0, check=True, amax=None, phase_breaks=(), normal_phases=(), socket_clock=False):
    """Paired arm paths with collision/velocity/acceleration checks.

    Socket handover may supply shared waypoint boundaries: retreat/turn and
    transport get independent clocks, retaining the two-arm pairing within
    each phase. Other callers retain their existing timing.
    """
    import motion_profile as profile
    amax = profile.ARM_A if amax is None else amax
    if not phase_breaks:
        out = (_socket_path(q,segs,vmax,dt,tmin,amax) if socket_clock else
               _sample_path(q,segs,vmax,dt,tmin,amax))
    else:
        counts = {len(path) for path in segs.values()}
        cuts = list(phase_breaks)
        if len(counts)!=1 or cuts!=sorted(set(cuts)) or any(c<=0 or c>=next(iter(counts)) for c in cuts):
            raise ValueError('Phase boundaries require equal paired path lengths and increasing internal indices')
        start, current, out = 0, dict(q), []
        for phase,end in enumerate(cuts+[next(iter(counts))]):
            chunk = {side:path[start:end] for side,path in segs.items()}
            v,a = (profile.ARM_V,profile.ARM_A) if phase in normal_phases else (vmax,amax)
            part = (_socket_path(current,chunk,v,dt,tmin,a) if socket_clock else
                    _sample_path(current,chunk,v,dt,tmin,a,continuous=True))
            if out:
                out.append(dict(current))  # one control tick at the common zero-velocity boundary
            out.extend(part)
            current.update(part[-1])
            start = end
    for i in range(len(out)) if check else ():
        h = collide.hits({**q, **out[i]}, held, first=True, ignore=IGNORE)
        if h:
            LAST_HIT[:] = [f"sample {i}/{len(out)}: {h[0]}"]
            return None
    return out


def last_hit():
    return LAST_HIT[0] if LAST_HIT else ""


def turn_plan(side, q, T0, kind, station, want, table=0.780):
    """Pick the part (top grasp on its horizontal pair), carry it 8 cm over the station with any hand yaw, turn it 90 deg about the closing axis so that its axis
    ends up `want` ("up": opening up, "down": pin down, "side": horizontal), let go 3.5 cm over the table. The other arm is parked out of the way. Returns
    ((start q, legs [down, lift, carry, yaw, turn, set]), held, T_after) or None; T_after is the part pose just before it is let go."""
    from layout import body_corners
    name = f"round_{kind}"
    other = "right" if side == "left" else "left"
    cands = grasp.top_grasp(kind, T0)[0]
    pres = grasp.top_grasp(kind, T0, standoff=0.08)[0]
    for Tg, Tp in zip(cands, pres):
        held = inv(Tg) @ T0
        ctr0 = held @ np.array([0, 0, grasp.MID[kind], 1.0])           # part centre in the hand frame
        for psi in np.radians(range(0, 360, 30)):
            E_st = Tg.copy()
            E_st[:3, :3] = Rotation.from_euler("z", psi).as_matrix() @ Tg[:3, :3]
            E_st[:3, 3] = [station[0], station[1], Tg[2, 3] + 0.08]
            ctr = (E_st @ ctr0)[:3]
            E_st[:2, 3] += np.array(station) - ctr[:2]                         # part centre right over the station
            for ang in (np.pi / 2, -np.pi / 2):
                Rt = Rotation.from_rotvec(E_st[:3, 0] * ang).as_matrix()
                zn = Rt @ (E_st @ held)[:3, 2]
                if (want == "up" and zn[2] < 0.9) or (want == "down" and zn[2] > -0.9) or (want == "side" and abs(zn[2]) > 0.3):
                    continue
                ctr = (E_st @ ctr0)[:3]
                E_turn = np.eye(4)
                E_turn[:3, :3] = Rt @ E_st[:3, :3]
                E_turn[:3, 3] = Rt @ (E_st[:3, 3] - ctr) + ctr
                Tn = E_turn @ held
                lo = (body_corners(name) @ Tn[:3, :3].T + Tn[:3, 3])[:, 2].min()
                E_set = E_turn.copy()
                E_set[2, 3] -= lo - (table + 0.035)
                E_lift = Tg.copy()
                E_lift[2, 3] = E_st[2, 3]
                for t in TORSOS:
                    q0 = {**_with_torso(q, t), **PARK[other]}
                    r = plan_legs(side, q0, Tp, [Tg, E_lift, {"E": E_st}, E_st, E_turn, E_set], None,
                                  [FINE, COARSE, COARSE, COARSE, (0.02, np.radians(10)), FINE])
                    if r:
                        return r, held, E_set @ held
    return None


def hits(q, held=None, ignore=None):
    """Collision pairs at joint values q (collide.hits; the current ignore list unless one is given)."""
    return collide.hits(q, held, first=True, ignore=set(IGNORE if ignore is None else ignore))


def peg_diag(side, q, T0, Ts, shape):
    """Debug: why no peg plan. Torsos reaching the grasp (pick) / the over-socket pose (place), and the first plan_legs failure."""
    cands = grasp.grasps("peg", T0, deep=True)[0]
    pres = grasp.grasps("peg", T0, standoff=0.08, deep=True)[0]
    pick = [t for t in TORSOS if any(ik.solve(side, Tp, _with_torso(q, t)) and ik.solve(side, Tg, _with_torso(q, t)) for Tg, Tp in zip(cands, pres))]
    goals = [over(Ts, 0.045, turn) @ inv(inv(Tg) @ T0) for Tg in cands for turn in turns_of(shape, False)]
    place = [t for t in TORSOS if any(ik.solve(side, E, _with_torso(q, t)) for E in goals)]
    tried = []
    for a in pick[:3]:
        for b in place[:3]:
            r = peg_plan(side, q, T0, Ts, a, turns_of(shape, False), b)
            tried.append((a, b, bool(r), list(PL_WHY)))
            if r:
                return {"grasps": len(cands), "pick": pick, "place": place, "tried": tried}
    return {"grasps": len(cands), "pick": pick, "place": place, "tried": tried,
            "grasp_z": [float(Tg[2, 3]) for Tg in cands], "goal_z": [float(E[2, 3]) for E in goals[:2]]}


def solve_ik(side, target, q, **kwargs):
    """Scene-independent IK for the controller, serialized with native FK data."""
    return ik.solve_numpy_contract(side, np.asarray(target), q, **kwargs)


def placement_load(postures):
    import posture_load
    return [posture_load.report(q) for q in postures]


def set_joint_velocity_caps(caps):
    """Use physical actuator caps in command timing; never change the robot."""
    import motion_profile
    return motion_profile.set_joint_velocity_caps(caps)
