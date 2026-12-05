"""Repair bin endpoint postures, then reject invalid goals before route search.

Executed by the existing CPU motion server (Pinocchio); no simulator or GT.
Lookup entries describe the placing arm and torso, not a safe parking pose for
the other arm in today's scene. A parked hand is kept in world coordinates.
"""
import numpy as np
import bin_slots
import robot as RB
import posture_load


def prepare(motion, side, start, candidates, held, other_fixed=False):
    ik = motion.ik
    other = 'right' if side == 'left' else 'left'
    other_names = ik.ARM[other]
    cache = {}
    result = []
    current = ik.ee_pose(other, start)
    home = ik.ee_pose(other, {**start, **RB.WORK})
    raised = home.copy(); raised[2, 3] += .20
    parked = home.copy(); parked[1, 3] += .18 if other == 'left' else -.18; parked[2, 3] += .05

    def clear(q):
        hit = motion.hits(q, held)
        if not hit:
            return True
        if not all('obst_' in h or 'held_' in h for h in hit):
            return False
        # Same 5 mm clearance policy as the final full-path validator.
        was_tight = motion.get_tight()
        try:
            motion.set_tight(True)
            return not motion.hits(q, held)
        finally:
            motion.set_tight(was_tight)

    adjusted=list(candidates)
    expanded=set()
    def lower_lean(index,original,target):
        if index in expanded:return
        expanded.add(index)
        for delta in (.10,.20,.30):
            seed={**original,'torso_3':original['torso_3']-delta}
            sol=ik.solve(side,np.asarray(target),seed,iters=150)
            if sol is None:continue
            seed.update(sol)
            if other_fixed:
                idle=ik.solve(other,ik.ee_pose(other,original),seed,iters=150)
                if idle is None:continue
                seed.update(idle)
            adjusted.append((index,seed,target))

    for index, goal, target in adjusted:
        target = np.asarray(target)
        above = target.copy(); above[2, 3] += .10
        # The placing arm's vertical path does not depend on the idle arm.
        up = motion.straight(side, goal, target, above, .01)
        if not up:
            continue
        variants = [('unchanged', {n: goal[n] for n in other_names})]
        if not other_fixed:
            key = tuple(goal.get(n, 0.) for n in [f'torso_{i}' for i in range(6)])
            if key not in cache:
                options = []
                seed = {**goal, **{n: start[n] for n in other_names}}
                for label, pose in [('current world pose', current), ('raised home', raised),
                                    ('parked home', parked), ('home world pose', home)]:
                    sol = ik.solve(other, pose, seed, iters=120)
                    if sol is not None:
                        options.append((label, sol))
                cache[key] = options
            variants += cache[key]
        seen = set()
        for label, arm in variants:
            key = tuple(round(arm[n], 5) for n in other_names)
            if key in seen:
                continue
            seen.add(key)
            q = {**goal, **arm}
            path = [{**w, **arm} for w in up]
            load=max((posture_load.report(w) for w in (q,path[-1])),key=lambda r:r['ratio'])
            if not load['ok']:
                lower_lean(index,goal,target)
                continue
            if not clear(q) or not clear(path[-1]):
                continue
            result.append({'index':index, 'q':q, 'up':path, 'parking':label,
                           'load_ratio':load['ratio'], 'seconds':bin_slots.travel_seconds(start, q, [path[-1], q])})
    return sorted(result, key=lambda row:row['seconds'])


def feasible(rows, valid):
    """One GPU batch for release AND above-bin endpoints; fail closed."""
    if not rows:
        return []
    flags = valid([q for row in rows for q in (row['q'], row['up'][-1])])
    if flags is None or len(flags) != 2 * len(rows):
        return []
    return [row for i, row in enumerate(rows) if flags[2*i] and flags[2*i+1]]
