"""Shared bin placement candidates and cheap, observation-only feasibility.

The two intermediate back-row centres are alternatives, not extra independent
storage capacity. No simulator truth is read here.
"""
import numpy as np
import motion_profile as profile

FLOOR = .786
SLOTS = {'left':(.675,.042), 'left2':(.675,.126),
         'right':(.675,-.042), 'right2':(.675,-.126),
         'Top-right-middle':(.762,-.045),
         'Top-middle':(.762,0.), 'Top-left-middle':(.762,.045)}
BACK = {name for name in SLOTS if name.startswith('Top-')}
HALF = np.array([.042,.033])
INNER_LO, INNER_HI = np.array([.601,-.174]), np.array([.809,.174])


def name_of(slot):
    return next(name for name, xy in SLOTS.items() if np.allclose(slot,xy,atol=1e-6,rtol=0))


def yaws(slot):
    base = np.pi/2 if name_of(slot) in BACK else 0.
    return base, base+np.pi


def pose(slot, yaw=None, release=.012):
    yaw = yaws(slot)[0] if yaw is None else yaw
    c,s = np.cos(yaw),np.sin(yaw)
    T = np.eye(4)
    T[:3,:3] = [[c,-s,0],[s,c,0],[0,0,1]]
    T[:3,3] = [*slot,FLOOR+release]
    return T


def footprint(slot, width=None):
    # At release each jaw opens 6 mm; allow another 10 mm for its thickness.
    half = HALF.copy()
    if width is not None:
        half[0 if width>.075 else 1] += .016
    return np.abs(pose(slot)[:2,:2]) @ half


def available(used=(), side='left', width=None, occupied=()):
    obstacles = [(np.asarray(xy),footprint(xy)) for xy in used]
    for T in occupied:
        T = np.asarray(T)
        obstacles.append((T[:2,3],np.abs(T[:2,:3]) @ np.array([.042,.033,.0195])))
    result = []
    for xy in SLOTS.values():
        p = np.asarray(xy); h = footprint(xy,width)
        if np.any(p-h < INNER_LO+.001) or np.any(p+h > INNER_HI-.001):
            continue
        if any(np.all(np.abs(p-c) < h+hh+.002) for c,hh in obstacles):
            continue
        result.append(xy)
    return sorted(result,key=lambda xy: -(1 if side=='left' else -1)*xy[1])


def pair_clear(a, width_a, b, width_b):
    # Both open grippers must fit at once, not just the two socket bodies.
    return bool(np.any(np.abs(np.asarray(a)-b) >= footprint(a,width_a)+footprint(b,width_b)+.002))


def travel_seconds(q, goal, waypoints=None):
    names = sorted(n for n in q.keys() | goal.keys() if '_arm_' in n or n in ('torso_1','torso_2','torso_3'))
    if not names:
        return 0.
    current = dict(q); points = [[current.get(n,goal.get(n,0.)) for n in names]]
    for w in (waypoints if waypoints is not None else [goal]):
        current.update(w)
        points.append([current.get(n,0.) for n in names])
    return profile.duration(points,names,v=profile.ARM_V,a=profile.ARM_A)


def aligned(T, slot):
    return abs(float(np.asarray(T)[:3,0] @ pose(slot)[:3,0])) > .97


def paired_options(options, widths):
    from itertools import product
    sides = list(options)
    pairs = []
    for rows in product(*(options[s] for s in sides)):
        if len(rows)==2 and not pair_clear(rows[0]['slot'],widths[sides[0]],rows[1]['slot'],widths[sides[1]]):
            continue
        pairs.append((max(row['seconds'] for row in rows),dict(zip(sides,rows))))
    return sorted(pairs,key=lambda item:item[0])

# Existing release clearance is 2 mm. Future placements reserve another 3 mm
# for measured release-position variation; current candidates retain the
# original exact footprint checks. This is geometry, never a seed lookup.
FUTURE_CLEARANCE = .005


def capacity_available(used=(), side='left', width=None, occupied=(), target=5):
    """Fastest-placement candidates that preserve room to finish the bin.

    Seven centres give only 128 occupied subsets. Prefer preserving wide
    grasps, with mixed grasp widths as fallback. Geometry does not promise IK.
    If the goal is already impossible, keep candidates with the best remaining
    capacity instead of abandoning otherwise reachable placements.
    """
    poses=tuple(tuple(np.asarray(T,float).ravel()) for T in occupied)
    used=tuple(tuple(map(float,p)) for p in used)
    return list(_capacity_cached(used,side,width,poses,int(target)))


from functools import lru_cache as _lru_cache


@_lru_cache(maxsize=256)
def _capacity_cached(used, side, width, poses, target):
    occupied=[np.array(T).reshape(4,4) for T in poses]
    current=available(used,side,width,occupied)
    if not current:return ()
    _,wide,mixed_capacity,mixed=_capacity_geometry(used,poses)
    wide,mixed=dict(wide),dict(mixed)
    if width is None:
        reachable=set(available(used,side,.066,occupied)+available(used,side,.084,occupied))
        current=[p for p in current if p in reachable]
    if not current:return ()
    needed=max(1,target-len(set(used)))
    # Prefer preserving the wide-pair grasp used after handovers. A mixed
    # sequence is the fallback; narrow grasps can require empty neighbours.
    for scores in (wide,mixed):
        viable=[p for p in current if scores[p]>=needed]
        if viable:return tuple(viable)
    if mixed_capacity>=needed:
        return ()  # another grasp width can still finish; do not seal its access
    best=max(mixed[p] for p in current)
    return tuple(p for p in current if mixed[p]==best)


def completion_capacity(used=(),occupied=(),wide_only=True):
    """Maximum additional robust footprint insertions, including paired choices."""
    poses=tuple(tuple(np.asarray(T,float).ravel()) for T in occupied)
    used=tuple(tuple(map(float,p)) for p in used)
    return _capacity_geometry(used,poses)[0 if wide_only else 2]


@_lru_cache(maxsize=256)
def _capacity_geometry(used,poses):
    occupied=[np.array(T).reshape(4,4) for T in poses]
    centres=list(SLOTS.values());points=np.array(centres)
    initial=sum(1<<centres.index(p) for p in set(used))
    widths=(.066,.084)
    # Known placed geometry is fixed; hypothetical future parts use their
    # nominal centres plus the explicitly reserved positioning allowance.
    obstacles=[(np.asarray(p),footprint(p)) for p in used]
    obstacles += [(T[:2,3],np.abs(T[:2,:3])@np.array([.042,.033,.0195])) for T in occupied]
    static=[]
    for w in widths:
        allowed=set()
        for xy in centres:
            p=np.asarray(xy);h=footprint(xy,w)
            if np.any(p-h<INNER_LO+.001) or np.any(p+h>INNER_HI-.001):continue
            if any(np.all(abs(p-c)<h+hh+FUTURE_CLEARANCE) for c,hh in obstacles):continue
            allowed.add(xy)
        static.append(allowed)
    bodies=np.array([footprint(p) for p in centres])
    blocks=[]
    for w in widths:
        grasp_boxes=np.array([footprint(p,w) for p in centres])
        overlap=np.all(abs(points[:,None]-points[None,:]) <
                       grasp_boxes[:,None]+bodies[None,:]+FUTURE_CLEARANCE,axis=2)
        blocks.append([sum(1<<j for j in range(len(centres)) if overlap[i,j]) for i in range(len(centres))])
    @_lru_cache(maxsize=128)
    def remaining(mask,wide_only):
        best=0
        for i,p in enumerate(centres):
            bit=1<<i
            if mask&bit:continue
            # Static includes current measured occupied footprints; future
            # nominal objects add the same positioning reserve.
            hypothetical=mask & ~initial
            if any(p in static[k] and not(hypothetical&blocks[k][i]) for k in ((1,) if wide_only else (0,1))):
                best=max(best,1+remaining(mask|bit,wide_only))
        return best
    def scores(wide_only):
        return tuple((p,1+remaining(initial|1<<i,wide_only)) for i,p in enumerate(centres) if not(initial&(1<<i)))
    return remaining(initial,True),scores(True),remaining(initial,False),scores(False)
