"""Reference collision semantics before active-pair bookkeeping was cached."""
def hits(q, held=None, first=False, ignore=()):
    """Colliding pairs at joint values q (dict). held {side: (T box centre in the ee frame, box size)}: a side not in held carries nothing; ignore: part names
    left out (the one being grasped, the socket being filled)."""
    held = held or {}
    qv = pin.neutral(MODEL)
    for n, i in _QI.items():
        if n in q:
            qv[i] = q[n]
    carried = set()
    for s in ("left", "right"):
        if s in held:
            T, size = held[s]
            hk = "socket" if abs(size[0] - 0.084) < 1e-3 else "peg"
            GEOM.geometryObjects[HELD[s][hk]].placement = EE_FRAME[s] * pin.SE3(np.asarray(T, float))
            carried.add(HELD[s][hk])
    every_held = {g for s in HELD for g in HELD[s].values()}
    for s in ("left", "right"):
        for k in HELD[s]:
            for i in _HELD_PAIRS[(s, k)]:                               # on only if every held box in the pair is carried now (a held-held pair needs both)
                cp = GEOM.collisionPairs[i]
                on = all(g in carried for g in (cp.first, cp.second) if g in every_held)
                GDATA.activateCollisionPair(i) if on else GDATA.deactivateCollisionPair(i)
    off_ = {i for s in HELD for k, g in HELD[s].items() if g not in carried for i in _HELD_PAIRS[(s, k)]}   # pairs with a held box nobody carries now

    def empty_hand(i):
        return i in off_
    for n in _OBST_PAIRS:
        on = n in _PLACED and n not in ignore
        for i in _OBST_PAIRS[n]:
            GDATA.activateCollisionPair(i) if on and not _TIGHT[0] and not empty_hand(i) else GDATA.deactivateCollisionPair(i)
        for i in _OBST_T_PAIRS[n]:
            GDATA.activateCollisionPair(i) if on and _TIGHT[0] and not empty_hand(i) else GDATA.deactivateCollisionPair(i)
    for r in GDATA.collisionResults:                                    # results are not reset for pairs the solver skips: clear them all first
        r.clear()
    pin.computeCollisions(MODEL, DATA, GEOM, GDATA, qv, first)
    out = []
    active = GDATA.activeCollisionPairs
    for k, cp in enumerate(GEOM.collisionPairs):
        if active[k] and GDATA.collisionResults[k].isCollision():          # a switched-off pair keeps its last result: skip it
            out.append(f"{GEOM.geometryObjects[cp.first].name} | {GEOM.geometryObjects[cp.second].name}")
            if first:
                break
    return out
