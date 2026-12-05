"""Clear a released empty hand from above the bin before the next joint move.

No truth/seed is consulted. Ordinary joint interpolation can dip a returning
empty wrist through a placed socket even after an initially vertical retreat.
Both arm legs and the combined trajectory retain normal collision checks.
"""
import numpy as np

def leave(kit,q,goal,extra,held=None):
    pending=getattr(kit,'bin_exit_arms',set())
    if not pending:return q
    held=held or {};segs={}
    loaded=set(getattr(kit,'loaded_sides',lambda:set())()) | set(held)
    torso_moves=any(n.startswith('torso_') and abs(goal.get(n,v)-v)>.02 for n,v in q.items())
    for side in list(pending):
        if side in loaded:
            pending.discard(side);continue
        if not torso_moves and not any(abs(goal.get(n,q[n])-q[n])>.02 for n in kit.ARM[side]):continue
        A=kit.ik.ee_pose(side,q)
        if A[0,3]<.60:
            pending.discard(side);continue
        B=A.copy();B[0,3]=.57;B[2,3]=max(B[2,3],1.08)
        path=kit.plan('straight',side,q,A,B,.015)
        if path:segs[side]=path
    if not segs:return q
    # move() checks every combined trajectory sample against current meshes,
    # neighbours and any load in the other hand; no relaxed or unchecked path.
    previous=kit.note;kit.note='empty hands: clear bin before next approach'
    try:
        result=kit.move(q,segs,extra,held)
    finally:kit.note=previous
    if result is not q:
        pending.difference_update(segs)
        kit.out.append('BIN EXIT: '+', '.join(segs)+' cleared toward table before next approach')
    return result
