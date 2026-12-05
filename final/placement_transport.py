"""Short bin transfers checked against meshes, neighbours and carried boxes.

The coarse GPU spheres can overlap an upper arm and the concave torso while
the meshes are clear. Try the same bounded joint interpolation used elsewhere
before asking the global planner. This never changes the collision model used
by that planner and never executes an unchecked escape.
"""
import hppfcl


def route(motion, start, goal, held, vmax=4.5, amax=14.):
    c = motion.collide
    target = {**start, **goal}
    samples = motion.trajectory(start, {'left':[target], 'right':[target]}, held,
                                vmax=vmax, amax=amax, check=False, socket_clock=True)
    # In addition to the usual path checks, cover the upper-arm/torso pair
    # responsible for the sphere false positive and all carried-part/bin pairs.
    extras = []
    for side in ('left','right'):
        proximal = c._ids(tuple(f'link_{side}_arm_{i}' for i in range(3)))
        upper = c._ids((f'link_{side}_arm_2',))
        extras += [(a,b) for a in proximal for b in c.ENV]
        extras += [(a,b) for a in upper for b in c._ids(('link_torso_5','link_head_2'))]
        if side in held:
            size = held[side][1]
            kind = 'socket' if abs(size[0]-.084)<.001 else 'peg'
            extras += [(c.HELD[side][kind],b) for b in c.ENV+c.TRUNK]
    request = hppfcl.CollisionRequest()
    result = hppfcl.CollisionResult()
    for i,sample in enumerate(samples):
        q = {**start, **sample}
        if any(n in q and not lo <= q[n] <= hi for n,(lo,hi) in motion.ik.LIMITS.items()):
            motion.LAST_HIT[:] = ['slot transport: joint limit']
            return None
        # hits() also updates geometry placements for the extra mesh checks.
        hits = c.hits(q,held,first=True,ignore=motion.IGNORE)
        if hits:
            motion.LAST_HIT[:] = [f'slot transport sample {i}/{len(samples)}: {hits[0]}']
            return None
        for a,b in extras:
            A,B = c.GEOM.geometryObjects[a],c.GEOM.geometryObjects[b]
            Ta,Tb = c.GDATA.oMg[a],c.GDATA.oMg[b]
            result.clear()
            hppfcl.collide(A.geometry,hppfcl.Transform3f(Ta.rotation,Ta.translation),
                          B.geometry,hppfcl.Transform3f(Tb.rotation,Tb.translation),request,result)
            if result.isCollision():
                motion.LAST_HIT[:] = [f'slot transport sample {i}/{len(samples)}: {A.name} | {B.name}']
                return None
    return [target]
