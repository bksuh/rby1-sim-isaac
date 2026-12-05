"""Load-safe whole-body fallback when a fixed-torso socket tilt has no IK.

Only geometric targets and calibrated joints enter this planner. The normal
local arm path remains first; every returned fallback carries its mesh check.
"""
import numpy as np
import robot as RB
import posture_load

TORSOS=tuple((sq,lean) for lean in (.2,.35,.5,.65) for sq in (.85,.75,.6))


def plan(motion, candidates, torsos=None):
    checked=0
    seen=[]
    tight=motion.get_tight()
    motion.set_tight(True)
    try:
        for index,candidate in enumerate(candidates):
            side,start,E,held=(candidate[k] for k in ('side','start','target','held'))
            # A different lift has a different approach path even when its
            # table-relative target matches. Only identical starts can reuse it.
            if any(side==s and np.allclose(E,e,atol=1e-8,rtol=0.) and
                   np.allclose(held,h,atol=1e-8,rtol=0.) and start.keys()==q.keys() and
                   all(abs(start[k]-q[k])<1e-8 for k in start) for s,e,h,q in seen):
                continue
            seen.append((side,E,held,start))
            other='right' if side=='left' else 'left'
            home={**start,**{k:RB.WORK[k] for k in motion.ik.ARM[other]+motion.TORSO}}
            idle_target=motion.ik.ee_pose(other,home)
            centre=np.eye(4);centre[2,3]=.0195
            boxes={side:(held@centre,(.084,.066,.039))}
            for squat,lean in (TORSOS if torsos is None else torsos):
                checked+=1
                seed={**start,'torso_1':squat,'torso_2':-2*squat,'torso_3':squat+lean}
                active=motion.ik.solve(side,E,seed,margin=.01,iters=200)
                if active is None:continue
                goal={**seed,**active}
                idle=motion.ik.solve(other,idle_target,{**goal,**{k:RB.WORK[k] for k in motion.ik.ARM[other]}},iters=300)
                if idle is None:continue
                goal.update(idle)
                if not posture_load.report(goal)['ok'] or motion.hits(goal,boxes):continue
                if any(not posture_load.report({k:start[k]+u*(goal.get(k,start[k])-start[k]) for k in start})['ok']
                       for u in (.2,.4,.6,.8)):
                    continue
                route=motion.slot_transport(start,goal,boxes)
                if route:
                    return {'index':index,'torso':(squat,lean),'route':route,'held_boxes':boxes,'checked':checked}
    finally:
        motion.set_tight(tight)
    return None
