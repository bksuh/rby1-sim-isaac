#!/usr/bin/env python3
"""Build reusable bin endpoint seeds on CPU; never connects to the simulator."""
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'final'),str(ROOT/'runtime/course/sim')]
import numpy as np
import bin_slots
import grasp
import ik
import motion
import robot as RB


def main():
    path = ROOT/'final/canned/slot_ik.json'
    original = json.loads(path.read_text()) if path.exists() else {}
    table = dict(original)
    torsos = [dict((k,RB.WORK[k]) for k in motion.TORSO)]
    torsos += [dict(torso_1=sq,torso_2=-2*sq,torso_3=sq+lean)
               for lean in (.2,.35,.5,.65,.75,.8) for sq in (.85,.75,.6)]
    torsos = [t for t in torsos if all(ik.LIMITS[k][0]+.02 <= v <= ik.LIMITS[k][1]-.02 for k,v in t.items())]
    motion.set_obstacles({})
    report = []; begin = time.perf_counter()
    for side in ('left','right'):
        other = 'right' if side=='left' else 'left'
        E_other = ik.ee_pose(other,RB.WORK)
        arm_seeds = [{k:v for k,v in row.items() if k.startswith(side+'_arm_')}
                     for key,row in original.items() if key.startswith(side+'|')]
        for slot in bin_slots.SLOTS.values():
            for yaw in bin_slots.yaws(slot):
                for axis in ('x','y'):
                    key = f'{side}|{slot[0]:.3f},{slot[1]:.3f}|{yaw:.2f}|{axis}'
                    if key in table:
                        continue
                    R = bin_slots.pose(slot,yaw)[:3,:3]
                    E = grasp._ee(R[:,0 if axis=='x' else 1],np.array([0,0,-1.]),
                                  np.array([*slot,bin_slots.FLOOR+.012+.037]),0.)
                    best = None
                    for torso in torsos:
                        for arm in arm_seeds+[{}]:
                            start = {**RB.WORK,**arm,**torso}
                            sol = ik.solve(side,E,start,iters=180)
                            if sol is None:
                                continue
                            q = {**start,**sol}
                            other_sol = ik.solve(other,E_other,q,iters=150)
                            parked = [{**q,**other_sol}] if other_sol else []
                            parked += [{**q,f'{other}_arm_1':v} for v in (0.,.8 if other=='left' else -.8)]
                            q = next((qp for qp in parked if not motion.collide.hits(qp)),None)
                            if q is None:continue
                            E_up = E.copy(); E_up[2,3] += .10
                            up = motion.straight(side,q,E,E_up,.01)
                            if not up or motion.collide.hits(up[-1]):
                                continue
                            cost = bin_slots.travel_seconds(RB.WORK,q)
                            if best is None or cost<best[0]:
                                best = (cost,q)
                            break
                    if best is not None:
                        table[key] = {k:float(best[1][k]) for k in ik.ARM['left']+ik.ARM['right']+motion.TORSO}
                    report.append({'key':key,'solved':best is not None})
    report_path = ROOT/'runs/bin_slots'
    report_path.mkdir(parents=True,exist_ok=True)
    (report_path/'slot_ik_before.json').write_text(json.dumps(original,indent=1))
    path.write_text(json.dumps(table,indent=1))
    result = {'seconds':time.perf_counter()-begin,'previous':len(original),'total':len(table),
              'rows':report,'method':'CPU FK/IK + static collision checks + 10 cm vertical path; no simulator'}
    (report_path/'slot_ik_build.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='rows'}))


if __name__ == '__main__':
    main()
