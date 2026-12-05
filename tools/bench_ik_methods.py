"""Compare equivalent IK solvers on synthetic grip perturbations, not seed layouts."""
from pathlib import Path
import sys,json,time,multiprocessing as mp
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'final'),str(ROOT/'runtime/course/sim')]
import ik,robot


def worker(conn):
    while True:
        job=conn.recv()
        if job is None:break
        side,target,q=job
        conn.send(ik.solve(side,target,q,iters=120))
    conn.close()


def main():
    rows=json.loads((ROOT/'final/canned/slot_ik.json').read_text())
    rng=np.random.default_rng(704261)
    queries=[]
    for i,(key,row) in enumerate(rows.items()):
        side=key.split('|')[0];q={**robot.WORK,**row}
        T=ik.ee_pose(side,q)
        for _ in range(4):
            target=T.copy();target[:3,3]+=rng.uniform(-.012,.012,3)
            target[:3,:3]=Rotation.from_rotvec(rng.normal(0,.06,3)).as_matrix()@target[:3,:3]
            queries.append((side,target,q))
    pconn,cconn=mp.get_context('fork').Pipe()
    proc=mp.get_context('fork').Process(target=worker,args=(cconn,));proc.start();cconn.close()
    results={};pin=ik._pin
    try:
        for mode in ('numpy','pinocchio','pinocchio_rpc'):
            ik._pin=None if mode=='numpy' else pin
            times=[];sols=[];errors=[]
            for side,T,q in queries:
                t=time.perf_counter()
                if mode.endswith('rpc'):
                    pconn.send((side,T,q));s=pconn.recv()
                else:s=ik.solve(side,T,q,iters=120)
                times.append((time.perf_counter()-t)*1000);sols.append(s is not None)
                if s is not None:
                    # Compare with the same nominal numpy forward kinematics.
                    E=ik.EE[side].pose({**q,**s})
                    errors.append(float(np.linalg.norm(E[:3,3]-T[:3,3])*1000))
            results[mode]={'count':len(queries),'solved':sum(sols),'total_ms':sum(times),
                           'median_ms':float(np.median(times)),'p95_ms':float(np.percentile(times,95)),
                           'maximum_position_error_mm':max(errors),'success_mask':sols}
    finally:
        ik._pin=pin;pconn.send(None);proc.join(10);pconn.close()
        if proc.is_alive():proc.terminate();proc.join()
    out=ROOT/'runs/socket_improvement_20261205/ik_method_benchmark.json'
    out.write_text(json.dumps({'method':'Random continuous +/-12mm and ~3.4deg grip perturbations about canonical bin IK; no simulator seed inputs','results':results},indent=2))
    print(json.dumps({k:{a:b for a,b in v.items() if a!='success_mask'} for k,v in results.items()},indent=2))

if __name__=='__main__':main()
