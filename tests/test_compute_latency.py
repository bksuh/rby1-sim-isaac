from pathlib import Path
import importlib.util,sys,threading,time,unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'final'),str(ROOT/'runtime/course/sim')]
import benchkit,ik
import robot

class ComputeTests(unittest.TestCase):
    def kit(self):
        k=benchkit.Kit.__new__(benchkit.Kit)
        k.check=lambda:None;k.note='test';k.waited={};k.compute_calls={}
        self.rendered=[]
        k.bench=SimpleNamespace(advance=lambda n:time.sleep(.001),
            world=SimpleNamespace(render=lambda:self.rendered.append(time.monotonic())))
        return k
    def test_completed_short_rpc_does_not_force_render(self):
        k=self.kit();ready=threading.Event();finished=threading.Event()
        def work():ready.wait(1);finished.set();return 'answer'
        def advance(n):ready.set();self.assertTrue(finished.wait(1));time.sleep(.001)
        k.bench.advance=advance
        self.assertEqual(k.wait(work),'answer');self.assertEqual(self.rendered,[])
    def test_long_rpc_keeps_rendering_and_propagates_failure(self):
        k=self.kit()
        def work():time.sleep(.23);raise ValueError('test failure')
        with self.assertRaisesRegex(ValueError,'test failure'):k.wait(work)
        self.assertGreaterEqual(len(self.rendered),1)
        self.assertLessEqual(len(self.rendered),3)
    def test_native_preserves_numpy_acceptance_and_pose(self):
        self.assertIsNotNone(ik._pin)
        pin=ik._pin;rng=np.random.default_rng(598124)
        qs=[]
        import json
        rows=json.loads((ROOT/'final/canned/slot_ik.json').read_text())
        for key,row in rows.items():
            side=key.split('|')[0];q={**robot.WORK,**row};T=ik.ee_pose(side,q)
            for j in range(5):
                target=T.copy();target[:3,3]+=rng.uniform(-.02,.02,3)
                target[:3,:3]=Rotation.from_rotvec(rng.normal(0,.08,3)).as_matrix()@target[:3,:3]
                if j==4:target[0,3]+=1.  # unreachable, not a seed-specific pose
                qs.append((side,target,q,dict(iters=150,free_yaw=(j==2),w_rot=0. if j==3 else 1.)))
        totals=[0.,0.];counts=[0,0]
        try:
            for side,T,q,kw in qs:
                ik._pin=None;t=time.perf_counter();a=ik.solve(side,T,q,**kw);totals[0]+=time.perf_counter()-t
                ik._pin=pin;t=time.perf_counter();b=ik.solve_numpy_contract(side,T,q,**kw);totals[1]+=time.perf_counter()-t
                self.assertEqual(a is None,b is None)
                for i,x in enumerate([a,b]):counts[i]+=x is not None
                if a is not None:
                    np.testing.assert_allclose([a[n] for n in ik.ARM[side]],[b[n] for n in ik.ARM[side]],atol=1e-7,rtol=1e-7)
        finally:ik._pin=pin
        print({'queries':len(qs),'solved':counts,'total_s':totals,'speedup':totals[0]/totals[1]})

if __name__=='__main__':unittest.main()
