"""Model wait must not step physics with newly spawned parts touching HOME."""
import ast,copy,os,sys,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT=Path.cwd() if os.environ.get('ASTRA_STAGED_FINAL') else Path(__file__).resolve().parents[1]
FINAL=Path(os.environ.get('ASTRA_STAGED_FINAL',str(ROOT/'final')))
sys.path[:0]=[str(FINAL),str(ROOT/'final'),str(ROOT/'runtime/course/sim')]
import motion,robot as RB,rig,layout

class ScanStartOrder(unittest.TestCase):
    def setUp(self):
        self.tree=ast.parse((FINAL/'socketflow.py').read_text())
        self.fn=next(n for n in self.tree.body if isinstance(n,ast.FunctionDef) and n.name=='_run')
        self.tight=motion.get_tight();motion.set_tight(True)

    def tearDown(self):motion.set_obstacles({},[]);motion.set_tight(self.tight)

    def initial_setup(self,fail=False):
        body=self.fn.body
        index=next(i for i,n in enumerate(body) if isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=='names')
        end=next(i for i in range(index+1,len(body)) if isinstance(body[i],ast.Import))
        calls=[];names=list(rig.HOME)
        bench=SimpleNamespace(names=names,home=np.array([rig.HOME[n] for n in names]),arm=SimpleNamespace(
            set_joint_positions=lambda v:calls.append(v.copy()),set_joint_position_targets=lambda v:calls.append(v.copy())))
        original=bench.home
        def reset(b,seed,test):
            calls.append(b.home[None].copy())  # restore's settling steps use this posture
            if fail:raise RuntimeError('reset failed')
        ns={'np':np,'bench':bench,'RB':RB,'seed':3,'dev_run':SimpleNamespace(reset=reset)}
        program=compile(ast.Module(body=copy.deepcopy(body[index:end]),type_ignores=[]),'<actual initial scan setup>','exec')
        if fail:
            with self.assertRaises(RuntimeError):exec(program,ns)
        else:exec(program,ns)
        self.assertIs(bench.home,original)
        return names,calls

    def test_actual_reset_settles_in_scan_before_first_wait(self):
        names,calls=self.initial_setup()
        self.assertEqual(len(calls),3)
        np.testing.assert_array_equal(calls[0],calls[1]);np.testing.assert_array_equal(calls[1],calls[2])
        desired={**rig.HOME,**RB.WORK,**RB.SCAN}
        np.testing.assert_allclose(calls[0][0],[desired[n] for n in names])
        setup=next(n.lineno for n in ast.walk(self.fn) if isinstance(n,ast.Call) and ast.unparse(n.func)=='bench.arm.set_joint_positions')
        first_wait=min(n.lineno for n in ast.walk(self.fn) if isinstance(n,ast.Call) and ast.unparse(n.func)=='kit.wait')
        self.assertLess(setup,first_wait)

    def test_reset_failure_also_restores_nominal_home(self):
        self.initial_setup(fail=True)

    def test_scan_start_is_clear_across_layouts_and_encoder_offsets(self):
        rng=np.random.default_rng(92817)
        for seed in range(100):
            scene={}
            for name,(position,rotation) in layout.layout(np.random.default_rng(seed)).items():
                T=np.eye(4);T[:3,:3]=rotation;T[:3,3]=position;scene[name]=T
            motion.set_obstacles(scene,[])
            scan={**rig.HOME,**RB.WORK,**RB.SCAN}
            physical={k:v+rng.uniform(-1,1)*(.0003 if 'finger' in k else np.radians(1)) for k,v in scan.items()}
            self.assertFalse(motion.hits(physical),f'layout {seed}')

    def test_home_collision_reproduces_the_observed_initial_failure(self):
        scene={}
        for name,(position,rotation) in layout.layout(np.random.default_rng(3)).items():
            T=np.eye(4);T[:3,:3]=rotation;T[:3,3]=position;scene[name]=T
        motion.set_obstacles(scene,[])
        self.assertTrue(any('square_socket' in hit for hit in motion.hits(rig.HOME)))

    def test_previous_job_collision_scene_is_cleared_before_calibration(self):
        calls=[n for n in ast.walk(self.fn) if isinstance(n,ast.Call)]
        calibration=next(n.lineno for n in calls if ast.unparse(n.func)=='calibration_mv.run')
        resets=[n for n in calls if ast.unparse(n.func)=='kit.plan' and n.args and isinstance(n.args[0],ast.Constant) and n.args[0].value=='set_obstacles' and len(n.args)>1 and isinstance(n.args[1],ast.Dict) and not n.args[1].keys]
        self.assertTrue(any(n.lineno<calibration for n in resets))

if __name__=='__main__':unittest.main()
