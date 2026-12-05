"""A placed part must not remain a phantom obstacle at its old held location."""
import ast,copy,json,os,sys,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT=Path.cwd() if os.environ.get('ASTRA_STAGED_FINAL') else Path(__file__).resolve().parents[1]
FINAL=Path(os.environ.get('ASTRA_STAGED_FINAL',str(ROOT/'final')))
sys.path[:0]=[str(FINAL),str(ROOT/'final'),str(ROOT/'runtime/course/sim')]
import ik,motion,robot as RB,grasp

class GraspSceneRefresh(unittest.TestCase):
    def setUp(self):
        self.input=json.loads((Path(__file__).parent/'fixtures/estimated_released_scene.json').read_text())
        self.scene={n:np.array(T) for n,T in self.input['scene'].items()}
        self.calls=[];self.tight=motion.get_tight();motion.set_tight(False)
        def plan(fn,*a):self.calls.append(fn);return getattr(motion,fn)(*a)
        kit=SimpleNamespace(true_T=lambda n:self.scene[n].copy(),PARTS=list(self.scene),ARM=ik.ARM,plan=plan)
        self.ns=dict(np=np,ik=ik,grasp=grasp,RB=RB,kit=kit,retries=SimpleNamespace(blocked=set()),
                     TABLE=.780,GRIP_PAD=.037,PICK_GAP=.010,TORSO_KEYS=('torso_1','torso_2','torso_3'),
                     TORSOS=[(sq,lean) for lean in (.2,.35,.5,.65) for sq in (.85,.75,.6)],SLIPPED=set(),
                     GRASP_SOURCES={},grasp_audit=lambda *a:None,out=[])
        tree=ast.parse((FINAL/'socketflow.py').read_text())
        for name in ('with_torso','ajar','other_home','grasp_plan'):
            fn=copy.deepcopy(next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name==name))
            ast.fix_missing_locations(fn);exec(compile(ast.Module(body=[fn],type_ignores=[]),'<actual '+name+'>','exec'),self.ns)
        self.old=ik.ee_pose('right',RB.WORK);self.old[:3,3]-=.13*self.old[:3,2]

    def tearDown(self):
        motion.set_obstacles({},[]);motion.set_tight(self.tight)

    def test_released_socket_leaves_the_collision_model_of_the_hand(self):
        motion.set_obstacles({**self.scene,'dual_socket':self.old},[self.input['part']])
        result=self.ns['grasp_plan']('left',self.input['part'],self.input['q'])
        self.assertIsNotNone(result)
        self.assertEqual(self.calls.count('set_obstacles'),1)

    def test_a_current_obstacle_at_that_location_still_blocks_the_grasp(self):
        self.scene['dual_socket']=self.old
        motion.set_obstacles({},[])
        result=self.ns['grasp_plan']('left',self.input['part'],self.input['q'])
        self.assertIsNone(result)

if __name__=='__main__':unittest.main()
