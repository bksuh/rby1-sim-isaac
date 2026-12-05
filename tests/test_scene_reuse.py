import ast,copy,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
class SceneTests(unittest.TestCase):
    def setUp(self):
        tree=ast.parse((Path(__file__).resolve().parents[1]/'final/curobo_server.py').read_text())
        branch=next(n for n in ast.walk(tree) if isinstance(n,ast.If) and ast.unparse(n.test)=="req['fn'] == 'scene'")
        code=ast.Module(body=copy.deepcopy(branch.body),type_ignores=[]);ast.fix_missing_locations(code)
        self.code=compile(code,'<actual scene RPC>','exec');self.calls=[]
        self.ns={'last_scene':None,'last_scene_count':0,
                 'scene_of':lambda p,i:SimpleNamespace(cuboid=dict(p)),
                 'planner':SimpleNamespace(update_world=lambda x:self.calls.append(x))}
    def scene(self,p,ignore=()):
        self.ns['req']={'fn':'scene','parts':p,'ignore':ignore};exec(self.code,self.ns);return self.ns['res']
    def test_identical_visible_scene_reuses_gpu_world_but_any_pose_change_updates(self):
        a=np.eye(4).tolist();b=np.eye(4).tolist();b[0][3]+=1e-9
        self.assertFalse(self.scene({'a':a})['cached']);self.assertTrue(self.scene({'a':a})['cached'])
        self.assertEqual(len(self.calls),1)
        self.assertFalse(self.scene({'a':b})['cached']);self.assertEqual(len(self.calls),2)
    def test_ignored_held_motion_can_reuse_but_releasing_or_removing_object_updates(self):
        a=np.eye(4).tolist();b=np.eye(4).tolist();b[0][3]=.7
        self.scene({'a':a,'held':a},['held'])
        self.assertTrue(self.scene({'held':b,'a':a},['held','unused'])['cached'])
        self.assertFalse(self.scene({'held':b,'a':a},[])['cached'])
        self.assertFalse(self.scene({'a':a},[])['cached'])
        self.assertEqual(len(self.calls),3)
    def test_failed_update_does_not_poison_scene_cache(self):
        a=np.eye(4).tolist()
        def fail(x):raise RuntimeError('GPU update failed')
        self.ns['planner'].update_world=fail
        with self.assertRaises(RuntimeError):self.scene({'a':a})
        self.assertIsNone(self.ns['last_scene'])
        self.ns['planner'].update_world=lambda x:self.calls.append(x)
        self.assertFalse(self.scene({'a':a})['cached']);self.assertEqual(len(self.calls),1)
if __name__=='__main__':unittest.main()
