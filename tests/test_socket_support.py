import ast,copy,sys,unittest
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1]/'final';sys.path.insert(0,str(ROOT))
import socket_support
class SupportTests(unittest.TestCase):
    def test_actual_relay_flow_places_the_back_on_the_table_before_pending_turn(self):
        tree=ast.parse((ROOT/'socketflow.py').read_text())
        def relevant(n):
            if not isinstance(n,ast.Assign):return False
            return any((isinstance(t,ast.Name) and t.id=='T_up_') or
                       (isinstance(t,ast.Subscript) and isinstance(t.value,ast.Name) and t.value.id=='T_up_') for t in n.targets)
        code=ast.Module(body=[copy.deepcopy(n) for n in ast.walk(tree) if relevant(n)],type_ignores=[]);ast.fix_missing_locations(code)
        T=np.eye(4);T[:3,:3]=Rotation.from_euler('x',90,degrees=True).as_matrix();T[:3,3]=(.45,0,1.08)
        ns={'np':np,'socket_support':socket_support,'Tb_':T,'d_':(.45,.05),'TABLE':.78}
        exec(compile(code,'<actual relay target>','exec'),ns)
        result=ns['T_up_'];self.assertAlmostEqual(result[2,2],1.)
        corners=np.array([[x,y,z,1.] for x in (-.042,.042) for y in (-.033,.033) for z in (0.,.039)])
        self.assertAlmostEqual(float((corners@result.T)[:,2].min()),.78)
    def test_relay_transport_and_descent_check_both_currently_held_socket_boxes(self):
        from types import SimpleNamespace
        tree=ast.parse((ROOT/'socketflow.py').read_text())
        fn=copy.deepcopy(next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='set_back'))
        fn.body=[ast.Global(names=n.names) if isinstance(n,ast.Nonlocal) else n for n in fn.body]
        ast.fix_missing_locations(fn);calls=[]
        def go(*a):calls.append(a[-1]);return {},True
        def descend(*a,**k):calls.append(a[-1]);return {},False
        kit=SimpleNamespace(obstacles=lambda *a:None,go_pose=go,straight=descend,
                            closed=lambda *a:{},plan=lambda *a:None,note='')
        ns=dict(np=np,inv=np.linalg.inv,kit=kit,q={},HOLD={'round_socket':('left',np.eye(4)),
                  'square_socket':('right',np.eye(4))},out=[])
        exec(compile(ast.Module(body=[fn],type_ignores=[]),'<actual set_back>','exec'),ns)
        self.assertFalse(ns['set_back']('left','round_socket',.084,np.eye(4),np.eye(4),['square_socket']))
        self.assertEqual(len(calls),2)
        for boxes in calls:
            self.assertEqual(set(boxes),{'left','right'})
            self.assertAlmostEqual(boxes['left'][0][2,3],.0195)
            self.assertEqual(boxes['left'][1],(.084,.066,.039))
    def test_all_rest_orientations_make_valid_upright_frames_without_mutating_input(self):
        rng=np.random.default_rng(7834)
        for R in Rotation.random(120,random_state=rng).as_matrix():
            T=np.eye(4);T[:3,:3]=R;before=T.copy();out=socket_support.face_up_pose(T,(.4,.2),.78)
            np.testing.assert_allclose(out[:3,:3].T@out[:3,:3],np.eye(3),atol=1e-12)
            self.assertAlmostEqual(np.linalg.det(out[:3,:3]),1.)
            np.testing.assert_allclose(out[:3,2],[0,0,1]);np.testing.assert_array_equal(T,before)
if __name__=='__main__':unittest.main()
