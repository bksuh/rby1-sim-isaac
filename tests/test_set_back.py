import ast,copy,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np

class SetBackTests(unittest.TestCase):
    def run_case(self, blocked):
        src=(Path(__file__).resolve().parents[1]/'final/socketflow.py').read_text()
        tree=ast.parse(src)
        fn=copy.deepcopy(next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='set_back'))
        fn.body=[ast.Global(names=n.names) if isinstance(n,ast.Nonlocal) else n for n in fn.body]
        tree=ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[]))
        opened=[];tight=[];old=np.eye(4);old[0,3]=.4;held=np.eye(4);goal=old.copy();goal[0,3]=.48
        kit=SimpleNamespace(obstacles=lambda *a:None,note='',
            go_pose=lambda *a:({'step':'above'},True),
            plan=lambda fn,value:tight.append(value),
            straight=lambda *a,**k:({'step':'blocked' if blocked else 'rest'},not blocked),
            drive=lambda *a,**k:opened.append(a) or {'step':'open'},
            closed=lambda *a:{'grip':1},opened=lambda *a:{'grip':0})
        ns={'np':np,'inv':np.linalg.inv,'kit':kit,'q':{},'HOLD':{'round_socket':('left',held)},'EST':{'round_socket':old},
            'ik':SimpleNamespace(ee_pose=lambda *a:np.eye(4)),'out':[]}
        exec(compile(tree,'<set_back from actual socketflow>','exec'),ns)
        ok=ns['set_back']('left','round_socket',.084,held,goal)
        return ok,opened,tight,old,goal,ns
    def test_blocked_descent_keeps_grip_and_does_not_fabricate_rest_pose(self):
        ok,opened,tight,old,goal,ns=self.run_case(True)
        self.assertFalse(ok);self.assertEqual(opened,[]);self.assertIn('round_socket',ns['HOLD'])
        np.testing.assert_array_equal(ns['EST']['round_socket'],old)
        self.assertFalse(tight[-1])
    def test_completed_descent_releases_and_records_rest_pose(self):
        ok,opened,tight,old,goal,ns=self.run_case(False)
        self.assertTrue(ok);self.assertEqual(len(opened),1);self.assertNotIn('round_socket',ns['HOLD'])
        np.testing.assert_array_equal(ns['EST']['round_socket'],goal)
        self.assertFalse(tight[-1])

if __name__=='__main__':unittest.main()
