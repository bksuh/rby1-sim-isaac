import ast,copy,importlib.util,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[1]/'final'
spec=importlib.util.spec_from_file_location('candidate_priority',ROOT/'socket_priority.py')
priority=importlib.util.module_from_spec(spec);spec.loader.exec_module(priority)

class PickCalled(Exception):pass

class RelayPriorityTests(unittest.TestCase):
    def test_real_selection_defers_relay_until_other_turnovers_are_attempted(self):
        for alternative in [True,False]:
            tree=ast.parse((ROOT/'socketflow.py').read_text())
            loops=[n for n in ast.walk(tree) if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='n'
                and isinstance(n.iter,ast.Name) and n.iter.id=='socks' and any(isinstance(x,ast.For) and isinstance(x.target,ast.Name) and x.target.id=='relay_ok' for x in ast.walk(n))]
            self.assertEqual(len(loops),1)
            wrapper=ast.parse('def choose():\n    global q, halted, tried, defer_relays, relay_pending').body[0]
            wrapper.body.append(copy.deepcopy(loops[0]));ast.fix_missing_locations(wrapper)
            calls=[]
            def pick(*args,**kwargs):calls.append(args);raise PickCalled()
            kit=SimpleNamespace(true_T=lambda n:np.eye(4),ARM={'left':[],'right':[]})
            ns={'socket_priority':priority,'np':np,'socks':['dual_socket','d_flat_socket'],
                'in_bin':[],'rest':{'dual_socket':'down','d_flat_socket':'side' if alternative else 'unseen'},
                'tried':set(),'halted':False,'GOAL':5,'q':{},'HO_AXES':('y','x'),
                'defer_relays':True,'relay_pending':set(),'kit':kit,'out':[],
                'retries':SimpleNamespace(blocked=set()),'refresh_sockets':lambda:None,
                'socket_phase_done':lambda:False,'head_consume':lambda *a:None,
                'free_of':lambda side,width=None:[(.675,-.042)] if width is None else [],
                'grasp_plan':lambda *a,**k:('x',.084,np.eye(4),np.eye(4),{},0),
                'grasp':SimpleNamespace(WIDTH={'socket':{'x':.084,'y':.066}}),
                'RB':SimpleNamespace(WORK={}), 'pick':pick, 'allowed':lambda n:True}
            exec(compile(ast.Module(body=[wrapper],type_ignores=[]),'<real relay selection>','exec'),ns)
            if alternative:
                ns['choose']();self.assertEqual(calls,[])
                self.assertEqual(ns['relay_pending'],{'dual_socket'})
            else:
                with self.assertRaises(PickCalled):ns['choose']()
                self.assertEqual(len(calls),1)
    def test_failed_turnovers_do_not_permanently_skip_the_deferred_socket(self):
        tree=ast.parse((ROOT/'socketflow.py').read_text())
        branch=next(n for n in ast.walk(tree) if isinstance(n,ast.If) and 'pass_ > 1' in ast.unparse(n.test))
        wrapper=ast.parse('def advance():\n    global defer_relays, relay_pending, flips, rest\n    for pass_ in [2]:\n        pass').body[0]
        loop=wrapper.body[-1];loop.body=[copy.deepcopy(branch),ast.parse("out.append('continued to face-down pass')").body[0]]
        ast.fix_missing_locations(wrapper)
        ns={'socks':['dual_socket','d_flat_socket'],'in_bin':[],
            'rest':{'dual_socket':'down','d_flat_socket':'side'},'EST':{'dual_socket':np.eye(4),'d_flat_socket':np.eye(4)},
            'tried':set(),'retries':SimpleNamespace(blocked=set()),'halted':False,
            'GOAL':5,'flips':0,'relay_pending':{'dual_socket'},'defer_relays':True,'out':[],
            'kit':SimpleNamespace(true_T=lambda n:n),'rest_of':lambda n:'side' if n=='d_flat_socket' else 'down',
            'refresh_sockets':lambda:None,'flip_drop':lambda n:False,'allowed':lambda n:True}
        exec(compile(ast.Module(body=[wrapper],type_ignores=[]),'<real turnover fallback>','exec'),ns)
        ns['advance']()
        self.assertFalse(ns['defer_relays']);self.assertEqual(ns['relay_pending'],set())
        self.assertIn('continued to face-down pass',ns['out'])

if __name__=='__main__':unittest.main()
