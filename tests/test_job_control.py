"""Exercise actual OS signals/files, without launching or moving a robot."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'final'),str(ROOT/'tools')]
import job_control as control
import job_entry
import session


def until(predicate, seconds=5):
    deadline = time.monotonic()+seconds
    while time.monotonic()<deadline:
        result = predicate()
        if result:
            return result
        time.sleep(.01)
    raise AssertionError('Timed out waiting for test condition')


class JobControl(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name)
        self.jobs = self.out/'jobs'
        self.jobs.mkdir()

    def job(self, name='one', target='/missing/should-not-import.py'):
        return {'_job_id':name,'_jobs_dir':str(self.jobs),'_target_module':target,
                '_target_type':'bench','seed':8}

    def test_cancel_is_scoped_and_completed_job_does_not_cancel_anything(self):
        first = control.RunContext(self.job())
        other = control.RunContext(self.job('two'))
        self.assertTrue(control.request_cancel(self.jobs,'one'))
        with self.assertRaises(control.JobCancelled):first.check()
        other.check()
        (self.jobs/'two.txt').write_text('completed')
        self.assertFalse(control.request_cancel(self.jobs,'two'))
        self.assertFalse((other.folder/'cancel.json').exists())

    def test_queued_cancel_skips_target_import_and_robot_access(self):
        control.request_cancel(self.jobs,'one')
        cache = SimpleNamespace(reset_stat_cache=lambda:None)
        with patch.dict(sys.modules,{'omni.ext._impl.stat_cache':cache}):
            report = job_entry.run(None,self.job())
        self.assertTrue(report.startswith('CANCELLED'))
        self.assertEqual(json.loads((self.jobs/'one/status.json').read_text())['state'],'cancelled')
        self.assertIsNone(control.ACTIVE)

    def test_progress_is_immediate_and_recovers_after_server_loss(self):
        ctx = control.RunContext(self.job())
        trial = self.out/'trial/job.log'
        with control.activate(ctx):
            ctx.set_state('running')
            ctx.record('start')
            log = control.ProgressLog(trial)
            log.extend(['calibration done','square placed'])
            self.assertIn('square placed',trial.read_text())
            self.assertIn('square placed',(ctx.folder/'progress.log').read_text())
        (self.jobs/'one.running').write_text(json.dumps(self.job()))
        control.recover_interrupted(self.jobs)
        self.assertEqual(json.loads((ctx.folder/'status.json').read_text())['state'],'interrupted')
        self.assertIn('square placed',trial.read_text())
        self.assertIn('INTERRUPTED',trial.read_text())
        self.assertFalse((self.jobs/'one.running').exists())
        self.assertTrue((self.jobs/'one.txt').read_text().startswith('INTERRUPTED'))

    def test_sigkill_retains_already_written_progress(self):
        code = '''
import sys,time
sys.path.insert(0,sys.argv[1])
import job_control as c
ctx=c.RunContext({'_job_id':'killed','_jobs_dir':sys.argv[2]})
with c.activate(ctx):
    ctx.set_state('running')
    log=c.ProgressLog()
    log.append('grasp verified')
    print('saved',flush=True)
    time.sleep(60)
'''
        p = subprocess.Popen([sys.executable,'-c',code,str(ROOT/'final'),str(self.jobs)],
                             stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        try:
            until(lambda:(self.jobs/'killed/events.jsonl').exists())
            p.kill()
            p.communicate(timeout=5)
            self.assertEqual(p.returncode,-signal.SIGKILL)
            self.assertIn('grasp verified',(self.jobs/'killed/progress.log').read_text())
        finally:
            if p.poll() is None:p.kill();p.wait()

    def test_real_ctrl_c_through_session_cancels_only_its_submission(self):
        script = 'import sys;sys.path.insert(0,sys.argv[1]);import session;sys.exit(session.run_job(sys.argv[2:]))'
        command = [sys.executable,'-c',script,str(ROOT/'tools'),sys.executable,
                   str(ROOT/'final/dev_job.py'),'/unused.py','--bench','--out',str(self.out),'--timeout','0']
        p = subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,start_new_session=True)
        try:
            queued = until(lambda:list(self.jobs.glob('*.json')))[0]
            job = json.loads(queued.read_text())
            name = job['_job_id']
            self.assertEqual(Path(job['module']).name,'job_entry.py')
            # Like a terminal: signal the session's foreground process group.
            os.killpg(p.pid,signal.SIGINT)
            cancel = self.jobs/name/'cancel.json'
            until(cancel.exists)
            self.assertEqual(json.loads(cancel.read_text())['job_id'],name)
            (self.jobs/f'{name}.txt').write_text(f'CANCELLED {name}')
            stdout,stderr = p.communicate(timeout=5)
            self.assertEqual(p.returncode,130,stderr)
            self.assertIn('Cancellation requested',stdout)
            self.assertNotIn('Traceback',stdout+stderr)
            self.assertEqual(len(list(self.jobs.glob('*/cancel.json'))),1)
        finally:
            if p.poll() is None:
                p.kill();p.wait()

    def test_timeout_creates_same_scoped_request(self):
        command = [sys.executable,str(ROOT/'final/dev_job.py'),'/unused.py','--bench',
                   '--out',str(self.out),'--timeout','.02']
        p = subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        try:
            cancel = until(lambda:list(self.jobs.glob('*/cancel.json')))[0]
            name = cancel.parent.name
            self.assertEqual(json.loads(cancel.read_text())['reason'],'timeout')
            (self.jobs/f'{name}.txt').write_text('CANCELLED '+name)
            stdout,stderr = p.communicate(timeout=5)
            self.assertEqual(p.returncode,124,stderr)
            self.assertNotIn('Traceback',stdout+stderr)
        finally:
            if p.poll() is None:p.kill();p.wait()

    def test_cancel_holds_current_encoder_position_and_bypasses_fallback(self):
        from benchkit import Kit
        from encoder_job import encoder_offsets
        from test_encoder_boundary import Arm
        import numpy as np
        arm = Arm()
        kit = Kit.__new__(Kit)
        kit.bench = SimpleNamespace(arm=arm,ticks=10)
        kit.note = 'grasp'
        control.request_cancel(self.jobs,'one')
        with control.activate(control.RunContext(self.job())),encoder_offsets(arm,[.02,-.03]):
            with self.assertRaises(control.JobCancelled):
                try:kit.check()
                except Exception:self.fail('Cancellation swallowed by generic fallback')
        np.testing.assert_allclose(arm.target,arm.q,atol=1e-7)


if __name__=='__main__':unittest.main()
