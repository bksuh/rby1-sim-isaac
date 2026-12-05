import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'final/rviz'))
from job_clock import JobClock


class JobTimer(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.jobs = Path(self.tmp.name)
        self.clock = JobClock(self.jobs)

    def job(self, name, start, state='running', end=200):
        folder = self.jobs/name
        folder.mkdir(exist_ok=True)
        (folder/'events.jsonl').write_text(json.dumps({'time':start,'message':'JOB '+name})+'\n')
        self.status(folder,state,end)
        return folder

    def status(self, folder, state, end):
        from datetime import datetime, timezone
        (folder/'status.json').write_text(json.dumps({'job_id':folder.name,'seed':8,'state':state,
            'updated_at':datetime.fromtimestamp(end,timezone.utc).isoformat()}))

    def test_running_advances_without_new_simulator_snapshots(self):
        self.job('one',100)
        self.assertEqual(self.clock.snapshot(now=110)['seconds'],10)
        self.assertEqual(self.clock.snapshot(now=173)['seconds'],73)

    def test_terminal_states_freeze_and_new_run_resets(self):
        folder = self.job('one',100)
        for state in ('completed','failed','cancelled','interrupted'):
            self.status(folder,state,125)
            self.assertEqual(self.clock.snapshot(now=400)['seconds'],25)
            self.assertEqual(self.clock.snapshot(now=900)['state'],state)
        self.job('two',1000)
        self.assertEqual(self.clock.snapshot(now=1002)['seconds'],2)

    def test_queued_job_does_not_reset_active_timer(self):
        self.job('one',100)
        (self.jobs/'two.json').write_text('{}')
        self.assertEqual(self.clock.snapshot(now=150)['job_id'],'one')

    def test_empty_jobs_and_malformed_status_are_tolerated(self):
        self.assertIsNone(self.clock.snapshot(now=100))
        folder = self.job('one',100)
        self.assertEqual(self.clock.snapshot(now=110)['seconds'],10)
        (folder/'status.json').write_text('{')
        self.assertEqual(self.clock.snapshot(now=120)['seconds'],20)


if __name__ == '__main__':
    unittest.main()
