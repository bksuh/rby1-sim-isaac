import sys, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'final'))
from head_observer import HeadObserver

class ForegroundPriorityTests(unittest.TestCase):
    def setUp(self):
        self.h=HeadObserver({}, {}, set(), [], '/tmp/unused-head-priority.jsonl',read_joints=lambda:{},cameras=('head',))
        self.h.poll=Mock()
        self.h._capture=Mock(return_value=True)
        self.bench=SimpleNamespace(world=SimpleNamespace(current_time=1.))
    def tearDown(self):
        self.h.executor.shutdown(wait=True,cancel_futures=True)
    def test_finished_background_result_is_consumed_without_launching_duplicate(self):
        with self.h.foreground():
            self.h._on_frame(self.bench)
        self.h.poll.assert_called_once()
        self.h._capture.assert_not_called()
        self.assertEqual(len(self.h.joint_history),1)
        self.h._on_frame(self.bench)
        self.h._capture.assert_called_once()
    def test_nested_exception_resumes_supply_without_wait_or_stale_queue(self):
        with self.assertRaisesRegex(RuntimeError,'scan failed'):
            with self.h.foreground():
                with self.h.foreground():
                    self.h._on_frame(self.bench)
                    raise RuntimeError('scan failed')
        self.assertFalse(self.h.status['foreground_scan'])
        self.assertEqual(self.h.foreground_depth,0)
        self.h._capture.assert_not_called()
        self.h._on_frame(self.bench)
        self.h._capture.assert_called_once()
    def test_existing_work_is_not_cancelled_or_drained(self):
        future=Mock()
        self.h.future=future
        with self.h.foreground():self.h._on_frame(self.bench)
        future.assert_not_called()
        self.assertFalse(future.mock_calls)
        self.h._capture.assert_not_called()
        self.assertIs(self.h.future,future)

if __name__=='__main__':unittest.main()
