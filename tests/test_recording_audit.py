import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'final'))
sys.path.insert(0,str(ROOT/'tools'))
import loaded_code_audit
import rviz_suite
import bin_slots


class LoadedSourceAudit(unittest.TestCase):
    def test_detects_executing_old_code_after_source_edit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/'probe.py'
            source='def operation(x):\n    return x + 1\n'
            path.write_text(source)
            module=types.ModuleType('recording_audit_probe');module.__file__=str(path)
            exec(compile(source,str(path),'exec'),module.__dict__)
            with patch.object(loaded_code_audit,'__file__',str(root/'loaded_code_audit.py')):
                first=loaded_code_audit.audit(root,[module])
                self.assertTrue(first['ok']);self.assertEqual(first['checked'],1)
                path.write_text('def operation(x):\n    return x + 2\n')
                second=loaded_code_audit.audit(root,[module])
                self.assertFalse(second['ok'])
                self.assertEqual(second['mismatches'],['probe.py:operation'])

    def test_detects_changed_nested_closure(self):
        a=compile('def f():\n def g(): return 1\n return g\n','a','exec').co_consts[0]
        b=compile('def f():\n def g(): return 2\n return g\n','a','exec').co_consts[0]
        self.assertNotEqual(loaded_code_audit.signature(a),loaded_code_audit.signature(b))


class RecordedEvaluation(unittest.TestCase):
    def part(self,slot):
        return bin_slots.pose(bin_slots.SLOTS[slot],release=.001).tolist()

    def test_rejects_sideways_and_misaligned_actual_parts(self):
        good=self.part('left')
        side=self.part('right');side[2][2]=0.
        wrong_yaw=self.part('Top-middle');wrong_yaw[1][0]=0.
        result=rviz_suite.evaluate_parts({'parts':{'round_socket':good,'dual_socket':side,
                                                'keyed_socket':wrong_yaw}})
        self.assertEqual(result['count'],1)

    def test_slot_cannot_count_twice(self):
        result=rviz_suite.evaluate_parts({'parts':{'round_socket':self.part('left'),
                                                'keyed_socket':self.part('left')}})
        self.assertEqual(result['count'],1)

    def test_image_capture_is_absent_from_ros_recording_topics(self):
        self.assertIn('/perception_hud/image',rviz_suite.TOPICS)
        self.assertIn('/tf_static',rviz_suite.TOPICS)
        self.assertIn('/stereo_cloud',rviz_suite.TOPICS)
        self.assertNotIn('/clock',rviz_suite.TOPICS)


if __name__=='__main__':unittest.main()
