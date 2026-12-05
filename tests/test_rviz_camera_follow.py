"""Exercise the actual camera-marker factory without requiring a ROS daemon."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

ROOT=Path(__file__).resolve().parents[1]


class Marker:
    # Defaults from visualization_msgs/Marker; an unlocked marker is transformed
    # into RViz's fixed frame once, even when its header names a moving frame.
    LINE_LIST=5; TEXT_VIEW_FACING=9; ADD=0
    def __init__(self):
        self.frame_locked=False
        self.header=SimpleNamespace(frame_id='')
        self.pose=SimpleNamespace(orientation=SimpleNamespace(w=0.),position=SimpleNamespace(z=0.))
        self.scale=SimpleNamespace(); self.color=SimpleNamespace()


class CameraMarkers(unittest.TestCase):
    def test_all_six_camera_frusta_and_labels_follow_moving_tf(self):
        tree=ast.parse((ROOT/'final/rviz/show_cams.py').read_text())
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Show')
        method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='markers')
        scope={'Marker':Marker,'MarkerArray':lambda:SimpleNamespace(markers=[]),
               'Point':lambda **kwargs:SimpleNamespace(**kwargs),
               'FX':305.3,'W':640,'H':480,'DEPTH':.12,'COLORS':{}}
        exec(compile(ast.Module(body=[method],type_ignores=[]),'show_cams.markers','exec'),scope)
        data=json.loads((ROOT/'final/rviz/stereo.json').read_text()); data['parts']={}
        result=scope['markers'](SimpleNamespace(data=data))
        self.assertEqual(len(result.markers),12)
        for m in result.markers:
            self.assertTrue(m.frame_locked,f'{m.header.frame_id}/{m.ns} freezes at its initial transform')
            self.assertTrue(m.header.frame_id.startswith('cam_'))


if __name__=='__main__':
    unittest.main()
