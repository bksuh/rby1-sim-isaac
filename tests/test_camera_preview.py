import ast
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'final'),str(ROOT/'final/rviz')]
import camera_preview
import camera_panel


class CameraPreview(unittest.TestCase):
    def test_default_off_removes_old_callback_and_opt_in_captures(self):
        callbacks={camera_preview.CALLBACK:Mock()}
        world=SimpleNamespace(render_callback_exists=lambda n:n in callbacks,
            remove_render_callback=lambda n:callbacks.pop(n),add_render_callback=lambda n,f:callbacks.update({n:f}))
        camera=Mock()
        camera.get_current_frame.return_value={'rendering_frame':1,'rendering_time':.1,'rgb':np.zeros((48,64,4),np.uint8)}
        bench=SimpleNamespace(world=world,cameras={'head':camera})
        with tempfile.TemporaryDirectory() as tmp,patch.object(camera_preview.astra_config,'OUT',Path(tmp)):
            self.assertIsNone(camera_preview.install(bench))
            self.assertFalse(callbacks);camera.get_current_frame.assert_not_called()
            self.assertFalse(camera_panel.enabled(Path(tmp)))
            preview=camera_preview.install(bench,enabled=True)
            self.assertEqual(preview.frames,1);self.assertTrue(camera_panel.enabled(Path(tmp)))
            path=Path(tmp)/'head_preview.npz';stamp=path.stat().st_mtime_ns
            self.assertIn(camera_preview.CALLBACK,callbacks)
            camera_preview.install(bench,enabled=False)
            self.assertFalse(callbacks);self.assertEqual(path.stat().st_mtime_ns,stamp)

    def test_rviz_off_stops_both_image_streams_and_image_reads(self):
        tree=ast.parse((ROOT/'final/rviz/live.py').read_text())
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Live')
        fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='tick')
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp);np.save(directory/'head.npy',np.zeros((10,10,3),np.uint8))
            obj=SimpleNamespace(camera_enabled=None,img_stamp=None,camera_time=0,hud_time=time.monotonic(),
                                data={},head_pub=Mock(),img_pub=Mock(),get_clock=lambda:SimpleNamespace(now=lambda:SimpleNamespace(to_msg=lambda:None)))
            render=Mock(return_value=(np.zeros((10,10,3),np.uint8),None))
            env=dict(os=os,Path=Path,PATH=str(directory/'live.json'),json=__import__('json'),
                     cameras_enabled=camera_panel.enabled,disabled_panel=camera_panel.disabled_panel,
                     render_cameras=render,Image=SimpleNamespace,Header=SimpleNamespace)
            exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),'RViz tick','exec'),env)
            with patch.object(np,'load',side_effect=AssertionError('disabled preview read an image')):
                env['tick'](obj);env['tick'](obj)
            render.assert_not_called()
            self.assertEqual(obj.img_pub.publish.call_count,1)  # one OFF card, then no frames
            self.assertEqual(obj.head_pub.publish.call_count,1)
            (directory/'camera_preview.json').write_text('{"enabled":true}')
            env['tick'](obj)
            render.assert_called_once()
            self.assertEqual(obj.img_pub.publish.call_count,2)
            self.assertEqual(obj.head_pub.publish.call_count,2)


if __name__=='__main__':unittest.main()
