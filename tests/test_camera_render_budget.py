import sys,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'final'))
from camera_render_budget import RenderBudget

class CameraRenderBudgetTests(unittest.TestCase):
    def setUp(self):
        self.textures={n:Mock() for s in ('head','left','right') for n in (s,s+'_r')}
        self.bench=SimpleNamespace(cameras={n:SimpleNamespace(_render_product=SimpleNamespace(hydra_texture=t)) for n,t in self.textures.items()})
    def test_head_keeps_running_and_exception_restores_wrist_then_all_cameras(self):
        with RenderBudget(self.bench) as budget:
            budget.set_pairs(('head',))
            for n in ('head','head_r'):self.textures[n].set_updates_enabled.assert_not_called()
            with self.assertRaisesRegex(RuntimeError,'scan failed'):
                with budget.require('left'):
                    self.assertEqual(budget.active,{'head','head_r','left','left_r'})
                    self.textures['left'].set_updates_enabled.assert_called_with(True)
                    raise RuntimeError('scan failed')
            self.assertEqual(budget.active,{'head','head_r'})
            self.textures['left'].set_updates_enabled.assert_called_with(False)
        self.assertEqual(budget.active,set(self.textures))
        for n in ('left','left_r','right','right_r'):self.textures[n].set_updates_enabled.assert_called_with(True)
    def test_opt_in_live_cameras_never_disable_products(self):
        with RenderBudget(self.bench,enabled=False) as budget:
            budget.set_pairs(('head',))
            with budget.require('left'):pass
        for texture in self.textures.values():texture.set_updates_enabled.assert_not_called()
    def test_multiview_background_retains_every_requested_pair(self):
        with RenderBudget(self.bench) as budget:
            budget.set_pairs(('head','right'))
            self.assertEqual(budget.active,{'head','head_r','right','right_r'})
            with budget.require('left'):
                with budget.require('right'):self.assertEqual(budget.active,set(self.textures))
            self.assertNotIn('left',budget.active)
            budget.restore();self.assertEqual(budget.active,set(self.textures))
    def test_missing_api_fails_open_without_disabling_any_camera(self):
        self.bench.cameras['left']=SimpleNamespace()
        logs=[]
        with RenderBudget(self.bench,log=logs) as budget:budget.set_pairs(('head',))
        self.assertFalse(budget.enabled);self.assertTrue(logs)
        for texture in self.textures.values():texture.set_updates_enabled.assert_not_called()
    def test_toggle_failure_restores_already_disabled_pair_and_falls_back(self):
        self.textures['left_r'].set_updates_enabled.side_effect=[RuntimeError('texture busy'),None]
        logs=[]
        with RenderBudget(self.bench,log=logs) as budget:
            budget.set_pairs(('head',))
            self.assertFalse(budget.enabled)
            self.assertEqual(budget.active,set(self.textures))
            self.textures['left'].set_updates_enabled.assert_called_with(True)
        self.assertIn('restored all cameras',logs[-1])

    def test_unknown_camera_does_not_partially_change_products(self):
        with RenderBudget(self.bench) as budget:
            with self.assertRaises(ValueError):budget.set_pairs(('missing',))
        for texture in self.textures.values():texture.set_updates_enabled.assert_not_called()
if __name__=='__main__':unittest.main()
