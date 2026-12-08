import json
import sys
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import session


class RVizSession(unittest.TestCase):
    def test_marker_refresh_keeps_gui_sim_and_live_joint_publisher(self):
        with tempfile.TemporaryDirectory() as directory:
            state=Path(directory)/'session.json'
            original={'sim':{'pid':17},'rviz':{'pid':23},'rviz_live':{'pid':24},'rviz_cameras':{'pid':25}}
            state.write_text(json.dumps(original))
            with patch.object(session,'STATE',state),patch.object(session,'alive',return_value=True), \
                 patch.object(Path,'glob',return_value=[]),patch.object(session.os,'killpg') as kill, \
                 patch.object(session,'spawn',side_effect=[{'pid':26},{'pid':27}]) as spawn:
                session.refresh_rviz()
            self.assertEqual([c.args[0] for c in kill.call_args_list],[24,25])
            updated=json.loads(state.read_text())
            self.assertEqual(updated['sim'],original['sim']);self.assertEqual(updated['rviz'],original['rviz'])
            camera=spawn.call_args_list[1].args
            self.assertEqual(camera[1]['RT758_LIVE_Q'],'1')
            self.assertEqual(camera[0][-1],'stereo.json')

    def test_run_commands_select_noise_and_calibration_explicitly(self):
        args=SimpleNamespace(action='run',seed=5,timeout=0,noise='on',calibration=None,scan_only=False)
        cmd=session.job_command(args)
        self.assertEqual(Path(cmd[2]).name,'encoder_job.py')
        self.assertIn('noise=1',cmd);self.assertIn('calibration=1',cmd)
        self.assertIn('pegs=1',cmd)
        self.assertIn('box=0',cmd);self.assertIn('side=0',cmd)
        self.assertIn('cam=0',cmd)
        self.assertIn('socket_axis=cnn',cmd)
        self.assertIn('head_gaze=1',cmd)
        self.assertIn('head_fs_iters=8',cmd)
        args.head_fs_iters=32
        self.assertIn('head_fs_iters=32',session.job_command(args))
        args.head_gaze=False
        self.assertIn('head_gaze=0',session.job_command(args))
        args.socket_axis='depth'
        self.assertIn('socket_axis=depth',session.job_command(args))
        self.assertEqual(cmd[cmd.index('--seed')+1],'5')
        args.noise='off';cmd=session.job_command(args)
        self.assertIn('noise=0',cmd);self.assertIn('calibration=0',cmd)
        args.noise='on';args.calibration='off';args.scan_only=True;cmd=session.job_command(args)
        self.assertIn('noise=1',cmd);self.assertIn('calibration=0',cmd);self.assertIn('scan_only=1',cmd)
        args.pegs=False
        self.assertIn('pegs=0',session.job_command(args))
        args.box=0;args.side=0
        cmd=session.job_command(args)
        self.assertIn('box=0',cmd);self.assertIn('side=0',cmd)
        args.box=1;args.side=3
        cmd=session.job_command(args)
        self.assertIn('box=1',cmd);self.assertIn('side=3',cmd)
        args.cam=True
        self.assertIn('cam=1',session.job_command(args))

    def test_gui_restart_preserves_simulator_and_ready_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);state=root/'session.json';sim={'pid':17,'start':'s'}
            state.write_text(json.dumps({'sim':sim,'rviz':{'pid':23}}));(root/'ready.json').write_text('ready')
            with patch.object(session,'STATE',state),patch.object(session.config,'OUT',root), \
                 patch.object(session,'alive',return_value=False),patch.object(session,'start_rviz') as start:
                session.restart_rviz();start.assert_called_once()
            self.assertEqual(json.loads(state.read_text()),{'sim':sim})
            self.assertEqual((root/'ready.json').read_text(),'ready')

    def test_restore_gui_preserves_running_simulator_and_ready(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = root / 'session.json'
            original_sim = {'pid': 17, 'start': '123', 'argv': ['sim']}
            state.write_text(json.dumps({'sim': original_sim, 'rviz': {'pid': 1}}))
            (root / 'ready.json').write_text('ready')
            with patch.object(session, 'STATE', state), patch.object(session.config, 'OUT', root), \
                 patch.object(session, 'alive', side_effect=lambda e: e.get('pid') == 17), \
                 patch.object(session, 'spawn', return_value={'pid': 23, 'start': '456'}) as spawn:
                session.start_rviz()
                self.assertEqual(spawn.call_count, 1)
                self.assertEqual(spawn.call_args.args[2], 'rviz')
            self.assertEqual(json.loads(state.read_text())['sim'], original_sim)
            self.assertEqual((root / 'ready.json').read_text(), 'ready')

    def test_start_repairs_missing_gui_when_sim_is_running(self):
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory) / 'session.json'
            state.write_text(json.dumps({'sim': {'pid': 17}, 'rviz': {'pid': 1}}))
            with patch.object(session, 'STATE', state), \
                 patch.object(session, 'alive', side_effect=lambda e: e.get('pid') == 17), \
                 patch.object(session, 'start_rviz') as repair, patch.object(session, 'spawn') as spawn:
                session.start()
                repair.assert_called_once()
                spawn.assert_not_called()

    def test_start_rviz_does_not_duplicate_live_gui(self):
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory) / 'session.json'
            state.write_text(json.dumps({'rviz': {'pid': 23}}))
            with patch.object(session, 'STATE', state), \
                 patch.object(session, 'alive', return_value=True), patch.object(session, 'spawn') as spawn:
                session.start_rviz()
                spawn.assert_not_called()

    def test_start_simulator_reuses_existing_rviz(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = root / 'session.json'
            state.write_text(json.dumps({'rviz': {'pid': 23}}))
            with patch.object(session, 'STATE', state), patch.object(session.config, 'OUT', root), \
                 patch.object(session, 'alive', side_effect=lambda e: e.get('pid') == 23), \
                 patch.object(session, 'spawn', return_value={'pid': 17}) as spawn:
                session.start()
                self.assertEqual(spawn.call_count, 1)
                self.assertEqual(spawn.call_args.args[2], 'sim')
            self.assertEqual(json.loads(state.read_text())['rviz']['pid'], 23)


if __name__ == '__main__':
    unittest.main()
