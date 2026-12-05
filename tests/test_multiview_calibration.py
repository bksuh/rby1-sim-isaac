import sys,threading,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'final'),str(ROOT/'runtime/course/sim')]
import calibration_mv as cal
import kin
from astra_mv.identifier import MultiViewIdentifier, TrackState

class CalibrationContracts(unittest.TestCase):
    def test_pose_chain_matches_current_rig_all_six_cameras(self):
        q={n:.05 for n in kin.ROTARY}
        for cam in cal.CAMS:
            np.testing.assert_allclose(cal.camera_frames(cam,q,{})[0],kin.camera_pose(cam,q),atol=1e-12)

    def test_recover_injected_offsets_from_projected_fixture(self):
        rng=np.random.default_rng(42)
        q0=dict(kin.rig.HOME)
        bias={n:rng.uniform(-.007,.007) for n in kin.ROTARY}
        K=np.array([[600.,0,320],[0,600,240],[0,0,1]])
        samples=[]
        # Synthetic calibrated geometry, no dependence on the renderer or object poses.
        for i in range(8):
            q={n:q0.get(n,0)+rng.uniform(-.3,.3) for n in kin.ROTARY}
            for cam in cal.CAMS:
                T,_=cal.camera_frames(cam,q,bias)
                pc=np.column_stack((rng.uniform(-.15,.15,24),rng.uniform(-.12,.12,24),rng.uniform(.5,.9,24)))
                xyz=pc@T[:3,:3].T+T[:3,3]
                samples.append(dict(cam=cam,q=q,K=K,xyz=xyz,uv=kin.project(K,T,xyz)))
        recovered,report=cal.solve(samples)
        self.assertLess(report['after_px'],.01)
        self.assertLess(report['after_px'],report['before_px']/100)
        for cam in cal.CAMS:
            a=cal.camera_frames(cam,q,recovered)[0];b=cal.camera_frames(cam,q,bias)[0]
            np.testing.assert_allclose(a,b,atol=3e-5)

    def test_coverage_failure_not_accepted(self):
        with self.assertRaisesRegex(ValueError,'coverage'):cal.solve([])

class InventoryContracts(unittest.TestCase):
    def make_net(self):
        net=MultiViewIdentifier.__new__(MultiViewIdentifier)
        net._lock=threading.RLock();net.tracks={}
        return net

    def test_exact_elimination_deduces_fifth_without_fake_visual_vote(self):
        net=self.make_net()
        for i in range(5):
            t=TrackState(role='peg',centre=np.array([i*.1,0,.8]))
            if i<4:
                t.frozen_logp=np.full(5,-12.);t.frozen_logp[i]=0
            net.tracks[str(i)]=t
        rows=net.assignment()
        self.assertEqual(len({r['shape'] for r in rows.values()}),5)
        self.assertEqual(rows['4']['shape'],'dual')
        self.assertGreater(rows['4']['p'],.99)
        self.assertEqual(rows['4']['views'],0)
        self.assertIsNone(rows['4']['facing'])

    def test_move_preserves_identity_but_discards_old_facing(self):
        net=self.make_net();net.set_track('P1','peg',[0,0,.8])
        t=net.tracks['P1'];t.views=[(np.array([0,0,1]),.9,np.log([.9,.025,.025,.025,.025]),np.array([0,0,1]),'head')]
        before=t.logp().copy();net.set_track('P1','peg',[.2,0,.9])
        np.testing.assert_allclose(t.logp(),before)
        self.assertEqual(t.views,[])
        self.assertIsNone(net.assignment()['P1']['facing'])


class PegGeometryContracts(unittest.TestCase):
    def surface(self,z,sx=.072,sy=.054):
        x,y=np.meshgrid(np.linspace(-sx/2,sx/2,35),np.linspace(-sy/2,sy/2,30))
        return np.column_stack((x.ravel()+.4,y.ravel()-.2,np.full(x.size,z)))

    def test_inverted_peg_has_correct_axis_and_origin(self):
        from pose_geometry import fit_peg
        T,state,_=fit_peg(self.surface(.831),.780,[0,0,-1])
        self.assertEqual(state,'down')
        np.testing.assert_allclose(T[:3,2],[0,0,-1])
        self.assertAlmostEqual(T[2,3],.831)
        self.assertAlmostEqual(np.linalg.det(T[:3,:3]),1)

    def test_upright_peg_uses_plate_not_pin_for_orientation(self):
        from pose_geometry import fit_peg
        pts=np.vstack((self.surface(.801),self.surface(.831,.024,.024)))
        T,state,_=fit_peg(pts,.780,[0,0,1])
        self.assertEqual(state,'up');self.assertAlmostEqual(T[2,3],.780)
        self.assertGreater(abs(T[0,0]),.99)

    def test_snapshot_replaces_stale_held_and_lost_pose(self):
        import rviz_live
        from unittest.mock import patch
        from types import SimpleNamespace
        old={'ghost':np.eye(4)};current={'returned':np.eye(4)}
        bench=SimpleNamespace(names=[],arm=SimpleNamespace(get_joint_positions=lambda:np.empty((1,0))))
        with patch.object(rviz_live,'truth',return_value={}),patch.object(rviz_live,'write') as writer,patch.object(rviz_live,'EST_STATUS',return_value={'est':current,'labels':{}}),patch.object(rviz_live,'MV_STATUS',None):
            rviz_live.snapshot(bench,est=old)
        self.assertEqual(set(writer.call_args.kwargs['est']),{'returned'})

if __name__=='__main__':unittest.main()
