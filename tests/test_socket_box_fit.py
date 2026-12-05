import os,sys,unittest
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.optimize._numdiff import approx_derivative
ROOT=Path.cwd() if os.environ.get('ASTRA_STAGED_FINAL') else Path(__file__).resolve().parents[1]
sys.path[:0]=[os.environ.get('ASTRA_STAGED_FINAL',str(ROOT/'final'))]
from socket_box_fit import BoxResidual


def original(points,half,z,centre,weight,x):
    cx,cy,yaw=x;c,s=np.cos(yaw),np.sin(yaw)
    R=np.array([[c,-s,0],[s,c,0],[0,0,1.]])
    q=np.abs((points-[cx,cy,z])@R)-half
    d=np.linalg.norm(np.maximum(q,0.),axis=1)+np.minimum(q.max(axis=1),0.)
    return np.r_[np.clip(np.abs(d),0.,.008),weight*(np.array([cx,cy])-centre)]


class AnalyticBoxFit(unittest.TestCase):
    def test_residual_and_jacobian_match_original_objective(self):
        rng=np.random.default_rng(918273)
        for height,half in [(.039,(.042,.033,.0195)),(.066,(.042,.0195,.033)),(.084,(.033,.0195,.042))]:
            p=rng.uniform(-.06,.06,(1200,3))+[.4,.2,.780+height/2]
            weight=.15*np.sqrt(len(p));centre=np.array([.4,.2]);x=np.array([.402,.203,.7])
            fit=BoxResidual(p,half,height,.780,centre,weight)
            ref=lambda v:original(p,half,.780+height/2,centre,weight,v)
            np.testing.assert_allclose(fit.residual(x),ref(x),atol=1e-14)
            np.testing.assert_allclose(fit.jacobian(x),approx_derivative(ref,x,method='3-point',abs_step=1e-8),rtol=1e-5,atol=1e-6)

    def test_optimizer_mutation_does_not_corrupt_cached_arrays(self):
        p=np.array([[.42,.2,.81],[.4,.23,.80]]);fit=BoxResidual(p,[.042,.033,.0195],.039,.780,[.4,.2],1.)
        x=np.array([.4,.2,.1]);before=fit.residual(x);fit.residual(x)[:]=0.;fit.jacobian(x)[:]=99.
        np.testing.assert_array_equal(fit.residual(x),before)
        self.assertLess(abs(fit.jacobian(x)).max(),10.)

if __name__=='__main__':unittest.main()
