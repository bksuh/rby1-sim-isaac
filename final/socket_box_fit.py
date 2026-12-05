"""Analytic Jacobian of the existing clipped box-distance fitting objective."""
import numpy as np


class BoxResidual:
    def __init__(self,points,half,height,table,centre,centre_weight):
        self.points=np.asarray(points,float)
        self.half=np.asarray(half,float)
        self.z=table+height/2
        self.centre=np.asarray(centre,float)
        self.weight=centre_weight
        self._x=None

    def evaluate(self,x):
        x=np.asarray(x,float)
        if self._x is not None and np.array_equal(x,self._x):return
        cx,cy,yaw=x;c,s=np.cos(yaw),np.sin(yaw)
        dx=self.points[:,0]-cx;dy=self.points[:,1]-cy
        local=np.column_stack((dx*c+dy*s,-dx*s+dy*c,self.points[:,2]-self.z))
        q=np.abs(local)-self.half
        outside=np.maximum(q,0.)
        length=np.linalg.norm(outside,axis=1)
        distance=length+np.minimum(q.max(axis=1),0.)
        self._residual=np.r_[np.clip(np.abs(distance),0.,.008),self.weight*(x[:2]-self.centre)]
        grad=np.zeros_like(local)
        out=length>0
        grad[out]=outside[out]/length[out,None]
        inside=np.flatnonzero(~out)
        grad[inside,np.argmax(q[inside],axis=1)]=1.
        grad*=np.sign(local)*np.sign(distance[:,None])
        grad[np.abs(distance)>=.008]=0.
        gx,gy=grad[:,0],grad[:,1]
        jac=np.column_stack((-c*gx+s*gy,-s*gx-c*gy,local[:,1]*gx-local[:,0]*gy))
        self._jacobian=np.vstack((jac,[self.weight,0.,0.],[0.,self.weight,0.]))
        self._x=x.copy()

    def residual(self,x):self.evaluate(x);return self._residual.copy()
    def jacobian(self,x):self.evaluate(x);return self._jacobian.copy()
