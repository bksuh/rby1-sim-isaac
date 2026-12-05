"""Scope actual arm motor speed caps to socket planning and command playback."""
import numpy as np
import motion_profile

class SocketVelocityLimits:
    def __init__(self,bench,planner,log):
        self.bench,self.planner,self.log=bench,planner,log
        self.active=False

    def __enter__(self):
        values=np.asarray(self.bench.arm.get_joint_max_velocities(),float).ravel()
        if len(values)!=len(self.bench.names):
            raise ValueError('Articulation speed limits do not match joint names')
        caps={n:float(v) for n,v in zip(self.bench.names,values) if '_arm_' in n}
        if len(caps)!=14:
            raise ValueError('Expected physical speed caps for both seven-joint arms')
        self.local_before=motion_profile.set_joint_velocity_caps(caps)
        try:
            self.remote_before=self.planner('set_joint_velocity_caps',caps)
        except Exception:
            motion_profile.set_joint_velocity_caps(self.local_before)
            raise
        self.active=True
        limited={n:round(v,4) for n,v in caps.items() if v<motion_profile.ARM_V}
        self.log.append(f'SOCKET ACTUATOR CAPS: nominal {motion_profile.ARM_V:g} rad/s / {motion_profile.ARM_A:g} rad/s²; actual lower motor speeds {limited}; physical settings unchanged')
        return self

    def close(self):
        if self.active:
            self.active=False
            motion_profile.set_joint_velocity_caps(self.local_before)
            self.planner('set_joint_velocity_caps',self.remote_before)

    def __exit__(self,*exc):
        self.close()
