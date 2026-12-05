"""Run assembly with the course's fixed encoder offsets and optional calibration.

This promotes the noise adapter used in runs/calib_noise/noise_job.py into the
normal launcher. The physical simulator is unchanged. Only the articulation
read/command boundary seen by the bench policy is shifted, as observe/command
are in the course API. True offsets are saved for diagnostics, never sent to
calibration or perception.
"""
from contextlib import contextmanager
import hashlib
import importlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import astra_config
import job_control

FINAL = Path(__file__).resolve().parent


@contextmanager
def encoder_offsets(arm, bias):
    """Restore the exact previous methods, including on exceptions."""
    names = ('get_joint_positions','set_joint_positions','set_joint_position_targets')
    methods = {n:getattr(arm,n) for n in names}
    owned = {n:n in arm.__dict__ for n in names}
    signatures = {n:inspect.signature(methods[n]) for n in names}
    bias = np.asarray(bias,float)

    def selected(name, args, kwargs):
        bound = signatures[name].bind_partial(*args,**kwargs)
        indices = bound.arguments.get('joint_indices')
        return bias if indices is None else bias[np.asarray(indices,int)]

    def get(*args, **kwargs):
        q = np.asarray(methods[names[0]](*args,**kwargs)).copy()
        return q + selected(names[0],args,kwargs).astype(q.dtype)

    def setter(name):
        def set_positions(positions, *args, **kwargs):
            p = np.asarray(positions,np.float32)
            delta = selected(name,(positions,*args),kwargs).astype(p.dtype)
            return methods[name](p-delta,*args,**kwargs)
        return set_positions

    arm.get_joint_positions = get
    arm.set_joint_positions = setter(names[1])
    arm.set_joint_position_targets = setter(names[2])
    try:
        yield
    finally:
        for name in names:
            if owned[name]:
                setattr(arm,name,methods[name])
            else:
                delattr(arm,name)


def run(bench, job):
    from contextlib import ExitStack
    from omni.ext._impl.stat_cache import reset_stat_cache
    reset_stat_cache()
    importlib.invalidate_caches()
    import calibration_mv, motion_profile, dev_run, camera_preview
    importlib.reload(calibration_mv)
    importlib.reload(motion_profile)
    importlib.reload(camera_preview)
    camera_preview.install(bench,enabled=str(job.get('cam','0'))=='1')

    noise = str(job.get('noise','1')) != '0'
    calibrate = str(job.get('calibration','1' if noise else '0')) != '0'
    seed = int(job.get('seed',8))
    trial = Path(job.get('trial',str(astra_config.OUT/'trials'/f'seed{seed}_{time.time_ns()}')))
    trial.mkdir(parents=True,exist_ok=True)
    settings = {'seed':seed,'noise':'on' if noise else 'off','calibration':'on' if calibrate else 'off',
                'noise_model':'fixed encoder zero offsets per seed','trial':str(trial),'job_id':job.get('_job_id'),
                'pegs':bool(int(job.get('pegs',1))),
                'box':int(job.get('box',4)), 'side':int(job.get('side',2)),
                'cam':str(job.get('cam','0'))=='1', 'socket_axis':str(job.get('socket_axis','cnn')),
                'head_gaze':str(job.get('head_gaze','1'))!='0',
                'depth_backend':os.environ.get('RT758_DEPTH','fs'),
                'foreground_mask_backend':str(job.get('foreground_mask_backend','sam3')),
                'head_mask_backend':'sam3'}
    (trial/'settings.json').write_text(json.dumps(settings,indent=2))
    (trial/'code_sha256.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(FINAL.glob('*.py'))},indent=2))
    routes = trial/'place_routes.json'
    shutil.copyfile(FINAL/'canned/place_routes.json',routes)
    header = 'ASSEMBLY SETTINGS '+json.dumps(settings)
    if job_control.ACTIVE is not None:
        job_control.ACTIVE.add_log(trial/'job.log')
        job_control.record(header)
    else:
        job_control.append(trial/'job.log',header)
    reset0 = dev_run.reset
    wrapped = False
    # The policy's hardcoded test=True reset is overridden only inside this run.
    with ExitStack() as resources:
        def reset(b, reset_seed, only=None, test=False):
            nonlocal wrapped
            if wrapped:
                raise RuntimeError('A second scene reset inside one assembly job is unsupported')
            reset0(b,reset_seed,only,test=not noise)
            bias = np.asarray(b.bias,float)
            (trial/'true_bias.json').write_text(json.dumps(dict(zip(b.names,bias.tolist())),indent=2))
            if noise:
                resources.enter_context(encoder_offsets(b.arm,bias))
            wrapped = True
        dev_run.reset = reset
        try:
            spec = importlib.util.spec_from_file_location('encoder_socketflow',FINAL/'socketflow.py')
            policy = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(policy)
            job_control.check()
            report = policy.run(bench,{**job,'calibration':'1' if calibrate else '0','routes':str(routes),'_log_path':str(trial/'job.log')})
        except Exception:
            import traceback
            if job_control.ACTIVE is None:
                job_control.append(trial/'job.log',traceback.format_exc())
            raise
        finally:
            dev_run.reset = reset0
            resources.close()
            if wrapped:
                # Return the persistent simulator to physical-coordinate hold.
                bench.arm.set_joint_position_targets(bench.arm.get_joint_positions())
            # Diagnostics only: distinguish stale imported code from different
            # observations/contact timing without changing the policy.
            try:
                import loaded_code_audit
                importlib.reload(loaded_code_audit)
                check = loaded_code_audit.audit(trial, (policy,))
                job_control.record(f'LOADED CODE AUDIT: {check["checked"]} functions; '
                                   f'mismatches={check["mismatches"]}')
            except Exception as exc:
                job_control.record(f'LOADED CODE AUDIT unavailable: {exc!r}')
    return header+'\n'+str(report)
