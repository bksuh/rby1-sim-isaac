"""Bench script: the socket phase on the full ten-part table, as the seed lays it. Scan (truth poses for now); face-up sockets go straight into the bin's
left slots by the left arm; when two are not in yet, a face-down socket is passed to the right arm in front of the chest (frontal handover) and set in a
right slot. Picks open the fingers only a little wider than the block and check the way down against the neighbours. Pegs are not touched.
  python3 final/dev_job.py final/socketflow.py --bench --arg seed=1"""
import importlib
import collections
importlib.invalidate_caches()
import json
import os
import pathlib
import time

import numpy as np
import astra_config
import fp_bridge
import mv_client
import calibration_mv
from pose_geometry import fit_peg

class ChangedTurnoverPose(RuntimeError):
    """The live observation changed before closure; rebuild the whole tilt plan."""


OUT = str(astra_config.OUT)


def run(bench, job):
    from contextlib import ExitStack
    with ExitStack() as resources:
        return _run(bench, job, resources)


def _run(bench, job, resources):
    importlib.invalidate_caches()
    import benchkit
    import curobo_client
    import dev_run
    import grasp
    import ik
    import motion_client
    import robot as RB
    import rviz_live
    import skills
    import bin_slots
    import placement_prefetch
    import placement_targets
    import placement_release
    import socket_priority
    importlib.reload(bin_slots)
    importlib.reload(placement_prefetch)
    importlib.reload(placement_targets)
    importlib.reload(placement_release)
    importlib.reload(socket_priority)
    for m in (benchkit, curobo_client, grasp, ik, motion_client, rviz_live, skills, fp_bridge):
        importlib.reload(m)
    from layout import TABLE
    from scipy.spatial.transform import Rotation as R
    inv = np.linalg.inv
    seed = int(job.get("seed", 1))
    socket_axis = str(job.get('socket_axis','cnn'))
    if socket_axis not in ('cnn','depth'):
        raise ValueError('socket_axis must be cnn or depth')
    box_limit, side_limit = int(job.get('box',4)), int(job.get('side',2))
    if not (0 <= box_limit <= 5 and 0 <= side_limit <= 5):
        raise ValueError('box and side must be integers from 0 to 5')
    # restore() itself advances 120 settling steps. Its HOME fingers can
    # intersect newly spawned parts, so use the existing SCAN posture for the
    # reset's first physics step, not only for later model waits. Restore the
    # nominal home array immediately; encoder/calibration semantics stay local.
    names = list(bench.names)
    HEAD = {k:v for k,v in RB.SCAN.items() if k.startswith('head')}
    full = np.array([{**RB.WORK,**RB.SCAN,**HEAD}.get(n,bench.home[k])
                     for k,n in enumerate(names)],np.float32)[None]
    nominal_home = bench.home
    try:
        bench.home = full[0].copy()
        dev_run.reset(bench, seed, test=True)
    finally:
        bench.home = nominal_home
    # The encoder adapter is installed by reset; command the same start through
    # that boundary before warmup and subsequent calibration observations.
    bench.arm.set_joint_positions(full)
    bench.arm.set_joint_position_targets(full)
    import job_control
    out = job_control.ProgressLog(job.get('_log_path'))
    kit = benchkit.Kit(bench, out)
    resources.callback(kit.save_compute_profile)
    if ik._pin is None and str(job.get('native_ik','1')) != '0':
        ik.REMOTE_SOLVER = kit.solve_ik
        resources.callback(setattr, ik, 'REMOTE_SOLVER', None)
        out.append('SOCKET IK: native planner process; NumPy convergence rules preserved')
    kit.limit_based_timing = True  # sockets and pegs: no arbitrary movement-duration floors
    kit.socket_phase = True       # all socket arm motion uses the normal finite caps, even while loaded
    import actuator_limits
    importlib.reload(actuator_limits)
    actuator_scope = resources.enter_context(actuator_limits.SocketVelocityLimits(
        bench,motion_client.call,out))
    out.append(f"SOCKET MOTION: arm {benchkit.profile.ARM_V:g} rad/s, {benchkit.profile.ARM_A:g} rad/s^2 (empty and loaded)")
    if str(job.get('finger_trace','1')) != '0':
        import finger_trace
        importlib.reload(finger_trace)
        trace_path = (pathlib.Path(job['_log_path']).with_name('finger_trace.jsonl') if job.get('_log_path') else
                      (job_control.ACTIVE.folder/'finger_trace.jsonl' if job_control.ACTIVE else
                       pathlib.Path(OUT)/f'finger_trace_seed{seed}_{time.time_ns()}.jsonl'))
        kit.finger_trace = resources.enter_context(finger_trace.FingerTrace(kit,trace_path))
    TICK_TAG = ['sockets']                                             # diagnostics: robot time (sim ticks) by the socketflow line that spent it
    TICKS_BY = collections.Counter()
    if str(job.get('tick_profile', '1')) != '0':
        import sys as _sys
        _adv_orig, _adv_owned = bench.advance, 'advance' in bench.__dict__

        def _adv_prof(frames, *a_, **k_):
            f_, kb_, sf_ = _sys._getframe(1), None, None
            while f_ is not None:
                fn_ = f_.f_code.co_filename
                if kb_ is None and not fn_.endswith('socketflow.py') and f_.f_code.co_name not in ('advance', '_adv_prof'):
                    kb_ = f"{pathlib.Path(fn_).stem}.{f_.f_code.co_name}"
                if fn_.endswith('socketflow.py'):
                    sf_ = f"{f_.f_code.co_name}:{f_.f_lineno}"
                    break
                f_ = f_.f_back
            TICKS_BY[(TICK_TAG[0], sf_, kb_)] += frames
            return _adv_orig(frames, *a_, **k_)
        bench.advance = _adv_prof

        def _adv_restore():
            if _adv_owned:
                bench.advance = _adv_orig
            else:
                bench.__dict__.pop('advance', None)
        resources.callback(_adv_restore)

    def tick_report(tag, top=22):
        rows_ = sorted(((k_, v_) for k_, v_ in TICKS_BY.items() if k_[0] == tag), key=lambda kv: -kv[1])
        tot_ = sum(v_ for _, v_ in rows_) / 120
        out.append(f"TICK PROFILE [{tag}]: {tot_:.1f} s robot; " + "; ".join(f"{k_[1]} {k_[2]} {v_ / 120:.1f}" for k_, v_ in rows_[:top]))
    calibration_mv.reset()
    rviz_live.write(targets={}, stations={}, placement={})             # nothing left over from earlier benches in RViz
    PEGTEST = int(job.get("pegtest", 0))                               # peg tests: four sockets set straight into the bin slots (no socket phase)
    BIN_SET = []
    if PEGTEST:
        from isaacsim.core.prims import RigidPrim
        rng_ = np.random.default_rng(seed)
        import shape as shape_mod_
        shapes_ = list(job["bin"].split(",")) if "bin" in job else list(rng_.permutation(shape_mod_.SHAPES)[:4])
        for (k_, xy_), sh_ in zip(skills.SLOTS.items(), rng_.permutation(shapes_)):
            v_ = RigidPrim(f"/World/Parts/{sh_}_socket")
            v_.initialize()
            yaw_ = float(rng_.choice([0.0, np.pi]))
            v_.set_world_poses(np.array([[xy_[0], xy_[1], skills.BIN_FLOOR + 0.001]], np.float32),
                               np.array([R.from_euler("z", yaw_).as_quat()[[3, 0, 1, 2]]], np.float32))
            v_.set_velocities(np.zeros((1, 6), np.float32))
            T_b = np.eye(4)
            T_b[:3, :3] = R.from_euler("z", yaw_).as_matrix()
            T_b[:3, 3] = [xy_[0], xy_[1], skills.BIN_FLOOR]
            BIN_SET.append(T_b)                                        # where the robot "put" them (known); which is which is read by the bin look
        bench.advance(60)
        out.append("peg test: four sockets set straight into the bin slots")
    import stereo_client
    importlib.reload(stereo_client)
    import stereo_view
    importlib.reload(stereo_view)
    import sam_client as sam_client_
    importlib.reload(sam_client_)
    importlib.reload(mv_client)
    import stereo_pose
    importlib.reload(stereo_pose)
    import part_net as part_net_
    importlib.reload(part_net_)                                        # peg_mask is newer than what the simulator first loaded                                      # classify(..., model) is newer than what the simulator first loaded
    from rig import STEREO
    stereo_client.start()

    import itertools
    import cv2
    import sam_client
    import scan
    import shape as shape_mod
    import stereo6d
    sam_client.start()
    if not PEGTEST and not int(job.get('scan_only',0)):
        kit.wait(lambda: sam_client.instances(np.zeros((8,8,3),np.uint8),prompts=(),backend='sam3'))
    GT = kit.true_T                                                    # the simulator's truth: ONLY to log how far the estimates are off
    import axis_audit
    importlib.reload(axis_audit)
    axis_path = (pathlib.Path(job['_log_path']).with_name('axis_audit.jsonl') if job.get('_log_path') else
                 (job_control.ACTIVE.folder/'axis_audit.jsonl' if job_control.ACTIVE else
                  pathlib.Path(OUT)/f'axis_audit_seed{seed}_{time.time_ns()}.jsonl'))
    def diagnostic_physical_joints():
        raw=type(bench.arm).get_joint_positions(bench.arm)  # display/GT only, bypass the encoder adapter
        return dict(zip(bench.names,map(float,raw[0])))
    axis_log = axis_audit.AxisAudit(axis_path,out,seed,job.get('_job_id'),rviz_live.truth,diagnostic_physical_joints)
    resources.callback(axis_log.close)
    if job_control.ACTIVE and axis_path.parent != job_control.ACTIVE.folder:
        link = job_control.ACTIVE.folder/'axis_audit.jsonl'
        if not link.exists():
            link.symlink_to(axis_path.resolve())
    out.append(f'AXIS AUDIT: {axis_path} (signed +Z, GT diagnostics only)')
    out.append(f'SOCKET AXIS: {socket_axis} (depth still fits position, size and resting orientation)')
    EST, HOLD, PLACED = {}, {}, set()
    placement_previews = {}
    pending_drop = {}  # estimated release XY, identity association only
    initial_head_ready = [False]
    head_fs_iters = int(job.get("head_fs_iters", 8))
    if head_fs_iters not in (8,16,32):
        raise ValueError("head_fs_iters must be 8, 16 or 32")
    out.append(f"SOCKET HEAD DEPTH: FS {head_fs_iters} iterations; wrist/peg default 32")
    import socket_retry
    importlib.reload(socket_retry)
    retries = socket_retry.DeferredRetries()
    observed_at = {}
    head_watch = None

    def remember_observations(updates):
        for update in updates:
            name=update['name']
            observed_at[name]=max(observed_at.get(name,float('-inf')),update['time'])

    def head_checkpoint():
        if head_watch is not None:
            updates = head_watch.checkpoint()
            remember_observations(updates)
            if updates:
                mv_client.bind_estimates(EST, HOLD)
            return updates
        return []

    def head_touch(*names):
        mv_client.invalidate_pose(n for n in names if n.endswith('_socket'))
        if head_watch is not None:
            head_watch.touch(*names)

    def head_consume(*names):
        if head_watch is not None:
            updates = head_watch.consume(names)
            remember_observations(updates)
            if updates:
                mv_client.bind_estimates(EST,HOLD)
            return updates
        return []
    def defer_socket_retry(name, reason):
        queued=retries.defer(name,time.monotonic())
        head_touch(name)  # invalidate observations captured before release
        head_checkpoint()
        out.append(f'SOCKET RETRY {"DEFER" if queued else "EXHAUSTED"} {name}: {reason}; '
                   + ('other sockets first, then a post-failure pose' if queued else 'no further grasp attempts'))

    kit.loaded_sides = lambda: {value[0] for value in HOLD.values() if value is not None}
    kit.wait(mv_client.reset)
    rviz_live.MV_STATUS = lambda: mv_client.hud(HOLD)
    CONSUMED = set()
    OPEN_CONF = {}                                                     # side/standing opening confidence: 1 = direct view, 0 = part_net guess
    LAST_TILT = [None]
    LAST_DROP = []                                                     # xy where the last flip_drop dropped a socket (kept in wrist_over framing)
    AIM = []                                                           # the table point the head camera is kept centred on
    LAST_CAM = []                                                      # the head camera of the last look (K, pose, w, h): free spots must be in its view

    def in_view(xy, margin=80):
        if not LAST_CAM:
            return True
        K_, Tc_, w_i, h_i = LAST_CAM
        pc = inv(Tc_) @ np.array([xy[0], xy[1], TABLE + 0.04, 1.0])
        if pc[2] <= 0.05:
            return False
        u_, v_ = K_[0, 0] * pc[0] / pc[2] + K_[0, 2], K_[1, 1] * pc[1] / pc[2] + K_[1, 2]
        return margin < u_ < w_i - margin and margin < v_ < h_i - margin                                                 # the hand that tipped the last socket over (moved out of the view for the next look)                                                 # parts as perceived (head stereo + CAD fit); parts in a hand: (hand, pose in the hand)
    FAR = np.eye(4)
    FAR[:3, 3] = (5.0, 5.0, -5.0)

    def rest_of(T):
        z = T[2, 2]
        if z > 0.9:
            return "up"
        if z < -0.9:
            return "down"
        return "side" if abs(T[2, :3] @ np.array([0.084, 0.066, 0.039])) / 2 < 0.04 else "standing"

    def match_gt(xy, kind="socket"):
        """(real name, true pose, xy distance mm) of the nearest real part of that kind: evaluation only, names ignored."""
        d_, m_ = min((np.hypot(*(GT(m)[:2, 3] - xy)), m) for m in kit.PARTS if m.endswith("_" + kind))
        return m_, GT(m_), d_ * 1000

    def holding(side, width):
        fa_, fb_ = RB.FINGERS[side]
        qn_ = kit.q_now()
        f_ = (abs(qn_[fa_]), abs(qn_[fb_]))
        return grasp.gap_holds(f_,width)

    def finger_centre(side):
        """Where the part between the fingers sits along the closing axis (hand x), from where each finger stopped [m]."""
        fa_, fb_ = RB.FINGERS[side]
        qn_ = kit.q_now()
        return grasp.finger_center((qn_[fa_],qn_[fb_]))

    def centre_socket(side, name, held, width, mid=None):
        """Keep existing references to held in sync: placement, handover, boxes. `mid`: the grip section's height in the part frame (pegs: plate middle)."""
        qm_ = kit.q_now()
        fingers_ = [qm_[n_] for n_ in RB.FINGERS[side]]
        if not grasp.gap_holds(fingers_,width):
            return held
        corrected_ = grasp.recenter_held(held,fingers_,grasp.MID['socket'] if mid is None else mid)
        delta_ = float(corrected_[0,3]-held[0,3])
        held[:] = corrected_
        if abs(delta_) > .0005:
            out.append(f'   GRIP CENTRE {name} in {side}: hand x {delta_*1000:+.1f} mm correction, '
                       f'jaw centre {grasp.finger_center(fingers_)*1000:+.1f} mm, gap {sum(abs(v_) for v_ in fingers_)*1000:.1f} mm')
        return held

    def est_T(n):
        if n in HOLD:
            s_, h_ = HOLD[n]
            return ik.ee_pose(s_, kit.q_now()) @ h_
        return EST.get(n, FAR)
    kit.true_T = est_T                                                 # every planning step reads the estimates from here on

    def grasp_audit(event, side, name, target=None, plan_estimate=None):
        """Output-only grasp diagnostics; results never feed back into control."""
        path = os.environ.get('RT758_POSE_AUDIT')
        try:
            path = path.replace('poses.jsonl','grasps.jsonl') if path else str(axis_path.with_name('grasps.jsonl'))
            record = {'event':event, 'side':side, 'name':name, 'wall':time.time(),
                'ticks':bench.ticks, 'estimate':est_T(name), 'plan_estimate':plan_estimate,
                'truth':rviz_live.truth(), 'ee':ik.ee_pose(side, kit.q_now()), 'target':target,
                'fingers':{f:kit.q_now()[f] for f in RB.FINGERS[side]}}
            with open(path,'a') as f:
                f.write(json.dumps(record, default=lambda x:np.asarray(x).tolist())+'\n')
        except Exception as exc:
            out.append(f'GRASP AUDIT error (diagnostics only): {exc!r}')

    def peg_audit(event, n=None, side=None, **extra):
        """Diagnostics only (never read back by the policy): every part's estimate and ground truth at a peg-phase step."""
        if event in ('result_in', 'result_jam'):
            out.append(f"   PEG IN {n} at {(bench.ticks - t0) / 120:.1f} s robot, {time.time() - wall0:.1f} s wall (sockets + pegs)")
        try:
            rec = {'event': event, 'name': n, 'side': side, 'wall': time.time(), 'ticks': bench.ticks,
                   'est': {m: est_T(m) for m in kit.PARTS if m in EST or m in HOLD}, 'truth': rviz_live.truth(),
                   'ee': ik.ee_pose(side, kit.q_now()) if side else None, 'held': HOLD[n][1] if n in HOLD else None,
                   'fingers': {f: kit.q_now()[f] for f in RB.FINGERS[side]} if side else None, **extra}
            with open(axis_path.with_name('peg_audit.jsonl'), 'a') as f:
                f.write(json.dumps(rec, default=lambda x: np.asarray(x).tolist()) + '\n')
        except Exception as exc:                                       # noqa: BLE001
            out.append(f'PEG AUDIT error (diagnostics only): {exc!r}')

    def live_estimates():
        # Recompute held transforms and remove lost objects on EVERY snapshot.
        poses = {n: est_T(n) for n in set(EST) | set(HOLD)}
        labels = {}
        for n, T in poses.items():
            xyz = ','.join(str(int(round(x*1000))) for x in T[:3,3])
            angles = ','.join(str(int(round(a))) for a in R.from_matrix(T[:3,:3]).as_euler('xyz',degrees=True))
            source = 'held prediction' if n in HOLD else 'last estimate'
            labels[n] = f"{n}|({xyz})mm|rpy({angles})|{source}"
        return {'est': poses, 'labels': labels,
                'head_gaze':{'enabled':False} if kit.head_gaze is None else dict(kit.head_gaze.status),
                'head_observer':{'enabled':False} if head_watch is None else dict(head_watch.status)}
    rviz_live.EST_STATUS = live_estimates


    def wrist_over(cam, pts_xy=None):
        """The `cam` hand's wrist stereo looking straight down over the given points (default: the sockets on the table), all in the picture, the other hand
        out of the way if it is over that half. FK + the bracket transform: the camera pose wanted -> the ee pose -> IK. True if it got there."""
        nonlocal q
        from rig import MOUNTS
        side = cam
        socks_ = [EST[n][:2, 3] for n in EST if n.endswith("_socket") and n not in HOLD and n not in PLACED] if pts_xy is None else list(pts_xy)
        P_ = np.array(socks_) if socks_ else np.array([[0.45, 0.20]])
        c_ = (P_.min(axis=0) + P_.max(axis=0)) / 2
        ext_ = (P_.max(axis=0) - P_.min(axis=0)) / 2 + 0.07            # half extents, a part's size round each
        Kw = np.asarray(bench.cameras[cam].get_intrinsics_matrix(), float)
        h_ = float(np.clip(max(ext_[1] * Kw[0, 0] / 320, ext_[0] * Kw[1, 1] / 240) * 1.15 + 0.06, 0.28, 0.60))   # image x along base y (the wider spread)
        kit.obstacles([])
        o_ = "right" if side == "left" else "left"
        goal_o = {k: RB.WORK[k] for k in kit.ARM[o_]}                  # the other hand home (out of the picture)
        tries_ = [int(job.get("wrist_tries", 6))]                      # path attempts: each failed one costs ~1-2 s (hands lifted out of part margins first)
        for dh_ in (0.0, 0.06, -0.04, 0.12):
            for xs_ in ((0, -1.0, 0), (0, 1.0, 0)):
                for roll_ in (0.0, 0.35, -0.35):
                    xc = np.array([np.sin(roll_), np.cos(roll_) * xs_[1], 0.0])
                    zc = np.array([0, 0, -1.0])
                    Tc = np.eye(4)
                    Tc[:3, :3] = np.column_stack([xc, np.cross(zc, xc), zc])
                    Tc[:3, 3] = [c_[0], c_[1], TABLE + h_ + dh_]
                    E_ = Tc @ inv(MOUNTS[cam])
                    sol_ = ik.solve(side, E_, {**q, **{k: RB.WORK[k] for k in kit.ARM[side]}}, iters=150)
                    if sol_ is None:
                        continue
                    for goal_o_ in (goal_o, {}):                       # the other hand home, else left where it is (its home may be blocked)
                        if tries_[0] <= 0:
                            out.append(f"      (no {cam} wrist pose over the sockets after {int(job.get('wrist_tries', 6))} path attempts)")
                            return False
                        tries_[0] -= 1
                        q2_, ok_ = kit.go(q, {**{k: sol_[k] for k in kit.ARM[side]}, **goal_o_}, {})
                        if ok_:
                            q = q2_
                            return True
        out.append(f"      (no {cam} wrist pose over the sockets at {np.round(c_, 3)}, {h_:.2f} m up)")
        return False

    camera_budget = None

    def look(why, clear=None, cam="head"):
        from contextlib import nullcontext
        with camera_budget.require(cam) if camera_budget is not None else nullcontext():
            return _look_with_gaze(why,clear,cam)

    def _look_with_gaze(why, clear=None, cam="head"):
        nonlocal q
        gaze=kit.head_gaze
        if gaze is None:
            return _look(why,clear,cam)
        # Explicit foreground scans own the head briefly; resume from measured
        # joints afterwards, never from the old planned head angle.
        with gaze.pause():
            measured=kit.q_now()
            q.update({n:measured[n] for n in ('head_0','head_1')})
            return _look(why,clear,cam)

    def _look(why, clear=None, cam="head"):
        """Head stereo look, no CAD fitting: FoundationStereo depth (published to RViz), SAM masks, and from each mask's points the part's pose
        directly: top height -> how it lies (39 mm flat, 66 mm on its side, 84 mm standing), the top face's min-area rectangle -> centre and yaw,
        a hole in a flat top -> opening up (else down); a side opening from the dark hole in the image. Names are only labels kept from look to look
        (which socket is which is read in the bin later). Parts in a hand are left alone."""
        nonlocal q
        t_ = time.time()
        kit.note = f"stereo: {why}: arms out of the view"            # both hands out wide and high (the scan posture): nothing hides the table
        if cam != "head" and (HOLD or not wrist_over(cam)):
            cam = "head"                                               # a hand busy or no pose over the sockets: the head looks instead
        if cam != "head":
            pass
        elif not HOLD and clear:                                         # only the hand that just worked over the table moves out of the view
            kit.obstacles([])
            moved_ = False
            for out_, up_ in ((0.20, 0.10), (0.14, 0.12), (0.08, 0.15), (0.0, 0.18)):   # out to its side and up, as far as it reaches
                for seed_c in ({**q, **{k: RB.WORK[k] for k in kit.ARM[clear]}}, q):
                    E_c = ik.ee_pose(clear, {**q, **{k: RB.WORK[k] for k in kit.ARM[clear]}})
                    E_c[1, 3] += out_ if clear == "left" else -out_
                    E_c[2, 3] += up_
                    s_c = ik.solve(clear, E_c, seed_c, iters=150)
                    if s_c:
                        q, moved_ = kit.go(q, {k: s_c[k] for k in kit.ARM[clear]}, {**kit.opened("left"), **kit.opened("right")})
                        if moved_:
                            break
                if moved_:
                    break
            if not moved_:
                out.append(f"      ({clear} hand could not move out of the view: looking anyway)")
        lean_ = q["torso_3"] - q["torso_1"]                            # the forward lean only (torso_3 = squat + lean): the legs stay as they are
        if lean_ > 0.02 and cam == "head":                                               # leaning in brings the camera close (narrow view): pitch the upper body back, as at the start
            kit.note = f"stereo: {why}: upper body back for the look"
            q, ok_t = kit.go(q, {"torso_3": q["torso_1"]}, {})
            if not ok_t:
                out.append("      (upper body could not lean back for the look: looking from here)")
        import kin                                                     # head re-aimed at the scan view's centre: a leaning torso pitches the camera down and the far parts leave the picture
        if not AIM:
            T_s = kin.camera_pose("head", {**q, **RB.WORK, **RB.SCAN})
            AIM.append(T_s[:3, 3] + 0.8 * T_s[:3, 2])                 # the point 0.8 m along the scan camera's axis (about the table)
        K0 = np.array([[400.0, 0, 320], [0, 400.0, 240], [0, 0, 1]])
        h_ = {"head_0": q["head_0"], "head_1": q["head_1"]}
        for _ in range(2):                                             # turn, then pitch, twice: the aim point back to the picture's centre
            for j_, c_, rng_ in (("head_0", 0, np.arange(-0.6, 0.61, 0.01)), ("head_1", 1, np.arange(-0.3, 1.31, 0.01))):
                h_[j_] = float(min(rng_, key=lambda v_: np.nan_to_num(abs(kin.project(K0, kin.camera_pose("head", {**q, **h_, j_: v_}), [AIM[0]])[0][c_] - K0[c_, 2]), nan=1e9)))
        if cam == "head" and max(abs(h_[k] - q[k]) for k in h_) > 0.01:
            q = kit.drive(q, {**q, **h_}, 20)
        kit.note = f"stereo: {why}"
        from contextlib import nullcontext
        with head_watch.foreground() if head_watch is not None else nullcontext():
            capture_time=time.monotonic()
            left, right, _, K, T_cam = stereo_view.capture(bench, cam=cam)
            meta = bench.cameras[cam].get_current_frame()
            axis_capture = axis_log.capture(cam,'foreground',why,meta.get('rendering_time'),
                                            float(bench.world.current_time),meta.get('rendering_frame'))
            axis_log.frame(axis_capture,left,right,K,T_cam,EST,HOLD,PLACED,
                           None if kit.head_gaze is None else dict(kit.head_gaze.status))
            HH_, WW_ = left.shape[:2]
            if WW_ == 1280:                                                # the head: SAM on the half-size image
                small = left.reshape(480, 2, 640, 2, 3).mean(axis=(1, 3)).astype(np.uint8)
                Ks = K.copy()
                Ks[:2] /= 2
                Ks[:2, 2] = (K[:2, 2] + 0.5) / 2 - 0.5
            else:                                                          # a wrist: 640 x 480 already
                small, Ks = left, K.copy()

            from concurrent.futures import ThreadPoolExecutor             # depth and masks at the same time (the masks need only the colour image)
            ex_ = ThreadPoolExecutor(2)
            f_d = ex_.submit(stereo_client.depth, left, right, K, STEREO[cam], iters=head_fs_iters if cam=="head" else 32)
            f_m = ex_.submit(sam_client.parts, small, backend=str(job.get('foreground_mask_backend','sam3')))
            if cam != "head":                                              # meanwhile the looking hand goes home: the next plans start from there
                kit.note = f"stereo: {why}: {cam} hand home"
                q, _ = kit.go(q, {k: RB.WORK[k] for k in kit.ARM[cam]}, {})
            depth, inst = kit.wait(lambda: (f_d.result(), f_m.result()))
            ex_.shutdown(wait=False)
            rviz_live.cloud(depth, left, K, T_cam)
            if cam == "head":                                              # free spots are chosen in the head's (wide) view: a wrist goes to look wherever they are
                LAST_CAM[:] = [K, T_cam, left.shape[1], left.shape[0]]
                if why == "scan" and str(job.get("dump_scan", "0")) == "1":   # diagnostics only: the scan picture and every peg's truth, for offline key-side tests
                    try:
                        pegs_ = [m for m in kit.PARTS if m.endswith("_peg")]
                        np.savez_compressed(axis_path.with_name(f"view_scan_head_{bench.ticks}.npz"), rgb=left, K=K, T_cam=T_cam,
                                            gt_names=np.array(pegs_), gt=np.array([GT(m) for m in pegs_]))
                    except Exception as e_:                            # noqa: BLE001
                        out.append(f"SCAN DUMP error: {e_!r}")
            import part_net
            depth_rejections=[]
            preds = kit.wait(mv_client.from_masks, left, depth, K, T_cam, inst, cam, depth_rejections)
            if calibration_mv.PENDING:
                kit.wait(calibration_mv.replay, out)
                depth_rejections.clear()
                preds = kit.wait(mv_client.from_masks, left, depth, K, T_cam, inst, cam, depth_rejections)
            if depth_rejections:
                out.append('MV DEPTH REJECT '+json.dumps({'camera':cam,'reason':why,
                    'capture_id':axis_capture['context']['capture_id'],'rejected':depth_rejections}))
            from stereo_pose import fit_instances
            dets, qualities = fit_instances(left, depth, K, T_cam, inst, preds, cam, TABLE,
                                   refine=lambda *args: kit.wait(fp_bridge.refine, *args), socket_axis=socket_axis)
            axis_log.write(axis_capture,[{'kind':kd,'quality':quality} for (kd,_,_,_),quality in zip(dets,qualities)])
            if why=='scan' and cam=='head':
                import initial_head_quality
                initial_head_ready[0],detail = initial_head_quality.complete(dets,qualities)
                out.append('INITIAL HEAD QUALITY '+json.dumps(detail))
        import scene_association
        free_names = [f"{sh}_{kind}" for kind in (("socket", "peg") if cam == "head" else ("socket",))
                      for sh in shape_mod.SHAPES if f"{sh}_{kind}" not in HOLD and f"{sh}_{kind}" not in PLACED]
        updates = scene_association.associate(dets, EST, free_names, part_net.CLASSES, pending_drop)
        seen_now = set(updates)
        for name, T in updates.items():
            EST[name] = T
            observed_at[name] = max(observed_at.get(name, float('-inf')), capture_time)
            if name in pending_drop:
                pending_drop.pop(name)
                out.append(f'SCENE TRACK {name}: reacquired after release; kept manipulation identity')
        unseen = [n for n in free_names if n in EST and n not in seen_now]
        if unseen:
            out.append('SCENE TRACK: temporarily unseen estimates retained as obstacles: '+', '.join(unseen))
        mv_client.bind_estimates(EST, HOLD)
        rviz_live.write(mv_hud=mv_client.hud(HOLD))
        rows = []
        for n, T in sorted(EST.items()):
            if n in HOLD or not n.endswith("_socket"):
                continue
            ctr_ = lambda T__: (T__[:3, 3] + T__[:3, 2] * 0.0195)[:2]  # the box centre (the origin is on the back face: a flipped opening moves it 39 mm)
            d_c, m_ = min((np.linalg.norm(ctr_(GT(m)) - ctr_(T)), m) for m in kit.PARTS if m.endswith("_socket"))
            Tt = GT(m_)
            yaw_e = np.degrees(np.arccos(np.clip(abs(T[:3, 0] @ Tt[:3, 0]), 0, 1)))
            flip_ = " FLIP" if T[:3, 2] @ Tt[:3, 2] < 0 else ""
            rows.append(f"{m_.rsplit('_', 1)[0]} {d_c * 1000:.0f}mm/{yaw_e:.0f}deg {rest_of(T)}{'' if rest_of(T) == rest_of(Tt) else '!=' + rest_of(Tt)}{flip_}")
        out.append("      [sockets seen vs the nearest real one (log only): " + "; ".join(rows) + "]")
        # how far off (log only): each estimate against the nearest true part of its kind
        errs, flips, named = [], 0, 0
        for n, T in EST.items():
            if n in HOLD:
                continue
            kind = n.rsplit("_", 1)[1]
            tru = min((GT(m) for m in kit.PARTS if m.endswith(kind)), key=lambda Tt: np.linalg.norm(Tt[:2, 3] - T[:2, 3]))
            errs.append(np.linalg.norm(tru[:2, 3] - T[:2, 3]) * 1000)
            named += min((m for m in kit.PARTS if m.endswith(kind)), key=lambda m: np.linalg.norm(GT(m)[:2, 3] - T[:2, 3])) == n
            if kind == "socket" and rest_of(T) != rest_of(tru):
                flips += 1
        try:                                                           # the camera image(s) for RViz, the estimated boxes drawn on (green: sockets, blue: pegs)
            import kin
            corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (0, 1)], float)

            def drawn(img, K_, T_):
                img = img.copy()
                for n_, T_p in EST.items():
                    if n_ in HOLD:
                        continue
                    dims = np.array([0.084, 0.066, 0.039]) if n_.endswith("_socket") else np.array([0.072, 0.054, 0.051])
                    P_ = (T_p[:3, :3] @ (corners * [dims[0] / 2, dims[1] / 2, dims[2]]).T).T + T_p[:3, 3]
                    pc_ = (inv(T_) @ np.c_[P_, np.ones(8)].T).T[:, :3]
                    if (pc_[:, 2] < 0.05).any():
                        continue
                    uv_ = np.c_[K_[0, 0] * pc_[:, 0] / pc_[:, 2] + K_[0, 2], K_[1, 1] * pc_[:, 1] / pc_[:, 2] + K_[1, 2]].astype(int)
                    col = (40, 230, 40) if n_.endswith("_socket") else (60, 120, 255)
                    for i_, j_ in ((0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)):
                        cv2.line(img, tuple(uv_[i_]), tuple(uv_[j_]), col, 2)
                    cv2.putText(img, f"{n_.rsplit('_', 1)[0]} {rest_of(T_p)}", tuple(uv_[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
                return img
            if cam == "head":
                img = cv2.resize(drawn(left, K, T_cam), (960, 720))
            else:                                                      # both wrist cameras side by side (the one that looked, and the other hand's)
                qn_ = kit.q_now()
                tiles = []
                for w_ in ("left", "right"):
                    im_ = left if w_ == cam else np.ascontiguousarray(bench.cameras[w_].get_rgba()[:, :, :3])
                    K_w = K if w_ == cam else np.asarray(bench.cameras[w_].get_intrinsics_matrix(), float)
                    T_w = T_cam if w_ == cam else kin.camera_pose(w_, qn_)
                    t_im = drawn(im_, K_w, T_w)
                    cv2.putText(t_im, f"{w_} wrist" + (" (looked)" if w_ == cam else ""), (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                    tiles.append(t_im)
                img = np.hstack(tiles)
            np.save(f"{OUT}/head.tmp.npy", img)
            os.replace(f"{OUT}/head.tmp.npy", f"{OUT}/head.npy")
            os.makedirs(f"{OUT}/looks", exist_ok=True)                # every look kept per seed, to look back at a misfit
            cv2.imwrite(f"{OUT}/looks/seed{seed}_{time.strftime('%H%M%S')}_{cam}_{why.replace(' ', '_')[:30]}.png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        except Exception as e_:                                        # noqa: BLE001
            out.append(f"      (head image not saved: {e_})")
        out.append(f"   (stereo: {why}: {len(dets)} parts in {time.time() - t_:.1f} s; vs the truth (log only): xy median {np.median(errs) if errs else float('nan'):.1f} mm, "
                   f"max {max(errs) if errs else float('nan'):.1f} mm, socket rest wrong {flips}, names right {named}/{len(errs)})")

    import turbo_dynamics
    out.append('TURBO DYNAMICS '+json.dumps(turbo_dynamics.apply(bench)))
    kp0, kd0 = (np.asarray(v, np.float32).ravel() for v in bench.arm.get_gains())
    SOFT_KX = float(job.get("soft", "1.5"))                             # the inserting arm's stiffness factor (the rest stay stiff)
    KP_X = {"arm": 5.0, "torso": 4.0}                                  # stiffer joint drives (allowed by the TA): the arm sags ~5x less under its own and the part's weight
    kx = np.array([KP_X["arm"] if "_arm_" in n else KP_X["torso"] if n.startswith("torso") else 1.0 for n in kit.names], np.float32)
    if kp0[kit.names.index("left_arm_0")] >= 2000:                     # stiffened by an earlier job (the sim stays open): back to the scene's own gains
        kp0, kd0 = kp0 / kx, kd0 / np.sqrt(kx)
    if job.get("stiff", "1") != "0":
        bench.arm.set_gains(kps=(kp0 * kx)[None], kds=(kd0 * np.sqrt(kx))[None])
    curobo_client.start()
    # The simulator/planners persist across jobs, but previous-scene parts do
    # not. Before perception there are no measured object poses in this job.
    kit.plan('set_obstacles',{},[])
    kit.wait(curobo_client.scene,{},[])
    bench.advance(30)
    if str(job.get('warm_perception', '1')) != '0' and not PEGTEST:  # the first job after the simulator starts loads the stereo / FoundationPose / CNN models in its scan
        try:                                                           # (~20 s); one throwaway pass of each here, before the clock starts (as cuRobo's start above)
            tw_ = time.time()
            l_w, r_w, _, K_w, T_w = stereo_view.capture(bench)
            d_w = kit.wait(lambda: stereo_client.depth(l_w, r_w, K_w, STEREO['head'], iters=head_fs_iters))
            kit.wait(stereo_client.depth, l_w, r_w, K_w, STEREO['head'])
            kit.wait(sam_client.parts, l_w.reshape(480, 2, 640, 2, 3).mean(axis=(1, 3)).astype(np.uint8))
            m_w = np.zeros(l_w.shape[:2], bool)
            m_w[l_w.shape[0] // 2 - 30:l_w.shape[0] // 2 + 30, l_w.shape[1] // 2 - 30:l_w.shape[1] // 2 + 30] = True
            T_pw = np.eye(4)
            T_pw[:3, 3] = [0.45, 0.0, 0.78]
            kit.wait(fp_bridge.refine, l_w, d_w, K_w, T_w, m_w, 'square_socket', T_pw, {})
            kit.wait(mv_client.predict_poses, l_w, K_w, T_w, [('square_socket', T_pw)], 'head')
            out.append(f'PERCEPTION WARM-UP before the clock: {time.time() - tw_:.1f} s wall')
        except Exception as e_:                                        # noqa: BLE001
            out.append(f'PERCEPTION WARM-UP failed (no effect on the run): {e_!r}')
    t0, wall0 = bench.ticks, time.time()
    q = kit.q_now()
    if job.get("calibration", "1") != "0":
        q = calibration_mv.run(kit, q, seed)
    look("scan")                                                       # the head: every part (the pegs stay from this)
    if not PEGTEST:
        if initial_head_ready[0] and str(job.get('initial_wrist','auto'))!='always':
            out.append('INITIAL SCAN: five reliable head sockets; calibration CNN views retained, wrist scan skipped')
            # The wrist scan also brought both hands home from the wide scan posture; every later plan starts from there.
            kit.note = "stereo: scan: both hands home"
            q, ok_h = kit.go(q, {k: RB.WORK[k] for k in kit.ARM["left"] + kit.ARM["right"]}, {})
            if not ok_h:
                for s_h in ("left", "right"):
                    q, ok_s = kit.go(q, {k: RB.WORK[k] for k in kit.ARM[s_h]}, {})
                    if not ok_s:
                        out.append(f"      ({s_h} hand could not go home after the scan)")
        else:
            look("scan", cam="left")  # use existing wrist scan only when head evidence is insufficient
    SCAN_P = {}                                                        # socket name -> the scan CNN's probability of that name (face-down sockets: low, often wrong)
    if not PEGTEST and str(job.get('scan_votes', 'all')) != 'fused':  # socket names again from one head frame (single-frame CNN): the fused tracks swap square / keyed / dual / round at times
        try:
            from scipy.optimize import linear_sum_assignment as lsa_
            socks_s = [n for n in EST if n.endswith('_socket') and n not in HOLD]
            if len(socks_s) >= 2:
                shp_s = list(shape_mod.SHAPES)
                img_s, _, _, K_s, T_s = stereo_view.capture(bench)
                poses_s = [(n, EST[n]) for n in socks_s]
                def cost_s(rows_):
                    return np.array([[-np.log(max(1e-3, pr_["probs"][part_net_.CLASSES.index(f"{sh}_socket")])) for sh in shp_s] for pr_ in rows_])
                c_f = cost_s(kit.wait(mv_client.from_poses, img_s, K_s, T_s, poses_s, "head"))
                c_h = cost_s(kit.wait(mv_client.predict_poses, img_s, K_s, T_s, poses_s, "head"))
                def right_s(c_):                                       # log only
                    r_, k_ = lsa_(c_)
                    return sum(1 for i, j in zip(r_, k_) if match_gt(EST[socks_s[i]][:2, 3])[0] == f"{shp_s[j]}_socket")
                names_now = sum(1 for n in socks_s if match_gt(EST[n][:2, 3])[0] == n)
                out.append(f"      (scan socket labels right (truth, log only): as scanned {names_now}/{len(socks_s)}, fused {right_s(c_f)}, head frame {right_s(c_h)}, both {right_s(c_f + c_h)})")
                mode_s = str(job.get('scan_votes', 'all'))
                c_use = c_h if mode_s == 'head' else c_f + c_h
                r_s, k_s = lsa_(c_use)
                ren_s = {socks_s[i]: f"{shp_s[j]}_socket" for i, j in zip(r_s, k_s)}
                for i, j in zip(r_s, k_s):
                    SCAN_P[f"{shp_s[j]}_socket"] = float(np.exp(-c_f[i, j]))
                out.append("SCAN SOCKET P: " + ", ".join(f"{k_.rsplit('_', 1)[0]} {v_:.2f}" + ("" if match_gt(EST[[o for o in socks_s if ren_s[o] == k_][0]][:2, 3])[0] == k_ else " (WRONG, log only)") for k_, v_ in SCAN_P.items()))
                if any(k_ != v_ for k_, v_ in ren_s.items()):
                    EST_s = {ren_s[n]: EST[n] for n in socks_s}
                    for n in socks_s:
                        del EST[n]
                    EST.update(EST_s)
                    mv_client.rename(ren_s)
                    out.append("SCAN SOCKET RENAME: " + ", ".join(f"{k_.rsplit('_', 1)[0]}->{v_.rsplit('_', 1)[0]}" for k_, v_ in ren_s.items() if k_ != v_))
        except Exception as e_:                                        # noqa: BLE001
            out.append(f"      (scan socket relabel failed: {e_!r})")
    if job.get("scan_only", "0") == "1":
        kit.note = "perception verification: no grasp executed"
        rviz_live.snapshot(bench, note=kit.note)
        return "\n".join(out)
    if str(job.get('head_gaze','1')) != '0' and not PEGTEST:
        import head_gaze
        import kin
        importlib.reload(head_gaze)
        kit.head_gaze=head_gaze.SocketGaze(EST,HOLD,PLACED,kin.camera_pose,
                                         log_path=axis_path.with_name('head_gaze.jsonl'))
        resources.callback(kit.head_gaze.close)
        out.append('HEAD GAZE enabled: remaining table sockets; head joints only, asynchronous with arm motion')
    if str(job.get('head_recheck',os.environ.get('RT758_HEAD_RECHECK','1'))) != '0':
        import head_observer
        importlib.reload(head_observer)
        head_watch = head_observer.HeadObserver(EST,HOLD,PLACED,out,
            astra_config.OUT/f'head_recheck_seed{seed}_{time.strftime("%Y%m%d-%H%M%S")}.jsonl',
            head_observer.LIVE_CONFIG,
            cameras=tuple(c.strip() for c in str(job.get('recheck_cameras','head')).split(',') if c.strip()),
            axis_audit=axis_log, socket_axis=socket_axis, head_fs_iters=head_fs_iters)
        resources.callback(head_watch.close)
        kit.frame_hook = head_watch.on_frame
        out.append(f"HEAD RECHECK enabled: {','.join(head_watch.cameras)} continuous FS + SAM3 + CNN + FoundationPose; each valid result applied immediately, latest frame next, no interval/confirmation wait")
    import camera_render_budget
    importlib.reload(camera_render_budget)
    camera_budget = resources.enter_context(camera_render_budget.RenderBudget(
        bench, enabled=str(job.get('cam','0'))!='1', log=out))
    camera_budget.set_pairs(head_watch.cameras if head_watch is not None else ('head',))
    TORSOS = [(sq, lean) for lean in (0.2, 0.35, 0.5, 0.65) for sq in (0.85, 0.75, 0.6)]
    TORSO_KEYS = ("torso_1", "torso_2", "torso_3")
    HOME_KEYS = kit.ARM["left"] + kit.ARM["right"] + list(TORSO_KEYS)   # home means the torso too (arm joints alone on a leaning torso hit the table parts)
    GOAL = box_limit or 5
    out.append(f'SOCKET PHASE SETTINGS: box={box_limit} (target {GOAL}), side={side_limit}')
    HO_AXES = tuple(job.get("ho_axes", "yx"))                          # the pair A takes for a handover (B gets the other)           # the same slots RViz draws as guides (skills.SLOTS)
    used = []

    def slot_hud(selected=(), state='planning'):
        rviz_live.write(placement={'selected':list(selected),'state':state,
                        'occupied':[bin_slots.name_of(xy) for xy in used]})

    capacity_logs = set()

    def slot_far(name, slot):
        """True if `slot` is the outer slot on the far side from this socket's pin-down peg (its picking hand then reaches it only with the torso leaning)."""
        try:
            if not PEG_AWARE or not sure_name(name) or peg_rank0(name) != 0:
                return False
        except NameError:
            return False
        p_ = name[:-len('_socket')] + '_peg'
        return p_ in EST and -np.sign(EST[p_][1, 3]) * slot[1] > 0.08

    def slot_pen(name, slot, side=None):
        """Seconds added to a slot on the far side from this socket's pin-down peg: the hand that picks that peg (its side) then
        reaches the socket without the torso leaning (a leaning torso lags ~3 deg under the peg = ~50 mm at the hand)."""
        try:
            if not PEG_AWARE or not sure_name(name) or peg_rank0(name) != 0:
                return 0.0
        except NameError:
            return 0.0
        if any(m_.endswith('_socket') and m_ != name for m_ in HOLD):    # two sockets held: the pair's own slot split stands (this hand's own two slots only)
            if str(job.get("slot_own_side", "1")) != "1" or side is None or (slot[1] > 0) != (side == "left"):
                return 0.0
        y_p = EST[name[:-len('_socket')] + '_peg'][1, 3]
        return float(job.get("slot_peg_pen", 2.5)) if -np.sign(y_p) * slot[1] > 0.08 else 0.0   # only the far outer slot (the near inner one needs no lean)

    def free_of(sd, width=None):
        """Seven candidate centres; exclude occupied footprints and jaw clearance."""
        occupied = [EST[n] for n in PLACED if n in EST and n.endswith('_socket')]
        result = bin_slots.capacity_available(used,sd,width,occupied,target=GOAL)
        if GOAL <= int(job.get('front_goal', 3)):                        # few sockets: the front row only while it has room (pegs reach the back row only with the torso leaning, which lags ~3 deg)
            front_ = [xy for xy in result if bin_slots.name_of(xy) not in bin_slots.BACK]
            if front_:
                result = front_
        key = (tuple(used),width,tuple(result))
        if width is not None and key not in capacity_logs:
            capacity_logs.add(key)
            deferred = [bin_slots.name_of(xy) for xy in bin_slots.available(used,sd,width,occupied) if xy not in result]
            if deferred:
                out.append(f'SLOT CAPACITY: {width*1000:.0f} mm grip; defer {deferred} to preserve space for target {GOAL}')
        return result
    H = np.array([0.42, 0.0, 1.05])                                    # the handover spot, in front of the chest

    def with_torso(qq, t):
        return {**qq, "torso_1": t[0], "torso_2": -2 * t[0], "torso_3": t[0] + t[1]}

    def arm_goal(side, sol):
        return {**{k: sol[k] for k in kit.ARM[side]}, **{k: sol[k] for k in TORSO_KEYS}}

    GRIP_PAD = 0.037                                                   # pad centre above the table (the fingertip is 25 mm lower): not too deep
    RELEASE_UP = 0.012                                                 # let go this far above the bin floor (no stamping on it)
    SAG = np.array([0.0, 0.0, 0.0])                                    # calibration knob: aim offset for the release (zero: stiff drives + the touch-up over the slot)
    PICK_GAP = 0.010                                                   # fingers open 6 mm wider than the block on each side when picking

    def ajar(side, width, gap=0.012):
        """Fingers just wider than the block: the neighbours stay clear."""
        a, b = RB.FINGERS[side]
        return {a: -(width / 2 + gap), b: width / 2 + gap}

    # ---- pick from above on a horizontal pair of side faces
    SLIPPED = set()                                                    # (socket, pair) it slipped out of once: not that pair again
    FLIP_FAIL = {}
    SOCK_TURN_SEEN = set()
    PEG_TURN_SEEN = set()
    HEAD_PEG_DONE = [False]
    TIP_FAILS = {}                                                     # peg -> (failed tips in a row at that spot, the spot)
    BACK_HAND = {}                                                     # back-row socket -> the hand that reaches it with the torso upright (None: either)
    SHOW_BACK = {}                                                     # peg -> (its lift pose, width): the carry starts from the show pose; back there if it wanders                                              # held pegs whose key / flat / pins side was read off their outline                                             # bin sockets whose key / flat / pins side was read off the opening                                                     # socket -> hands whose turnover pick failed (the other hand tried first next time)
    GRASP_SOURCES = {}

    def plan_updated(name, choice, stage):
        import head_observer
        head_consume(name)
        source=GRASP_SOURCES.get(id(choice[2]))
        if source is not None and head_observer.grasp_pose_changed(source,est_T(name)):
            out.append(f'HEAD REPLAN {name}: latest pose changed during {stage}; discard old target before closing')
            grasp_audit('socket_replan_'+stage,'left' if est_T(name)[1,3]>0 else 'right',name,choice[2],source)
            return True
        return False

    def grasp_plan(side, name, qb, torsos=None, quiet=False, axes=("x", "y"), skip=()):
        """A top grasp for `side` on `name` from joint values qb (the other arm as in qb): (axis, width, Tg, Tp, q_pre, off) or None. Nothing moves."""
        if name in retries.blocked:
            return None
        T0 = kit.true_T(name).copy()
        Rm, o = T0[:3, :3], T0[:3, 3]
        up_ = Rm[2, 2] > 0.8

        def top_on(axis_, standoff=0.0, off=0.0):
            """Top grasps closing along axis_, the pads moved `off` along the faces (off-centre: away from a neighbour)."""
            c0 = Rm @ grasp.AXES[axis_]
            along = np.cross([0, 0, 1.0], c0 - c0[2] * np.array([0, 0, 1.0]))   # horizontal, across the closing axis
            along /= np.linalg.norm(along)
            pads = o + Rm @ np.array([0, 0, grasp.TOP_PADS["socket"] if up_ else grasp.MID["socket"]]) + off * along
            h_ = abs(Rm[2, :]) @ np.array([0.084, 0.066, 0.039])      # how tall it stands
            pads[2] = TABLE + max(GRIP_PAD, h_ - 0.022)                # flat: the top ~70 % (fingertips 12 mm up); tall: 22 mm below its top (the palm clears it)
            c = Rm @ grasp.AXES[axis_]
            c = c - c[2] * np.array([0, 0, 1.0])
            c /= np.linalg.norm(c)
            return [grasp._ee(sg * c, np.array([0, 0, -1.0]), pads, standoff) for sg in (1.0, -1.0)]

        # Placement/head updates can move EST without a new GPU scene request.
        # Refresh the CPU preflight too, otherwise released parts remain at
        # their old held positions when this call changes the ignore list.
        kit.plan("set_obstacles", {m:kit.true_T(m) for m in kit.PARTS}, [name])
        choice, rejected = None, []
        OFFS = {"x": (0.0, 0.012, -0.012), "y": (0.0, 0.015, -0.015, 0.025, -0.025)}   # pads along the 66 / 84 mm faces
        cands = [(axis, off) for axis in axes for off in OFFS[axis]]   # x pair first: fingers along the row, clear of the neighbours
        cross = (T0[1, 3] > 0.02) if side == "right" else (T0[1, 3] < -0.02)   # this hand over the other hand's half of the table
        oh = {}                                                        # the other arm per torso candidate, worked out once

        def other_for(t):
            if t not in oh:
                oh[t] = other_home(with_torso(qb, t), side, park=cross)
            return oh[t]
        fallback = None                                                # a descent clear only by the 5 mm margin: used if none clears the full 15 mm
        for axis, off in sorted(cands, key=lambda c: (abs(c[1]) > 0, axes.index(c[0]), abs(c[1]))):   # centred first (preferred pair first), then off-centre
            if (axis, round(off, 3)) in skip or (name, axis) in SLIPPED:   # tried for real: the hand was stopped / it slipped out
                continue
            width = grasp.WIDTH["socket"][axis]
            for Tg, Tp in zip(top_on(axis, 0.0, off), top_on(axis, 0.12, off)):   # come in 12 cm above: clear of standing neighbours
                for t in (torsos or TORSOS):
                    qt = other_for(t)
                    if qt is None:
                        continue
                    qt = {**qt, **ajar(side, width, PICK_GAP)}
                    sp = ik.solve(side, Tp, qt)
                    if sp is None:
                        continue
                    path = kit.plan("straight", side, {**qt, **sp}, Tp, Tg, 0.01)
                    if path is None:
                        continue
                    kit.plan("set_tight", False)
                    clash = kit.plan("hits", {**qt, **sp})
                    if clash:                                          # the top of the descent needs the full margin (the way to it)
                        rejected.append(f"{axis}{off * 1000:+.0f}mm above: {clash}")
                        break
                    if kit.plan("trajectory", {**qt, **sp}, {side: path}, None, 1.0, 1.0 / 60, 1.0) is not None:
                        choice = (axis, width, Tg, Tp, {**qt, **sp}, off)   # clear by 15 mm all the way down
                        break
                    kit.plan("set_tight", True)
                    ok_t = kit.plan("trajectory", {**qt, **sp}, {side: path}, None, 1.0, 1.0 / 60, 1.0) is not None
                    if not ok_t:
                        rejected.append(f"{axis}{off * 1000:+.0f}mm: {kit.plan('last_hit')}")
                    kit.plan("set_tight", False)
                    if ok_t and fallback is None:
                        fallback = (axis, width, Tg, Tp, {**qt, **sp}, off)
                    break                                              # this approach decided (fingers / gripper body vs the neighbours)
                if choice:
                    break
            if choice:
                break
        choice = choice or fallback
        kit.plan("set_tight", False)
        if choice is not None:
            GRASP_SOURCES[id(choice[2])]=T0.copy()
            grasp_audit('socket_plan_result',side,name,choice[2],T0)
        if not quiet and rejected and choice is None:
            out.append(f"   {name}: grasps rejected (neighbours): " + "; ".join(rejected))
        if not quiet and choice is None:
            out.append(f"   {name}: no grasp from above that clears the neighbours")
        return choice

    def pick(side, name, other_goal=None, axes=("x", "y"), to_slot=False, first=None, lift_to=None, expected_pose=None):
        nonlocal q
        kit.socket_slow = False                                        # (set again by place() for a socket on its wide pair)
        if name in retries.blocked:
            return None
        kit.obstacles([name])
        o_ = "right" if side == "left" else "left"
        other_goal = other_goal or {k: RB.WORK[k] for k in kit.ARM[o_]}   # the other arm goes home on the same move (no separate trip)
        skip = set()
        for attempt in range(3):                                       # a grasp the hand is physically stopped on: the next candidate (off-centre / other pair)
            updates=head_consume(name)
            if expected_pose is not None:
                from head_observer import grasp_pose_changed
                if grasp_pose_changed(expected_pose,est_T(name)):
                    out.append(f'HEAD REPLAN {name}: changed pose invalidated the planned turnover')
                    raise ChangedTurnoverPose(name)
            if any(u['name']==name for u in updates):
                first=None
                skip.clear()
                out.append(f'HEAD RECHECK {name}: using updated pose; discarded cached grasp')
            kit.obstacles([name])                                      # use latest neighbours before every attempt, including the first
            choice = first if (attempt == 0 and first is not None) else grasp_plan(side, name, {**q, **other_goal}, axes=axes, skip=skip, quiet=attempt > 0)
            while choice is not None and to_slot and not place_ok(side, name, choice):   # a grasp it could not then set in a slot: not that one
                skip.add((choice[0], round(choice[5], 3)))
                choice = grasp_plan(side, name, {**q, **other_goal}, axes=axes, skip=skip, quiet=True)
            if choice is None:
                return None
            axis, width, Tg, Tp, q_pre, off = choice
            if plan_updated(name,choice,'planning'):
                if expected_pose is not None:raise ChangedTurnoverPose(name)
                first=None;skip.clear()
                continue
            grasp_audit('socket_plan', side, name, Tg)
            if off:
                out.append(f"   {name}: grasped {off * 1000:+.0f} mm off centre on its {axis} pair (neighbours)")
            kit.note = f"{side}: pick {name} on its {axis} pair"
            goal = arm_goal(side, q_pre)
            goal.update({k: q_pre[k] for k in kit.ARM[o_]})            # the other arm as planned (home hand pose / parked), not home joints on a leaning torso
            q, ok = kit.go(q, goal, {**ajar(side, width, PICK_GAP)})
            if not ok:
                out.append(f"   {name}: no path to over it")
                return None
            kit.comp.clear()
            kit.arrive(q, [side], tol=0.004, rounds=4)                 # only drives if the hand is off (no fixed pause)
            if plan_updated(name,choice,'approach'):
                if expected_pose is not None:raise ChangedTurnoverPose(name)
                first=None;skip.clear();q=kit.q_now()
                continue
            kit.plan("set_tight", True)
            q, ok = kit.straight(q, side, Tp, Tg, ajar(side, width, PICK_GAP), tmin=0.35)
            kit.arrive(q, [side], rounds=2)                            # a short touch-up only: pushing on (offsets winding up) would shove a part it rests on
            if plan_updated(name,choice,'descent'):
                q=kit.q_now();E_b=ik.ee_pose(side,q);E_b[2,3]=max(E_b[2,3]+.04,Tp[2,3])
                q,_=kit.straight(q,side,ik.ee_pose(side,q),E_b,ajar(side,width,PICK_GAP),step=.015)
                kit.plan('set_tight',False)
                if expected_pose is not None:raise ChangedTurnoverPose(name)
                first=None;skip.clear()
                continue
            short = np.linalg.norm(ik.ee_pose(side, kit.q_now())[:3, 3] - Tg[:3, 3])
            d_g = ik.ee_pose(side, kit.q_now())[:3, 3] - Tg[:3, 3]
            if (0.005 < short and np.linalg.norm(d_g[:2]) < 0.004 and 0 < d_g[2] < float(job.get("pick_commit_mm", 14)) / 1000
                    and str(job.get("pick_commit", "1")) != "0"):          # right over it, only a little high: committed, closed there (a 39 mm socket still gives ~18 mm of finger)
                out.append(f"   {name}: hand stopped {d_g[2] * 1000:.0f} mm high over the grasp: closed there all the same")
                short = 0.0
            if short > 0.005:
                T_s = kit.true_T(name)
                out.append(f"   {name}: hand stopped {short * 1000:.0f} mm short of the grasp (not closing), deferred until other sockets "
                           f"[socket axis z {T_s[2, 2]:+.3f}, base {(T_s[2, 3] - TABLE) * 1000:+.1f} mm, hand off {np.round((ik.ee_pose(side, kit.q_now())[:3, 3] - Tg[:3, 3]) * 1000, 1)}]")
                kit.comp.clear()
                E_b = ik.ee_pose(side, q)
                E_b[2, 3] = Tp[2, 3]
                q, _ = kit.straight(q, side, ik.ee_pose(side, q), E_b, ajar(side, width, PICK_GAP), step=0.015)
                kit.plan("set_tight", False)
                defer_socket_retry(name,'stopped short of grasp')
                return None
            grasp_audit('socket_preclose', side, name, Tg)
            head_touch(name)  # protect only from physical closure onward
            q = kit.drive(q, {**q, **kit.closed(side, width)}, 10)
            bench.advance(6)
            held_g = inv(ik.ee_pose(side, kit.q_now())) @ est_T(name)   # the part in the hand, from its estimated pose at the grasp
            centre_socket(side,name,held_g,width)
            for lift in ((lift_to,) if lift_to else (0.18, 0.12, 0.08)):   # well up before turning anywhere (standing neighbours are 84 mm tall), as high as the arm reaches
                E_up = ik.ee_pose(side, q)
                E_up[2, 3] += lift
                if kit.plan("straight", side, q, ik.ee_pose(side, q), E_up, 0.015):
                    break
            q, ok = kit.straight(q, side, ik.ee_pose(side, q), E_up, kit.closed(side, width), step=0.015, tmin=0.3)
            kit.plan("set_tight", False)
            w_o = grasp.WIDTH["socket"]["y" if axis == "x" else "x"]
            if not holding(side, width) and holding(side, w_o):         # the fingers stopped on the other pair: the socket lies turned 90 deg from its estimate
                out.append(f"   {name}: the fingers stopped at the {w_o * 1000:.0f} mm pair, not the {width * 1000:.0f} mm one: its estimate turned 90 deg about its axis")
                Rz90 = np.eye(4)
                Rz90[:3, :3] = R.from_euler("z", 90, degrees=True).as_matrix()
                held_g = held_g @ Rz90                                 # about the socket's axis (through its origin on the back face's centre)
                EST[name] = ik.ee_pose(side, kit.q_now()) @ held_g
                axis, width = ("y" if axis == "x" else "x"), w_o
            if holding(side, width):
                centre_socket(side,name,held_g,width)
                HOLD[name] = (side, held_g)
                grasp_audit('socket_lift', side, name)
                return axis, width, held_g
            fa_, fb_ = RB.FINGERS[side]
            out.append(f"   {name}: slipped out on its {axis} pair, deferred until other sockets "
                       f"[hand at the grasp was {short * 1000:.1f} mm off, fingers closed to {abs(kit.q_now()[fa_]) * 1000:.0f}/{abs(kit.q_now()[fb_]) * 1000:.0f} mm (part half-width {width * 500:.0f})]")   # let go, the next candidate
            SLIPPED.add((name, axis))
            q = kit.drive(q, {**q, **kit.opened(side)}, 10)
            E_off = ik.ee_pose(side, q)
            E_off[2, 3] += 0.08
            q, _ = kit.straight(q, side, ik.ee_pose(side, q), E_off, kit.opened(side), step=0.015)
            defer_socket_retry(name,'grasp did not hold after lift')
            return None
        return None

    def other_home(qq, side, park=False):
        """qq with the other arm holding its home hand pose (the world pose it has at home), whatever the torso: home joints on a leaning torso would
        put that hand down into the table parts. park: that hand moved out (and up) to its own side, clear of work over its half of the table.
        None if no IK (the caller drops that candidate)."""
        o_ = "right" if side == "left" else "left"
        E_o = ik.ee_pose(o_, {**qq, **{k: RB.WORK[k] for k in kit.ARM[o_] + list(TORSO_KEYS)}})
        if park:
            E_o = E_o.copy()
            E_o[1, 3] += 0.18 if o_ == "left" else -0.18
            E_o[2, 3] += 0.05
        s_o = ik.solve(o_, E_o, {**qq, **{k: RB.WORK[k] for k in kit.ARM[o_]}}, iters=300)
        return {**qq, **s_o} if s_o else None

    # ---- set a held socket (opening up) in a free slot on this arm's side
    SLOT_IK_F = pathlib.Path(__file__).with_name("canned") / "slot_ik.json"
    SLOT_IK = json.loads(SLOT_IK_F.read_text()) if SLOT_IK_F.exists() else {}   # slot_ik_table.py: one solved pose per (hand, slot, yaw, closing axis)
    ROUTES_F = pathlib.Path(job.get("routes", pathlib.Path(__file__).with_name("canned") / "place_routes.json"))
    ROUTES = json.loads(ROUTES_F.read_text()) if ROUTES_F.exists() else {}     # routes that worked before: replayed, not planned again
    slot_prefetch = placement_prefetch.PlacementPrefetch()
    resources.callback(slot_prefetch.close)

    def slot_path(q0, segs, held_boxes, tmin=0., breaks=(), normal=()):
        """Prepare a placement path without moving; never bypass a collision."""
        tr = kit._trajectory(q0,segs,held_boxes,tmin,phase_breaks=breaks,normal_phases=normal)
        if tr is None:
            hit = kit.plan('last_hit')
            if ('obst_' in hit or 'held_' in hit) and not kit.plan('get_tight'):
                kit.plan('set_tight',True)
                try:
                    tr = kit._trajectory(q0,segs,held_boxes,tmin,phase_breaks=breaks,normal_phases=normal)
                finally:
                    kit.plan('set_tight',False)
            if tr is None:
                out.append('SLOT PATH REJECTED '+kit.plan('last_hit'))
        return tr

    def confirm_placement(commanded, got, aims):
        """One bounded arrival check shared by single and paired placement."""
        def repair(measured, sides):
            T_box = np.eye(4); T_box[2,3] = .0195
            boxes = {s:(h @ T_box,(.084,.066,.039))
                     for n,(s,h) in HOLD.items() if n.endswith('_socket')}
            segments = {}
            for s in sides:
                target = aims[s] @ inv(got[s][2])
                target[:3,3] += SAG
                path = kit.plan('straight',s,measured,ik.ee_pose(s,measured),target,.005)
                if not path:
                    return None
                segments[s] = path
            trajectory = slot_path(measured,segments,boxes)
            if trajectory is None:
                return None
            # Preserve the force targets of BOTH hands, including a hand
            # already at its slot. No torso/other-arm repositioning here.
            shut = {k:v for s,(_,w,_) in got.items() for k,v in kit.closed(s,w).items()}
            shut.update({k:commanded[k] for k in commanded if 'finger' in k and k not in shut})
            return kit.play(measured,trajectory,shut)
        result = placement_release.confirm(kit,commanded,got,aims,holding,repair)
        for s,(name,_,held) in got.items():
            grasp_audit('socket_release_check',s,name,aims[s] @ inv(held))
        return result

    def place(side, name, width, held, other_goal=None, lead=None, tag="direct", also_held=()):
        nonlocal q
        selection_started = time.perf_counter()
        kit.socket_slow = (width >= float(job.get("socket_wide_m", 0.075)) and tag != "handover"   # taken off the table on its wide (84 mm) pair (the drops so far;
                           and str(job.get("socket_wide_slow", "1")) != "0")                          # a wide pair after the handover never slid out):
        if kit.socket_slow:                                            # the loaded-arm caps (at 4.5 rad/s it slid out of the fingers on the way to a slot); reset at the next pick
            out.append(f"   {name}: held on its wide pair ({width * 1000:.0f} mm): carried at the loaded-arm speed")
        if other_goal is None and not also_held:                       # the other hand goes home on the same move (as can_place assumed)
            other_goal = {k: RB.WORK[k] for k in kit.ARM["right" if side == "left" else "left"]}
        kit.obstacles([name, *also_held])                              # what the hands hold is not an obstacle
        if not holding(side, width):                                   # it slipped out on the way: nothing to place, no slot taken
            out.append(f"   {name}: not in the {side} hand any more (lost on the way)")
            HOLD.pop(name, None)
            EST.pop(name, None)
            return False
        free = free_of(side, width)                                    # any free slot (its own side first); a 66 mm grip needs empty neighbours

        other = "right" if side == "left" else "left"
        lead = {s_: p_ for s_, p_ in (lead or {}).items() if p_}
        if other in lead and side in lead:                             # overlapped: B starts turning it up (pulling out) once A is a third of the way out (all at once knocks the socket out)
            pa_, pb_ = lead[other], lead[side]
            m_ = len(pa_) // 3
            n_ = max(len(pa_), m_ + len(pb_))
            lead = {other: pa_ + [pa_[-1]] * (n_ - len(pa_)), side: [dict(q)] * m_ + pb_ + [pb_[-1]] * (n_ - m_ - len(pb_))}
        q_s = dict(q)                                                  # where the lead-in (A backing off, B turning it up) ends
        for s_, p_ in lead.items():
            q_s.update({k: p_[-1][k] for k in kit.ARM[s_]})
        moving = kit.ARM[side] + list(TORSO_KEYS)
        kit.note = f"{side}: {name} to a slot"
        supplied = slot_prefetch.take(name,side)
        preview = placement_previews.pop((name,side),None)
        if preview is not None and np.linalg.norm(preview['held'][:3,3]-held[:3,3])<.010 and R.from_matrix(preview['held'][:3,:3].T@held[:3,:3]).magnitude()<np.radians(5):
            supplied.append(preview)
            out.append(f'SLOT PREFLIGHT {name}: reusing checked endpoint seed; revalidate actual grip')
        prefetched = {(tuple(row['slot']),round(row['yaw'],6)):row['q'] for row in supplied}
        if supplied:
            out.append(f"SLOT PREFETCH {name}: {len(supplied)} endpoint seeds ready during handover; no wait; actual grip revalidated")
        cands = []
        for slot in free:
            per = []
            for yaw in bin_slots.yaws(slot):
                T_slot = np.eye(4)
                T_slot[:3, :3] = R.from_euler("z", yaw).as_matrix()
                T_slot[:3, 3] = [slot[0], slot[1], skills.BIN_FLOOR + RELEASE_UP]
                E_pl = T_slot @ inv(held)
                E_pl[:3, 3] += SAG                                     # the hand ends this much off its target at the bottom (gravity sag, frozen while moving)
                key = f"{side}|{slot[0]:.3f},{slot[1]:.3f}|{yaw:.2f}|{tag}"
                c = ROUTES.get(key)
                if c and max(abs(c["start"][k] - q_s[k]) for k in c["start"]) < 0.1 and all(r["ok"] for r in kit.plan("placement_load",[c["wps"][-1],c["down"][-1]])):
                    E_end = ik.ee_pose(side, {**q_s, **c["down"][-1]})     # a saved route only if it ends where THIS grip puts the hand (it does not know the grip)
                    if np.linalg.norm(E_end[:3, 3] - E_pl[:3, 3]) < 0.005 and np.degrees(np.arccos(np.clip((np.trace(E_end[:3, :3].T @ E_pl[:3, :3]) - 1) / 2, -1, 1))) < 5:
                        seconds = bin_slots.travel_seconds(q_s,{**q_s,**c['down'][-1]},c['wps']+c['down'])
                        per.append((seconds, slot, yaw, T_slot, E_pl, key, None))
                        continue
                sol, tabled = None, False
                tabs_ = [t_ for yk_ in bin_slots.yaws(slot) for cl_ in ("x", "y") for t_ in [SLOT_IK.get(f"{side}|{slot[0]:.3f},{slot[1]:.3f}|{yk_:.2f}|{cl_}")] if t_]
                tabs_.sort(key=lambda t_: -float(ik.ee_pose(side, {**q_s, **t_})[:3, 0] @ E_pl[:3, 0]))   # the table pose whose fingers close the same way first
                supplied_seed = prefetched.get((tuple(slot),round(yaw,6)))
                if supplied_seed:
                    tabs_.insert(0,supplied_seed)
                for t_ in tabs_[:2]:                                   # the table's pose for this slot first: a solved pose a few mm away always converges
                    if sol is not None:
                        continue
                    seed_ = {**q_s, **(other_goal or {}), **t_}
                    if also_held:
                        seed_.update({k:q_s[k] for k in kit.ARM[other]})
                    sol = ik.solve(side, E_pl, seed_, iters=150)
                    if sol is not None:
                        q_pl = ({**seed_,**sol} if not also_held and all(k in t_ for k in kit.ARM[other]) else
                                other_home({**seed_, **sol}, side) or other_home({**seed_, **sol}, side, park=True))
                        sol = sol if q_pl is not None else None
                        sol, tabled = (sol, True) if q_pl is not None else (None, False)
                if sol is None:
                    sol = ik.solve(side, E_pl, {**q_s, **(other_goal or {})}, iters=150)   # local IK from where the arm is: same wrist branch, no swinging round
                    if sol is not None:
                        q_pl = {**q_s, **(other_goal or {}), **sol}
                home_arm = {k: RB.WORK[k] for k in kit.ARM[side]}
                seeds_x = [{k: RB.WORK[k] for k in TORSO_KEYS}, {**home_arm, **{k: RB.WORK[k] for k in TORSO_KEYS}}] + \
                          [{**home_arm, **{k: v for k, v in with_torso({}, t_).items()}} for t_ in TORSOS]   # upright torso first, then leaning (a handover is done upright: the bin needs a lean)
                for seed_x in (seeds_x if not (cands or per) else []):  # one combination solved already: no long search for the others
                    if sol is not None:
                        break
                    seed_ = {**q_s, **(other_goal or {}), **seed_x}
                    sol = ik.solve(side, E_pl, seed_, iters=150)
                    if sol is not None:
                        q_pl = other_home({**seed_, **sol}, side) or other_home({**seed_, **sol}, side, park=True)   # home hand pose, else parked out of the way
                        sol = sol if q_pl is not None else None
                if sol is None and not (cands or per):
                    sol = kit.wait(curobo_client.ik, q_s, {f"ee_{side}": E_pl, f"ee_{other}": ik.ee_pose(other, {**q_s, **(other_goal or {})})})
                    if sol is not None:
                        q_pl = {**q_s, **{k: v for k, v in sol.items() if k in q}}   # other arm as IK solved it (torso may differ)
                if sol is None:
                    out.append(f"      (slot {slot} yaw {np.degrees(yaw):.0f}: no IK; hand would be at {np.round(E_pl[:3, 3], 3)}, tool {np.round(-E_pl[:3, 2], 2)}, closing {np.round(E_pl[:3, 0], 2)})")
                    continue
                roll = f"{side}_arm_6"                                 # the wrist roll only spins the hand in place: allowed further than the arm joints
                travel = max(abs(q_pl[k] - q_s[k]) * (0.6 if k == roll else 1.0) for k in moving)
                if travel > 2.0 and not tabled:                        # a joint swinging > ~115 deg: the arm going round (a table pose is a sane one, near home)
                    big = {k: round(float(np.degrees(q_pl[k] - q_s[k]))) for k in moving if abs(q_pl[k] - q_s[k]) > 1.0}
                    out.append(f"      (slot {slot} yaw {np.degrees(yaw):.0f}: IK needs a {np.degrees(travel):.0f} deg swing {big}, skipped)")
                    continue
                per.append((bin_slots.travel_seconds(q_s,q_pl), slot, yaw, T_slot, E_pl, key, q_pl))
            cands.extend(per)
        cands.sort(key=lambda c_:c_[0] + slot_pen(name, c_[1], side))       # compare times across ALL slots, including torso limits (+ the peg's side, below)
        out.append('SLOT RANK '+name+': '+', '.join(f'{bin_slots.name_of(c_[1])}/{np.degrees(c_[2]):.0f}={c_[0]:.2f}s' for c_ in cands))
        ranked_at = time.perf_counter()
        T_box = np.eye(4); T_box[2, 3] = .0195
        held_boxes = {s:(h @ T_box,(.084,.066,.039)) for n,(s,h) in HOLD.items() if n.endswith('_socket')}
        held_boxes[side] = (held @ T_box,(.084,.066,.039))
        endpoints = kit.plan('placement_endpoints',side,q_s,
                             [(i,c_[6],c_[4]) for i,c_ in enumerate(cands) if c_[6] is not None],
                             held_boxes,bool(also_held))
        usable = placement_targets.feasible(endpoints,curobo_client.valid)
        # Every candidate is validated cheaply before any expensive route search.
        # Keep alternative idle-arm postures if a valid goal's route is blocked.
        prepared = [(*c_,None,'saved route') for c_ in cands if c_[6] is None]
        for row in usable:
            c_ = cands[row['index']]
            prepared.append((row['seconds'],*c_[1:6],row['q'],row['up'],row['parking']))
        prepared.sort(key=lambda c_:c_[0] + slot_pen(name, c_[1], side))
        out.append(f'SLOT TARGETS {name}: rank {(ranked_at-selection_started)*1000:.1f} ms, '
                   f'endpoint check {(time.perf_counter()-ranked_at)*1000:.1f} ms; '
                   f'{len(usable)}/{len(endpoints)} postures feasible; invalid goals skipped before route search')
        home_route, home_checked = None, False
        route_calls = 0
        execution_seconds = 0.
        for seconds, slot, yaw, T_slot, E_pl, key, q_pl, up, parking in prepared:
            E_pp = E_pl.copy()
            E_pp[2, 3] += 0.10
            c = ROUTES.get(key)
            if q_pl is None:
                if max(abs(c['start'][k]-q_s[k]) for k in c['start']) >= .1:
                    continue  # after an executed retry, the old cached start is no longer ours
                wps = [{**q_s, **w} for w in c["wps"]]
                down = [{**q_s, **w} for w in c["down"]]
                dn = kit.plan("straight", side, wps[-1], ik.ee_pose(side, wps[-1]), E_pl, 0.01)   # this grip's own way down from the replayed top
                if dn:
                    down = dn
                fresh = False
                out.append(f"      (slot {slot}: saved route replayed)")
            else:
                keys = kit.ARM["left"] + kit.ARM["right"] + list(TORSO_KEYS)
                route_calls += 1
                wps = kit.slot_route(q_s, {k: up[-1][k] for k in keys},held_boxes)
                via_ = False
                if wps is None:                                        # no direct path: by way of home (both arms and the torso at WORK), the held part kept
                    mid_ = {k: RB.WORK[k] for k in keys}
                    if not home_checked:
                        home_route = kit.slot_route(q_s, mid_,held_boxes)
                        home_checked = True
                        route_calls += 1
                    w1_ = home_route
                    w2_ = kit.slot_route({**q_s, **mid_}, {k: up[-1][k] for k in keys},held_boxes) if w1_ else None
                    route_calls += bool(w1_)
                    wps, via_ = (w1_ + w2_, True) if w1_ and w2_ else (None, False)
                    out.append(f"      (slot {slot} yaw {np.degrees(yaw):.0f}: no direct path, by way of home: {'ok' if wps else 'none either'})")
                if wps is None:
                    continue
                span = max(max(w[k] for w in wps) - min(w[k] for w in wps) - abs(up[-1][k] - q_s[k]) for k in keys)
                if span > 0.6 and not via_:                            # the planner wandered (a joint swinging out and back): not this route
                    out.append(f"      (slot {slot} yaw {np.degrees(yaw):.0f}: path detours {np.degrees(span):.0f} deg, skipped)")
                    continue
                down = up[::-1][1:] + [q_pl]
                fresh = True
            kit.note = f"{side}: {name} to slot {slot}"
            out.append(f'SLOT SELECT {name}: {bin_slots.name_of(slot)}, yaw {np.degrees(yaw):.0f}, estimated travel {seconds:.2f}s; '
                       f'idle arm {parking}; validating path')
            selected_slot = [{'slot':bin_slots.name_of(slot),'part':name,'hand':side}]
            # The synchronized handover and transport keep separate clocks.
            # A padded retreat/turn must not slow the entire cached route.
            lead_n = max((len(p_) for p_ in lead.values()),default=0)
            paired_lead = {s_: (lead.get(s_,[]) + [lead[s_][-1]]*(lead_n-len(lead[s_])) if s_ in lead else [dict(q)]*lead_n)
                           for s_ in ('left','right')}
            segs = {s_:paired_lead[s_]+wps for s_ in ('left','right')}
            T_box = np.eye(4)
            T_box[2, 3] = 0.0195
            held_boxes = {s:(h @ T_box,(.084,.066,.039)) for n,(s,h) in HOLD.items() if n.endswith('_socket')}
            held_boxes[side] = (held @ T_box,(.084,.066,.039))
            descent = slot_path(wps[-1],{side:down},held_boxes,.4)
            transport = slot_path(q,segs,held_boxes,breaks=(lead_n,) if lead_n else (),
                                  normal=(0,) if lead_n else ()) if descent is not None else None
            if transport is None:
                slot_hud(selected_slot,'blocked')
                ROUTES.pop(key, None)
                continue
            out.append(f'SLOT READY {name}: selection + route + validation {time.perf_counter()-selection_started-execution_seconds:.3f}s; '
                       f'{route_calls} route calls')
            slot_hud(selected_slot,'placing')
            execution_started = time.perf_counter()
            q2 = kit.play(q,transport,{**kit.closed(side,width),**(kit.opened(other) if lead else {})},normal_speed=bool(lead_n))
            kit.arrive(q2, [side], tol=0.0015, rounds=3, learn=0.)     # fast transit lag is not a static joint offset
            q = kit.play(q2,descent,kit.closed(side,width))
            if fresh:
                arm_keys = kit.ARM["left"] + kit.ARM["right"] + list(TORSO_KEYS)
                ROUTES[key] = {"start": {k: q_s[k] for k in arm_keys}, "wps": [{k: w[k] for k in arm_keys} for w in wps],
                               "down": [{k: w[k] for k in arm_keys} for w in down]}
                ROUTES_F.write_text(json.dumps(ROUTES))
            if np.linalg.norm(ik.ee_pose(side, q)[:3, 3] - E_pl[:3, 3]) > 0.02:
                out.append(f"   {name}: descent into slot {slot} blocked, trying the next")
                q = kit.q_now(); q_s = dict(q); lead = {}
                home_route, home_checked = None, False
                execution_seconds += time.perf_counter()-execution_started
                continue
            if not holding(side, width):
                out.append(f"   {name}: not in the {side} hand at the slot")
                HOLD.pop(name, None)
                EST.pop(name, None)
                return False
            q, release_ready = confirm_placement(q,{side:(name,width,held)},{side:T_slot})
            if not holding(side,width):
                out.append(f"   {name}: lost during arrival check in the {side} hand")
                HOLD.pop(name,None)
                EST.pop(name,None)
                return False
            Ts_ = kit.true_T(name)
            off = max(np.linalg.norm(Ts_[:2, 3] - T_slot[:2, 3]), Ts_[2, 3] - T_slot[2, 3])
            if side not in release_ready:                              # still short after bounded recovery: keep holding, try another route
                out.append(f"   {name}: hand stopped {off * 1000:.0f} mm short of slot {slot} "
                           f"({np.round((ik.ee_pose(side, kit.q_now())[:3, 3] - E_pl[:3, 3]) * 1000, 0)} mm, socket {np.round((kit.true_T(name)[:3, 3] - T_slot[:3, 3]) * 1000, 0)}), lifting back")
                q = kit.move(q, {side: down[::-1][1:]}, kit.closed(side, width), None, 0.8)
                ROUTES.pop(key, None)
                q = kit.q_now(); q_s = dict(q); lead = {}
                home_route, home_checked = None, False
                execution_seconds += time.perf_counter()-execution_started
                out.append(f'SLOT RETRY {name}: replanning from measured post-retract joints; handover lead consumed')
                continue
            ok = True
            T0 = kit.true_T(name)
            dbg = (f"down ok {ok}, hand {np.round((ik.ee_pose(side, kit.q_now())[:3, 3] - E_pl[:3, 3]) * 1000, 1)} mm off, "
                   f"socket before release {np.round((T0[:3, 3] - T_slot[:3, 3]) * 1000, 1)} mm, yaw {np.degrees(yaw):.0f}")
            if not holding(side, width):                               # lost on the way down: no slot taken
                out.append(f"   {name}: not in the {side} hand at the slot")
                HOLD.pop(name, None)
                EST.pop(name, None)
                return False
            T_rel = release_ready[side]                               # measured pose used by the release decision
            q = kit.drive(q, {**q, **ajar(side, width, 0.006)}, 6)
            bench.advance(4)
            HOLD.pop(name, None)
            T_rel[2, 3] = skills.BIN_FLOOR
            EST[name] = T_rel                                          # on the bin floor under the hand
            PLACED.add(name)
            E_u = ik.ee_pose(side, q)
            E_u[2, 3] += 0.10
            q, ok = kit.straight(q, side, ik.ee_pose(side, q), E_u, ajar(side, width, 0.006), step=0.015, tmin=0.25)
            q = kit.drive(q, {**q, **kit.opened(side)}, 8)
            used.append(slot)
            kit.bin_exit_arms.add(side)
            slot_hud(selected_slot,'placed')
            bench.advance(5)
            d = np.hypot(*(T_rel[:2, 3] - T_slot[:2, 3])) * 1000
            ok = d < 25
            m_, Tt, dd = match_gt(T_slot[:2, 3])                       # log only: the real socket now at that slot
            out.append(f"   {name}: {'IN BIN' if ok else 'MISSED'} ({d:.1f} mm off slot {slot} by the estimate; truth (log only): {m_.rsplit('_', 1)[0]} "
                       f"{dd:.1f} mm off, {'UPSIDE DOWN' if Tt[2, 2] < -0.9 else 'up' if Tt[2, 2] > 0.9 else 'ON ITS SIDE'}, "
                       f"long side {np.degrees(np.arccos(np.clip(abs(Tt[0, 0]), 0, 1))):.0f} deg off x; the estimate in the hand said "
                       f"{np.degrees(np.arccos(np.clip(abs(T_rel[0, 0]), 0, 1))):.0f} deg)")
            out.append(f"      [{dbg}]")
            return ok
        out.append(f"   {name}: no way into a free {side} slot")
        slot_hud(state='no feasible route')
        return None                                                    # still in the hand

    # ---- both arms at once: two face-up sockets, one per hand, picked and set in the two slots together
    def pick_both(nl, nr):
        """Plan both grasps on one torso pose (nothing moves unless both work), then reach, close and lift together. {side: (name, width, held)} or None."""
        nonlocal q
        if {nl,nr} & retries.blocked:
            return None
        kit.obstacles([nl, nr])
        cl = grasp_plan("left", nl, q, quiet=True)
        if cl is None:
            return None
        t_ = (cl[4]["torso_1"], cl[4]["torso_3"] - cl[4]["torso_1"])
        cr = grasp_plan("right", nr, cl[4], torsos=[t_], quiet=True)  # the right grasp with the left hand already over its socket, same torso
        if cr is None:
            return None
        q_pre = {**cl[4], **{k: cr[4][k] for k in kit.ARM["right"]}}
        kit.plan("set_ignore", [])
        if kit.plan("hits", q_pre):
            return None
        both_open = {**ajar("left", cl[1], PICK_GAP), **ajar("right", cr[1], PICK_GAP)}
        kit.note = f"both hands: pick {nl} and {nr}"
        if plan_updated(nl,cl,'pair_planning') or plan_updated(nr,cr,'pair_planning'):
            return None
        q, ok = kit.go(q, {k: q_pre[k] for k in HOME_KEYS}, both_open)
        if not ok:
            return None
        kit.comp.clear()
        kit.arrive(q, ["left", "right"], tol=0.004, rounds=4)
        if plan_updated(nl,cl,'pair_approach') or plan_updated(nr,cr,'pair_approach'):
            q=kit.q_now()
            return None
        kit.plan("set_tight", True)
        kit.plan("set_ignore", [nl, nr])
        pl = kit.plan("straight", "left", q, cl[3], cl[2], 0.01)
        pr = kit.plan("straight", "right", q, cr[3], cr[2], 0.01)
        if pl and pr:
            q = kit.move(q, {"left": pl, "right": pr}, both_open, None, 0.35)
        kit.arrive(q, ["left", "right"])
        qm = kit.q_now()
        offs_ = {s_: (ik.ee_pose(s_, qm)[:3, 3] - c_[2][:3, 3]) * 1000 for s_, c_ in (("left", cl), ("right", cr))}
        changed=plan_updated(nl,cl,'pair_descent') or plan_updated(nr,cr,'pair_descent')
        if changed or pl is None or pr is None or max(np.linalg.norm(ik.ee_pose(s_, qm)[:3, 3] - c_[2][:3, 3]) for s_, c_ in (("left", cl), ("right", cr))) > 0.005:
            out.append(f"   both hands: did not get down onto {nl} / {nr} (not closing)")
            ups = {s_: kit.plan("straight", s_, q, ik.ee_pose(s_, q), c_[3], 0.015) for s_, c_ in (("left", cl), ("right", cr))}
            q = kit.move(q, {s_: p_ for s_, p_ in ups.items() if p_}, both_open, None, 0.8)
            kit.plan("set_tight", False)
            if not changed and pl is not None and pr is not None:
                for s_,n_ in (('left',nl),('right',nr)):
                    if np.linalg.norm(offs_[s_])>5:
                        defer_socket_retry(n_,'paired approach stopped short')
            return None
        shut = {**kit.closed("left", cl[1]), **kit.closed("right", cr[1])}
        grasp_audit('socket_preclose', 'left', nl, cl[2])
        grasp_audit('socket_preclose', 'right', nr, cr[2])
        head_touch(nl,nr)
        q = kit.drive(q, {**q, **shut}, 10)
        bench.advance(6)
        held_g = {s_: inv(ik.ee_pose(s_, kit.q_now())) @ est_T(n_) for s_, n_ in (("left", nl), ("right", nr))}   # each part in its hand, from its estimate
        for s_,n_,c_ in (('left',nl,cl),('right',nr,cr)):
            centre_socket(s_,n_,held_g[s_],c_[1])
        lifts = {}
        for s_ in ("left", "right"):
            for lift in (0.18, 0.12, 0.08):                            # well up (the planner needs a start clear of the parts), as high as this arm reaches
                E_up = ik.ee_pose(s_, q)
                E_up[2, 3] += lift
                lifts[s_] = kit.plan("straight", s_, q, ik.ee_pose(s_, q), E_up, 0.015)
                if lifts[s_]:
                    break
        q = kit.move(q, {s_: p_ for s_, p_ in lifts.items() if p_}, shut, None, 0.3)
        kit.plan("set_tight", False)
        got, empty = {}, []
        grasp_audit('socket_lift', 'left', nl)
        grasp_audit('socket_lift', 'right', nr)
        for s_, n_, c_ in (("left", nl, cl), ("right", nr, cr)):
            if not lifts.get(s_) or not holding(s_, c_[1]):
                fa_, fb_ = RB.FINGERS[s_]
                qn_ = kit.q_now()
                out.append(f"   {n_}: slipped out on its {c_[0]} pair (not that pair again) [hand at the grasp {np.round(offs_[s_], 1)} mm off, "
                           f"fingers {abs(qn_[fa_]) * 1000:.0f}/{abs(qn_[fb_]) * 1000:.0f} mm (part half-width {c_[1] * 500:.0f}), grasp {c_[5] * 1000:+.0f} mm off centre]")
                SLIPPED.add((n_, c_[0]))
                empty.append(s_)
                continue
            centre_socket(s_,n_,held_g[s_],c_[1])
            HOLD[n_] = (s_, held_g[s_])
            got[s_] = (n_, c_[1], held_g[s_])
        if empty and got:                                              # the empty hand opens and goes home, out of the way of the one still holding
            q = kit.drive(q, {**q, **{k: v for s_ in empty for k, v in kit.opened(s_).items()}}, 10)
            kit.obstacles([v[0] for v in got.values()])
            kit.note = f"{empty[0]} hand home (empty)"
            q, _ = kit.go(q, {k: RB.WORK[k] for s_ in empty for k in kit.ARM[s_]},
                          {**{k: v for s_ in empty for k, v in kit.opened(s_).items()}, **{k: v for s_, v_ in got.items() for k, v in kit.closed(s_, v_[1]).items()}})
        elif empty:
            q = kit.drive(q, {**q, **{k:v for s_ in empty for k,v in kit.opened(s_).items()}},10)
        for s_ in empty:
            defer_socket_retry(nl if s_=='left' else nr,'paired grasp did not hold after lift')
        return got

    def place_both(got):
        """Both held sockets into their own slots on one move: the yaw that turns each arm least, one route, down together, let go together.
        {side: True / False (released) }, or None if no joint move was found (nothing moved, both still held)."""
        nonlocal q
        kit.obstacles([v[0] for v in got.values()])
        kit.plan("set_ignore", [v[0] for v in got.values()])           # the sockets in the hands are not obstacles
        sides = list(got)
        options = {}
        for side in sides:
            n_, w_, held_ = got[side]
            options[side] = placement_prefetch.solve_seeds(ik,side,q,held_,free_of(side,w_),SLOT_IK,RB.WORK)
            if not options[side]:
                return None
        best = None
        combos = bin_slots.paired_options(options,{s:got[s][1] for s in sides})
        pen_ = float(job.get("pair_peg_pen", 1.0))                     # a socket in the outer slot away from its pin-down peg: up to this many seconds of travel traded for the other slot
        if pen_ > 0 and combos:
            far_ = lambda row_: sum(slot_far(got[s][0], tuple(row_[1][s]['slot'])) for s in sides)   # noqa: E731
            if far_(combos[0]):
                combos = sorted(combos, key=lambda row_: row_[0] + pen_ * far_(row_))
                out.append(f"SLOT PAIR PEG SIDE: fastest pair puts a socket away from its peg; now "
                           + ", ".join(f"{got[s][0].rsplit('_', 1)[0]}={bin_slots.name_of(tuple(combos[0][1][s]['slot']))}" for s in sides)
                           + f" ({combos[0][0]:.2f} s, {far_(combos[0])} far)")
        occupied = [EST[n] for n in PLACED if n in EST and n.endswith('_socket')]
        capacity = [(row,bin_slots.completion_capacity(
            [*used,*(tuple(ch['slot']) for ch in row[1].values())],occupied)) for row in combos]
        if capacity:
            needed = max(0,GOAL-len(used)-len(sides))
            best_capacity = max(c for _,c in capacity)
            if best_capacity < needed:
                capacity = [(row,bin_slots.completion_capacity(
                    [*used,*(tuple(ch['slot']) for ch in row[1].values())],occupied,wide_only=False)) for row in combos]
                best_capacity = max(c for _,c in capacity)
            combos = [row for row,c in capacity if c>=min(needed,best_capacity)]
        # Cheap endpoint estimates rank all pairs. Only the first feasible pair
        # gets a full route; do not run a GPU planner for every displayed slot.
        for estimate, chosen in combos[:8]:                          # bound coupled IK work; sequential placement is the fallback
            slot_of = {s:tuple(chosen[s]['slot']) for s in sides}
            yw = {s:chosen[s]['yaw'] for s in sides}
            T_slots = {(s,yw[s]):bin_slots.pose(slot_of[s],yw[s]) for s in sides}
            E_pls = {(s,yw[s]):T_slots[(s,yw[s])] @ inv(got[s][2]) for s in sides}
            for E_pl in E_pls.values():
                E_pl[:3,3] += SAG
            from_table = False
            tab_both = dict(q)
            for s_ in sides:
                t_ = chosen[s_]['q']
                tab_both.update({k: t_[k] for k in kit.ARM[s_]+list(TORSO_KEYS)})
            bases_ = [tab_both,dict(q),{**q,**{k:RB.WORK[k] for k in TORSO_KEYS}}]
            bases_ += [{**tab_both,'torso_3':tab_both['torso_3']-delta} for delta in (.10,.20,.30)]
            for base_ in bases_:
                q_pl = dict(base_)
                for side in sides:
                    sol = ik.solve(side, E_pls[(side, yw[side])], q_pl, iters=150)
                    if sol is None:
                        break
                    q_pl.update(sol)
                else:
                    sol = True
                if sol is not None:
                    if not kit.plan('placement_load',[q_pl])[0]['ok']:
                        sol = None
                        continue
                    from_table = base_ is tab_both
                    break
            if sol is None:
                continue
            travel = max(abs(q_pl[k] - q[k]) * (0.6 if k.endswith("arm_6") else 1.0) for k in HOME_KEYS)
            if travel > 2.0 and not from_table:
                continue
            ups = {}
            for side in sides:
                E_pp = E_pls[(side, yw[side])].copy()
                E_pp[2, 3] += 0.10
                ups[side] = kit.plan("straight", side, q_pl, E_pls[(side, yw[side])], E_pp, 0.01)
            if any(u_ is None for u_ in ups.values()):
                continue
            q_raised={**q_pl,**{k:v for s_ in sides for k,v in ups[s_][-1].items() if k in kit.ARM[s_]}}
            if not kit.plan('placement_load',[q_raised])[0]['ok']:
                continue
            best = (estimate, yw, q_pl, ups)
            break
        if best is None:
            out.append("      (both hands: no slot pose for both)")
            return None
        _, yw, q_pl, ups = best
        out.append('SLOT SELECT both: '+', '.join(f'{s}={bin_slots.name_of(slot_of[s])}' for s in sides)+f'; estimated parallel travel {best[0]:.2f}s')
        aims = {s_: T_slots[(s_, yw[s_])] for s_ in sides}
        q_top = {**q_pl, **{k: v for s_ in sides for k, v in ups[s_][-1].items() if k in kit.ARM[s_]}}
        downs = {}
        for s_ in sides:                                               # each hand down its own straight line, the other hand at its top until the end
            downs[s_] = [{**q_top, **{k: w[k] for k in kit.ARM[s_]}} for w in ups[s_][::-1][1:]] + [{**q_top, **{k: q_pl[k] for k in kit.ARM[s_]}}]
        held_shut = {k: v for s_, (n_, w_, h_) in got.items() for k, v in kit.closed(s_, w_).items()}
        kit.note = "both hands: to the slots"
        T_box = np.eye(4); T_box[2,3] = .0195
        held_boxes = {s:(v[2] @ T_box,(.084,.066,.039)) for s,v in got.items()}
        wps = kit.slot_route(q, {k: q_top[k] for k in HOME_KEYS},held_boxes)
        if wps is None:
            return None
        selected_slots = [{'slot':bin_slots.name_of(slot_of[s]),'part':got[s][0],'hand':s} for s in sides]
        descent = slot_path(wps[-1],downs,held_boxes,.4)
        transport = slot_path(q,{'left':wps,'right':wps},held_boxes) if descent is not None else None
        if transport is None:
            slot_hud(selected_slots,'blocked')
            return None
        slot_hud(selected_slots,'placing')
        q2 = kit.play(q,transport,held_shut)
        kit.arrive(q2, sides, tol=0.0015, rounds=3, learn=0.)          # do not learn fast transit lag into both descent targets
        q = kit.play(q2,descent,held_shut)
        res = {}
        q, release_ready = confirm_placement(q,got,aims)
        let = {s:got[s] for s in release_ready}
        loose = {k: v for s_, (n_, w_, h_) in let.items() for k, v in ajar(s_, w_, 0.006).items()}
        T_rel = release_ready
        q = kit.drive(q, {**q, **loose}, 6)
        bench.advance(4)
        for s_, (n_, w_, h_) in let.items():
            HOLD.pop(n_, None)
            T_rel[s_][2, 3] = skills.BIN_FLOOR
            EST[n_] = T_rel[s_]
            PLACED.add(n_)
        rise = {}
        for s_ in let:
            E_u = ik.ee_pose(s_, q)
            E_u[2, 3] += 0.10
            rise[s_] = kit.plan("straight", s_, q, ik.ee_pose(s_, q), E_u, 0.015)
        q = kit.move(q, {s_: p_ for s_, p_ in rise.items() if p_}, {**held_shut, **loose}, None, 0.25)
        q = kit.drive(q, {**q, **{k: v for s_ in let for k, v in kit.opened(s_).items()}}, 8)
        bench.advance(5)
        for s_, (n_, w_, h_) in let.items():
            d = np.hypot(*(T_rel[s_][:2, 3] - aims[s_][:2, 3])) * 1000
            ok = d < 25
            m_, Tt, dd = match_gt(aims[s_][:2, 3])                     # log only
            used.append(slot_of[s_])
            out.append(f"   {n_}: {'IN BIN' if ok else 'MISSED'} ({d:.1f} mm off slot {slot_of[s_]} by the estimate; truth (log only): {m_.rsplit('_', 1)[0]} "
                       f"{dd:.1f} mm off, {'UPSIDE DOWN' if Tt[2, 2] < -0.9 else 'up' if Tt[2, 2] > 0.9 else 'ON ITS SIDE'}) [both hands]")
            res[s_] = ok
        kit.bin_exit_arms.update(let)
        slot_hud(selected_slots,'placed' if len(let)==len(got) else 'partial')
        for s_ in got:
            if s_ not in let:
                n_,w_,_ = got[s_]
                if holding(s_,w_):
                    res[s_] = None                                     # kept in hand after bounded arrival recovery
                else:
                    HOLD.pop(n_,None)
                    EST.pop(n_,None)
                    res[s_] = False
        return res

    # ---- frontal handover: A (left) holds it, B (right) takes it level and turns the opening up
    PART_GEOM = {"socket": ((0.084, 0.066, 0.039), 0.0195, 0.0195),   # box, its centre along the part's z, where B's pads go along z
                 "peg": ((0.072, 0.054, 0.051), 0.0255, 0.0105)}      # peg: B's pads across the middle of the plate (the back grasp's place)

    def handover(name, width_a, held_a, turn=-90, A="left", kind="socket"):
        with kit.normal_handover():
            out.append(f'HANDOVER NORMAL SPEED: {name}; same finite velocity/acceleration limits as ordinary free motion')
            return handover_motion(name,width_a,held_a,turn,A,kind)

    def handover_motion(name, width_a, held_a, turn=-90, A="left", kind="socket"):
        """A gives, B takes. A left: B is the right hand (y -). A right: everything mirrored in y. A socket face-down (opening along A's tool) and a peg pin up
        (pin against A's tool) both come out of B's -90 deg turn the way they go in: opening up / pin down."""
        nonlocal q
        dims_, zc_, mid_ = PART_GEOM[kind]
        B = "right" if A == "left" else "left"
        sy = 1.0 if A == "left" else -1.0
        if kind == 'socket':
            centre_socket(A,name,held_a,width_a)
        T_ = kit.true_T(name)
        axis_b = "y" if abs((inv(T_)[:3, :3] @ ik.ee_pose(A, q)[:3, 0])[0]) > 0.7 else "x"   # B closes on the pair A does not hold
        w_b = grasp.WIDTH[kind][axis_b]
        c_now = ik.ee_pose(A, q)[:3, 0]
        torso = {k: RB.WORK[k] for k in TORSO_KEYS}
        sA, best_ = None, 9.0
        home_A = {k: RB.WORK[k] for k in kit.ARM[A]}
        for sa_ in ((1.0, -1.0) if c_now[0] >= 0 else (-1.0, 1.0)):    # the solution nearest the home arm (a wrapped branch leaves A stuck at B's hand)
            E_A = grasp._ee(np.array([1.0, 0, 0]) * sa_, np.array([0, -sy, 0]), H, 0.0)
            c_held = (held_a @ np.array([0, 0, mid_, 1.0]))[:3]        # the part's middle in A's hand (an off-centre grasp moves it)
            E_A[:3, 3] += H - (E_A[:3, :3] @ c_held + E_A[:3, 3])      # the socket's centre (not the pads) at the handover spot
            for seed_A in ({**q, **torso, **home_A}, {**q, **torso}):
                s_ = ik.solve(A, E_A, seed_A, iters=150)
                if s_:
                    d_ = max(abs(s_[k] - home_A[k]) for k in home_A)
                    if d_ < best_:
                        sA, best_ = s_, d_
        if sA is not None:
            out.append(f"      [handover pose {A} arm: {[round(float(sA[k]), 2) for k in kit.ARM[A]]}, {best_:.2f} rad from home at most]")
        if sA is None:
            out.append(f"   {name}: A has no IK at the handover pose")
            return None
        kit.obstacles([name])
        T_goal = ik.ee_pose(A,{**q,**torso,**sA}) @ held_a
        E_Bw = grasp.handover_receiver(T_goal,axis_b,B,mid_,.22)
        sBw = ik.solve(B, E_Bw, {**q, **torso, **sA}, iters=150)
        goal = {**torso, **{k: sA[k] for k in kit.ARM[A]}}
        if sBw:
            goal.update({k: sBw[k] for k in kit.ARM[B]})
        else:
            out.append(f'   {name}: B has no IK at the face-normal wait pose')
            return None
        if kind == 'socket':
            E_receive = grasp.handover_receiver(T_goal,axis_b,B,mid_)
            held_expected = inv(E_receive) @ T_goal
            slot_prefetch.submit(name,B,{**q,**goal},held_expected,free_of(B,w_b),SLOT_IK,RB.WORK)
        kit.note = "handover: A in front of the chest, B beside it"
        T_box = np.eye(4)
        T_box[2, 3] = zc_                                              # the part's box centre in its frame (origin on the back face)
        q, ok = kit.go(q, goal, {**kit.closed(A, width_a), **kit.opened(B)}, {A: (held_a @ T_box, dims_)})   # the part in A's hand checked too
        if not ok:                                                     # its neighbours in the way: up higher first, then again
            E_hi = ik.ee_pose(A, q)
            E_hi[2, 3] += 0.10
            q, ok_hi = kit.straight(q, A, ik.ee_pose(A, q), E_hi, kit.closed(A, width_a), {A: (held_a @ T_box, dims_)}, tmin=0.4)
            if ok_hi:
                q, ok = kit.go(q, goal, {**kit.closed(A, width_a), **kit.opened(B)}, {A: (held_a @ T_box, dims_)})
        if not ok:
            out.append(f"   {name}: no path to the handover pose")
            return None
        if kind == 'socket':
            centre_socket(A,name,held_a,width_a)
        else:
            settle_arm(A, q)                                           # the giver's wrist where it was sent before B aims at the peg (a trailing wrist turned it away: B closed on nothing)
        previous_q = q
        measured = kit.q_now()
        if kind == 'socket':
            q,Tn,E_B = grasp.handover_approach(measured,held_a,A,B,axis_b,mid_,ik.ee_pose)
        else:
            Tn = kit.true_T(name)
            E_B = grasp.handover_receiver(Tn,axis_b,B,mid_)
        # Small durable record for offline replay; no physics steps or camera work.
        audit_path = pathlib.Path(job.get('_log_path',str(pathlib.Path(OUT)/'job.log'))).with_name('handover_approach.jsonl')
        T_command = ik.ee_pose(A,previous_q) @ held_a
        error_mm = float(np.linalg.norm(Tn[:3,3]-T_command[:3,3])*1000)
        error_deg = float(np.degrees(R.from_matrix(Tn[:3,:3] @ T_command[:3,:3].T).magnitude()))
        audit_id = f'{name}:{bench.ticks}'
        record = dict(event='approach',id=audit_id,name=name,giver=A,receiver=B,kind=kind,
                      q_command=q,q_previous=previous_q,q_measured=measured,held=held_a,box=T_box,dims=dims_,axis=axis_b,mid=mid_,
                      target=E_B,part_target=Tn,position_error_mm=error_mm,angle_error_deg=error_deg,
                      ticks=bench.ticks,wall=time.time())
        with audit_path.open('a') as f:
            f.write(json.dumps(record,default=lambda x:np.asarray(x).tolist())+'\n')
        model_error = float(np.linalg.norm(Tn-(ik.ee_pose(A,q)@held_a)))
        out.append(f'HANDOVER FRAME {name}: previous command tracking error {error_mm:.2f} mm / {error_deg:.2f} deg; '
                   f'approach target/model matrix error {model_error:.2g}; replay {audit_path}')
        q, ok = kit.straight(q, B, ik.ee_pose(B, q), E_B,
                            {**kit.closed(A, width_a), **kit.opened(B)},
                            {A:(held_a @ T_box,dims_)},tmin=0.45)
        with audit_path.open('a') as f:
            f.write(json.dumps(dict(event='result',id=audit_id,ok=bool(ok),
                                   hit=kit.plan('last_hit') if not ok else '',wall=time.time()))+'\n')
        if not ok:
            out.append(f"   {name}: B could not come in onto the socket")
            return None
        kit.arrive(q, [B], rounds=3)
        w_other = [w for w in grasp.WIDTH[kind].values() if abs(w - w_b) > 1e-6][0]
        q = kit.drive(q, {**q, **kit.closed(B, min(w_b, w_other))}, 12)   # closed far enough for either pair: the fingers stop on whichever is across them
        bench.advance(4)
        if not holding(B, w_b) and holding(B, w_other):                # the other pair is between B's fingers: the part sits turned 90 deg from its estimate
            out.append(f"   {name}: {B}'s fingers stopped at the {w_other * 1000:.0f} mm pair, not the {w_b * 1000:.0f} mm one: its estimate turned 90 deg about its axis")
            Rz90 = np.eye(4)
            Rz90[:3, :3] = R.from_euler("z", 90, degrees=True).as_matrix()
            Rz90[:3, 3] = (np.eye(3) - Rz90[:3, :3]) @ np.array([0, 0, mid_])   # about the part's axis through its middle
            held_a[:] = held_a @ Rz90
            HOLD[name] = (A,held_a)
            w_b = w_other
        q = kit.drive(q, {**q, **kit.closed(B, w_b)}, 6)
        if not holding(B,w_b):                                       # Gap differs from the part: A keeps it while B retreats.
            out.append(f"   {name}: {B} hand closed on nothing at the handover, {A} keeps it (fingers {[round(abs(kit.q_now()[f_]) * 1000, 1) for f_ in RB.FINGERS[B]]} mm, part half-width {w_b * 500:.0f} mm)")
            q = kit.drive(q, {**q, **kit.opened(B)}, 8)
            E_bk = ik.ee_pose(B, q)
            E_bk[1, 3] += -sy * 0.12
            q, _ = kit.straight(q, B, ik.ee_pose(B, q), E_bk, {**kit.closed(A, width_a), **kit.opened(B)}, step=0.015, tmin=0.3)
            return None
        # Determine the receiver's grip while A still holds, before releasing A.
        held_b = inv(ik.ee_pose(B, kit.q_now())) @ est_T(name)
        if kind == 'socket':
            centre_socket(B,name,held_b,w_b)
        elif str(job.get("peg_centre", "1")) != "0":                  # the peg's plate between B's pads: its place along the closing axis read off the fingers
            centre_socket(B,name,held_b,w_b,grasp.MID['peg'])
        q = kit.drive(q, {**q, **kit.opened(A)}, 10)
        E_aw = ik.ee_pose(A, q)
        E_aw[1, 3] += sy * 0.15
        HOLD[name] = (B, held_b)
        T_x = kit.true_T(name)
        out.append(f"      [handover {A}->{B}: opening points {np.round(-T_x[:3, 2], 2)} (want {'-y' if A == 'left' else '+y'}), "
                   f"B tool {np.round(ik.ee_pose(B, kit.q_now())[:3, 2], 2)}, socket in B: axis {np.round(held_b[:3, 2], 2)}]")
        Tn = kit.true_T(name)
        ctr = Tn[:3, 3] + Tn[:3, :3] @ np.array([0, 0, mid_])
        E_now = ik.ee_pose(B, q)
        Rx = R.from_euler("x", sy * turn, degrees=True).as_matrix()  # face-down: the opening faces B, -90 turns it up (mirrored: +90)
        E_pitch = np.eye(4)
        E_pitch[:3, :3] = Rx @ E_now[:3, :3]
        E_pitch[:3, 3] = Rx @ (E_now[:3, 3] - ctr) + ctr
        E_pitch[1, 3] -= sy * 0.06                                     # B pulls out to its own side while it turns: clear of A's fingers
        pa = []
        for d_ in ((0, sy * 0.15, 0), (0, sy * 0.08, 0.08), (0, sy * 0.10, 0), (0, 0, 0.12), (-0.10, sy * 0.05, 0), (0, sy * 0.06, 0)):   # straight out of B's way; this arm's IK may not reach the first
            E_aw = ik.ee_pose(A, q)
            E_aw[:3, 3] += d_
            pa = kit.plan("straight", A, q, ik.ee_pose(A, q), E_aw, 0.015) or []
            if pa:
                break
        pb = kit.plan("straight", B, q, E_now, E_pitch, 0.02) or []
        if not pa or not pb:
            out.append(f"      (handover back-off: A path {'ok' if pa else 'NONE'}, B turn {'ok' if pb else 'NONE'})")
        return w_b, held_b, {A: pa, B: pb}                            # played by place as the start of one smooth move to the slot

    # ---- would `side` reach a free slot with the grasp it would take on `name`? (IK only, nothing moves)
    def can_place(side, name):
        o_ = "right" if side == "left" else "left"
        checked_ = set()
        for axes_ in (("x", "y"), ("y",), ("x",)):                     # the best grasp first; if its pair has no free slot (a 66 mm grip needs empty neighbours), each pair alone
            ch = grasp_plan(side, name, {**q, **{k: RB.WORK[k] for k in kit.ARM[o_]}}, quiet=True, axes=axes_)
            if ch is None:
                continue
            key_ = (ch[0],tuple(np.asarray(ch[2]).ravel()),tuple(sorted(ch[4].items())))
            if key_ in checked_:
                continue
            checked_.add(key_)
            if place_ok(side, name, ch):
                return ch                                              # the grasp itself (the pick reuses it)
        return None

    def place_ok(side, name, ch):
        """Check release pose, above-bin reach, load and mesh clearance before grasp."""
        o_ = "right" if side == "left" else "left"
        held_ = inv(ch[2]) @ kit.true_T(name)                          # the socket in the hand as it will be held
        # Both physical jaws converge to an approximately +8 mm centre in
        # this gripper. This is a shared preflight prior; execution still uses
        # the measured centre after closing, never this estimate.
        held_[0,3] += .008 - (held_ @ np.array([0.,0.,.0195,1.]))[0]
        poses_ = {n:kit.true_T(n) for n in kit.PARTS}
        box_=np.eye(4);box_[2,3]=.0195
        placement_previews.pop((name,side),None)
        def feasible_(goal_,target_):
            import placement_targets
            rows_ = kit.plan('placement_preview',side,ch[4],[(0,goal_,target_)],
                             {side:(held_@box_,(.084,.066,.039))},poses_,[name])
            rows_ = placement_targets.feasible(rows_,lambda qs_:kit.wait(curobo_client.valid_in_scene,poses_,[name],qs_))
            if not rows_:return False
            placement_previews[(name,side)] = dict(slot=slot,yaw=yaw,q=rows_[0]['q'],held=held_.copy())
            return True
        for slot in free_of(side, ch[1]):                              # any free slot (a 66 mm grip: neighbours empty)
            for yaw in bin_slots.yaws(slot):
                T_slot = np.eye(4)
                T_slot[:3, :3] = R.from_euler("z", yaw).as_matrix()
                T_slot[:3, 3] = [slot[0], slot[1], skills.BIN_FLOOR + RELEASE_UP]
                E_pl = T_slot @ inv(held_)
                tab_ = [{**ch[4], **t_} for cl_ in ("x", "y") for t_ in [SLOT_IK.get(f"{side}|{slot[0]:.3f},{slot[1]:.3f}|{yaw:.2f}|{cl_}")] if t_]
                for k_s, seed_ in enumerate(tab_ + [ch[4], {**ch[4], **{k: RB.WORK[k] for k in TORSO_KEYS}}]):   # the table's solved poses first
                    sol_ = ik.solve(side, E_pl, seed_, iters=300)
                    if sol_ is None:
                        continue
                    moving_ = kit.ARM[side] + list(TORSO_KEYS)
                    travel_ = max(abs(sol_.get(k, seed_[k]) - ch[4][k]) * (0.6 if k == f"{side}_arm_6" else 1.0) for k in moving_)
                    if k_s < len(tab_) or travel_ <= 2.0:              # as place() takes it: a table pose, or no joint swinging round (> ~115 deg)
                        if feasible_({**seed_,**sol_},E_pl):
                            return True
        for slot in free_of(side, ch[1]):                              # last: the global IK, as placing itself does
            for yaw in bin_slots.yaws(slot):
                T_slot = np.eye(4)
                T_slot[:3, :3] = R.from_euler("z", yaw).as_matrix()
                T_slot[:3, 3] = [slot[0], slot[1], skills.BIN_FLOOR + RELEASE_UP]
                q_h = {**q, **{k: RB.WORK[k] for k in HOME_KEYS}}
                sol_ = kit.wait(curobo_client.ik, q_h, {f"ee_{side}": T_slot @ inv(held_), f"ee_{o_}": ik.ee_pose(o_, q_h)})
                if sol_ is not None and max(abs(sol_.get(k, ch[4][k]) - ch[4][k]) for k in kit.ARM[side]) <= 2.0:
                    if feasible_({**q_h,**sol_},T_slot@inv(held_)):
                        return True
        return False

    # ---- put a held socket back where it lay (a step after the pick failed)
    def set_back(side, name, width, held, T_rest, also_held=()):
        nonlocal q
        try:
            SHOW_BACK.pop(name, None)                                  # set down: no carry from a show pose follows
        except NameError:                                              # (set_back exercised on its own by the tests)
            pass
        E_rest = T_rest @ inv(held)
        E_rest[2, 3] += 0.005
        E_above = E_rest.copy()
        E_above[2, 3] += 0.12
        boxes = None
        if name.endswith('_socket'):
            centre = np.eye(4); centre[2,3] = .0195
            boxes = {sd:(h @ centre,(.084,.066,.039))
                     for n,(sd,h) in HOLD.items() if n.endswith('_socket')}
            boxes[side] = (held @ centre,(.084,.066,.039))
        kit.obstacles([name, *also_held])
        kit.note = f"{side}: set {name} back down"
        q2, ok = kit.go_pose(q, side, E_above, kit.closed(side, width), boxes)
        if not ok:
            return False
        q = q2
        kit.plan("set_tight", True)
        q, ok = kit.straight(q, side, E_above, E_rest, kit.closed(side, width), boxes, tmin=0.5)
        if not ok and name.endswith('_socket'):
            kit.plan("set_tight", False)
            out.append(f"   {name}: set-back descent blocked; keeping the grip and held pose")
            return False
        q = kit.drive(q, {**q, **kit.opened(side)}, 10)
        HOLD.pop(name, None)
        EST[name] = T_rest.copy()                                      # where it was set down
        E_u = ik.ee_pose(side, q)
        E_u[2, 3] += 0.10
        q, _ = kit.straight(q, side, ik.ee_pose(side, q), E_u, kit.opened(side), step=0.015)
        kit.plan("set_tight", False)
        out.append(f"   {name}: set back down")
        return True

    def drop_free(side, name, width, held):
        """Last resort for a socket still in the hand: set down as it is held (turned however) at a free spot on this hand's side, off the bin. True if let go."""
        T_now = ik.ee_pose(side, kit.q_now()) @ held
        crn_ = np.array([[sx * 0.042, sy * 0.033, z_, 1.0] for sx in (-1, 1) for sy in (-1, 1) for z_ in (0.0, 0.039)])
        oth_ = [kit.true_T(m)[:2, 3] for m in kit.PARTS if m != name and abs(kit.true_T(m)[0, 3]) < 0.6]
        sy_ = 1.0 if side == "left" else -1.0
        for xy_ in [(x_, sy_ * y_) for y_ in (0.15, 0.20, 0.25, 0.30, 0.10) for x_ in (0.42, 0.47, 0.52)]:
            if any(np.linalg.norm(np.array(xy_) - o) < 0.12 for o in oth_):
                continue
            T_d = T_now.copy()
            T_d[:2, 3] = xy_
            T_d[2, 3] += (TABLE + 0.005) - min((T_d @ c_)[2] for c_ in crn_)
            if set_back(side, name, width, held, T_d):
                out.append(f"   {name}: set down at {xy_} as it was held (no slot, no way back)")
                return True
        return False

    def drop_last(side, name, width):
        """The very last resort for a socket stuck in the hand (no slot, no set-down, no drop_free): the arm home, then over a spot of the table with nothing
        under it on this hand's side, straight down as far as it goes, let go (it lands however; the hand is free for the pegs). True if let go."""
        nonlocal q
        if str(job.get("socket_drop_last", "1")) == "0":
            return False
        kit.obstacles([name])
        q, _ = kit.go(q, {k: RB.WORK[k] for k in kit.ARM[side]}, kit.closed(side, width))
        oth_ = [kit.true_T(m)[:2, 3] for m in kit.PARTS if m != name and abs(kit.true_T(m)[0, 3]) < 0.6]
        sy_ = 1.0 if side == "left" else -1.0
        E0 = ik.ee_pose(side, q)
        for xy_ in [(x_, sy_ * y_) for y_ in (0.22, 0.28, 0.16, 0.32) for x_ in (0.40, 0.45, 0.35, 0.50)]:
            if any(np.linalg.norm(np.array(xy_) - o) < 0.13 for o in oth_):
                continue
            E1 = E0.copy()
            E1[:2, 3] = xy_
            q1_, ok1 = kit.straight(q, side, E0, E1, kit.closed(side, width), tmin=0.4) if np.linalg.norm(E1[:2, 3] - E0[:2, 3]) > 0.005 else (q, True)
            if not ok1:
                continue
            q = q1_
            for dz_ in (0.20, 0.15, 0.10, 0.06):                       # as low as a straight path goes
                E2 = ik.ee_pose(side, q).copy()
                E2[2, 3] -= dz_
                q2_, ok2 = kit.straight(q, side, ik.ee_pose(side, q), E2, kit.closed(side, width), tmin=0.4)
                if ok2:
                    q = q2_
                    break
            q = kit.drive(q, {**q, **kit.opened(side)}, 15)
            bench.advance(60)
            HOLD.pop(name, None)
            EST.pop(name, None)
            E3 = ik.ee_pose(side, q).copy()
            E3[2, 3] += 0.10
            q, _ = kit.straight(q, side, ik.ee_pose(side, q), E3, kit.opened(side), step=0.015)
            q, _ = kit.go(q, {k: RB.WORK[k] for k in kit.ARM[side]}, kit.opened(side))
            out.append(f"   {name}: let go over a free spot of the table at {np.round(xy_, 2)} (nothing else worked); on with the rest")
            return True
        return False

    # ---- a socket on its side / standing: grip the horizontal pair that is not its axis, turn it 90 deg about the fingers, drop it from 2 cm
    def flip_drop_once(name):
        """Plan first, then move: for each hand, a grasp, the lift and a tilt that lands it face-up (face-down only if no hand can tip it face-up).
        Only a plan that works end to end is executed (no picking up just to put it back)."""
        nonlocal q
        if name in retries.blocked:
            return False
        head_consume(name)
        T_rest = kit.true_T(name).copy()
        if rest_of(T_rest) in ('up','down'):
            return False
        Rm = T_rest[:3, :3]
        ax = "x" if abs(Rm[2, 0]) < abs(Rm[2, 1]) else "y"            # the more horizontal of the socket's x / y: turning about it stands the axis up
        near = "left" if T_rest[1, 3] > 0 else "right"
        if free_of("left") and not free_of("right"):                   # the hand that will put it in: it tips it over, on its own side
            near = "left"
        elif free_of("right") and not free_of("left"):
            near = "right"
        arms = (near, "right" if near == "left" else "left")
        arms = tuple(sorted(arms, key=lambda a_: a_ in FLIP_FAIL.get(name, ())))
        y_side = 0.25 if near == "left" else -0.25
        corners = np.array([[sx * 0.042, sy * 0.033, z_] for sx in (-1, 1) for sy in (-1, 1) for z_ in (0.0, 0.039)])
        ctr0 = T_rest[:3, 3] + Rm @ np.array([0, 0, grasp.MID["socket"]])
        c = Rm @ grasp.AXES[ax]
        c /= np.linalg.norm(c)
        kit.obstacles([name])

        def tilt_of(E_hold, deg, sg, T_hold, ctr_):
            Rc = R.from_rotvec(sg * np.radians(deg) * c).as_matrix()
            E_t = np.eye(4)
            E_t[:3, :3] = Rc @ E_hold[:3, :3]
            E_t[:3, 3] = Rc @ (E_hold[:3, 3] - ctr_) + ctr_
            T_t = np.eye(4)
            T_t[:3, :3] = Rc @ T_hold[:3, :3]
            T_t[:3, 3] = Rc @ (T_hold[:3, 3] - ctr_) + ctr_
            low = min((T_t[:3, :3] @ k_ + T_t[:3, 3])[2] for k_ in corners)
            E_t[2, 3] += (TABLE + 0.02) - low                          # the lowest corner 2 cm above the table
            return E_t, (Rc @ T_hold[:3, :3])[2, 2]

        others = [kit.true_T(m)[:2, 3] for m in kit.PARTS if m != name and abs(kit.true_T(m)[0, 3]) < 1.5]
        free_spots = [np.array([x_, y_]) for x_ in np.arange(0.42, 0.57, 0.035) for y_ in np.arange(-0.36, 0.37, 0.05)   # always a free spot well out in front (the
                      if not (x_ > 0.55 and abs(y_) < 0.23) and all(np.linalg.norm(np.array([x_, y_]) - o_) > 0.12 for o_ in others) and in_view((x_, y_))]   # head camera sees it whole), never where it lay
        spots_of = {near: sorted(free_spots, key=lambda v_: np.linalg.norm(v_ - np.array([0.48, 0.22 if y_side > 0 else -0.22])))[:8],
                    ("right" if near == "left" else "left"): sorted(free_spots, key=lambda v_: np.linalg.norm(v_ - np.array([0.48, 0.0])))[:8]}   # the other hand: the middle (the placing hand reaches it)
        spots = spots_of[near]
        plan_ = None
        why_flip = []
        body_candidates = []
        body_plans = []
        body_torso = None
        for want_up in (True,):                                          # face-up only (face-down would need a handover; leave it if no hand can tip it face-up)
            for side in arms:
                o_ = "right" if side == "left" else "left"
                ch = grasp_plan(side, name, {**q, **{k: RB.WORK[k] for k in kit.ARM[o_]}}, quiet=True, axes=(ax,))
                if ch is None:
                    why_flip.append(f"{side}: no grasp on the {ax} pair")
                    continue
                q_pre, Tg = ch[4], ch[2]
                sg_ = ik.solve(side, Tg, q_pre, iters=150)
                if sg_ is None:
                    why_flip.append(f"{side}: no IK at the grasp")
                    continue
                n_spots = 0
                q_g = {**q_pre, **sg_}
                for lift in (0.18, 0.12, 0.08):
                    E_up = Tg.copy()
                    E_up[2, 3] += lift
                    up_p = kit.plan("straight", side, q_g, Tg, E_up, 0.015)
                    if not up_p:
                        why_flip.append(f"{side}: no lift {lift}")
                        continue
                    for spot in spots_of[side]:                        # tip it over here, or carried to a free spot
                        d_ = np.r_[spot - ctr0[:2], 0.0]
                        E_mv = E_up.copy()
                        E_mv[:3, 3] += d_
                        mv_p = up_p if not d_.any() else kit.plan("straight", side, up_p[-1], E_up, E_mv, 0.015)
                        if not mv_p:
                            continue
                        n_spots += 1
                        T_mv = T_rest.copy()
                        T_mv[:3, 3] += d_ + np.array([0, 0, lift])
                        for deg in (50, 65, 40):                       # past the tipping point (~31 deg on its side): 50 tips it over at once
                            for sgn in (1.0, -1.0):
                                E_t, zz = tilt_of(E_mv, deg, sgn, T_mv, ctr0 + d_ + np.array([0, 0, lift]))
                                if (zz > 0) != want_up or abs(zz) < np.sin(np.radians(deg)) - 0.05:
                                    continue
                                body_candidates.append(dict(side=side,start=mv_p[-1],target=E_t,held=inv(Tg)@T_rest))
                                body_plans.append((side,want_up,deg,sgn,d_,ch,lift))
                                if ik.solve(side, E_t, mv_p[-1], iters=150) is None:   # the tilted end itself out of reach: not this one
                                    continue
                                if kit.plan("straight", side, mv_p[-1], E_mv, E_t, 0.01):
                                    plan_ = (side, want_up, deg, sgn, d_, ch, lift)
                                    break
                            if plan_:
                                break
                        if plan_:
                            break
                    if plan_:
                        break                                          # the highest lift that works
                if plan_:
                    break
            if plan_:
                break
        if plan_ is None and body_candidates:
            body_plan = kit.plan('turnover_body',body_candidates)
            if body_plan is not None:
                plan_ = body_plans[body_plan['index']]
                body_torso = body_plan['torso']
                out.append(f'TURNOVER BODY {name}: fixed torso could not tilt; load-safe mesh-checked posture {body_torso}, {body_plan["checked"]} IK candidates')
        if plan_ is None:
            out.append(f"   {name}: no hand can pick it and tip it over (left where it is) [{'; '.join(why_flip[:6])}; {len(spots)} free spots]")
            for s_ in ("left", "right"):                               # why: each hand's grasp search, reasons logged
                if grasp_plan(s_, name, q) is None:
                    out.append(f"      ({s_}: no grasp at all)")
            return False
        side, want_up, deg, sgn, d_, ch_, lift_ = plan_
        if plan_updated(name,ch_,'flip_planning'):
            raise ChangedTurnoverPose(name)
        r = pick(side, name, axes=(ax,), first=ch_, lift_to=lift_,expected_pose=T_rest)
        if r is None:
            out.append(f"   {name}: the planned pick did not work")
            FLIP_FAIL.setdefault(name, set()).add(side)
            return False
        width = r[1]
        if d_.any():                                                   # carry it to the free spot at the same height
            E0 = ik.ee_pose(side, q)
            E1 = E0.copy()
            E1[:3, 3] += d_
            kit.note = f"{side}: carry {name} to a free spot"
            q, ok = kit.straight(q, side, E0, E1, kit.closed(side, width), step=0.015, tmin=0.5)
            out.append(f"   {name}: carried {np.linalg.norm(d_) * 100:.0f} cm to a free spot to tip it over")
        E = ik.ee_pose(side, kit.q_now() if body_torso is not None else q)
        Tn = kit.true_T(name)
        ctr = Tn[:3, 3] + Tn[:3, :3] @ np.array([0, 0, grasp.MID["socket"]])
        for deg_, sgn_ in [(deg, sgn)] + [(d_, s_) for d_ in (40, 55, 70) for s_ in (1.0, -1.0) if (d_, s_) != (deg, sgn)]:
            E_t, zz = tilt_of(E, deg_, sgn_, Tn, ctr)
            if (zz > 0) != want_up or abs(zz) < np.sin(np.radians(deg_)) - 0.05:
                continue
            kit.note = f"{side}: tilt {name} {deg_} deg and drop it"
            if body_torso is not None:
                # Rebuild from the measured grip, not the pre-pick nominal box.
                measured = kit.q_now()
                actual_held = HOLD[name][1]
                actual_plan = kit.plan('turnover_body',[dict(side=side,start=measured,target=E_t,held=actual_held)],(body_torso,))
                if actual_plan is None:
                    continue
                route = actual_plan['route']
                q2 = kit.move(measured,{'left':route,'right':route},kit.closed(side,width),actual_plan['held_boxes'])
                observed = ik.ee_pose(side,kit.q_now())
                angle = R.from_matrix(observed[:3,:3].T@E_t[:3,:3]).magnitude()
                ok = q2 is not measured and np.linalg.norm(observed[:3,3]-E_t[:3,3])<.01 and angle<np.radians(5.)
                if not ok:
                    q = q2
                    E = ik.ee_pose(side,kit.q_now())
                    Tn = kit.true_T(name)
                    ctr = Tn[:3,3]+Tn[:3,:3]@np.array([0,0,grasp.MID['socket']])
            else:
                q2, ok = kit.straight(q, side, E, E_t, kit.closed(side, width), step=0.01, tmin=0.6)   # local only: a global IK here crossed the arms
            if not ok or q2 is q:
                continue
            q = q2
            T_release = ik.ee_pose(side, kit.q_now()) @ HOLD[name][1]
            pending_drop[name] = (T_release[:3,3] + .0195*T_release[:3,2])[:2].copy()
            q = kit.drive(q, {**q, **kit.opened(side)}, 10)
            HOLD.pop(name, None)
            EST.pop(name, None)                                        # fell: where it lies now is measured by the next look
            bench.advance(40)
            E_u = ik.ee_pose(side, q)
            E_u[2, 3] += 0.08                                          # straight up first (open fingers pass the fallen socket), then away
            q, _ = kit.straight(q, side, ik.ee_pose(side, q), E_u, kit.opened(side), step=0.015)
            E_b = ik.ee_pose(side, q)
            E_b[:3, 3] -= 0.06 * E_b[:3, 2]
            q, _ = kit.straight(q, side, ik.ee_pose(side, q), E_b, kit.opened(side), step=0.015)
            out.append(f"   {name}: {side} hand tilted it {deg_} deg and dropped it (truth, log only: {rest_of(GT(name))})")
            LAST_TILT[0] = side
            return True
        E_d = E.copy()                                                 # the planned tilt failed on the real pose: set it back down
        E_d[2, 3] -= (Tn[2, 3] - T_rest[2, 3]) - 0.005
        q, _ = kit.straight(q, side, E, E_d, kit.closed(side, width), step=0.015)
        q = kit.drive(q, {**q, **kit.opened(side)}, 10)
        HOLD.pop(name, None)
        EST[name] = T_rest.copy()
        E_u = ik.ee_pose(side, q)
        E_u[2, 3] += 0.10
        q, _ = kit.straight(q, side, ik.ee_pose(side, q), E_u, kit.opened(side), step=0.015)
        out.append(f"   {name}: planned tilt failed, set back down")
        return False
    def flip_drop(name):
        nonlocal q
        # An observation update before closure is not a failed physical grasp.
        # Rebuild the entire pick/lift/tilt chain once from the existing newest
        # pose. Actual grasp failures still use the deferred retry mechanism.
        for attempt in range(2):
            try:
                return flip_drop_once(name)
            except ChangedTurnoverPose:
                q = kit.q_now()
                if name in HOLD or name in retries.blocked:
                    return False
                head_consume(name)
                if rest_of(kit.true_T(name)) not in ('side','standing'):
                    return False  # ordinary up/down flow handles the new state
                if attempt == 0:
                    out.append(f'TURNOVER REPLAN {name}: current observed pose; rebuild pick and tilt, no rescan')
                else:
                    out.append(f'TURNOVER REPLAN {name}: pose changed twice; no closure on stale target')
        return False

    # ---- the flow
    socks = [n for n in kit.PARTS if n.endswith("_socket")]
    rest = {n: rest_of(kit.true_T(n)) if (n in EST or n in HOLD) else "unseen" for n in socks}
    out.append("sockets: " + ", ".join(f"{n.rsplit('_', 1)[0]} {r}" for n, r in rest.items()))
    in_bin = []
    if PEGTEST:                                                        # the bin is full already: its sockets under made-up names (the bin look reads them)
        for n in [n for n in EST if n.endswith("_socket") and EST[n][0, 3] > 0.6]:
            del EST[n]
        names_ = [n for n in rng_.permutation([f"{sh}_socket" for sh in shape_mod.SHAPES]) if n not in EST][:4]
        for n, T_b in zip(names_, BIN_SET):
            EST[n] = T_b
        in_bin = list(names_)
        used.extend(tuple(T_b[:2,3]) for T_b in BIN_SET)
        PLACED.update(in_bin)
    halted = False                                                     # a socket is stuck in a hand: nothing more this phase
    side_only_finish = False
    tried = set()
    flips = 0
    defer_relays = True
    relay_pending = set()
    PEG_AWARE = bool(int(job.get('pegs', 1))) and str(job.get('peg_aware', '1')) != '0' and GOAL < len(socks)

    def peg_rank0(n):                                                  # how the socket's peg lies: 0 pin down (straight in), 1 pin up (handover), 2 side (tip)
        p_ = n[:-len('_socket')] + '_peg'
        if p_ not in EST:
            return 1
        return {'down': 0, 'up': 1}.get(rest_of(kit.true_T(p_)), 2)

    def sure_name(n):
        return SCAN_P.get(n, 1.0) >= float(job.get('scan_sure', 0.85))

    def peg_rank(n):                                                   # a socket whose name the scan is unsure of may be any of the unsure names: their mean
        if sure_name(n) or n in in_bin:
            return float(peg_rank0(n))
        uns_ = [m for m in socks if m not in in_bin and not sure_name(m)] or [n]
        return float(np.mean([peg_rank0(m) for m in uns_]))

    SOCK_COST = {'up': 7.0, 'down': 13.0, 'side': 22.0, 'standing': 22.0}   # robot seconds to put a socket in by how it lies (pick+place / handover / tip+rescan)
    PEG_COST = (15.0, 28.0, 60.0)                                      # and its peg: pin down / pin up (handover) / side (tip)

    def peg_cost(n):
        if sure_name(n) or n in in_bin:
            return PEG_COST[peg_rank0(n)]
        uns_ = [m for m in socks if m not in in_bin and not sure_name(m)] or [n]
        return float(np.mean([PEG_COST[peg_rank0(m)] for m in uns_]))

    def pair_cost(n):
        r_ = rest_of(kit.true_T(n)) if n in EST else 'unseen'
        return SOCK_COST.get(r_, 30.0) + peg_cost(n)

    def allowed(n):                                                    # only the sockets whose socket + peg take the least time (the best two, ties within the slack)
        if not PEG_AWARE:
            return True
        avail_ = [m for m in socks if m not in in_bin and m not in tried and m not in retries.blocked]
        if n not in avail_:
            return True
        flat_ = [m for m in avail_ if m in EST and rest_of(kit.true_T(m)) in ('up', 'down')]
        if str(job.get("side_last", "1")) != "0" and len(flat_) >= GOAL - len(in_bin):   # face-up / face-down ones fill the bin: the side ones (tip + rescan) are not chosen
            if n not in flat_:
                return False
            avail_ = flat_
        want_ = max(1, min(GOAL - len(in_bin), 2))
        costs_ = sorted(pair_cost(m) for m in avail_)
        return pair_cost(n) <= costs_[min(want_, len(costs_)) - 1] + float(job.get('sock_slack', 4.0))

    if PEG_AWARE:
        socks.sort(key=pair_cost)
        out.append("PEG-AWARE SOCKETS: " + ", ".join(f"{n.rsplit('_', 1)[0]} (socket {rest_of(kit.true_T(n)) if n in EST else 'unseen'}, peg {('pin down', 'pin up', 'side/unseen')[peg_rank0(n)]}{'' if sure_name(n) else ', name unsure'}: {pair_cost(n):.0f} s)" for n in socks))

    def refresh_sockets():
        updates=head_checkpoint()
        for update in updates:
            tried.discard(update['name'])  # an earlier failed attempt does not describe a newly observed pose
        rest.update({n:rest_of(kit.true_T(n)) if n in EST or n in HOLD else 'unseen' for n in socks})

    def socket_phase_done():
        nonlocal side_only_finish
        if len(in_bin) >= GOAL:
            return True
        if not halted and socket_priority.remaining_are_sideways(socks,in_bin,rest,HOLD,limit=side_limit):
            if not side_only_finish:
                out.append(f'SOCKET PHASE -> PEGS: side={side_limit}; remaining sockets '+
                           ', '.join(n for n in socks if n not in in_bin)+' are all side; skip tipping')
            side_only_finish = True
        return side_only_finish

    def resume_failed_sockets():
        if not retries.pending or HOLD:
            return False
        head_checkpoint()
        pending=[n for n in retries.pending if n not in in_bin]
        if not pending:
            return False
        if any(n not in EST or not retries.fresh(n,observed_at) for n in pending):
            out.append('SOCKET RETRY RESCAN: other socket attempts finished; '+', '.join(pending))
            look('retry failed sockets',cam='head')
            head_checkpoint()
        ready=retries.release(observed_at,EST,in_bin)
        for name in ready:
            SLIPPED.difference_update({item for item in SLIPPED if item[0]==name})
        for name in pending:
            out.append(f'SOCKET RETRY {"READY" if name in ready else "SKIP"} {name}: '
                       + ('post-failure pose, fresh grasp planning' if name in ready else 'no valid post-failure pose'))
        return bool(ready)

    # Finish the ordinary socket work before allowing a failed physical grasp again.
    # Each socket gets at most one additional attempt; scans occur only at this boundary.
    time_retries_ = 0
    SOCK_AT_RETRY = [-1]
    for retry_round in range(len(socks)+4):
        if retry_round:
            if halted or socket_phase_done():
                break
            if not resume_failed_sockets():
                tot_s = float(job.get("total_budget", 0))
                if not (tot_s > 0 and time_retries_ < int(job.get("socket_time_retries", 2))
                        and time.time() - wall0 < tot_s * float(job.get("socket_retry_frac", 0.45))):
                    break
                time_retries_ += 1                                     # time left (a long budget): looked at again, every socket left tried again (the hand that failed last)
                out.append(f"SOCKET TIME RETRY {time_retries_}: {len(in_bin)}/{GOAL} in the bin at {time.time() - wall0:.0f} s of {tot_s:.0f} s: looked at again, tried again")
                kit.obstacles([])
                q, _ = kit.go(q, {k: RB.WORK[k] for k in HOME_KEYS}, {**kit.opened("left"), **kit.opened("right")})
                sig_s = {n_: (rest_of(EST[n_]), tuple(np.round(EST[n_][:2, 3], 2))) for n_ in socks if n_ in EST and n_ not in in_bin}
                look('time retry', cam='head')
                head_checkpoint()
                if sig_s and sig_s == {n_: (rest_of(EST[n_]), tuple(np.round(EST[n_][:2, 3], 2))) for n_ in socks if n_ in EST and n_ not in in_bin} \
                        and str(job.get("socket_retry_same", "0")) == "0" and len(in_bin) == SOCK_AT_RETRY[0]:
                    out.append("SOCKET TIME RETRY: nothing moved and nothing went in since the last try: the same tries would fail the same way, on to the pegs")
                    break
                SOCK_AT_RETRY[0] = len(in_bin)
                retries.blocked.clear()
                relay_pending.clear()
            flips = 0
            tried.clear()
        for pass_ in range(1, 8):                                          # after pass 1: turn ONE over, put it straight in, again only while a slot is free
            refresh_sockets()
            if halted or socket_phase_done():
                break
            if pass_ > 1 and not any(rest.get(n) in ('up','down') and n not in in_bin and n not in tried and n not in relay_pending and n not in retries.blocked and allowed(n) for n in socks):
                # A neighbour knocked flat can be handled directly on the next
                # pass. Do not terminate after trying to tip a different socket.
                todo = [n for n in socks if n not in in_bin and n not in tried and n not in retries.blocked and n in EST and rest_of(kit.true_T(n)) in ("side", "standing") and allowed(n)]
                if halted or len(in_bin) >= GOAL:
                    break
                turned = False
                for n in (todo if flips < 6 else ()):
                    flips += 1
                    if flip_drop(n):
                        turned = True
                        break
                if not turned:                                             # nothing could be turned over: the table is as it was, the same tries would fail again
                    refresh_sockets()
                    if any(rest.get(n) in ('up','down') and n not in in_bin and n not in tried and n not in relay_pending and n not in retries.blocked and allowed(n) for n in socks):
                        continue
                    if relay_pending:
                        defer_relays = False
                        out.append('RELAY RESUME: alternative turnovers exhausted; '+', '.join(sorted(relay_pending)))
                        relay_pending.clear()
                    else:
                        break
                if turned:
                    # Existing rescan uses the head: post-turn overhead wrist CNN axes
                    # can be nearly horizontal and snap to the wrong opening sign.
                    look("after turning one over", clear=LAST_TILT[0], cam="head")
                    rest = {n: rest_of(kit.true_T(n)) if (n in EST or n in HOLD) else "unseen" for n in socks}
                    out.append("after turning over: " + ", ".join(f"{n.rsplit('_', 1)[0]} {r}" for n, r in rest.items() if n not in in_bin))
            ups_ = [n for n in socks if rest[n] == "up"]
            tried = set()
            while not halted and GOAL-len(in_bin) >= 2 and not socket_phase_done() and free_of("left") and free_of("right"):  # never pick past the requested bin count
                refresh_sockets()
                ups_ = [n for n in socks if rest[n]=='up']
                left_ = [n_ for n_ in ups_ if n_ not in in_bin and n_ not in tried and n_ not in retries.blocked and allowed(n_)]
                if len(left_) < 2:
                    break
                got = None
                rests_ = {n_: kit.true_T(n_) for n_ in left_}
                pairs_ = [(nl, nr) for nl in sorted(left_, key=lambda n_: -kit.true_T(n_)[1, 3])   # the left hand from the left side of the table
                          for nr in sorted([n_ for n_ in left_ if n_ != nl], key=lambda n_: kit.true_T(n_)[1, 3])]
                if str(job.get("pair_peg_hand", "0")) != "0":         # decided before the pick: each socket in the hand on its pin-down peg's side (it then lands
                    def wrong_(n_, hand_):                             # in that side's slots, where that peg's hand reaches it without the torso leaning)
                        try:
                            if not PEG_AWARE or not sure_name(n_) or peg_rank0(n_) != 0:
                                return 0
                        except NameError:
                            return 0
                        p_ = n_[:-len('_socket')] + '_peg'
                        return int(p_ in EST and (EST[p_][1, 3] > 0) != (hand_ == "left"))
                    first_ = pairs_[0] if pairs_ else None
                    pairs_.sort(key=lambda pr_: wrong_(pr_[0], "left") + wrong_(pr_[1], "right"))
                    if pairs_ and pairs_[0] != first_:
                        out.append(f"PAIR BY PEG SIDE: left hand {pairs_[0][0].rsplit('_', 1)[0]}, right hand {pairs_[0][1].rsplit('_', 1)[0]} (each socket on its peg's side)")
                for nl, nr in pairs_:
                    if True:
                        head_consume(nl,nr)
                        refresh_sockets()
                        if rest[nl]!='up' or rest[nr]!='up' or {nl,nr}&retries.blocked:
                            continue
                        rests_.update({nl:kit.true_T(nl).copy(),nr:kit.true_T(nr).copy()})
                        got = pick_both(nl, nr)
                        if got is not None:
                            break
                if got is None:
                    break
                tried |= {v[0] for v in got.values()}
                if got:
                    res2 = place_both(got)
                    if res2 is None:                                           # no joint move: one hand at a time, still holding
                        res2 = {}
                        for s_, (n_, w_, h_) in got.items():
                            res2[s_] = place(s_, n_, w_, h_, also_held=[v[0] for o_, v in got.items() if o_ != s_ and res2.get(o_) is None])
                    in_bin += [got[s_][0] for s_, ok_ in res2.items() if ok_]
                    stuck = {s_: got[s_] for s_ in got if res2.get(s_) is None}   # still in a hand: put back where it lay (never dropped)
                    for s_ in list(stuck):
                        n_, w_, h_ = stuck[s_]
                        if set_back(s_, n_, w_, h_, rests_[n_], also_held=[v[0] for o_, v in stuck.items() if o_ != s_]):
                            del stuck[s_]
                    for s_ in list(stuck):                             # no slot and no way back: let go over a free spot (the pegs go on for the sockets in)
                        n_, w_, h_ = stuck[s_]
                        if drop_free(s_, n_, w_, h_) or drop_last(s_, n_, w_):
                            HOLD.pop(n_, None)
                            tried.add(n_)
                            retries.blocked.add(n_)
                            del stuck[s_]
                    if stuck:
                        kit.note = "both home"
                        q, _ = kit.go(q, {k: RB.WORK[k] for k in HOME_KEYS},
                                      {**kit.opened("left"), **kit.opened("right"), **{k: v for s_, v_ in stuck.items() for k, v in kit.closed(s_, v_[1]).items()}})
                        out.append(f"   {[v[0] for v in stuck.values()]}: still in hand, socket phase stopped")
                        halted = True
            for n in socks:                                                # 1. face-up: straight in, one hand
                refresh_sockets()
                if socket_phase_done():
                    break
                if rest[n] != 'up' or n in in_bin or n in tried or n in retries.blocked or halted or not allowed(n):
                    continue
                if len(in_bin) >= GOAL:
                    break
                head_consume(n)
                refresh_sockets()
                if rest[n]!='up':
                    continue
                T_rest1 = kit.true_T(n)
                first = "left" if free_of("left") else "right"             # the arm on a free slot's side first
                r = None
                for arm in (first, "right" if first == "left" else "left"):
                    ch_ = can_place(arm, n)                                # plan first: a hand that could not then reach a free slot does not pick it up
                    if ch_ is None:
                        continue
                    r = pick(arm, n, to_slot=True, first=ch_)
                    if r is not None or n in retries.blocked:
                        break
                if n in retries.blocked:
                    tried.add(n)
                    continue
                if r is None:                                              # neither hand both picks it and reaches a free slot: moved to the middle by the one that picks it,
                    for g_ in ("left", "right"):                           # then put in by the one that reaches the slot
                        o_r = "right" if g_ == "left" else "left"
                        if not free_of(o_r) or grasp_plan(g_, n, q, quiet=True) is None:
                            continue
                        T_r0 = kit.true_T(n).copy()
                        r_g = pick(g_, n)
                        if r_g is None:
                            out.append(f"   {n}: relay: the {g_} hand could not pick it")
                            if n in retries.blocked:
                                break
                            continue
                        others_ = [kit.true_T(m)[:2, 3] for m in kit.PARTS if m != n and abs(kit.true_T(m)[0, 3]) < 0.6]
                        moved_ = False
                        grid_ = sorted(((x_s, y_s) for x_s in np.arange(0.40, 0.53, 0.03) for y_s in np.arange(-0.12, 0.13, 0.03)), key=lambda v: abs(v[1]))
                        for xy_ in [v for clr_ in (0.15, 0.12) for v in grid_ if all(np.linalg.norm(np.array(v) - o) >= clr_ for o in others_)]:   # room for a centred grasp by the other hand, else less
                            T_m = kit.true_T(n).copy()
                            T_m[:3, 3] = [xy_[0], xy_[1], TABLE]
                            if set_back(g_, n, r_g[1], r_g[2], T_m):
                                moved_ = True
                                break
                        if not moved_:
                            out.append(f"   {n}: relay: no free middle spot to set it on (still held: set back)")
                            if not set_back(g_, n, r_g[1], r_g[2], T_r0):
                                halted = True
                                out.append(f"   {n}: relay set-back blocked; socket phase stopped with grip held")
                                break
                            continue
                        out.append(f"   {n}: face-up, handed on: the {g_} hand set it in the middle for the {o_r} hand")
                        q, _ = kit.go(q, {k: RB.WORK[k] for k in kit.ARM[g_]}, kit.opened(g_))
                        ch_r = can_place(o_r, n)
                        r = pick(o_r, n, to_slot=True, first=ch_r) if ch_r is not None else None
                        if r is not None:
                            arm = o_r
                        break
                if r is None:
                    out.append(f"   {n}: face-up at {np.round(kit.true_T(n)[:2, 3], 3)}, but no hand has a grasp + lift + free slot for it (grasps: left {[c_ is not None for c_ in [grasp_plan('left', n, q, quiet=True, axes=a_) for a_ in ('x', 'y')]]}, right {[c_ is not None for c_ in [grasp_plan('right', n, q, quiet=True, axes=a_) for a_ in ('x', 'y')]]}; free left {free_of('left')}, right {free_of('right')})")
                    tried.add(n)
                    continue
                res = place(arm, n, r[1], r[2])
                width_h = r[1]
                if res:
                    in_bin.append(n)
                elif res is None and set_back(arm, n, width_h, r[2], T_rest1):   # no slot reachable: put it back where it lay
                    tried.add(n)
                elif res is None and drop_free(arm, n, width_h, r[2]):
                    tried.add(n)
                elif res is None and drop_last(arm, n, width_h):
                    tried.add(n)
                    retries.blocked.add(n)
                elif res is None:                                              # still held: never drop it on the way home
                    q, _ = kit.go(q, {k: RB.WORK[k] for k in HOME_KEYS}, {**kit.opened("left" if arm == "right" else "right"), **kit.closed(arm, width_h)})
                    out.append(f"   {n}: still in the {arm} hand (no slot reachable), socket phase stopped")
                    halted = True
                    break
            for n in socks:                                                # 2. face-down by the frontal handover
                refresh_sockets()
                if socket_phase_done():
                    break
                if rest[n] != 'down' or n in in_bin or n in tried or n in retries.blocked or not allowed(n):
                    continue
                if len(in_bin) >= GOAL or halted:
                    break
                head_consume(n)
                refresh_sockets()
                if rest[n]!='down':
                    continue
                T_rest_ = kit.true_T(n)
                fr_ = free_of("left") or free_of("right") or []
                A_ = "right" if fr_ and np.mean([v[1] for v in fr_]) > 0 else "left"   # B is the hand on the side of the free slots (it reaches them); A gives
                r, relay = None, False
                deferred_for_turnover = False
                for relay_ok in (False, True):                             # a relay: B has no slot, so it sets the socket down face-up in the middle and A puts it in
                    for A_try in (A_, "right" if A_ == "left" else "left"):
                        B_try = "right" if A_try == "left" else "left"
                        if not (free_of(B_try) or (relay_ok and free_of(A_try))):
                            continue
                        o_ = B_try
                        ch_ = grasp_plan(A_try, n, {**q, **{k: RB.WORK[k] for k in kit.ARM[o_]}}, quiet=True, axes=HO_AXES)
                        if ch_ is None:
                            continue
                        w_taker = grasp.WIDTH["socket"]["y" if ch_[0] == "x" else "x"]   # B closes on the pair A does not hold
                        if not free_of(B_try, w_taker) and not relay_ok:   # B could not set it down with that grip: not this way (unless relayed)
                            out.append(f"   {n}: {B_try} hand would take it on its {'66' if w_taker < 0.07 else '84'} mm pair with no slot for that: not handed over this way")
                            continue
                        relay = not free_of(B_try, w_taker)
                        alternatives = socket_priority.turnover_alternatives(n,socks,in_bin,rest,retries.blocked)
                        if relay and defer_relays and alternatives:
                            relay_pending.add(n)
                            deferred_for_turnover = True
                            out.append(f'RELAY DEFER {n}: clear '+', '.join(alternatives)+' first; no grasp executed')
                            break
                        relay_pending.discard(n)
                        A_ = A_try
                        r = pick(A_, n, axes=HO_AXES, first=ch_)           # A on the y pair if it can, so B gets the x pair (fingers along the row in the bin)
                        break
                    if r is not None or n in retries.blocked or deferred_for_turnover:
                        break
                if deferred_for_turnover:
                    tried.add(n)
                    continue
                if r is not None and relay:
                    out.append(f"   {n}: relayed: {A_} hand gives it, the other turns it face-up and sets it down in the middle, {A_} puts it in")
                if r is None:
                    out.append(f"   {n}: face-down, but no handover way works (no giver grasp, or no taker slot)")
                    for s_ in ("left", "right"):
                        if grasp_plan(s_, n, q, axes=HO_AXES) is None:
                            out.append(f"      ({s_}: no grasp at all)")
                    tried.add(n)
                    continue
                B_ = "right" if A_ == "left" else "left"
                hb = handover(n, r[1], r[2], A=A_)
                if hb is None and set_back(A_, n, r[1], r[2], T_rest_):    # no handover: put it back where it lay, try the next
                    tried.add(n)
                    continue
                res = place(B_, n, hb[0], hb[1], {k: RB.WORK[k] for k in kit.ARM[A_]}, hb[2], "handover") if hb and not relay else None
                holder, wh = (B_, hb[0]) if hb else (A_, r[1])            # a failed handover leaves it in A's hand
                if res is None and hb:                                     # the receiver turn is still pending; set an explicit face-up table target
                    kit.obstacles([n])
                    kit.note = f"{A_} hand away from the handover spot"     # A is still right at B's hand (its back-off was not played): move it home first
                    pa_ = hb[2].get(A_) or []
                    if pa_:
                        q = kit.move(q, {A_: pa_}, {**kit.opened(A_), **kit.closed(B_, hb[0])}, None, 0.5)
                    q, _ = kit.go(q, {k: RB.WORK[k] for k in kit.ARM[A_]}, {**kit.opened(A_), **kit.closed(B_, hb[0])})
                    Tb_ = kit.true_T(n)
                    held_b_ = inv(ik.ee_pose(B_, kit.q_now())) @ Tb_
                    others_ = [kit.true_T(m)[:2, 3] for m in kit.PARTS if m != n and abs(kit.true_T(m)[0, 3]) < 1.5]
                    import socket_support
                    downs_ = socket_support.setdown_spots(T_rest_[:2,3],others_,A_)
                    put_ = False
                    for d_ in downs_:                                      # receiver can reach the shared middle even when it cannot reach the original pickup
                        T_up_ = socket_support.face_up_pose(Tb_,d_,TABLE)
                        if set_back(B_, n, hb[0], held_b_, T_up_):
                            put_ = True
                            break
                    if put_ and free_of(A_):                                # also recover a nominally direct handover whose placement proved blocked
                        ch_r = can_place(A_, n)
                        r_r = pick(A_, n, to_slot=True, first=ch_r) if ch_r is not None else None
                        res_r = place(A_, n, r_r[1], r_r[2]) if r_r is not None else None
                        if res_r:
                            in_bin.append(n)
                            continue
                        if r_r is not None and res_r is None:
                            if not set_back(A_, n, r_r[1], r_r[2], T_up_):
                                halted = True
                                out.append(f"   {n}: relay set-back blocked; socket phase stopped with grip held")
                                break
                        out.append(f"   {n}: relay: {A_} hand could not put it in from the middle")
                    if put_:
                        tried.add(n)
                        continue
                if res:
                    in_bin.append(n)
                elif res is None and drop_free(holder, n, wh, inv(ik.ee_pose(holder, kit.q_now())) @ kit.true_T(n)):
                    tried.add(n)
                elif res is None:                                              # still held: never drop it on the way home; stop the socket phase here
                    q, _ = kit.go(q, {k: RB.WORK[k] for k in HOME_KEYS},
                                  {**kit.opened("right" if holder == "left" else "left"), **kit.closed(holder, wh)})
                    out.append(f"   {n}: still in the {holder} hand, socket phase stopped")
                    halted = True
                    break
    BIN_DIRECT = (bool(int(job.get("pegs", 1))) and bool(in_bin) and str(job.get("bin_views", "3")) != "1"
                  and str(job.get("bin_direct", "1")) != "0")         # pegs next: the hands go from the last slot straight to their places over the bin (no trip home, no head shot)
    if not halted and not BIN_DIRECT:                                  # one trip home at the end (none between sockets: each pick takes the other arm home)
        kit.note = "both home"
        q, _ = kit.go(q, {k: RB.WORK[k] for k in HOME_KEYS}, {**kit.opened("left"), **kit.opened("right")})
    # ---- pegs: which socket sits in which slot (left wrist over the bin, part_net per top face), the pegs measured by the right wrist (rest, plate pose,
    #      shape), then pin-down pegs straight onto the socket of their shape (back grasp, carry, pin-first descent; keyed / d_flat: the other turn if short)
    from scipy.optimize import linear_sum_assignment
    PEG_REST = {}
    BINCAP = {}
    CAM_BIAS = {}                                                      # camera -> xy offset of its measurements against the fused bin poses (bin look)                                                        # the bin look's extra frames (head, right wrist): image, K, camera pose
    PEG_UNKNOWN = set()                                                # pegs whose shape is not known yet (pin down: only the plate's back shows)
    PEG_PRIOR = {}                                                     # fused multi-view CNN probabilities per peg name (SHAPES order), before it is picked
    PEG_DEADLINE = [None]                                              # wall time the peg budget ends (None: no budget)
    BAD_SOCKET = set()                                                 # bin socket labels a sure peg of that shape could not enter at all (the label is likely wrong)
    SHAPE_EASE = {"square": 0, "round": 0.5, "dual": 1, "keyed": 1, "d_flat": 2}   # first-try insertion ease seen in the runs (d_flat jams ~6-8 mm in)
    PEG_SIDE_DIM = {}                                                  # pegs on their side: (the edge on top's length, the height) [m]
    TIP_AT = {}                                                        # where each tipped peg was let go
    TIPPED = set()                                                     # pegs this hand just tipped over (known: their name follows them to where they fell)

    def motion_over(Ts, gap, turn):                                    # the peg pose over socket Ts (as motion.over): pin down, `gap` above seating, turned
        M = np.eye(4)
        M[:3, :3] = np.diag([1.0, -1.0, -1.0])
        M[2, 3] = skills.SOCKET_DEPTH + skills.PLATE + gap
        Rt = np.eye(4)
        Rt[:3, :3] = R.from_euler("z", turn).as_matrix()
        return Ts @ M @ Rt

    def snap_wrist(cam):
        left_, right_, _, K_, T_ = stereo_view.capture(bench, cam=cam)
        return left_, right_, K_, T_

    def dump_view(tag, img_d, depth_d, K_d, T_d, kind):
        """Diagnostics only: a view's colour, depth, camera and the parts' estimates and truth, for offline matching tests."""
        if str(job.get("dump_views", "0")) == "0" and not (tag.startswith("bin") and str(job.get("dump_bin", "1")) != "0"):
            return                                                     # (the bin views always: their placed poses + truth, for offline tuning of the fusion)
        try:
            names_ = [m for m in kit.PARTS if m.endswith("_" + kind)]
            np.savez_compressed(axis_path.with_name(f"view_{tag}_{bench.ticks}.npz"), rgb=img_d, depth=np.asarray(depth_d, np.float32), K=K_d, T_cam=T_d,
                                est_names=np.array([m for m in names_ if m in EST]), est=np.array([EST[m] for m in names_ if m in EST]),
                                gt_names=np.array(names_), gt=np.array([GT(m) for m in names_]))
        except Exception as e_:                                        # noqa: BLE001
            out.append(f"VIEW DUMP error (diagnostics only): {e_!r}")

    def bin_identify():
        nonlocal q, in_bin
        import part_net
        bin_ = list(in_bin)
        BINCAP.clear()

        def aim_head(P_b):                                             # the head turned / pitched so P_b is in the middle of its picture
            nonlocal q
            import kin
            K0 = np.array([[400.0, 0, 320], [0, 400.0, 240], [0, 0, 1]])
            h_ = {"head_0": q["head_0"], "head_1": q["head_1"]}
            for _ in range(2):
                for j_, c_, rng_ in (("head_0", 0, np.arange(-0.6, 0.61, 0.01)), ("head_1", 1, np.arange(-0.3, 1.31, 0.01))):
                    h_[j_] = float(min(rng_, key=lambda v_: np.nan_to_num(abs(kin.project(K0, kin.camera_pose("head", {**q, **h_, j_: v_}), [P_b])[0][c_] - K0[c_, 2]), nan=1e9)))
            q = kit.drive(q, {**q, **h_}, 20)

        def two_wrists_over_bin():                                     # both wrist cameras over the bin at once, from either side, tilted to its middle (one move)
            nonlocal q
            from rig import MOUNTS
            P_ = np.array([EST[n][:2, 3] for n in bin_])
            c_ = (P_.min(axis=0) + P_.max(axis=0)) / 2
            tgt_ = np.array([c_[0], c_[1], skills.BIN_FLOOR + 0.039])
            kit.obstacles([])
            tries_ = int(job.get("bin_two_tries", 4))
            for h_ in (0.34, 0.40, 0.28):
                for off_ in (0.15, 0.11, 0.19):
                    for dx_ in (-0.04, 0.0):
                        sols_ = {}
                        for side_, sg_ in (("left", 1.0), ("right", -1.0)):
                            Pc_ = np.array([c_[0] + dx_, c_[1] + sg_ * off_, tgt_[2] + h_])
                            zc = tgt_ - Pc_
                            zc /= np.linalg.norm(zc)
                            for xs_ in (-1.0, 1.0):
                                for roll_ in (0.0, 0.35, -0.35):
                                    v_ = np.array([np.sin(roll_), np.cos(roll_) * xs_, 0.0])
                                    xc = v_ - (v_ @ zc) * zc
                                    xc /= np.linalg.norm(xc)
                                    Tc = np.eye(4)
                                    Tc[:3, :3] = np.column_stack([xc, np.cross(zc, xc), zc])
                                    Tc[:3, 3] = Pc_
                                    sol_ = ik.solve(side_, Tc @ inv(MOUNTS[side_]), {**q, **{k: RB.WORK[k] for k in kit.ARM[side_]}}, iters=150)
                                    if sol_ is not None:
                                        sols_[side_] = sol_
                                        break
                                if side_ in sols_:
                                    break
                        if len(sols_) < 2:
                            continue
                        if tries_ <= 0:
                            return False
                        tries_ -= 1
                        q2_, ok_ = kit.go(q, {**{k: sols_["left"][k] for k in kit.ARM["left"]}, **{k: sols_["right"][k] for k in kit.ARM["right"]},
                                              **{k: RB.WORK[k] for k in TORSO_KEYS}}, {**kit.opened("left"), **kit.opened("right")})
                        if ok_:
                            q = q2_
                            return True
            return False

        def measure_tops(cam_, img_m, depth_m, K_m, T_c):              # each socket's top face in one view: {socket: measured pose}
            res_ = {}
            mg_ = float(job.get("bin_mask_margin_mm", 0.0)) / 1000      # the picture crop 3 cm wider than the placed top (a socket 2-3 cm off its slot was cut off and never
            for n in bin_:                                             # measured clean); the top's own rect below still keeps the neighbours out
                T_n = EST[n]
                P_ = (T_n @ np.array([[sx * (0.042 + mg_), sy * (0.033 + mg_), 0.039, 1.0] for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]).T).T[:, :3]
                pc_ = (inv(T_c) @ np.c_[P_, np.ones(4)].T).T[:, :3]
                if np.any(pc_[:, 2] <= 0.05):
                    continue
                uv_ = np.c_[K_m[0, 0] * pc_[:, 0] / pc_[:, 2] + K_m[0, 2], K_m[1, 1] * pc_[:, 1] / pc_[:, 2] + K_m[1, 2]].astype(np.int32)
                m_ = np.zeros(img_m.shape[:2], np.uint8)
                cv2.fillConvexPoly(m_, uv_, 1)
                m_ = cv2.dilate(m_, np.ones((21, 21), np.uint8)) > 0   # a margin round the estimate: the real top may sit a few mm aside
                pts = stereo6d.cloud(depth_m, K_m, T_c, m_)
                z_top = skills.BIN_FLOOR + 0.039
                top = pts[np.abs(pts[:, 2] - z_top) < 0.004]
                if len(top) < 200:
                    out.append(f"      ({n}: {len(top)} top points in the bin [{cam_}]: not measured in this view)")
                    continue
                T_m, w_, l_ = T_n.copy(), 0.0, 0.0
                for wide_ in (0.0, 0.03):                              # not one clean top in its own rect: once more in a wider one (a socket ~3 cm off its slot)
                    if wide_ and 80 <= max(w_, l_) <= 89 and 62 <= min(w_, l_) <= 71:
                        break
                    T_m = T_n.copy()
                    for it_ in range(4):                               # this top only: its points within the current estimate's top face (+6 mm), measured again
                        rel_ = (top - T_m[:3, 3]) @ T_m[:3, :3]
                        near = top[(np.abs(rel_[:, 0]) < 0.048 + wide_) & (np.abs(rel_[:, 1]) < 0.039 + wide_)]
                        if len(near) < 200:
                            break
                        (cx_, cy_), (w_, l_), ang_ = cv2.minAreaRect((near[:, :2] * 1000).astype(np.float32))
                        a_ = np.radians(ang_)
                        ex_m = np.array([np.cos(a_), np.sin(a_), 0.0]) if w_ >= l_ else np.array([-np.sin(a_), np.cos(a_), 0.0])   # along the 84 mm side
                        if ex_m @ T_n[:3, 0] < 0:                      # the box alone is the same either way round: keep the side it was placed with
                            ex_m = -ex_m
                        T_m = np.eye(4)
                        T_m[:3, :3] = np.column_stack([ex_m, np.cross([0, 0, 1.0], ex_m), [0, 0, 1.0]])
                        T_m[:3, 3] = [cx_ / 1000, cy_ / 1000, skills.BIN_FLOOR]
                if not (80 <= max(w_, l_) <= 89 and 62 <= min(w_, l_) <= 71):
                    out.append(f"      ({n}: top measured {max(w_, l_):.0f} x {min(w_, l_):.0f} mm [{cam_}]: not a clean top, not used from this view)")
                    continue
                res_[n] = T_m
            return res_

        def common_removed(meas_):                                     # one shift shared by every socket is the camera's own pose error (calibration residual), not the sockets moving
            d_ = np.array([meas_[n][:2, 3] - EST[n][:2, 3] for n in meas_])
            b_ = d_.mean(axis=0) if len(d_) >= 3 else np.zeros(2)
            spread_ = float(np.max(np.linalg.norm(d_ - b_, axis=1))) if len(d_) else 0.0
            use_ = len(d_) >= 3 and np.linalg.norm(b_) > 0.0015 and spread_ < 0.003 and str(job.get("bin_common", "1")) != "0"
            res_ = {}
            for n, T_m_ in meas_.items():
                T_m_ = T_m_.copy()
                if use_:
                    T_m_[:2, 3] -= b_
                res_[n] = T_m_
            return res_, b_, spread_, use_

        def err_gt(T_):                                                # log only
            m_t = match_gt(T_[:2, 3])
            return np.linalg.norm(T_[:2, 3] - GT(m_t[0])[:2, 3]) * 1000

        multi_ = str(job.get("bin_views", "3")) != "1"
        caps_ = {}
        from concurrent.futures import ThreadPoolExecutor
        ex_ = ThreadPoolExecutor(3)
        futs_ = {}
        if multi_ and str(job.get("bin_head_view", "0")) == "1":     # the head first, while the arms are home (over the bin they would hide it); it saw 1-2 tops mostly: off
            try:
                aim_head(np.mean([EST[n][:3, 3] for n in bin_], axis=0) + [0, 0, 0.04])
                l_h, r_h, _, K_h, T_h = stereo_view.capture(bench)
                caps_["head"] = (l_h, r_h, K_h, T_h)
                futs_["head"] = ex_.submit(stereo_client.depth, l_h, r_h, K_h, STEREO["head"])
            except Exception as e_:                                    # noqa: BLE001
                out.append(f"      (bin head view failed: {e_!r})")
        if multi_:
            kit.note = "pegs: which socket is where (both wrists over the bin)"
            multi_ = two_wrists_over_bin()
            if not multi_:
                out.append("      (no pose for both wrists over the bin: the left wrist alone)")
        if not multi_:
            if not wrist_over("left", [EST[n][:2, 3] for n in bin_]):
                ex_.shutdown(wait=False)
                return
        kit.note = "pegs: which socket is where (left wrist over the bin)" if not multi_ else kit.note
        for cam_ in (("left", "right") if multi_ else ("left",)):
            caps_[cam_] = snap_wrist(cam_)
            futs_[cam_] = ex_.submit(stereo_client.depth, caps_[cam_][0], caps_[cam_][1], caps_[cam_][2], STEREO[cam_])
        img, img_r, K_, T_ = caps_["left"]
        q, _ = kit.go(q, {k: RB.WORK[k] for k in kit.ARM["left"]}, {})   # the right one goes on to look at the pegs from there
        depths_ = {c_: kit.wait(f_.result) for c_, f_ in futs_.items()}
        ex_.shutdown(wait=False)
        depth = depths_["left"]
        rviz_live.cloud(depth, img, K_, T_)
        for c_, d_ in depths_.items():
            dump_view(f"bin_{c_}", caps_[c_][0], d_, caps_[c_][2], caps_[c_][3], "socket")
        if "head" in caps_:
            BINCAP["head"] = (caps_["head"][0], caps_["head"][2], caps_["head"][3])
        if "right" in caps_:
            BINCAP["right"] = (caps_["right"][0], caps_["right"][2], caps_["right"][3])
        W_ = {"left": 1.0, "right": 1.0, "head": float(job.get("bin_head_weight", 0.5))}
        per_ = {}
        raws_ = {}
        for cam_ in depths_:
            raw_ = measure_tops(cam_, caps_[cam_][0], depths_[cam_], caps_[cam_][2], caps_[cam_][3])
            if not raw_:
                continue
            raws_[cam_] = raw_
            cor_, b_, spread_, use_ = common_removed(raw_)
            per_[cam_] = cor_
            out.append(f"   bin look [{cam_}]: {len(raw_)} tops, common shift {np.round(b_ * 1000, 1)} mm (spread {spread_ * 1000:.1f}) {'removed' if use_ else 'kept'}; "
                       f"truth (log only): raw " + ", ".join(f"{n.rsplit('_', 1)[0]} {err_gt(T_m_):.1f}" for n, T_m_ in raw_.items())
                       + " / after " + ", ".join(f"{err_gt(T_m_):.1f}" for T_m_ in cor_.values()) + " mm")
        placed_kf_ = {n: EST[n].copy() for n in bin_ if n in EST}         # the placed poses: the Kalman prior below
        gate0_, agree0_ = float(job.get("bin_gate_mm", 4.0)) / 1000, float(job.get("bin_agree_mm", 2.5)) / 1000

        def disputed_(n_):                                             # no view to trust as it stands: every view far from the placed pose and none agreeing
            got0_ = [(c_, per_[c_][n_]) for c_ in per_ if n_ in per_[c_]]
            ok0_ = [c_ for c_, T_m_ in got0_ if np.linalg.norm(T_m_[:2, 3] - EST[n_][:2, 3]) <= gate0_
                    or any(o_ != c_ and np.linalg.norm(T_m_[:2, 3] - T_o[:2, 3]) <= agree0_ for o_, T_o in got0_)]
            return len(ok0_) < len(got0_) or not got0_
        extra_ = [n for n in bin_ if disputed_(n)][:int(job.get("bin_extra_views", 2))]
        close_caps_ = []
        for n_x in extra_:                                             # one more view, close and straight down over that socket: a third say on where it is
            cam_x = "right"
            if not wrist_over(cam_x, [EST[n_x][:2, 3]]):
                cam_x = "left"
                if not wrist_over(cam_x, [EST[n_x][:2, 3]]):
                    out.append(f"      ({n_x}: no wrist pose for a close view)")
                    continue
            cap_x = snap_wrist(cam_x)
            close_caps_.append((cap_x[0], cap_x[2], cap_x[3]))
            d_x = kit.wait(lambda: stereo_client.depth(cap_x[0], cap_x[1], cap_x[2], STEREO[cam_x]))
            dump_view(f"bin_close_{cam_x}_{n_x.rsplit('_', 1)[0]}", cap_x[0], d_x, cap_x[2], cap_x[3], "socket")
            raw_x = measure_tops(cam_x, cap_x[0], d_x, cap_x[2], cap_x[3])
            key_x = f"{cam_x}_close_{n_x.rsplit('_', 1)[0]}"
            W_[key_x] = 1.0
            if n_x in raw_x:
                per_[key_x] = {n_x: raw_x[n_x]}
                out.append(f"      ({n_x}: close {cam_x} view {np.round((raw_x[n_x][:2, 3] - EST[n_x][:2, 3]) * 1000, 1)} mm from the placed pose; "
                           f"truth (log only): {err_gt(raw_x[n_x]):.1f} mm)")
            else:
                out.append(f"      ({n_x}: close {cam_x} view: no clean top)")
        fused_ = {}
        for n in bin_:
            got_ = [(c_, W_[c_], per_[c_][n]) for c_ in per_ if n in per_[c_]]
            gate_, agree_ = gate0_, agree0_
            keep_ = [(c_, w_, T_m_) for c_, w_, T_m_ in got_                # a view far from where the socket was placed counts only if another view agrees with it
                     if np.linalg.norm(T_m_[:2, 3] - EST[n][:2, 3]) <= gate_
                     or any(o_ != c_ and np.linalg.norm(T_m_[:2, 3] - T_o[:2, 3]) <= agree_ for o_, _, T_o in got_)]
            if len(keep_) < len(got_):
                out.append(f"      ({n}: bin view(s) {[c_ for c_, _, _ in got_ if all(c_ != k_[0] for k_ in keep_)]} dropped: > {gate_ * 1000:.0f} mm from the placed pose, no other view agreeing)")
            got_ = [(w_, T_m_) for _, w_, T_m_ in keep_]
            if not got_:
                continue
            w_sum = sum(w_ for w_, _ in got_)
            T_f = np.eye(4)
            T_f[:3, 3] = sum(w_ * T_m_[:3, 3] for w_, T_m_ in got_) / w_sum
            ex_f = sum(w_ * T_m_[:3, 0] for w_, T_m_ in got_)
            ex_f[2] = 0.0
            ex_f /= np.linalg.norm(ex_f)
            T_f[:3, :3] = np.column_stack([ex_f, np.cross([0, 0, 1.0], ex_f), [0, 0, 1.0]])
            fused_[n] = T_f
        for cam_, raw_ in raws_.items():                               # each camera's own offset against the fused poses (the peg look uses the right wrist again)
            d_c = [raw_[n][:2, 3] - fused_[n][:2, 3] for n in raw_ if n in fused_]
            if len(d_c) >= 2:
                CAM_BIAS[cam_] = np.mean(d_c, axis=0)
        if CAM_BIAS:
            out.append("   bin look camera offsets vs the fused poses: " + ", ".join(f"{c_} {np.round(v_ * 1000, 1)} mm" for c_, v_ in CAM_BIAS.items()))
        if fused_:
            before_ = {n: err_gt(EST[n]) for n in fused_}
            EST.update(fused_)
            err_ = [err_gt(EST[n]) for n in fused_]
            out.append(f"   bin look: {len(per_)} view(s) {sorted(per_)}; truth (log only): before mean {np.mean(list(before_.values())):.1f} mm, "
                       f"fused mean {np.mean(err_):.1f} mm, max {np.max(err_):.1f} mm")
        outline_ok_ = False
        if str(job.get("bin_outline", "1")) != "0":                    # the top face's 84 x 66 outline and its opening (both known) matched to the wrist pictures' edges: touching
            try:                                                       # neighbours merge into one top in depth, their outlines and openings stay apart in the image
                import hole_match
                import kin
                views_o = [(caps_[c_][0], caps_[c_][2], caps_[c_][3]) for c_ in ("left", "right") if c_ in caps_] + close_caps_
                maps_o = hole_match.edge_maps(views_o)
                outline_ok_ = True
                thr_o = float(job.get("bin_outline_px", 1.4))          # per view (mean px over the views that see it)

                def sees_(T_n, v_):                                    # the socket's whole top inside this picture (a view it is out of only adds the cap)
                    rgb_v, K_v, T_v = v_
                    C_ = np.array([[sx * 0.042, sy * 0.033, 0.039] for sx in (-1, 1) for sy in (-1, 1)]) @ T_n[:3, :3].T + T_n[:3, 3]
                    uv_ = kin.project(np.asarray(K_v, float), np.asarray(T_v, float), C_)
                    h_v, w_v = rgb_v.shape[:2]
                    return bool(np.isfinite(uv_).all() and (uv_[:, 0] > 5).all() and (uv_[:, 0] < w_v - 5).all() and (uv_[:, 1] > 5).all() and (uv_[:, 1] < h_v - 5).all())
                moved_o = []

                def truth_s_(n_):                                      # log only: the true socket of that shape
                    try:
                        return GT(n_)
                    except Exception:                                  # noqa: BLE001
                        return None
                for n in bin_:
                    sh_o = n.rsplit("_", 1)[0]
                    maps_n = [m_ for m_, v_ in zip(maps_o, views_o) if sees_(EST[n], v_)]
                    if not maps_n:
                        out.append(f"      ({n}: outline: no view sees its whole top)")
                        continue
                    nv_ = len(maps_n)
                    r1_ = hole_match.match(None, EST[n], shapes=(sh_o,), flips=(0.0, np.pi), shift=0.012, shift_step=0.002, rots_deg=(-3, 0, 3), maps=maps_n, kind="socket_top")
                    r2_ = hole_match.match(None, r1_["T"], shapes=(sh_o,), flips=(0.0,), shift=0.002, shift_step=0.0005, rots_deg=(-1, 0, 1), maps=maps_n, kind="socket_top")
                    sc_o = r2_["best"][5] / nv_
                    T_o = EST[n].copy()
                    T_o[:2, 3] = r2_["T"][:2, 3]                       # the centre from the outline
                    d_o = np.linalg.norm(T_o[:2, 3] - EST[n][:2, 3]) * 1000
                    take_ = sc_o <= thr_o
                    if sh_o in ("keyed", "d_flat", "dual") and str(job.get("bin_turn_before_names", "0")) == "1":   # (old place: before the bin labels; the names may be swapped there)
                        T_c_ = EST[n].copy()                           # the turn from the opening alone (the top's rectangle is the same either way round and drowns the key)
                        T_c_[:2, 3] = r2_["T"][:2, 3]
                        r3_ = hole_match.match(None, T_c_, shapes=(sh_o,), flips=(0.0, np.pi), shift=0.002, shift_step=0.0005, rots_deg=(-2, 0, 2), maps=maps_n, kind="socket")
                        s0_, s1_ = r3_["by"][(sh_o, 0.0)][0] / nv_, r3_["by"][(sh_o, np.pi)][0] / nv_
                        rt_ = float(job.get("bin_turn_ratio", 0.85))
                        if not (s1_ < rt_ * s0_ or s0_ < rt_ * s1_) and str(job.get("bin_turn_close", "1")) != "0":   # not told apart: one close look straight down at it
                            cam_c = next((c_ for c_ in ("right", "left") if wrist_over(c_, [T_c_[:2, 3]])), None)
                            if cam_c is not None:
                                cap_c = snap_wrist(cam_c)
                                v_c = (cap_c[0], cap_c[2], cap_c[3])
                                dump_view(f"bin_turn_{cam_c}_{sh_o}", cap_c[0], np.zeros(cap_c[0].shape[:2], np.float32), cap_c[2], cap_c[3], "socket")
                                if sees_(T_c_, v_c):
                                    r4_ = hole_match.match(None, T_c_, shapes=(sh_o,), flips=(0.0, np.pi), shift=0.003, shift_step=0.0005, rots_deg=(-2, 0, 2),
                                                           maps=hole_match.edge_maps([v_c]), kind="socket")
                                    s0_, s1_ = r4_["by"][(sh_o, 0.0)][0], r4_["by"][(sh_o, np.pi)][0]
                                    out.append(f"      ({n}: the turn not told apart from the bin views: close {cam_c} look: as placed {s0_:.2f} px, turned {s1_:.2f} px)")
                                else:
                                    out.append(f"      ({n}: close {cam_c} look: its top not whole in the picture)")
                        out.append(f"      ({n}: opening as placed {s0_:.2f} px, turned half round {s1_:.2f} px per view; truth (log only): placed yaw "
                                   f"{'?' if truth_s_(n) is None else ('right' if EST[n][:3, 0] @ truth_s_(n)[:3, 0] > 0 else 'WRONG')})")
                        if s1_ < float(job.get("bin_turn_ratio", 0.85)) * s0_ and s1_ <= float(job.get("bin_turn_px", 3.0)):
                            T_t = EST[n].copy()
                            T_t[:3, :2] *= -1.0                       # turned half round about its axis (the 180 deg retry at the insertion stays)
                            if take_:
                                T_t[:2, 3] = T_o[:2, 3]
                            yaw_ok_ = lambda T_: "?" if truth_s_(n) is None else ("right" if T_[:3, 0] @ truth_s_(n)[:3, 0] > 0 else "WRONG")
                            out.append(f"      ({n}: the opening says it is turned half round: score {s1_:.2f} vs {s0_:.2f} px; truth (log only): yaw before {yaw_ok_(EST[n])}, after {yaw_ok_(T_t)})")
                            EST[n] = T_t
                            T_o = T_t
                            moved_o.append(n) if not take_ else None
                    out.append(f"      ({n}: outline {'taken' if take_ else 'not taken'}: score {sc_o:.2f} px per view ({nv_} views), moved {d_o:.1f} mm; truth (log only): "
                               f"{err_gt(EST[n]):.1f} -> {err_gt(T_o):.1f} mm)")
                    if take_:
                        EST[n] = T_o
                        moved_o.append(n)
                if moved_o:
                    out.append(f"   bin outline: {len(moved_o)}/{len(bin_)} sockets placed by their outline; truth (log only): mean {np.mean([err_gt(EST[n]) for n in bin_]):.1f} mm, "
                               f"max {np.max([err_gt(EST[n]) for n in bin_]):.1f} mm")
            except Exception as e_:                                    # noqa: BLE001
                out.append(f"      (bin outline failed: {e_!r})")
        if str(job.get("bin_kf", "1")) != "0" and placed_kf_:          # a linear Kalman filter per socket: the placed pose as the prior (~5 mm), every view's top measure
            try:                                                       # (~2 mm, the head 2x) and outline fit (~1.5 mm, worse with a loose fit) as measurements, the cleanest
                sp_ = float(job.get("bin_kf_prior_mm", 5.0)) / 1000    # first, each gated (Mahalanobis, 99 %). Offline on the saved bin views: today's rule kept the placed pose
                sm_t = float(job.get("bin_kf_top_mm", 1.2)) / 1000     # 22/54 times > 3 mm off; the filter 2/54 (p90 7.9 -> 1.9 mm).
                sm_o = float(job.get("bin_kf_outline_mm", 1.5)) / 1000
                gate_k = float(job.get("bin_kf_gate", 9.21))
                kf_log, kf_rec = [], []
                for n in bin_:
                    if n not in placed_kf_:
                        continue
                    x_k = placed_kf_[n][:2, 3].copy()
                    P_k = np.eye(2) * sp_ ** 2
                    zs_ = [(f"top {c_}", d_[n][:2, 3], sm_t * (2.0 if c_ == "head" else 1.0)) for c_, d_ in per_.items() if n in d_]
                    if outline_ok_:
                        sh_k = n.rsplit("_", 1)[0]
                        for vw_k, mp_k in zip(views_o, maps_o):
                            if not sees_(placed_kf_[n], vw_k):
                                continue
                            r1_ = hole_match.match(None, placed_kf_[n], shapes=(sh_k,), flips=(0.0, np.pi), shift=0.012, shift_step=0.002, rots_deg=(-3, 0, 3), maps=[mp_k], kind="socket_top")
                            r2_ = hole_match.match(None, r1_["T"], shapes=(sh_k,), flips=(0.0,), shift=0.002, shift_step=0.0005, rots_deg=(-1, 0, 1), maps=[mp_k], kind="socket_top")
                            zs_.append(("outline", r2_["T"][:2, 3], sm_o * max(1.0, r2_["best"][5] / 1.5)))
                    used_ = 0
                    for lab_k, z_k, sg_k in sorted(zs_, key=lambda t_: t_[2]):   # (names of their own: K_, T_ etc. are this function's camera)
                        S_k = P_k + np.eye(2) * sg_k ** 2
                        in_k = z_k - x_k
                        if in_k @ np.linalg.solve(S_k, in_k) > gate_k:
                            continue
                        G_k = P_k @ np.linalg.inv(S_k)
                        x_k = x_k + G_k @ in_k
                        P_k = (np.eye(2) - G_k) @ P_k
                        used_ += 1
                    T_k = EST[n].copy()
                    T_k[:2, 3] = x_k
                    kf_rec.append({"name": n, "placed": placed_kf_[n][:2, 3].tolist(), "rule": EST[n][:2, 3].tolist(), "kf": x_k.tolist(),
                                   "z": [[lab_k, np.asarray(z_k).tolist(), float(sg_k)] for lab_k, z_k, sg_k in zs_],
                                   "truth": GT(match_gt(placed_kf_[n][:2, 3])[0])[:2, 3].tolist()})
                    kf_log.append(f"{n.rsplit('_', 1)[0]} {used_}/{len(zs_)} ({err_gt(EST[n]):.1f} -> {err_gt(T_k):.1f})")
                    EST[n] = T_k
                out.append("   bin Kalman fusion (measurements used / given; truth, log only: the rule's pose -> the filter's, mm): " + ", ".join(kf_log))
                try:                                                   # every bin look kept: the prior, each measurement, both results and the truth (offline tuning)
                    axis_path.with_name(f"bin_kf_{bench.ticks}.json").write_text(json.dumps({"seed": seed, "sockets": kf_rec}))
                except Exception as e_:                                # noqa: BLE001
                    out.append(f"      (bin Kalman record not saved: {e_!r})")
            except Exception as e_:                                    # noqa: BLE001
                out.append(f"      (bin Kalman fusion failed: {e_!r})")
        peg_audit('bin_look')
        crops, cen = [], []
        for n in bin_:
            T_n = EST[n]
            P_ = (T_n @ np.array([[sx * 0.042, sy * 0.033, 0.039, 1.0] for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]).T).T[:, :3]
            pc_ = (inv(T_) @ np.c_[P_, np.ones(4)].T).T[:, :3]
            uv_ = np.c_[K_[0, 0] * pc_[:, 0] / pc_[:, 2] + K_[0, 2], K_[1, 1] * pc_[:, 1] / pc_[:, 2] + K_[1, 2]].astype(np.int32)
            m_ = np.zeros(img.shape[:2], np.uint8)
            cv2.fillConvexPoly(m_, uv_, 1)
            crops.append(part_net.crop(img, m_ > 0))
            cen.append(uv_.mean(axis=0).astype(int))
        bin_net = False  # fa_multiview predicts mating +Z, not the legacy key-side +X.
        preds = kit.wait(mv_client.from_poses, img, K_, T_, [(n, EST[n]) for n in bin_], "left")
        shp = list(shape_mod.SHAPES)
        cost = np.array([[-np.log(max(1e-6, pr_["probs"][part_net.CLASSES.index(f"{sh}_socket")])) for sh in shp] for pr_ in preds])
        if str(job.get("bin_head", "1")) != "0":                       # a second view (the head, from the front): one wrist picture mixes up square / keyed / dual now and then
            try:
                import kin
                P_b = np.mean([EST[n][:3, 3] for n in bin_], axis=0) + [0, 0, 0.04]
                K0 = np.array([[400.0, 0, 320], [0, 400.0, 240], [0, 0, 1]])
                h_ = {"head_0": q["head_0"], "head_1": q["head_1"]}
                for _ in range(2):
                    for j_, c_, rng_ in (("head_0", 0, np.arange(-0.6, 0.61, 0.01)), ("head_1", 1, np.arange(-0.3, 1.31, 0.01))):
                        h_[j_] = float(min(rng_, key=lambda v_: np.nan_to_num(abs(kin.project(K0, kin.camera_pose("head", {**q, **h_, j_: v_}), [P_b])[0][c_] - K0[c_, 2]), nan=1e9)))
                if "head" in BINCAP:                                   # taken already with the arms home (multi-view bin look)
                    left_h, K_h, T_h = BINCAP["head"]
                elif "right" in BINCAP and str(job.get("bin_label_head", "0")) != "1":   # both wrist frames: their labels were right every time; no head turn
                    left_h = None
                else:
                    q = kit.drive(q, {**q, **h_}, 20)
                    left_h, _, _, K_h, T_h = stereo_view.capture(bench)
                poses_b = [(n, EST[n]) for n in bin_]
                def cost_of(rows_):
                    return np.array([[-np.log(max(1e-3, pr_["probs"][part_net.CLASSES.index(f"{sh}_socket")])) for sh in shp] for pr_ in rows_])
                cost_w1 = cost_of(kit.wait(mv_client.predict_poses, img, K_, T_, poses_b, "left"))      # single frames: the fused tracks carry the
                cost_h1 = cost_of(kit.wait(mv_client.predict_poses, left_h, K_h, T_h, poses_b, "head")) if left_h is not None else np.zeros_like(cost)  # socket phase's labels (wrong at times)
                cost_r1 = cost_of(kit.wait(mv_client.predict_poses, BINCAP["right"][0], BINCAP["right"][1], BINCAP["right"][2], poses_b, "right")) if "right" in BINCAP else np.zeros_like(cost_h1)
                def right_of(c_):                                      # log only
                    r_, k_ = linear_sum_assignment(c_)
                    return sum(1 for i, j in zip(r_, k_) if match_gt(EST[bin_[i]][:2, 3])[0] == f"{shp[j]}_socket")
                out.append(f"      (bin labels right (truth, log only): fused {right_of(cost)}/{len(bin_)}, wrist frame {right_of(cost_w1)}, head frame {right_of(cost_h1)}, "
                           f"both frames {right_of(cost_w1 + cost_h1)}, all three {right_of(cost + cost_w1 + cost_h1)}"
                           + (f", right wrist {right_of(cost_r1)}, three frames {right_of(cost_w1 + cost_h1 + cost_r1)}" if "right" in BINCAP else "") + ")")
                mode_ = str(job.get("bin_votes", "frames"))
                cost = cost_w1 + cost_h1 + cost_r1 if mode_ == "frames" else cost + cost_w1 + cost_h1 + cost_r1 if mode_ == "all" else cost
            except Exception as e_:                                    # noqa: BLE001
                out.append(f"      (bin head view failed: {e_!r}; the wrist alone)")
        rows, cols = linear_sum_assignment(cost)
        new_bin = {bin_[i]: f"{shp[j]}_socket" for i, j in zip(rows, cols)}
        rest_names = [f"{sh}_socket" for sh in shp if f"{sh}_socket" not in new_bin.values()]
        old_tab = [n for n in EST if n.endswith("_socket") and n not in bin_]
        ren = {**new_bin, **dict(zip(old_tab, rest_names))}
        EST_s = {ren[n]: T for n, T in EST.items() if n in ren}
        for n in list(EST):
            if n in ren:
                del EST[n]
        EST.update(EST_s)
        in_bin = [new_bin[n] for n in bin_]
        mv_client.rename(ren)
        rviz_live.write(mv_hud=mv_client.hud(HOLD))
        PLACED.clear()
        PLACED.update(in_bin)
        if outline_ok_ and str(job.get("bin_outline_turn", "1")) != "0":   # keyed / d_flat / dual: which way round, from the opening, now that the names are right
            try:
                rt_ = float(job.get("bin_turn_ratio", 0.85))
                for n in [m_ for m_ in in_bin if m_.rsplit("_", 1)[0] in ("keyed", "d_flat", "dual")]:
                    sh_o = n.rsplit("_", 1)[0]
                    T_c_ = EST[n].copy()
                    yaw_ok_ = lambda T_: "?" if truth_s_(n) is None else ("right" if T_[:3, 0] @ truth_s_(n)[:3, 0] > 0 else "WRONG")
                    sc_ = []
                    maps_n = [m_ for m_, v_ in zip(maps_o, views_o) if sees_(T_c_, v_)]
                    if maps_n:
                        r3_ = hole_match.match(None, T_c_, shapes=(sh_o,), flips=(0.0, np.pi), shift=0.003, shift_step=0.0005, rots_deg=(-2, 0, 2), maps=maps_n, kind="socket")
                        sc_.append(("bin views", r3_["by"][(sh_o, 0.0)][0] / len(maps_n), r3_["by"][(sh_o, np.pi)][0] / len(maps_n)))
                    if str(job.get("bin_turn_close", "1")) != "0":   # always one close look straight down at it (the bin views see the opening at a slant, a neighbour over it)
                        cam_c = next((c_ for c_ in ("right", "left") if wrist_over(c_, [T_c_[:2, 3]])), None)
                        if cam_c is not None:
                            cap_c = snap_wrist(cam_c)
                            v_c = (cap_c[0], cap_c[2], cap_c[3])
                            if sees_(T_c_, v_c):
                                r4_ = hole_match.match(None, T_c_, shapes=(sh_o,), flips=(0.0, np.pi), shift=0.003, shift_step=0.0005, rots_deg=(-2, 0, 2),
                                                       maps=hole_match.edge_maps([v_c]), kind="socket")
                                sc_.append((f"close {cam_c}", r4_["by"][(sh_o, 0.0)][0], r4_["by"][(sh_o, np.pi)][0]))
                    dec_ = None                                        # the close look decides if it tells them apart, else the bin views
                    for src_, s0_, s1_ in sorted(sc_, key=lambda t_: 0 if t_[0].startswith("close") else 1):
                        if s1_ < rt_ * s0_ and s1_ <= float(job.get("bin_turn_px", 3.0)):
                            dec_ = (True, src_, s0_, s1_)
                            break
                        if s0_ < rt_ * s1_ and s0_ <= float(job.get("bin_turn_px", 3.0)):
                            dec_ = (False, src_, s0_, s1_)
                            break
                    if dec_ is None:
                        out.append(f"      ({n}: which way round not told apart ({'; '.join(f'{a_}: {b_:.2f} / {c_:.2f} px' for a_, b_, c_ in sc_) or 'no view'}); "
                                   f"the placed yaw kept; truth (log only): {yaw_ok_(EST[n])})")
                        continue
                    SOCK_TURN_SEEN.add(n)
                    T_t = EST[n].copy()
                    if dec_[0]:
                        T_t[:3, :2] *= -1.0                            # turned half round about its axis (the 180 deg retry at the insertion stays)
                    out.append(f"      ({n}: {'turned half round' if dec_[0] else 'the way it was placed'} by its opening ({dec_[1]}: as placed {dec_[2]:.2f}, "
                               f"turned {dec_[3]:.2f} px); truth (log only): before {yaw_ok_(EST[n])}, after {yaw_ok_(T_t)})")
                    EST[n] = T_t
            except Exception as e_:                                    # noqa: BLE001
                out.append(f"      (bin turn check failed: {e_!r})")
        if bin_net:                                                    # keyed / d_flat sockets: the side of the key / flat read off the image, the socket's +x turned to it
            for i_, n in enumerate(in_bin):
                if n.rsplit("_", 1)[0] not in ("keyed", "d_flat"):
                    continue
                side_w = T_[:3, :3] @ np.asarray(preds[i_]["axis"], float)
                v_ = float(side_w @ EST[n][:3, 0])
                if abs(v_) > 0.3:
                    if v_ < 0:
                        EST[n] = EST[n] @ np.diag([-1.0, -1.0, 1.0, 1.0])
                    SOCK_SIDE[n] = True
                    T_tr = GT(match_gt(EST[n][:2, 3])[0])
                    out.append(f"      ({n}: its {n.rsplit('_', 1)[0]} side read off the image ({'turned 180' if v_ < 0 else 'as placed'}, vote {v_:+.2f}); "
                               f"truth (log only): {'right' if T_tr[:3, 0] @ EST[n][:3, 0] > 0 else 'WRONG'})")
        if str(job.get("bin_outline", "0")) != "0" and caps_:         # each socket's own opening outline matched to the image edges of every bin view: its key side and its hole centre
            try:
                import hole_match
                importlib.reload(hole_match)
                maps_o = hole_match.edge_maps([(c_[0], c_[2], c_[3]) for c_ in caps_.values()])
                thr_ = float(job.get("outline_score", 5.0)) * len(caps_) / 3.0   # summed over the views: ~0.6-1.8 px a view for a good fit
                for n in in_bin:
                    sh_o = n.rsplit("_", 1)[0]
                    r_o = hole_match.match(None, EST[n], shapes=(sh_o,), maps=maps_o)
                    sc0, sc1 = r_o["by"][(sh_o, 0.0)][0], r_o["by"][(sh_o, np.pi)][0]
                    asym_o = sh_o in ("keyed", "d_flat", "dual")
                    fl_ = np.pi if (asym_o and sc1 < sc0) else 0.0
                    sc_, dx_, dy_, rot_ = r_o["by"][(sh_o, fl_)]
                    T_old = EST[n].copy()
                    M_ = np.eye(4)
                    a_ = fl_ + (rot_ if sc_ < thr_ else 0.0)
                    M_[:2, :2] = [[np.cos(a_), -np.sin(a_)], [np.sin(a_), np.cos(a_)]]
                    if sc_ < thr_:
                        M_[:2, 3] = [dx_, dy_]
                    T_new = T_old @ M_
                    if str(job.get("bin_outline", "log")) == "1":         # applied (else logged only: with the peg's own side unknown in the hand it does not pick the turn)
                        EST[n] = T_new
                        if asym_o and abs(sc1 - sc0) > float(job.get("outline_margin", 0.3)):
                            SOCK_SIDE[n] = True
                    T_tr = GT(match_gt(T_new[:2, 3])[0])
                    out.append(f"      ({n}: opening outline fit {sc_:.2f} px ({len(caps_)} views; half turn {sc1:.2f} vs {sc0:.2f}): "
                               f"{'turned 180, ' if fl_ else ''}{'moved ' + str(np.round(np.array([dx_, dy_]) * 1000, 1)) + ' mm' if sc_ < thr_ else 'centre kept (fit too loose)'}"
                               f"{', key side known' if SOCK_SIDE.get(n) else ''}; truth (log only): centre {np.linalg.norm(T_old[:2, 3] - T_tr[:2, 3]) * 1000:.1f} -> "
                               f"{np.linalg.norm(T_new[:2, 3] - T_tr[:2, 3]) * 1000:.1f} mm"
                               + (f", side {'right' if T_tr[:3, 0] @ T_old[:3, 0] > 0 else 'WRONG'} -> {'right' if T_tr[:3, 0] @ T_new[:3, 0] > 0 else 'WRONG'}" if asym_o else "") + ")")
            except Exception as e_:                                    # noqa: BLE001
                out.append(f"      (opening outline fit failed: {e_!r})")
        right_ = sum(1 for n in in_bin if match_gt(EST[n][:2, 3])[0] == n)
        for n in in_bin:                                               # log only: each bin estimate against the real socket nearest it
            m_b, T_b, d_b = match_gt(EST[n][:2, 3])
            out.append(f"      ({n} at {np.round(EST[n][:2, 3], 3)} yaw {np.degrees(np.arctan2(EST[n][1, 0], EST[n][0, 0])):.0f}: truth {m_b.rsplit('_', 1)[0]} "
                       f"{d_b:.1f} mm off, yaw {np.degrees(np.arctan2(T_b[1, 0], T_b[0, 0])):.0f})")
        out.append(f"   bin read by the left wrist: {', '.join(f'{n.rsplit(chr(95), 1)[0]}' for n in in_bin)} (truth, log only: {right_}/{len(in_bin)} right)")
        try:
            vis = img.copy()
            for n, c_ in zip(in_bin, cen):
                cv2.putText(vis, n.rsplit("_", 1)[0], (int(c_[0]) - 30, int(c_[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 40, 40), 2)
            np.save(f"{OUT}/head.tmp.npy", vis)
            os.replace(f"{OUT}/head.tmp.npy", f"{OUT}/head.npy")
            cv2.imwrite(f"{OUT}/looks/seed{seed}_{time.strftime('%H%M%S')}_left_bin.png", cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
        except Exception as e_:                                        # noqa: BLE001
            out.append(f"      (bin image not saved: {e_})")

    def peg_head_view():
        """The head turned to the pegs on the table: SAM masks + stereo + the multi-view CNN on its picture (the tracks fuse it with the wrist view
        that follows, so a peg the wrist alone misnames gets a second say). Positions stay the wrist's."""
        nonlocal q
        import kin
        from contextlib import nullcontext
        pts_ = [EST[m][:3, 3] for m in EST if m.endswith("_peg") and m not in HOLD and m not in TIPPED]
        if not pts_:
            return
        try:
            P_ = np.mean(pts_, axis=0)
            K0 = np.array([[400.0, 0, 320], [0, 400.0, 240], [0, 0, 1]])
            h_ = {"head_0": q["head_0"], "head_1": q["head_1"]}
            for _ in range(2):
                for j_, c_, rng_ in (("head_0", 0, np.arange(-0.6, 0.61, 0.01)), ("head_1", 1, np.arange(-0.3, 1.31, 0.01))):
                    h_[j_] = float(min(rng_, key=lambda v_: np.nan_to_num(abs(kin.project(K0, kin.camera_pose("head", {**q, **h_, j_: v_}), [P_])[0][c_] - K0[c_, 2]), nan=1e9)))
            gz_ = kit.head_gaze.pause() if kit.head_gaze is not None else nullcontext()
            with gz_:
                q = kit.drive(q, {**q, **h_}, 20)
                l_h, r_h, _, K_h, T_h = stereo_view.capture(bench)
            d_h = kit.wait(lambda: stereo_client.depth(l_h, r_h, K_h, STEREO["head"]))
            inst_h = [d for d in kit.wait(lambda: sam_client.parts(l_h)) if d["kind"] == "peg"]
            rows_h = kit.wait(lambda: mv_client.from_masks(l_h, d_h, K_h, T_h, inst_h, "head"))
            out.append(f"      (peg look: the head saw {sum(r_ is not None for r_ in rows_h)} pegs too)")
        except Exception as e_:                                        # noqa: BLE001
            out.append(f"      (peg look: head view failed: {e_!r})")

    def peg_look():
        """Right wrist over the pegs: per SAM peg mask, its height -> pin down (the plate's back on top, 51 mm) / pin up (the pin on top, the plate at 21 mm) /
        on its side; the plate's min-area rectangle -> centre and yaw (x along the 72 mm side, 180 deg either way: the turns cover it); names by part_net."""
        nonlocal q
        import part_net
        pegs_ = [EST[n][:2, 3] for n in EST if n.endswith("_peg")]
        if not wrist_over("right", pegs_):
            return False
        kit.note = "pegs: right wrist over the pegs"
        img, img_r, K_, T_ = snap_wrist("right")
        from concurrent.futures import ThreadPoolExecutor
        ex_ = ThreadPoolExecutor(2)
        f_d = ex_.submit(stereo_client.depth, img, img_r, K_, STEREO["right"])
        f_m = ex_.submit(sam_client.parts, img)
        if str(job.get("peg_skip_home_look", "0")) == "0":           # home while the pictures are processed: the first pick is planned from home (from the scan pose it lands on an IK branch with no carry)
            q, _ = kit.go(q, {k: RB.WORK[k] for k in kit.ARM["right"]}, {})
        hv_ = str(job.get("peg_head_view", "first"))
        if hv_ != "0" and str(job.get("peg_skip_home_look", "0")) == "0" and (hv_ == "all" or not HEAD_PEG_DONE[0]):
            HEAD_PEG_DONE[0] = True                                    # the first look only (each costs ~7 s: stereo + SAM + CNN on the head picture)
            peg_head_view()                                            # the head too (the arm home, out of its view): a second view of every peg for the names
        depth, inst = kit.wait(lambda: (f_d.result(), f_m.result()))
        ex_.shutdown(wait=False)
        rviz_live.cloud(depth, img, K_, T_)
        dump_view("pegs_right", img, depth, K_, T_, "peg")
        inst = [d for d in inst if d["kind"] == "peg"]
        if CONSUMED and str(job.get("peg_drop_consumed_obs", "1")) != "0":   # a peg already put in shows in its socket: that is no table peg (it would take a name
            keep_, drop_ = [], []                                      # and push every other one off by one): its mask left out of the CNN and the naming
            for d0 in inst:
                pts_ = stereo6d.cloud(depth, K_, T_, np.asarray(d0["mask"], bool))
                c_ = np.median(pts_[:, :2], axis=0) if len(pts_) >= 30 else None
                hit_ = None if c_ is None else next((sh_c for sh_c in CONSUMED if f"{sh_c}_socket" in EST
                                                     and np.linalg.norm(c_ - EST[f"{sh_c}_socket"][:2, 3]) < float(job.get("peg_consumed_r", 0.035))), None)
                (drop_ if hit_ else keep_).append(hit_ or d0)
            if drop_:
                out.append(f"      (peg look: {len(drop_)} peg(s) already in their sockets left out: {drop_})")
            inst = keep_
        preds = kit.wait(mv_client.from_masks, img, depth, K_, T_, inst, "right")
        dets_ = []
        ELIM_ = set()
        for d, pr in zip(inst, preds):
            if pr is None:
                continue
            mk = cv2.erode(d["mask"].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            pts = stereo6d.cloud(depth, K_, T_, mk)
            pts = pts[(pts[:, 2] > TABLE + 0.003) & (pts[:, 2] < TABLE + 0.12)]
            if len(pts) < 50:
                continue
            T, rest_, side_dim = fit_peg(pts, TABLE, T_[:3,:3] @ np.asarray(pr["axis"]))
            if rest_ == "side":
                PEG_SIDE_DIM[len(dets_)] = side_dim
            j_fp = int(np.argmax(pr["probs"][:5]))
            if pr["probs"][j_fp] >= 0.85:
                T = kit.wait(fp_bridge.refine, img, depth, K_, T_, mk,
                             f"{shape_mod.SHAPES[j_fp]}_peg", T)
            if "right" in CAM_BIAS:                                    # the right wrist's offset seen in the bin look
                T_b = T.copy()
                T_b[:2, 3] -= CAM_BIAS["right"]
                g_ = min((GT(m) for m in kit.PARTS if m.endswith("_peg")), key=lambda G_: np.linalg.norm(G_[:2, 3] - T[:2, 3]))
                out.append(f"      (peg look: right wrist offset {np.round(CAM_BIAS['right'] * 1000, 1)} mm {'removed' if str(job.get('peg_cam_bias', '0')) == '1' else 'not removed'}; "
                           f"truth (log only): {np.linalg.norm(T[:2, 3] - g_[:2, 3]) * 1000:.1f} -> {np.linalg.norm(T_b[:2, 3] - g_[:2, 3]) * 1000:.1f} mm)")
                if str(job.get("peg_cam_bias", "0")) == "1":
                    T = T_b
            pp_ = np.asarray(pr["probs"], float).copy()
            if CONSUMED and str(job.get("cnn_drop_consumed", "1")) != "0":   # a shape already put in is no peg on the table: its share spread over the rest
                for sh_c in CONSUMED:
                    if sh_c in shape_mod.SHAPES:
                        pp_[shape_mod.SHAPES.index(sh_c)] = 0.0
                if pp_[:5].sum() > float(job.get("cnn_left_min", 0.05)):
                    pp_[:5] = pp_[:5] / pp_[:5].sum()
                else:                                                  # all of it on shapes already put in: none of those; an even share over the rest
                    left_c = [j_ for j_, sh_c in enumerate(shape_mod.SHAPES) if sh_c not in CONSUMED]
                    pp_[:5] = 0.0
                    for j_ in left_c:
                        pp_[j_] = 1.0 / max(1, len(left_c))
                    ELIM_.add(len(dets_))
            dets_.append((T, rest_, pp_))
        n_exp_ = 5 - len(CONSUMED) - sum(1 for m_ in HOLD if m_.endswith("_peg"))
        if len(dets_) < n_exp_ and str(job.get("peg_left_look", "1")) != "0":   # the right wrist did not see them all (a slanted view, one in its own shadow / behind
            try:                                                       # another): the left wrist over the ones it missed, as in the bin look
                seen_xy_ = [D_[0][:2, 3] for D_ in dets_]
                miss_ = [EST[m_][:2, 3] for m_ in EST if m_.endswith("_peg") and m_ not in HOLD and m_.rsplit("_", 1)[0] not in CONSUMED
                         and all(np.linalg.norm(EST[m_][:2, 3] - xy_) > 0.04 for xy_ in seen_xy_)]
                pts_l = [xy_ for xy_ in miss_ if xy_[1] > -float(job.get("peg_left_look_ymin", 0.10))]   # the left wrist reaches the left / middle only
                added_ = 0
                if not pts_l:
                    out.append(f"      (peg look: the right wrist missed {len(miss_)} peg(s), none where the left wrist reaches)")
                elif wrist_over("left", pts_l):
                    kit.note = "pegs: left wrist over the pegs the right one missed"
                    img_l, img_lr, K_l, T_l = snap_wrist("left")
                    depth_l = kit.wait(lambda: stereo_client.depth(img_l, img_lr, K_l, STEREO["left"]))
                    inst_l = [d0 for d0 in kit.wait(lambda: sam_client.parts(img_l)) if d0["kind"] == "peg"]
                    dump_view("pegs_left", img_l, depth_l, K_l, T_l, "peg")
                    if CONSUMED and str(job.get("peg_drop_consumed_obs", "1")) != "0":
                        keep_l = []
                        for d0 in inst_l:
                            pts0 = stereo6d.cloud(depth_l, K_l, T_l, np.asarray(d0["mask"], bool))
                            c0 = np.median(pts0[:, :2], axis=0) if len(pts0) >= 30 else None
                            if c0 is not None and any(f"{sh_c}_socket" in EST and np.linalg.norm(c0 - EST[f"{sh_c}_socket"][:2, 3]) < float(job.get("peg_consumed_r", 0.035))
                                                      for sh_c in CONSUMED):
                                continue
                            keep_l.append(d0)
                        inst_l = keep_l
                    preds_l = kit.wait(mv_client.from_masks, img_l, depth_l, K_l, T_l, inst_l, "left")
                    for d0, pr0 in zip(inst_l, preds_l):
                        if pr0 is None:
                            continue
                        mk0 = cv2.erode(d0["mask"].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                        pts0 = stereo6d.cloud(depth_l, K_l, T_l, mk0)
                        pts0 = pts0[(pts0[:, 2] > TABLE + 0.003) & (pts0[:, 2] < TABLE + 0.12)]
                        if len(pts0) < 50:
                            continue
                        T0_, rest0_, side_dim0 = fit_peg(pts0, TABLE, T_l[:3, :3] @ np.asarray(pr0["axis"]))
                        if any(np.linalg.norm(T0_[:2, 3] - D_[0][:2, 3]) < 0.03 for D_ in dets_):   # the right wrist has it already
                            continue
                        if rest0_ == "side":
                            PEG_SIDE_DIM[len(dets_)] = side_dim0
                        pp0 = np.asarray(pr0["probs"], float).copy()
                        if CONSUMED and str(job.get("cnn_drop_consumed", "1")) != "0":
                            for sh_c in CONSUMED:
                                if sh_c in shape_mod.SHAPES:
                                    pp0[shape_mod.SHAPES.index(sh_c)] = 0.0
                            if pp0[:5].sum() > float(job.get("cnn_left_min", 0.05)):
                                pp0[:5] = pp0[:5] / pp0[:5].sum()
                            else:
                                left_c = [j_ for j_, sh_c in enumerate(shape_mod.SHAPES) if sh_c not in CONSUMED]
                                pp0[:5] = 0.0
                                for j_ in left_c:
                                    pp0[j_] = 1.0 / max(1, len(left_c))
                                ELIM_.add(len(dets_))
                        dets_.append((T0_, rest0_, pp0))
                        added_ += 1
                    q, _ = kit.go(q, {k: RB.WORK[k] for k in kit.ARM["left"]}, {})
                out.append(f"      (peg look: the right wrist saw {len(dets_) - added_} of {n_exp_} pegs; the left wrist added {added_})")
            except Exception as e_:                                    # noqa: BLE001
                out.append(f"      (peg look: left wrist view failed: {e_!r})")
        side_dims = dict(PEG_SIDE_DIM)
        PEG_SIDE_DIM.clear()
        if not dets_:
            out.append("   pegs: the right wrist saw none")
            return False
        shp = list(shape_mod.SHAPES)
        head_ = {n: EST[n][:2, 3] for n in EST if n.endswith("_peg") and n not in PEG_UNKNOWN and n.rsplit("_", 1)[0] not in CONSUMED}   # (a peg already in its socket names nothing on the table)   # named by the head scan (part_net on its view) or seen held; never a placeholder
        names_d, used_ = [None] * len(dets_), set()
        for i, (T_i, r_i, _) in enumerate(dets_):
            if r_i not in ("up", "side"):                              # pin up / on its side: the head saw the pin
                continue
            near_ = sorted((np.linalg.norm(xy - T_i[:2, 3]), n) for n, xy in head_.items() if n not in used_ and n not in TIPPED)
            if near_ and near_[0][0] < (0.03 if r_i == "up" else 0.045):
                names_d[i] = near_[0][1]
                used_.add(near_[0][1])
        pairs_ = sorted((np.linalg.norm(dets_[i][0][:2, 3] - TIP_AT.get(n_t, head_[n_t])), n_t, i) for n_t in TIPPED if n_t in head_
                        for i, (T_i, r_i, _) in enumerate(dets_) if names_d[i] is None and r_i in ("up", "side"))
        for _, n_t, i in pairs_:                                       # a peg just tipped over can roll: the free pin-up / side one nearest where it was let go
            if n_t not in used_ and names_d[i] is None:
                names_d[i] = n_t
                used_.add(n_t)
        TIPPED.clear()
        PEG_UNKNOWN.clear()
        left_names = [f"{sh}_peg" for sh in shp if f"{sh}_peg" not in used_ and sh not in CONSUMED]   # never the name of a peg already put in
        free_ = [i for i in range(len(dets_)) if names_d[i] is None]
        if free_ and left_names:                                       # pin down (or no head name): named by the fused multi-view CNN (one of each); still read from below before it goes in
            cost_ = np.array([[-np.log(max(1e-6, float(dets_[i][2][shp.index(m.rsplit("_", 1)[0])]))) for m in left_names] for i in free_])
            for r_, c_ in zip(*linear_sum_assignment(cost_)):
                names_d[free_[r_]] = left_names[c_]
                PEG_UNKNOWN.add(left_names[c_])
        PEG_PRIOR.clear()
        for n in [n for n in EST if n.endswith("_peg")]:
            del EST[n]
        rows_ = []
        for i, n in enumerate(names_d):
            if n is None:
                continue
            j = shp.index(n.rsplit("_", 1)[0])
            EST[n], PEG_REST[n] = dets_[i][0], dets_[i][1]
            PEG_PRIOR[n] = np.asarray(dets_[i][2][:5], float)
            if i in ELIM_:                                             # named by elimination (the others are sure of theirs): that name, not sure (shown to the head)
                pe_ = np.full(5, 0.0)
                left_e = [j_ for j_, sh_c in enumerate(shape_mod.SHAPES) if sh_c not in CONSUMED and j_ != j]
                for j_ in left_e:
                    pe_[j_] = 0.4 / max(1, len(left_e))
                pe_[j] = 0.6
                PEG_PRIOR[n] = pe_
                out.append(f"      ({n}: the CNN gave it only shapes already put in: named {shp[j]} by elimination)")
            if i in side_dims:
                PEG_SIDE_DIM[n] = side_dims[i]
            m_ = min((m for m in kit.PARTS if m.endswith("_peg")), key=lambda m: np.linalg.norm(GT(m)[:2, 3] - dets_[i][0][:2, 3]))
            Tt = GT(m_)
            out.append(f"      (peg {n}: est origin {np.round(dets_[i][0][:3, 3], 3)} z {np.round(dets_[i][0][:3, 2], 2)} x {np.round(dets_[i][0][:3, 0], 2)}; "
                       f"truth {m_}: origin {np.round(Tt[:3, 3], 3)} z {np.round(Tt[:3, 2], 2)} x {np.round(Tt[:3, 0], 2)})")
            rows_.append(f"{shp[j]} {dets_[i][1]} ({'right' if m_ == n else 'is ' + m_.rsplit('_', 1)[0]}, {np.linalg.norm(Tt[:2, 3] - dets_[i][0][:2, 3]) * 1000:.0f} mm, "
                         f"pin {'up' if Tt[2, 2] > 0.9 else 'down' if Tt[2, 2] < -0.9 else 'side'}, CNN {float(PEG_PRIOR[n][j]):.2f})")
        mv_client.bind_estimates(EST, HOLD)
        rviz_live.write(mv_hud=mv_client.hud(HOLD))
        out.append("   pegs seen by the right wrist [truth, log only]: " + "; ".join(rows_))
        peg_audit('peg_look', rest={m: PEG_REST.get(m) for m in EST if m.endswith('_peg')},
                  prior={m: PEG_PRIOR.get(m) for m in EST if m.endswith('_peg')})
        return True

    PEG_BOX = (0.072, 0.054, 0.051)
    T_PBOX = np.eye(4)
    T_PBOX[2, 3] = 0.0255                                              # the peg's box centre in its frame (origin on the plate's back)

    def show_tools(sy):
        """Tool directions for showing a peg held by its plate's back (the pin along the tool) to the head camera, from level towards the other hand
        to tipped up and back towards the camera: (tool, how much the pin faces the camera) best first."""
        import kin
        cam_ = kin.camera_pose("head", {**q, **RB.WORK, **RB.SCAN})[:3, 3]
        v_ = (cam_ - H) / np.linalg.norm(cam_ - H)
        out_ = []
        for u_ in (0.0, 0.35, 0.7, 1.0, 1.4):
            for b_ in (0.0, 0.3, 0.6):
                t_ = np.array([-b_, -sy, u_])
                t_ /= np.linalg.norm(t_)
                out_.append((t_, float(t_ @ v_)))
        return sorted(out_, key=lambda tv: -tv[1])

    def show_solve(s_, held, q_seed, skip=(), bad=()):
        """The held peg (pin down in the hand, the pin along the tool) at the handover spot in front of the chest, turned so its pin faces the head
        camera as much as the arm allows (pin cross-section and length both seen). Clear for our checker. (sol, how much the pin faces the camera) or None."""
        sy = 1.0 if s_ == "left" else -1.0
        box_ = {s_: (held @ T_PBOX, PEG_BOX)}
        torso = {k: RB.WORK[k] for k in TORSO_KEYS}
        home_ = {k: RB.WORK[k] for k in kit.ARM[s_]}
        for tool_, vis_ in show_tools(sy):
            for ci_, c0 in enumerate((np.array([1.0, 0, 0]), np.array([0, 0, 1.0]), np.array([-1.0, 0, 0]), np.array([0, 0, -1.0]))):
                if ci_ % 2 in skip:                                    # turned 90 deg about the pin from a view already taken
                    continue
                c_ = c0 - (c0 @ tool_) * tool_
                if np.linalg.norm(c_) < 0.3:
                    continue
                c_ /= np.linalg.norm(c_)
                E_ = grasp._ee(c_, tool_, H, 0.0)
                c_h = (held @ np.array([0, 0, 0.0105, 1.0]))[:3]
                E_[:3, 3] += H - (E_[:3, :3] @ c_h + E_[:3, 3])      # the plate's middle at the handover spot
                for seed_ in ({**q_seed, **torso, **home_}, {**q_seed, **torso}):
                    sol_ = ik.solve(s_, E_, seed_, iters=150)
                    if sol_ is None or kit.plan("hits", {**q_seed, **torso, **sol_}, box_):
                        continue
                    if any(max(abs(sol_[k] - b_[k]) for k in kit.ARM[s_]) < 0.05 for b_ in bad):   # its way there was blocked already
                        continue
                    return sol_, vis_, ci_ % 2
        return None

    PEG_SIDE = {}                                                      # pegs whose key / flat side was read off the image (the turn is known)
    SOCK_SIDE = {}                                                     # bin sockets whose key / flat side was read off the image

    def fit_held(s_, n, left_, right_, K_, T_, m_half, T_now, depth=None):
        """The held peg's place in the hand from the head's stereo: the plate's points (in the estimated peg frame, below the pin) fitted with the
        plate box (72 x 54 x 21 mm) by a shift; the held transform corrected by it (it slips along the fingers). None if too few points."""
        from scipy.optimize import least_squares
        if depth is None:
            depth = kit.wait(stereo_client.depth, left_, right_, K_, STEREO["head"])
        m_full = cv2.resize(m_half.astype(np.uint8), (left_.shape[1], left_.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        pts = stereo6d.cloud(depth, K_, T_, cv2.erode(m_full.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        loc = (inv(T_now) @ np.c_[pts, np.ones(len(pts))].T).T[:, :3]
        half = np.array([0.036, 0.027, 0.0105])
        off = np.zeros(4)                                              # shift x, y, z and a turn about the pin
        plate = loc[:0]
        for it_ in range(3):                                           # the plate's points picked round the current fit, fitted again (a slip of 10 mm and more happens)
            rel = loc - off[:3]
            plate = loc[(rel[:, 2] > -0.008) & (rel[:, 2] < 0.024) & (np.abs(rel[:, 0]) < 0.045) & (np.abs(rel[:, 1]) < 0.036)]
            if len(plate) < 60:
                break

            def res(x):
                c_, s_ = np.cos(x[3]), np.sin(x[3])
                d_ = plate - [x[0], x[1], 0.0105 + x[2]]
                d_ = np.c_[c_ * d_[:, 0] + s_ * d_[:, 1], -s_ * d_[:, 0] + c_ * d_[:, 1], d_[:, 2]]
                q_ = np.abs(d_) - half
                return np.clip(np.linalg.norm(np.maximum(q_, 0), axis=1) + np.minimum(q_.max(axis=1), 0), -0.01, 0.01)
            r_ = least_squares(res, off, loss="huber", f_scale=0.002, bounds=([-0.03] * 3 + [-0.09], [0.03] * 3 + [0.09]))
            off = r_.x
        if len(plate) < 60:
            out.append(f"      ({n}: {len(plate)} plate points in the head stereo: the hand's estimate kept)")
            return None
        Toff = np.eye(4)
        Toff[:3, :3] = R.from_euler("z", off[3]).as_matrix()
        Toff[:3, 3] = off[:3]
        if abs(off[2]) > float(job.get("peg_hover_max_z_mm", 12.0)) / 1000:   # a depth shift that large is a bad fit (other points taken for the plate): not used at all
            out.append(f"      ({n}: plate fit shifted {off[2] * 1000:.1f} mm along the pin: not a plausible slip, the hold kept)")
            return None
        if (off[2] > float(job.get("peg_fit_max_up_mm", 8.0)) / 1000
                or abs(off[3]) > np.radians(float(job.get("peg_fit_max_turn_deg", 5.0)))):   # plate pushed up the pin, or the turn at its bound: other points taken for the plate
            out.append(f"      ({n}: plate fit shift {np.round(off[:3] * 1000, 1)} mm, turn {np.degrees(off[3]):+.1f} deg: implausible (up > 8 mm or turn at its bound), the hold kept)")
            return None                                                # (417 past fits vs truth: these were wrong 17 times, right 5; > 5 mm errors 35 -> 23)
        if str(job.get("peg_hover_xy_only", "1")) != "0":             # the fit's shift along the pin (depth) is its noisiest part (~3-5 mm): xy and turn only
            Toff[2, 3] = 0.0
        held_new = HOLD[n][1] @ Toff
        T_tr = GT(min((m for m in kit.PARTS if m.endswith("_peg")), key=lambda m: np.linalg.norm(GT(m)[:3, 3] - T_now[:3, 3])))
        h_tr = inv(ik.ee_pose(s_, kit.q_now())) @ T_tr                # log only
        out.append(f"      ({n}: plate fitted to {len(plate)} stereo points: shift {np.round(off[:3] * 1000, 1)} mm, turn {np.degrees(off[3]):+.1f} deg, rms {np.sqrt(np.mean(r_.fun ** 2)) * 1000:.1f} mm; "
                   f"truth (log only): hand estimate off {np.round((HOLD[n][1][:3, 3] - h_tr[:3, 3]) * 1000, 1)} mm -> {np.round((held_new[:3, 3] - h_tr[:3, 3]) * 1000, 1)} mm)")
        return held_new

    def edge_refine_held(s_, n, sh_e, held, img_s, K_f, T_c, m_peg, E_cap, truth_=None):
        """The held peg's place in the hand from its outline in the head picture (half size): shape.refine_edges from the present hold and from the hold turned 180 deg
        about the pin; the turned one taken only if clearly better (its key / flat / pins then on the other side). A fit that moves it > 12 mm or 12 deg is not taken."""
        try:
            K_s = np.asarray(K_f, float).copy()
            K_s[:2] *= img_s.shape[1] / 1280.0 if img_s.shape[1] != 1280 else 1.0
            reg_ = np.asarray(m_peg, bool)
            if reg_.shape != img_s.shape[:2]:
                reg_ = cv2.resize(reg_.astype(np.uint8), (img_s.shape[1], img_s.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
            if reg_.sum() < 150:
                out.append(f"      ({n}: outline fit: the peg's mask too small)")
                return held
            Rz_ = np.diag([-1.0, -1.0, 1.0, 1.0])
            T0_ = E_cap @ held
            t_ = time.time()
            T1_, c1_ = shape_mod.refine_edges(img_s, K_s, T_c, "peg", sh_e, T0_, reg_, iters=int(job.get("peg_edge_iters", 3)))
            T2_, c2_ = shape_mod.refine_edges(img_s, K_s, T_c, "peg", sh_e, T0_ @ Rz_, reg_, iters=int(job.get("peg_edge_iters", 3)))
            flip_ = c2_ < float(job.get("peg_edge_flip_ratio", 0.93)) * c1_
            if flip_ or c1_ < float(job.get("peg_edge_flip_ratio", 0.93)) * c2_:   # told apart either way: its side is read
                PEG_TURN_SEEN.add(n)
            T_b, c_b = (T2_, c2_) if flip_ else (T1_, c1_)
            T_ref = T0_ @ Rz_ if flip_ else T0_
            d_t = np.linalg.norm(T_b[:3, 3] - T_ref[:3, 3])
            d_r = np.degrees(np.arccos(np.clip((np.trace(T_ref[:3, :3].T @ T_b[:3, :3]) - 1) / 2, -1, 1)))
            msg_ = ""
            if truth_ is not None:                                     # log only: the true peg against the hold before and after, and the key side
                G_ = GT(truth_)
                msg_ = (f"; truth (log only): {np.linalg.norm(T0_[:3, 3] - G_[:3, 3]) * 1000:.1f} -> {np.linalg.norm(T_b[:3, 3] - G_[:3, 3]) * 1000:.1f} mm, "
                        f"key side {'right' if (T_b[:3, 0] @ G_[:3, 0]) > 0 else 'WRONG'} (before {'right' if (T0_[:3, 0] @ G_[:3, 0]) > 0 else 'WRONG'})")
            if d_t > float(job.get("peg_edge_max_mm", 12.0)) / 1000 or d_r > float(job.get("peg_edge_max_deg", 12.0)):
                out.append(f"      ({n}: outline fit moved it {d_t * 1000:.1f} mm / {d_r:.1f} deg: not taken{msg_})")
                return held @ Rz_ if flip_ else held
            if str(job.get("peg_edge_pose", "0")) == "0":             # the turn only: the hold kept as measured (stereo plate fit), turned half round if the outline says so
                out.append(f"      ({n}: outline: {'turned 180 deg' if flip_ else 'the way it was'} (cost {c1_:.2f} vs turned {c2_:.2f}, {time.time() - t_:.1f} s); "
                           f"the fit's own {d_t * 1000:.1f} mm / {d_r:.1f} deg not applied{msg_})")
                return held @ Rz_ if flip_ else held
            out.append(f"      ({n}: outline fit {'turned 180 deg, ' if flip_ else ''}{d_t * 1000:.1f} mm / {d_r:.1f} deg, cost {c1_:.2f} vs turned {c2_:.2f}, "
                       f"{time.time() - t_:.1f} s{msg_})")
            return inv(E_cap) @ T_b
        except Exception as e_:                                        # noqa: BLE001
            out.append(f"      ({n}: outline fit failed: {e_!r})")
            return held

    def peg_from_head(s_, n, pre=None, width=0.054, other_home=None):
        """The held peg shown to the head camera (show_solve), SAM's pieces of it joined, part_net's held-view net over ALL FIVE peg classes; unsure
        (< 0.8): turned 90 deg about the pin and shown again, the two views' probabilities multiplied. Back to the lift pose after. The crops are saved
        for training (label = the truth: training data only). Returns (shape, p) or (None, p)."""
        nonlocal q
        import part_net
        held = HOLD[n][1]
        q_back = {k: q[k] for k in kit.ARM[s_] + list(TORSO_KEYS)}     # the lift pose: the carry to the socket is planned from there afterwards
        box_ = {s_: (held @ T_PBOX, PEG_BOX)}
        comb, used, best, truth_, side_votes = None, [], None, None, []
        kit.obstacles([n])                                             # the show poses checked against what the move is checked against
        o_home_ = {k: RB.WORK[k] for k in kit.ARM[other_home]} if other_home else {}   # the other hand home on the same move (after a handover)
        for view_ in range(1):                                         # one view: turned 90 deg about the pin for a second one the peg slipped out of the fingers
            pre_ = pre if view_ == 0 and pre and not kit.plan("hits", {**q, **{k: RB.WORK[k] for k in TORSO_KEYS}, **pre[0]}, box_) else show_solve(s_, held, {**q, **q_back}, skip=used)
            if pre_ is None:
                out.append(f"   {n}: no {'' if view_ == 0 else 'second '}pose that shows it to the head camera")
                break
            sol_, vis_, ci_ = pre_
            used.append(ci_)
            out.append(f"      ({n}: view {view_ + 1}, its pin {np.degrees(np.arccos(np.clip(vis_, -1, 1))):.0f} deg off the camera's line of sight)")
            kit.note = f"pegs: {n} shown to the head camera (view {view_ + 1})"
            q, ok_ = kit.go(q, {**{k: sol_[k] for k in kit.ARM[s_]}, **{k: RB.WORK[k] for k in TORSO_KEYS}, **o_home_}, kit.closed(s_, width), box_)
            bad_ = [sol_]
            while not ok_ and len(bad_) < 4:                           # its way blocked (a part on the table under the arm): another show pose
                alt_ = show_solve(s_, held, {**q, **q_back}, skip=used[:-1], bad=bad_)
                if alt_ is None:
                    break
                sol_, vis_, _ = alt_
                bad_.append(sol_)
                q, ok_ = kit.go(q, {**{k: sol_[k] for k in kit.ARM[s_]}, **{k: RB.WORK[k] for k in TORSO_KEYS}, **o_home_}, kit.closed(s_, width), box_)
            if not ok_:
                out.append(f"   {n}: no path to show it to the head camera ({kit.plan('last_hit')})")
                break
            import kin
            K0 = np.array([[400.0, 0, 320], [0, 400.0, 240], [0, 0, 1]])
            h_ = {"head_0": q["head_0"], "head_1": q["head_1"]}
            for _ in range(2):                                         # the head turned / pitched so the handover spot is in the middle of the picture
                for j_, c_, rng_ in (("head_0", 0, np.arange(-0.6, 0.61, 0.01)), ("head_1", 1, np.arange(-0.3, 1.31, 0.01))):
                    h_[j_] = float(min(rng_, key=lambda v_: np.nan_to_num(abs(kin.project(K0, kin.camera_pose("head", {**q, **h_, j_: v_}), [H])[0][c_] - K0[c_, 2]), nan=1e9)))
            q = kit.drive(q, {**q, **h_}, 20)
            left_, right_, _, K_, T_ = stereo_view.capture(bench)
            E_cap = ik.ee_pose(s_, kit.q_now())                        # the hand where the picture was taken (the outline fit below is in this frame)
            from concurrent.futures import ThreadPoolExecutor
            ex_dep = ThreadPoolExecutor(1)                             # the depth runs beside SAM and the CNN; the plate fit and FoundationPose share it
            f_dep = ex_dep.submit(stereo_client.depth, left_, right_, K_, STEREO["head"])
            ex_dep.shutdown(wait=False)
            small_ = left_.reshape(480, 2, 640, 2, 3).mean(axis=(1, 3)).astype(np.uint8)
            T_now = ik.ee_pose(s_, kit.q_now()) @ held
            truth_ = min((m for m in kit.PARTS if m.endswith("_peg")), key=lambda m: np.linalg.norm(GT(m)[:3, 3] - T_now[:3, 3]))   # log only
            inst = kit.wait(sam_client.parts, small_)
            m_peg = part_net.peg_mask([d0["mask"] for d0 in inst], K_, T_, T_now, 0.5)   # SAM's pieces of the held peg joined (plate + pins)
            if m_peg is None:
                out.append(f"   {n}: no mask on the held peg in the head view")
                continue
            crop_ = part_net.crop(small_, m_peg)
            pr = kit.wait(mv_client.from_poses, left_, K_, T_, [(n, T_now)], "head")[0]
            # No +X side vote: fa_multiview facing is the mating +Z axis.
            if view_ == 0:                                             # where the peg really sits in the hand: the plate (72 x 54 x 21) fitted to the head's stereo points
                h_fit = fit_held(s_, n, left_, right_, K_, T_, m_peg, T_now, kit.wait(f_dep.result))
                held = held if h_fit is None else h_fit
                box_ = {s_: (held @ T_PBOX, PEG_BOX)}
            pv = np.array([pr["probs"][part_net.CLASSES.index(f"{sh}_peg")] for sh in shape_mod.SHAPES])   # all five peg classes
            pv = pv / max(1e-9, pv.sum())
            comb = pv  # already fused over novel views and exact inventory; do not count twice.
            best, posterior = pr["shape"], pr["p"]
            if CONSUMED and str(job.get("cnn_drop_consumed", "1")) != "0":   # the held peg is none of the shapes already put in
                pv_c = pv.copy()
                for sh_c in CONSUMED:
                    if sh_c in shape_mod.SHAPES:
                        pv_c[shape_mod.SHAPES.index(sh_c)] = 0.0
                if pv_c.sum() > 1e-9 and best in CONSUMED:
                    pv_c = pv_c / pv_c.sum()
                    out.append(f"      ({n}: the CNN said {best} (already put in): {shape_mod.SHAPES[int(np.argmax(pv_c))]} {pv_c.max():.2f} among the rest)")
                    pv = comb = pv_c
                    best, posterior = shape_mod.SHAPES[int(np.argmax(pv_c))], float(pv_c.max())
                    pr = {**pr, "shape": best, "p": posterior}
            own_ = n.rsplit("_", 1)[0]
            if best != own_ and own_ in shape_mod.SHAPES and str(job.get("peg_outline_vote", "1")) != "0":   # the CNN (one of each) contradicts the name it was tracked by:
                try:                                                   # both shapes' CAD outlines against the picture; the clearly better one names it
                    K_v = np.asarray(K_, float).copy()
                    K_v[:2] *= small_.shape[1] / float(left_.shape[1])
                    reg_v = cv2.resize(np.asarray(m_peg, np.uint8), (small_.shape[1], small_.shape[0]), interpolation=cv2.INTER_NEAREST) > 0 \
                        if np.asarray(m_peg).shape != small_.shape[:2] else np.asarray(m_peg, bool)
                    T_v = ik.ee_pose(s_, kit.q_now()) @ held
                    c_own = min(shape_mod.refine_edges(small_, K_v, T_, "peg", own_, T_v @ R_, reg_v, iters=1)[1] for R_ in (np.eye(4), np.diag([-1.0, -1.0, 1.0, 1.0])))
                    c_cnn = min(shape_mod.refine_edges(small_, K_v, T_, "peg", best, T_v @ R_, reg_v, iters=1)[1] for R_ in (np.eye(4), np.diag([-1.0, -1.0, 1.0, 1.0])))
                    out.append(f"      ({n}: the CNN says {best}, it was tracked as {own_}: outline {own_} {c_own:.2f} vs {best} {c_cnn:.2f} px (truth, log only: {truth_.rsplit('_', 1)[0]}))")
                    if c_own < float(job.get("peg_outline_vote_ratio", 0.9)) * c_cnn:
                        best, posterior = own_, 1.0
                        pr = {**pr, "shape": own_, "p": 1.0}
                except Exception as e_:                                # noqa: BLE001
                    out.append(f"      ({n}: outline vote failed: {e_!r})")
            accepted_identity = posterior >= 0.8 and pr["total_views"] > 0 and best not in CONSUMED
            rviz_live.write(mv_hud=mv_client.hud(HOLD))
            out.append(f"   {n}: view {view_ + 1}: " + ", ".join(f"{sh} {v:.2f}" for sh, v in sorted(zip(shape_mod.SHAPES, pv), key=lambda kv: -kv[1]))
                       + f"; together: {best} {comb.max():.2f} (truth, log only: {truth_.rsplit('_', 1)[0]})")
            try:
                os.makedirs(f"{OUT}/showdata", exist_ok=True)
                np.savez_compressed(f"{OUT}/showdata/s{seed}_{time.strftime('%H%M%S')}_{truth_}.npz", crop=crop_, label=truth_)
                vis = cv2.resize(left_.copy(), (960, 720))
                cv2.putText(vis, f"view {view_ + 1}: {best} {comb.max():.2f}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 40, 40), 3)
                np.save(f"{OUT}/head.tmp.npy", vis)
                os.replace(f"{OUT}/head.tmp.npy", f"{OUT}/head.npy")
                cv2.imwrite(f"{OUT}/looks/seed{seed}_{time.strftime('%H%M%S')}_head_shown{view_ + 1}_{n}.png", cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
            except Exception as e_:                                    # noqa: BLE001
                out.append(f"      (show image not saved: {e_})")
            if accepted_identity:
                break
        if comb is not None and accepted_identity:
            depth_fp = kit.wait(f_dep.result)                          # the same picture's depth (already computed)
            E_seen = ik.ee_pose(s_, kit.q_now())
            T_fp = kit.wait(fp_bridge.refine, left_, depth_fp, K_, T_, m_peg, f"{best}_peg", E_seen @ held)
            held = inv(E_seen) @ T_fp
            box_ = {s_: (held @ T_PBOX, PEG_BOX)}
        sh_e = (best if comb is not None and accepted_identity else n.rsplit("_", 1)[0])
        if (comb is not None and m_peg is not None and sh_e in ("keyed", "d_flat", "dual")
                and str(job.get("peg_edge_refine", "1")) != "0"):    # the outline: the CAD peg (pin / key / flat included) rendered in the head view, its outline and
            held = edge_refine_held(s_, n, sh_e, held, small_, K_, T_, m_peg, E_cap, truth_)   # creases fitted to the picture's edges; the 180 deg turn tried too
            box_ = {s_: (held @ T_PBOX, PEG_BOX)}
        if str(job.get("peg_show_direct", "1")) != "0" and comb is not None:   # the carry is planned from the show pose (no return); back to the lift pose there
            SHOW_BACK[n] = (dict(q_back), width)                       # only if that carry wanders (the lift pose is the pick plan's own branch)
        else:
            kit.note = f"pegs: {n} back to the lift pose"
            q, _ = kit.go(q, q_back, kit.closed(s_, width), box_)
        if comb is None:
            return None, 0.0
        if best in ("keyed", "d_flat") and side_votes:                 # the key / flat side read off the image: the peg's +x turned to it, the turn then known
            v_ = float(np.mean(side_votes))
            if abs(v_) > 0.3:
                if v_ < 0:
                    held = held @ np.diag([-1.0, -1.0, 1.0, 1.0])
                PEG_SIDE[n] = True
                out.append(f"   {n}: {best} side read off the image ({'turned 180' if v_ < 0 else 'as estimated'}, vote {v_:+.2f})")
        HOLD[n] = (s_, held)
        return (best if accepted_identity else None), float(posterior)   # unsure: not put in

    def peg_pick_plan(s_t, q_t, T0):
        """The planner's back-grasp pick; if it needs the wrist roll near its limit (> ~2.2 rad: the hand then meets the forearm and the roll stops
        ~1.2 rad short, the fingers come down across the plate), the half-turned grasp too (the plate's back is symmetric), the held transform
        turned back. The one with the smaller roll."""
        p1 = kit.plan("peg_pick", s_t, q_t, T0)
        j6_ = f"{s_t}_arm_6"
        lim_ = float(job.get("peg_wrist_lim", 2.2))
        if not p1 or abs(p1[0][0].get(j6_, 0.0)) <= lim_ or str(job.get("peg_pick_flip", "1")) == "0":
            return p1
        Rz_ = np.diag([-1.0, -1.0, 1.0, 1.0])
        p2 = kit.plan("peg_pick", s_t, q_t, T0 @ Rz_)
        if p2 and abs(p2[0][0].get(j6_, 0.0)) < abs(p1[0][0].get(j6_, 0.0)):
            out.append(f"      (pick: wrist roll {p1[0][0][j6_]:+.2f} rad near its limit: the half-turned back grasp ({p2[0][0][j6_]:+.2f} rad))")
            return (p2[0], p2[1] @ Rz_, p2[2], p2[3])
        return p1

    def pick_peg_back(n, sh_plan, check_insp=False, only=None, require_socket=False, all_turns=True):
        """A pin-down peg picked by its plate's back (deep back grasp), lifted. Its socket is not known before the look: the pick is planned against an
        empty bin socket this hand reaches, else against a spot in the middle of the table (only the pick and the lift are used). (side, plan) or None."""
        nonlocal q
        head_consume(n)
        head_touch(n)
        kit.note = f"pegs: pick {n} (pin down)"
        T_mid = np.eye(4)                                              # a stand-in target right where it lies (the carry is not used: whoever picks it reaches it)
        T_mid[:3, :3] = R.from_euler("z", np.arctan2(EST[n][1, 0], EST[n][0, 0])).as_matrix()
        T_mid[:3, 3] = [EST[n][0, 3], EST[n][1, 3], TABLE]
        targets_ = [(sh_e, EST[f"{sh_e}_socket"]) for sh_e in [sh_plan] + [m.rsplit("_", 1)[0] for m in in_bin if m.rsplit("_", 1)[0] != sh_plan]] + [(sh_plan, T_mid)]
        ph = None
        q_aj = {**q, **ajar("left", grasp.WIDTH["peg"]["y"], 0.010), **ajar("right", grasp.WIDTH["peg"]["y"], 0.010)}   # planned with the fingers just open (neighbours close by)
        if require_socket and not only:                                # its socket known (CNN sure): only a hand that picks it AND reaches its socket in every turn it may need
            Ts_r = EST[f"{sh_plan}_socket"]
            turns_r = kit.plan("turns_of", sh_plan, False)
            need_all_ = all_turns and sh_plan in ("keyed", "d_flat", "dual")   # its side is not read: the first turn may be the wrong one, the other must be reachable too
            kit.obstacles([n])
            cand_ = []
            for s_t in (("right", "left") if EST[n][1, 3] < 0 else ("left", "right")):
                p_t = None
                for tight_ in (False, True):
                    kit.plan("set_tight", tight_)
                    p_t = peg_pick_plan(s_t, q_aj, EST[n])
                    kit.plan("set_tight", False)
                    if p_t:
                        break
                if not p_t:
                    continue
                seeds_ = ({**q, **p_t[0][1][1][-1]}, {**q, **{k: RB.WORK[k] for k in kit.ARM[s_t]}})
                o_t = "right" if s_t == "left" else "left"
                q_h = {**q, **{k: RB.WORK[k] for k in HOME_KEYS}}

                def reach_(t_):                                        # 2: this arm alone at the present torso; 1: only with the whole body (torso lean); 0: not
                    E_t = motion_over(Ts_r, 0.045, t_) @ inv(p_t[1])
                    if any(ik.solve(s_t, E_t, sd_, iters=150) is not None for sd_ in seeds_):
                        return 2
                    return 1 if kit.wait(curobo_client.ik, q_h, {f"ee_{s_t}": E_t, f"ee_{o_t}": ik.ee_pose(o_t, q_h)}) is not None else 0
                ok_t = [reach_(t_) for t_ in (turns_r[:2] if need_all_ else turns_r[:4])]
                if all(ok_t) if need_all_ else any(ok_t):
                    arm_only_ = all(v_ == 2 for v_ in ok_t) if need_all_ else any(v_ == 2 for v_ in ok_t)
                    if arm_only_ or str(job.get("peg_prefer_arm_only", "1")) == "0":
                        ph = [(s_t, n, p_t)]
                        break
                    cand_.append((s_t, n, p_t))                        # reaches only by leaning (often into the other arm): the other hand is asked first
                    out.append(f"      ({n}: the {s_t} hand reaches the {sh_plan} socket only with the torso leaning: the other hand asked first)")
                    continue
                out.append(f"      ({n}: the {s_t} hand picks it but reaches {sum(map(bool, ok_t))}/{len(ok_t)} turns over the {sh_plan} socket)")
            if not ph and cand_ and str(job.get("peg_skip_lean", "0")) != "0":   # either hand reaches its socket only with the torso leaning (which stalls ~3 deg under the
                out.append(f"   {n}: no hand reaches the {sh_plan} socket without the torso leaning: not picked (time kept for the other pegs)")   # peg: the pin often cannot go down)
                return None
            if not ph and cand_:
                ph = [cand_[0]]
            if not ph:
                out.append(f"   {n}: no hand picks it and also reaches the {sh_plan} socket: not picked now")
                return None
        for sh_t, Ts in (targets_ if only else []):                    # the socket known (a relay): a plan all the way in; unknown: the pick and lift alone (below)
            kit.obstacles([n, f"{sh_t}_socket"])
            for tight_ in (False, True):
                kit.plan("set_tight", tight_)
                phases = kit.plan("schedule", "peg", q_aj, {f"{sh_t}_peg": EST[n]}, {f"{sh_t}_socket": Ts}, None, (), False, (sh_t,))
                kit.plan("set_tight", False)
                ph = phases[0] if phases else None
                if ph and only and ph[0][0] != only:                   # this hand only (a relay: the other one just set it down)
                    ph = None
                if ph and ph[0][0] is not None:
                    break
            if ph and ph[0][0] is not None:
                sh_plan = sh_t
                break
        Ts = EST[f"{sh_plan}_socket"]
        if not ph or ph[0][0] is None:                                 # no plan through to a socket: the pick and lift alone (where it goes is decided after the look)
            kit.obstacles([n])
            for s_t in ((only,) if only else ("right", "left") if EST[n][1, 3] < 0 else ("left", "right")):
                for tight_ in (False, True):
                    kit.plan("set_tight", tight_)
                    p_t = peg_pick_plan(s_t, q_aj, EST[n])
                    kit.plan("set_tight", False)
                    if p_t:
                        ph = [(s_t, n, p_t)]
                        break
                if ph and ph[0][0] is not None:
                    break
        if not ph or ph[0][0] is None:
            out.append(f"   {n}: no arm picks it")
            for s_d in ("right", "left"):
                d_ = kit.plan("peg_diag", s_d, q, EST[n], Ts, sh_plan)
                out.append(f"      ({s_d}: pick torsos {len(d_['pick'])}, place torsos {len(d_['place'])}, tried {[t_[3] for t_ in d_['tried']][:3]})")
                d_ = kit.plan("peg_diag", s_d, q, EST[n], T_mid, sh_plan)
                out.append(f"      ({s_d}, stand-in over itself: pick torsos {len(d_['pick'])}, place torsos {len(d_['place'])}, tried {[t_[3] for t_ in d_['tried']][:3]})")
            return None
        s_, _, p_ = ph[0]
        pre_ = None
        if check_insp:
            pre_ = show_solve(s_, p_[1], {**q, **p_[0][1][1][-1]})
            if pre_ is None:
                out.append(f"   {n}: no inspection pose from its lift: not picked")
                return None
        op, cl = ajar(s_, grasp.WIDTH["peg"]["y"], 0.010), kit.closed(s_, grasp.WIDTH["peg"]["y"])
        peg_audit('pick_start', n, s_)
        goal_p = {k: v for k, v in p_[0][0].items() if k.startswith(s_ + "_arm") or k.startswith("torso")}
        ok_ = False
        if str(job.get("peg_pick_high", "1")) != "0":                 # over the pegs high (the torso lags under a lean and the hand sinks ~3-5 cm): 8 cm above the
            E_pre = ik.ee_pose(s_, {**q, **goal_p})                     # pre-grasp pose first, then straight down to it; the hand lifted first if it is low now
            if ik.ee_pose(s_, kit.q_now())[2, 3] < E_pre[2, 3] + 0.05:
                E_u = ik.ee_pose(s_, q)
                E_u[2, 3] = E_pre[2, 3] + 0.08
                q, _ = kit.straight(q, s_, ik.ee_pose(s_, q), E_u, op, tmin=0.3)
            E_hi = E_pre.copy()
            E_hi[2, 3] += 0.08
            sol_hi = ik.solve(s_, E_hi, {**q, **goal_p}, iters=150)
            if sol_hi is not None:
                o_home = {} if str(job.get("peg_no_home", "0")) == "0" else {k: RB.WORK[k] for k in kit.ARM["right" if s_ == "left" else "left"]}   # the other hand out of the way on the same move
                q2_, ok_hi = kit.go(q, {**goal_p, **{k: sol_hi[k] for k in kit.ARM[s_]}, **o_home}, op)
                if ok_hi:
                    q = q2_
                    kit.settle(q, rounds=int(job.get("peg_settle_rounds", 3)))   # a short settle: the straight descent and arrive below correct the rest
                    settle_arm(s_, q)                                  # but the arm itself there (a trailing wrist turns the fingers into the plate on the way down)
                    q, ok_ = kit.straight(q, s_, ik.ee_pose(s_, q), E_pre, op, tmin=0.3)
        if not ok_:
            q, ok_ = kit.go(q, {**goal_p, **({} if str(job.get("peg_no_home", "0")) == "0" else {k: RB.WORK[k] for k in kit.ARM["right" if s_ == "left" else "left"]})}, op)
        peg_audit('pick_over', n, s_, q_cmd={k: q[k] for k in kit.ARM[s_]}, q_meas={k: kit.q_now()[k] for k in kit.ARM[s_]},
                  E_pre_yaw=float(np.degrees(np.arctan2(*ik.ee_pose(s_, {**q, **goal_p})[[1, 0], 0]))), ok_hi=bool(ok_))
        if not ok_:
            out.append(f"   {n}: no path to over it")
            return None
        q = kit.move(q, {s_: p_[0][1][0]}, op, None, 1.0)
        kit.arrive(q, [s_])
        short_ = ik.ee_pose(s_, kit.q_now())[2, 3] - ik.ee_pose(s_, {**q, **p_[0][1][0][-1]})[2, 3]
        if short_ > 0.005:                                             # stopped above the grasp (on the plate's edge / a neighbour): not closed, up again
            out.append(f"   {n}: the {s_} hand stopped {short_ * 1000:.0f} mm short of the grasp (not closed)")
            E_u = ik.ee_pose(s_, q)
            E_u[2, 3] += 0.08
            q, _ = kit.straight(q, s_, ik.ee_pose(s_, q), E_u, op, tmin=0.4)
            return None
        grasp_audit('peg_preclose', s_, n)
        peg_audit('pick_down', n, s_)
        q = kit.drive(q, {**q, **cl}, 25)
        bench.advance(40)
        if not holding(s_, grasp.WIDTH["peg"]["y"]):                   # closed on nothing (the fingers shut past the plate): open, up, not this one
            out.append(f"   {n}: the {s_} hand closed on nothing")
            q = kit.drive(q, {**q, **op}, 15)
            E_u = ik.ee_pose(s_, q)
            E_u[2, 3] += 0.08
            pth = kit.plan("straight", s_, q, ik.ee_pose(s_, q), E_u)
            if pth:
                q = kit.play(q, kit.plan("trajectory", q, {s_: pth}, None, kit.VMAX, 1.0 / 60, 0.5, False), op)
            return None
        held_c = p_[1].copy()
        if str(job.get("peg_centre", "1")) != "0":                      # where the plate sits along the closing axis, read off the fingers (the pick estimate is often ~7 mm off there)
            centre_socket(s_, n, held_c, grasp.WIDTH["peg"]["y"], grasp.MID["peg"])
        HOLD[n] = (s_, held_c)
        q = kit.move(q, {s_: p_[0][1][1]}, cl, {s_: p_[3]}, 0.8)      # lifted
        kit.settle(q, rounds=int(job.get("peg_settle_rounds", 3)))
        grasp_audit('peg_lift', s_, n)
        peg_audit('picked_back', n, s_)
        return (s_, p_, pre_) if check_insp else (s_, p_)

    def relay_insert(s_, n, sh, width, force_turn=None):
        """Hand s_ holds peg n (pin down, shape known) but does not reach its socket: set down pin down in the middle, the other hand takes it by its
        plate's back and puts it in."""
        nonlocal q
        if n not in HOLD:                                              # no longer in a hand (dropped, or a re-pick closed on nothing)
            return False
        held = HOLD[n][1]
        T_w = ik.ee_pose(s_, kit.q_now()) @ held
        x_ = T_w[:3, 0] - T_w[2, 0] * np.array([0, 0, 1.0])
        x_ /= np.linalg.norm(x_)
        z_ = np.array([0, 0, -1.0])
        others_ = [kit.true_T(m)[:2, 3] for m in kit.PARTS if m != n and abs(kit.true_T(m)[0, 3]) < 0.6]
        spots_ = sorted(((x_s, y_s) for x_s in np.arange(0.38, 0.55, 0.03) for y_s in np.arange(-0.15, 0.16, 0.03)), key=lambda v: abs(v[1]) + 0.5 * abs(v[0] - 0.45))
        o_s = "left" if s_ == "right" else "right"
        known_ = bool(PEG_SIDE.get(n, False) and SOCK_SIDE.get(f"{sh}_socket", False))

        def other_reaches(T_d):
            """The other hand has a plan from this set-down pose (its back grasp fixed by how it lies) all the way into the socket."""
            kit.obstacles([n, f"{sh}_socket"])
            ph_ = kit.plan("schedule", "peg", q, {f"{sh}_peg": T_d}, {f"{sh}_socket": EST[f"{sh}_socket"]}, None, (), known_, (sh,))
            return bool(ph_ and ph_[0] and ph_[0][0][0] == o_s)

        free_ = [v for clr_ in (0.13, 0.10) for v in spots_ if all(np.linalg.norm(np.array(v) - o) >= clr_ for o in others_)]   # the free spots nearest the middle (both hands reach them), room round them
        n_chk = int(job.get("relay_checks", 4))                         # each check is a whole plan (~5 s of wall): a few only
        tries_ = [(xy_, yaw_, True) for xy_ in free_[:2] for yaw_ in (0, 180)][:n_chk] + [(xy_, yaw_, False) for xy_ in free_ for yaw_ in (0, 90, -90, 180)]
        sb_fail_ = 0
        for xy_, yaw_, need_other in tries_:                           # first a way it lies that the other hand can take into the socket, else any
            if need_other and PEG_DEADLINE[0] is not None and time.time() + 30 > PEG_DEADLINE[0]:
                continue                                               # each check is a whole plan (~5 s of wall time): past the budget, just set it down
            ok_d = False
            Rz_ = R.from_euler("z", yaw_, degrees=True).as_matrix()
            T_d = np.eye(4)
            T_d[:3, :3] = Rz_ @ np.column_stack([x_, np.cross(z_, x_), z_])
            T_d[:3, 3] = [xy_[0], xy_[1], TABLE + 0.051]
            if ik.solve(s_, T_d @ inv(held), {**q, **{k: RB.WORK[k] for k in kit.ARM[s_]}}, iters=150) is None:
                continue
            if need_other and not other_reaches(T_d):
                continue
            if set_back(s_, n, width, held, T_d):
                ok_d = True
            else:
                sb_fail_ += 1
                if sb_fail_ >= int(job.get("relay_setdown_tries", 3)):   # every spot failing the same way: straight down where it hangs
                    E_n = ik.ee_pose(s_, kit.q_now())
                    E_d = E_n.copy()
                    E_d[2, 3] -= max(0.0, (E_n @ held)[2, 3] - (TABLE + 0.056))
                    q, ok_s = kit.straight(q, s_, E_n, E_d, kit.closed(s_, width), tmin=0.4)
                    if not ok_s:
                        out.append(f"   {n}: no set-down spot after {sb_fail_} tries and no straight way down: kept in the hand")
                        return False
                    q = kit.drive(q, {**q, **kit.opened(s_)}, 10)
                    EST[n] = E_d @ held
                    HOLD.pop(n, None)
                    E_u = ik.ee_pose(s_, q)
                    E_u[2, 3] += 0.10
                    q, _ = kit.straight(q, s_, ik.ee_pose(s_, q), E_u, kit.opened(s_), step=0.015)
                    out.append(f"   {n}: no set-down spot after {sb_fail_} tries: put straight down where it hung")
                    ok_d = True
            if ok_d:
                PEG_REST[n] = "down"
                q, _ = kit.go(q, {k: RB.WORK[k] for k in kit.ARM[s_]}, kit.opened(s_))
                if PEG_DEADLINE[0] is not None and time.time() + 30 > PEG_DEADLINE[0]:   # the other hand's pick, look and insert take ~30 s
                    out.append(f"   {n}: set down for the other hand; not taken up again: past the peg time budget")
                    return False
                r_ = pick_peg_back(n, sh, only="left" if s_ == "right" else "right")
                if r_ is None:
                    return False
                peg_from_head(r_[0], n)                                # where it sits in this hand: the plate fitted on the head's stereo (the shape label is kept)
                res_ = insert_held(r_[0], n, sh, HOLD[n][1], grasp.WIDTH["peg"]["y"], r_[1][3], force_turn=force_turn)
                if isinstance(res_, tuple):                            # neither hand reaches the turn that fits
                    res_ = False
                if res_ is False and n in HOLD:                        # neither hand reaches it: out of the way (its own outer side), not in the middle
                    s2_ = r_[0]
                    sy2_ = 1.0 if s2_ == "left" else -1.0
                    oth_ = [kit.true_T(m)[:2, 3] for m in kit.PARTS if m != n and abs(kit.true_T(m)[0, 3]) < 0.6]
                    T_w2 = ik.ee_pose(s2_, kit.q_now()) @ HOLD[n][1]
                    x2_ = T_w2[:3, 0] - T_w2[2, 0] * np.array([0, 0, 1.0])
                    x2_ /= np.linalg.norm(x2_)
                    for xy2_ in [(x_s, sy2_ * y_s) for y_s in (0.30, 0.27, 0.24, 0.21) for x_s in (0.40, 0.45, 0.50)]:
                        if any(np.linalg.norm(np.array(xy2_) - o) < 0.11 for o in oth_):
                            continue
                        T_d2 = np.eye(4)
                        T_d2[:3, :3] = np.column_stack([x2_, np.cross(z_, x2_), z_])
                        T_d2[:3, 3] = [xy2_[0], xy2_[1], TABLE + 0.051]
                        if set_back(s2_, n, grasp.WIDTH["peg"]["y"], HOLD[n][1], T_d2):
                            out.append(f"   {n}: neither hand reaches its socket: set down out of the way at {xy2_}")
                            break
                    HOLD.pop(n, None)
                    q, _ = kit.go(q, {k: RB.WORK[k] for k in kit.ARM[s2_]}, kit.opened(s2_))
                return res_
        out.append(f"   {n}: no free spot in the middle to hand it on")
        return False

    def soft_arm(side, on):
        """The arm's joint drives at the scene's own stiffness (on) or the stiffened one (off)."""
        k_ = kx.copy()
        if on:
            kit.precision_sides.add(side)
        else:
            kit.precision_sides.discard(side)
        if on:
            k_[[kit.names.index(j) for j in kit.ARM[side]]] = SOFT_KX
        bench.arm.set_gains(kps=(kp0 * k_)[None], kds=(kd0 * np.sqrt(k_))[None])

    def hover_refine(s_, n, held):
        """The held peg hovering over its socket, looked at by the head (head turned to it, no arm motion): the plate fitted on the head
        stereo (fit_held) corrects where it sits in the hand. The corrected hold, or None."""
        nonlocal q
        import kin
        import part_net
        T_now = ik.ee_pose(s_, kit.q_now()) @ held
        P_ = (T_now @ np.array([0, 0, 0.0255, 1.0]))[:3]
        K0 = np.array([[400.0, 0, 320], [0, 400.0, 240], [0, 0, 1]])
        h_ = {"head_0": q["head_0"], "head_1": q["head_1"]}
        for _ in range(2):                                             # the head turned / pitched so the held peg is in the middle of the picture
            for j_, c_, rng_ in (("head_0", 0, np.arange(-0.6, 0.61, 0.01)), ("head_1", 1, np.arange(-0.3, 1.31, 0.01))):
                h_[j_] = float(min(rng_, key=lambda v_: np.nan_to_num(abs(kin.project(K0, kin.camera_pose("head", {**q, **h_, j_: v_}), [P_])[0][c_] - K0[c_, 2]), nan=1e9)))
        q = kit.drive(q, {**q, **h_}, 20)
        left_, right_, _, K_, T_ = stereo_view.capture(bench)
        T_now = ik.ee_pose(s_, kit.q_now()) @ held
        small_ = left_.reshape(480, 2, 640, 2, 3).mean(axis=(1, 3)).astype(np.uint8)
        from concurrent.futures import ThreadPoolExecutor             # depth and the mask at the same time (the mask needs only the colour image)
        ex_ = ThreadPoolExecutor(1)
        f_d = ex_.submit(stereo_client.depth, left_, right_, K_, STEREO["head"], iters=int(job.get("peg_hover_iters", 8)))
        inst = kit.wait(sam_client.parts, small_)
        depth_ = kit.wait(f_d.result)
        ex_.shutdown(wait=False)
        m_peg = part_net.peg_mask([d0["mask"] for d0 in inst], K_, T_, T_now, 0.5)
        if m_peg is None:
            out.append(f"      ({n}: hover look: no mask on the held peg)")
            return None
        HOLD[n] = (s_, held)
        return fit_held(s_, n, left_, right_, K_, T_, m_peg, T_now, depth_)

    TORSO_COMP_ADDED = {}

    def settle_arm(s_, q_, tol_deg=1.0, max_s=2.0):
        """Hold q_ until this arm's joints are within tol_deg of it (the wrist roll, 8 Nm and 2.1 rad/s, trails a large turn by > 1 rad), at most max_s.
        True if they got there."""
        for _ in range(int(max_s * 120 / 6)):
            qm_ = kit.q_now()
            if max(abs(q_[k] - qm_[k]) for k in kit.ARM[s_] if k in q_) < np.radians(tol_deg):
                return True
            bench.advance(6)
            kit.check()
        return False

    def insert_held(*a_, **k_):
        """insert_held_ with any torso compensation it added (a torso stopped short under the peg) taken off again afterwards."""
        TORSO_COMP_ADDED.clear()
        try:
            return insert_held_(*a_, **k_)
        finally:
            for k, d_ in TORSO_COMP_ADDED.items():
                kit.comp[k] = kit.comp.get(k, 0.0) - d_
            TORSO_COMP_ADDED.clear()

    def insert_held_(s_, n, sh, held, width, box, key_known=False, retry=True, force_turn=None):
        """Hand s_ holds peg n pin down (`held`): carried over the socket of shape `sh`, pin first down, the other turn if it stops short (keyed / d_flat),
        let go, hand up and home. True if it went in."""
        nonlocal q
        Ts = EST[f"{sh}_socket"]
        cl, op = kit.closed(s_, width), kit.opened(s_)
        t_i0 = bench.ticks
        def t_i(label):                                                # diagnostic only: robot seconds spent so far in this insertion
            out.append(f"      (insert timing {n}: {label} at {(bench.ticks - t_i0) / 120:.1f} s robot)")
        if not holding(s_, width):
            out.append(f"   {n}: not in the {s_} hand any more (lost before the carry)")
            HOLD.pop(n, None)
            return "out"
        kit.obstacles([n, f"{sh}_socket"])
        kit.note = f"pegs: {n} -> the {sh} socket"
        side_known_ = bool(key_known or (PEG_SIDE.get(n, False) and SOCK_SIDE.get(f"{sh}_socket", False)))
        turns = kit.plan("turns_of", sh, side_known_)                  # both sides read: one go
        if sh == "dual" and len(turns) == 2:                           # the dual pins: the half turn fitted at the first try every time so far (its side is not read)
            turns = (turns[1], turns[0])
        if force_turn is not None:                                     # the other turn was found wrong by the other hand already
            turns = (force_turn,)
        turns_all_ = tuple(turns)
        pref_turn_ = (force_turn is None and not side_known_ and sh in ("keyed", "d_flat", "dual") and n in PEG_TURN_SEEN
                      and f"{sh}_socket" in SOCK_TURN_SEEN and str(job.get("peg_turn_seen_first", "1")) != "0")
        if pref_turn_:                                                 # the peg's and the socket's sides both read off their outlines: every way over the socket
            turns = (0.0,)                                             # (direct, from the lift pose, a fresh arm pose, the torso leaning) planned for the turn
            out.append(f"   {n}: its side and the {sh} socket's both read: planned for the matching turn only")   # that fits; the other only if none reaches it
        tail = kit.plan("peg_tail", s_, q, held, Ts, turns, box)
        if tail is None:
            kit.plan("set_tight", True)
            tail = kit.plan("peg_tail", s_, q, held, Ts, turns, box)
            kit.plan("set_tight", False)
        sb_ = SHOW_BACK.pop(n, None)
        if tail is None and sb_ is not None:                           # no carry from the show pose: back to the lift pose (the pick's branch), planned again from there
            q, ok_b = kit.go(q, sb_[0], cl, {s_: box})
            if ok_b:
                sb_ = None
                tail = kit.plan("peg_tail", s_, q, held, Ts, turns, box)
                out.append(f"   {n}: no carry from the show pose: back to the lift pose first{'' if tail is not None else ' (none from there either)'}")
        if tail is None:                                               # the arm is on an IK branch that does not reach (after a handover): over the socket by the
            why_ = kit.plan("pt_why")                                  # whole-body planner's own IK first, then the rest from there
            for turn_ in turns[:2]:                                    # one move over the socket (not one per turn: a round peg has 12), then every turn from there
                kit.obstacles([n])                                     # a long move: its own socket is an obstacle too (a peg swung through it moves it)
                q2_, ok_ = kit.go_pose(q, s_, motion_over(Ts, 0.12, turn_) @ inv(held), cl, {s_: box})
                kit.obstacles([n, f"{sh}_socket"])
                if not ok_:
                    continue
                q = q2_
                tail = kit.plan("peg_tail", s_, q, held, Ts, turns, box)
                if tail is not None:
                    out.append(f"   {n}: over its socket by a fresh arm pose first (turn {np.degrees(turn_):.0f})")
                break
        if tail is None:                                               # the whole-body IK (torso lean) over the socket, as the pick check found it; the tail from there
            o_w = "right" if s_ == "left" else "left"
            q_h = {**q, **{k: RB.WORK[k] for k in HOME_KEYS}}
            for turn_ in turns[:2]:
                sol_w = kit.wait(curobo_client.ik, q_h, {f"ee_{s_}": motion_over(Ts, 0.08, turn_) @ inv(held), f"ee_{o_w}": ik.ee_pose(o_w, q_h)})
                if sol_w is None:
                    continue
                kit.obstacles([n])
                q2_, ok_ = kit.go(q, {k: sol_w[k] for k in kit.ARM[s_] + list(TORSO_KEYS) if k in sol_w}, cl, {s_: box})
                kit.obstacles([n, f"{sh}_socket"])
                if not ok_:
                    continue
                q = q2_
                tail = kit.plan("peg_tail", s_, q, held, Ts, turns, box)
                if tail is not None:
                    out.append(f"   {n}: over its socket by the whole-body IK pose first (turn {np.degrees(turn_):.0f})")
                break
        def synth_tail():
            """No planned tail: the arm's own IK straight to the pose over the socket (at the present torso), each turn in order; a tail of that one pose."""
            for turn_ in turns[:4]:
                for sd_ in (q, {**q, **{k: RB.WORK[k] for k in kit.ARM[s_]}}):
                    sol_ = ik.solve(s_, motion_over(Ts, 0.045, turn_) @ inv(held), sd_, iters=200)
                    if sol_ is not None and max(abs(sol_[k] - q[k]) for k in kit.ARM[s_]) > float(job.get("peg_synth_max_rad", 2.0)):
                        sol_ = None                                    # a far branch: no tail from it (a wild swing over the bin otherwise)
                    if sol_ is not None:
                        out.append(f"   {n}: no planned tail: over its socket by the arm's own IK (turn {np.degrees(turn_):.0f})")
                        return ([None, ([], [], [{**q, **sol_}])], held, turn_, box)
            return None
        if tail is None and pref_turn_:                                # the matching turn has no planned way at all: both turns, as the planner likes (turned at the hover)
            turns = turns_all_
            tail = kit.plan("peg_tail", s_, q, held, Ts, turns, box)
            out.append(f"   {n}: no planned way with the matching turn: both turns planned{'' if tail is not None else ' (none either)'}")
        if tail is None and str(job.get("peg_synth_tail", "1")) != "0":
            tail = synth_tail()
        if tail is None and pref_turn_:                                # no way at all with the matching turn: both turns, as before
            turns = turns_all_
            tail = kit.plan("peg_tail", s_, q, held, Ts, turns, box)
            out.append(f"   {n}: no way over the socket with the matching turn: both turns planned{'' if tail is not None else ' (none either)'}")
        if tail is None:
            out.append(f"   {n}: the {s_} hand has no way to the {sh} socket ({why_})")
            return False
        def travel_(tl_, q0_):                                         # joint travel along the carry waypoints [rad]: a wandering IK branch makes a slow, long carry
            keys_ = kit.ARM[s_] + list(TORSO_KEYS)
            pts_ = [q0_] + tl_[0][1][0] + tl_[0][1][1] + tl_[0][1][2]
            return float(sum(max(abs(b_.get(k, a_.get(k, 0.0)) - a_.get(k, 0.0)) for k in keys_) for a_, b_ in zip(pts_, pts_[1:])))
        tr0_ = travel_(tail, q)
        if sb_ is not None and tr0_ > float(job.get("peg_show_back_rad", 2.5)):   # the carry from the show pose wanders: from the lift pose instead
            q_s0 = dict(q)
            q, ok_b = kit.go(q, sb_[0], cl, {s_: box})
            if ok_b:
                tail_b = kit.plan("peg_tail", s_, q, held, Ts, (tail[2],) + tuple(t_ for t_ in turns if t_ != tail[2]), box)
                if tail_b is not None:
                    out.append(f"   {n}: the carry from the show pose wandered {tr0_:.1f} rad: from the lift pose instead ({travel_(tail_b, q):.1f} rad)")
                    tail = tail_b
                    tr0_ = travel_(tail, q)
                else:
                    q, _ = kit.go(q, q_s0, cl, {s_: box})
        if tr0_ > 4.0 and pref_turn_ and len(turns) == 1:             # the matching turn's way wanders: both turns, the shorter carry kept (turned at the hover)
            tail_b2 = kit.plan("peg_tail", s_, q, held, Ts, turns_all_, box)
            if tail_b2 is not None and travel_(tail_b2, q) < tr0_:
                out.append(f"   {n}: the matching turn's carry wanders {tr0_:.1f} rad: both turns planned, {travel_(tail_b2, q):.1f} rad")
                tail, turns = tail_b2, turns_all_
                tr0_ = travel_(tail, q)
        if tr0_ > 4.0:                                                 # over the socket by the whole-body planner's own IK first, then the short tail from there
            for turn_ in turns[:2]:
                kit.obstacles([n])
                q2_, ok_ = kit.go_pose(q, s_, motion_over(Ts, 0.12, turn_) @ inv(held), cl, {s_: box})
                kit.obstacles([n, f"{sh}_socket"])
                if not ok_:
                    continue
                q = q2_                                                # the arm moved: the old tail no longer starts here
                tail = kit.plan("peg_tail", s_, q, held, Ts, turns, box)
                if tail is None and str(job.get("peg_synth_tail", "1")) != "0":
                    tail = synth_tail()
                if tail is None:
                    out.append(f"   {n}: carry waypoints wandered {tr0_:.1f} rad; over its socket by a fresh arm pose, but no tail from there")
                    return False
                out.append(f"   {n}: carry waypoints wandered {tr0_:.1f} rad: over its socket by a fresh arm pose first, then {travel_(tail, q):.1f} rad")
                break
        t_i(f'planned ({travel_(tail, q):.1f} rad of carry waypoints)')
        legs_ = tail[0][1][0] + tail[0][1][1] + tail[0][1][2]             # carry, turn, over the socket
        goal_ = {k: legs_[-1][k] for k in kit.ARM[s_] + list(TORSO_KEYS) if k in legs_[-1]}
        sol_a = ik.solve(s_, motion_over(Ts, 0.045, tail[2]) @ inv(tail[1]), {**q, **{k: legs_[-1][k] for k in kit.ARM[s_] if k in legs_[-1]}}, iters=200)
        if sol_a is not None and str(job.get("peg_keep_torso", "1")) != "0":   # the arm alone at the present torso: a moved torso lags ~3 deg under load (= ~50 mm at the hand)
            goal_ = {k: sol_a[k] for k in kit.ARM[s_]}
        direct_ = kit._trajectory(q, {s_: [{**q, **goal_}]}, {s_: tail[3]}) if goal_ and str(job.get("peg_direct", "1")) != "0" else None
        if direct_ is not None:                                        # one collision-checked joint move to the pose over the socket: the waypoint chain's uneven steps slowed the whole carry
            q = kit.play(q, direct_, cl)
            t_i(f'carried straight to over the socket ({len(direct_) / 60:.1f} s; waypoint carry has {len(legs_)} steps)')
        else:
            ok_p = False
            if goal_ and str(job.get("peg_plan_carry", "1")) != "0":  # the planner's own path to that joint goal (the waypoint chain is slow: ~14 s)
                kit.obstacles([n])
                q2_, ok_p = kit.go(q, goal_, cl, {s_: tail[3]})
                kit.obstacles([n, f"{sh}_socket"])
                if ok_p:
                    q = q2_
                    t_i('carried by a planned path to over the socket')
            if not ok_p:
                q = kit.move(q, {s_: legs_}, cl, {s_: tail[3]})
                t_i('carried along the waypoints')
        kit.settle(q, rounds=int(job.get("peg_settle_rounds", 3)))   # short: the hover look, soft-arm arrival and sag fix below correct the rest
        settle_arm(s_, q)
        t_i('settled')
        held, turn = tail[1], tail[2]
        gap_c = float(np.linalg.norm(ik.ee_pose(s_, kit.q_now())[:3, 3] - ik.ee_pose(s_, q)[:3, 3]))
        if gap_c > 0.015:                                              # the arm does not get where it was sent: which joints lag (diagnostics), then the waypoint carry from here
            qm_ = kit.q_now()
            lag_ = sorted(((abs(q[k] - qm_[k]), k) for k in kit.ARM[s_] + list(TORSO_KEYS) if k in q), reverse=True)[:3]
            out.append(f"   {n}: hand {gap_c * 1000:.0f} mm from where it was sent after the carry; lagging joints "
                       + ", ".join(f"{k} {np.degrees(e):.1f} deg" for e, k in lag_))
            t_lag_ = {k: q[k] - qm_[k] for k in TORSO_KEYS if k in q and abs(q[k] - qm_[k]) > np.radians(0.5)}
            if t_lag_ and str(job.get("peg_torso_resolve", "1")) != "0":   # the torso stops short under the load (torso_1 at its 270 Nm limit): the same torso command kept
                for k, d_ in t_lag_.items():                           # (moved into the compensation), the plans told where the torso really is, the arm solved there
                    kit.comp[k] = kit.comp.get(k, 0.0) + d_
                    q[k] = qm_[k]
                    TORSO_COMP_ADDED[k] = TORSO_COMP_ADDED.get(k, 0.0) + d_
                E_t = motion_over(Ts, 0.045, turn) @ inv(held)
                sol_m = ik.solve(s_, E_t, q, iters=200)
                if sol_m is not None:
                    q = kit.drive(q, {**q, **{k: sol_m[k] for k in kit.ARM[s_]}}, 40)
                    kit.settle(q, rounds=3)
                    gap_c = float(np.linalg.norm(ik.ee_pose(s_, kit.q_now())[:3, 3] - E_t[:3, 3]))
                    out.append(f"   {n}: arm solved again at the torso it reached ({', '.join(f'{k} {np.degrees(d_):.1f} deg short' for k, d_ in t_lag_.items())}): hand {gap_c * 1000:.0f} mm from over the socket")
                else:
                    out.append(f"   {n}: no arm pose over the socket at the torso it reached")
            if direct_ is not None and gap_c > 0.015:
                q_now_ = {**q, **{k: qm_[k] for k in kit.ARM[s_] + list(TORSO_KEYS)}}
                tail_w = kit.plan("peg_tail", s_, q_now_, held, Ts, turns, box)
                if tail_w is not None:
                    q = kit.move(q_now_, {s_: tail_w[0][1][0] + tail_w[0][1][1] + tail_w[0][1][2]}, cl, {s_: tail_w[3]})
                    kit.settle(q)
                    tail = tail_w
                    held, turn = tail[1], tail[2]
                    out.append(f"   {n}: carried again along the waypoints: {np.linalg.norm(ik.ee_pose(s_, kit.q_now())[:3, 3] - ik.ee_pose(s_, q)[:3, 3]) * 1000:.0f} mm off")
        if (pref_turn_ and abs(np.angle(np.exp(1j * turn))) > 0.1 and sh in ("keyed", "d_flat", "dual")
                and str(job.get("peg_turn_at_hover", "1")) != "0"):  # over the socket the other way round (no way there with the matching turn):
            E_m = motion_over(Ts, 0.045, 0.0) @ inv(held)              # turned to the matching one here, before any descent (not after a failed try)
            j6_ = kit.ARM[s_][-1]
            sol_m = None
            for seed_m in (q, {**q, j6_: q[j6_] - np.pi}, {**q, j6_: q[j6_] + np.pi}, {**q, **{k: RB.WORK[k] for k in kit.ARM[s_]}}):
                sol_m = ik.solve(s_, E_m, seed_m, iters=200)
                if sol_m is not None:
                    break
            ok_m = False
            if sol_m is not None:
                prec_m = set(kit.precision_sides)
                kit.precision_sides.clear()
                q2_, ok_m = kit.go(q, {k: sol_m[k] for k in kit.ARM[s_]}, cl, {s_: tail[3]})
                kit.precision_sides.update(prec_m)
                if ok_m:
                    q = q2_
                    kit.settle(q, rounds=int(job.get("peg_settle_rounds", 3)))
                    settle_arm(s_, q)
            out.append(f"   {n}: over the socket turned {np.degrees(turn):.0f} deg; "
                       + ("turned to the matching turn there before going down" if ok_m else "no way to the matching turn there: down as it is"))
            if ok_m:
                turn = 0.0
        HOLD[n] = (s_, held)
        peg_audit('hover', n, s_, socket=f"{sh}_socket", turn=turn)
        fitted_ = False
        if str(job.get("peg_hover_look", "1")) != "0":                # the head turned to the hovering peg: its place in the hand fitted on the head stereo, no show pose
            held2 = hover_refine(s_, n, held)
            fitted_ = held2 is not None
            if held2 is not None and (abs((held2[:3, 3] - held[:3, 3])[2]) > float(job.get("peg_hover_max_z_mm", 12.0)) / 1000
                                      or np.linalg.norm(held2[:3, 3] - held[:3, 3]) > float(job.get("peg_hover_max_mm", 15.0)) / 1000):
                out.append(f"      ({n}: hover look moved the hold by {np.round((held2[:3, 3] - held[:3, 3]) * 1000, 1)} mm: not a plausible slip in the fingers, the hold kept)")
                held2 = None
            if held2 is not None and np.linalg.norm(held2[:3, 3] - held[:3, 3]) < float(job.get("peg_hover_min_mm", 1.5)) / 1000:
                out.append(f"      ({n}: hover look within {np.linalg.norm(held2[:3, 3] - held[:3, 3]) * 1000:.1f} mm of the hold: kept the hold (the fit's own noise is ~2-3 mm))")
                held2 = None
            if held2 is not None:
                d_h = np.linalg.norm(held2[:3, 3] - held[:3, 3])
                held = held2
                HOLD[n] = (s_, held)
                if d_h > 0.001:                                        # back over the socket with the corrected hold
                    pth_h = kit.plan("straight", s_, q, ik.ee_pose(s_, q), motion_over(Ts, 0.045, turn) @ inv(held), 0.002)
                    if pth_h:
                        q = kit.move(q, {s_: pth_h}, cl, {s_: tail[3]}, 0.0)
                t_i(f'hover look: hold corrected by {d_h * 1000:.1f} mm')
                peg_audit('hover_refined', n, s_, socket=f"{sh}_socket", turn=turn, shift_mm=d_h * 1000)
        pth = kit.plan("straight", s_, q, motion_over(Ts, 0.045, turn) @ inv(held), motion_over(Ts, 0.017, turn) @ inv(held), 0.001)
        kit.obstacles([n] + list(in_bin))                              # the last 28 mm straight down: the plate (72 x 54) stays over this socket's top (84 x 66)
        soft_arm(s_, True)                                             # pin first in a compliant arm: a pin on the rim gives way, it does not shove the socket
        bench.advance(20)
        gap_a = kit.arrive(q, [s_], tol=0.001, rounds=6)               # a closed-loop touch-up over the socket in that softer arm (it sags more), as the sockets get over their slots
        e_xy_ = (ik.ee_pose(s_, kit.q_now())[:3, 3] - (motion_over(Ts, 0.045, turn) @ inv(held))[:3, 3]) * 1000
        t_i(f'soft arm arrived (gap {gap_a * 1000:.1f} mm; hand vs over-socket target {np.round(e_xy_, 1)} mm)')
        E_h = motion_over(Ts, 0.045, turn) @ inv(held)
        d_off = np.zeros(3)                                            # where the hand is sent minus where it should be: the arm's (or torso's) sag, sent against it
        def resid_():
            return float(np.linalg.norm(ik.ee_pose(s_, kit.q_now())[:3, 3] - E_h[:3, 3]))
        if resid_() > 0.06:                                            # not over the socket at all (a carry stopped by the collision guard): there by a planned move first
            out.append(f"   {n}: hand {resid_() * 1000:.0f} mm from over the socket after the carry: planned there again")
            q2_, ok_g = kit.go_pose(q, s_, E_h, cl, {s_: tail[3]})
            if ok_g:
                q = q2_
                kit.settle(q)
        def cart_fix(cap):
            nonlocal q, d_off
            for _ in range(4):
                err_ = ik.ee_pose(s_, kit.q_now())[:3, 3] - E_h[:3, 3]
                if np.linalg.norm(err_) < 0.0008:
                    break
                d_new = d_off - err_
                if np.linalg.norm(d_new) > cap:
                    break
                E_c = E_h.copy()
                E_c[:3, 3] += d_new
                sol_c = ik.solve(s_, E_c, q, iters=100)
                if sol_c is None:
                    break
                d_off = d_new
                q = kit.drive(q, {**q, **{k: sol_c[k] for k in kit.ARM[s_]}}, 10)
                bench.advance(15)
        use_fix_ = str(job.get("peg_cart_fix", "1")) != "0"
        if use_fix_:
            cart_fix(float(job.get("peg_fix_cap_mm", 75)) / 1000)
        r_a = resid_() if use_fix_ else gap_a
        odd_ = r_a > (0.004 if use_fix_ else 0.010)                    # the hand is not over the socket (pressed on something / the peg moved): no descent, no release
        if odd_:                                                       # a soft arm stretched far can sag under gravity: stiff again, touched up, then the descent in the stiff arm
            soft_arm(s_, False)
            kit.precision_sides.add(s_)
            gap_b = kit.arrive(q, [s_], tol=0.001, rounds=6)
            if use_fix_:
                cart_fix(float(job.get("peg_fix_cap_mm", 75)) / 1000)
                gap_b = resid_()
            out.append(f"   {n}: soft arm {r_a * 1000:.0f} mm off over the socket; stiff again: {gap_b * 1000:.1f} mm")
            odd_ = gap_b > 0.004
            if gap_b > 0.020:                                          # the pose itself is not reached even stiff: measuring the hold again does not help
                retry = False
        if odd_:
            out.append(f"   {n}: hand {r_a * 1000:.0f} mm off its pose over the socket: not let down there")
            pth = None
        elif use_fix_:
            E_d = motion_over(Ts, 0.017, turn) @ inv(held)
            E_d[:3, 3] += d_off
            pth = kit.plan("straight", s_, q, ik.ee_pose(s_, q), E_d, 0.001)
            t_i(f'sent {np.round(d_off * 1000, 1)} mm against the sag: hand {np.round((ik.ee_pose(s_, kit.q_now())[:3, 3] - E_h[:3, 3]) * 1000, 1)} mm from over the socket')
        if not pth and not odd_ and str(job.get("peg_descent_ik", "1")) != "0":   # no straight line down (the planner's step IK failed): the bottom pose solved alone, one slow step
            E_b = motion_over(Ts, 0.017, turn) @ inv(held)
            E_b[:3, 3] += d_off
            sol_b = None
            rng_b = np.random.default_rng(0)
            seeds_b = [q, {**q, **{k: goal_[k] for k in kit.ARM[s_] if k in goal_}}, {**q, **{k: RB.WORK[k] for k in kit.ARM[s_]}}] + \
                      [{**q, **{k: q[k] + float(rng_b.uniform(-0.15, 0.15)) for k in kit.ARM[s_]}} for _ in range(8)]
            for seed_b in seeds_b:                                     # near-by seeds too (an arm re-solved at a stalled torso sits at its reach edge; the local IK stalls)
                sol_b = ik.solve(s_, E_b, seed_b, iters=300)
                if sol_b is not None and max(abs(sol_b[k] - q[k]) for k in kit.ARM[s_]) < 0.6:   # a small move only (no swing over the bin)
                    break
                sol_b = None
            if sol_b is not None:
                pth = [{**q, **{k: sol_b[k] for k in kit.ARM[s_]}}]
                out.append(f"   {n}: no straight path down over the socket: the bottom pose solved alone, one slow step")
            else:
                lim_ = {k: (round(float(q[k] - ik.LIMITS[k][0]), 2), round(float(ik.LIMITS[k][1] - q[k]), 2)) for k in kit.ARM[s_]}
                near_ = {k: v_ for k, v_ in lim_.items() if min(v_) < 0.15}
                sol_f = ik.solve(s_, E_b, q, iters=600, margin=0.0)
                out.append(f"   {n}: no straight path down over the socket and no pose at the bottom (joints near a limit: {near_}; "
                           f"without the joint margin: {'solved, ' + str({k: round(sol_f[k] - q[k], 2) for k in kit.ARM[s_]}) if sol_f is not None else 'not solved either'}; "
                           f"hand {np.round(ik.ee_pose(s_, q)[:3, 3], 3)}, bottom {np.round(E_b[:3, 3], 3)})")
                if str(job.get("peg_unreach_relay", "0")) != "0":      # this hand cannot get the pin down there at all: up, and the other hand puts it in (relay)
                    soft_arm(s_, False)
                    E_u = ik.ee_pose(s_, q)
                    E_u[2, 3] += 0.06
                    q, _ = kit.straight(q, s_, ik.ee_pose(s_, q), E_u, cl, {s_: tail[3]}, tmin=0.4)
                    out.append(f"   {n}: handed to the other hand (set down in the middle, picked again, put in)")
                    return False
        if pth:
            q = kit.move(q, {s_: pth}, cl, {s_: tail[3]}, 1.5)        # pin first, slow
        bench.advance(30)
        t_i('descended')
        short = ik.ee_pose(s_, kit.q_now())[2, 3] - (motion_over(Ts, 0.017, turn) @ inv(held))[2, 3]
        out.append(f"   {n}: hand {short * 1000:+.1f} mm from where it was sent (turn {np.degrees(turn):.0f})")
        peg_audit('descended', n, s_, socket=f"{sh}_socket", turn=turn, short_mm=short * 1000)
        if not holding(s_, width):                                     # nothing between the fingers: the peg fell out on the way (the hand then reaches any depth)
            out.append(f"   {n}: not in the {s_} hand any more at the socket (fingers {[round(abs(kit.q_now()[f_]) * 1000, 1) for f_ in RB.FINGERS[s_]]} mm): not counted")
            soft_arm(s_, False)
            HOLD.pop(n, None)
            E_u = ik.ee_pose(s_, q)
            E_u[2, 3] += 0.08
            q, _ = kit.straight(q, s_, ik.ee_pose(s_, q), E_u, op, tmin=0.3)
            kit.obstacles([])
            q, _ = kit.go(q, {k: RB.WORK[k] for k in kit.ARM[s_]}, op)
            peg_audit('result_lost', n, s_, socket=f"{sh}_socket")
            return "out"
        if short < -0.008:                                             # well below a seated peg: it slid in the fingers or tilted, not a real 'in'
            out.append(f"   {n}: hand {-short * 1000:.0f} mm below the seated depth: the peg moved in the hand, not counted as in")
            odd_ = True
        if odd_:
            short = 1.0
        if not odd_ and short > float(job.get("peg_wrong_mm", 25.0)) / 1000:   # the pin did not enter at all (a wrong turn stops ~10-16 mm up): not this socket's shape
            out.append(f"   {n}: stopped {short * 1000:.0f} mm up: the pin does not enter at all; the {sh} label of this socket is doubted, no search")
            BAD_SOCKET.add(sh)
            odd_, retry = True, False
        n_try_, n_skip_ = 0, 0
        if short > 0.004:                                              # log only: how the real peg sits over the real socket at the first try
            m_s0, Ts_t0, _ = match_gt(Ts[:2, 3])
            m_p0 = min((m for m in kit.PARTS if m.endswith("_peg")), key=lambda m: np.linalg.norm(GT(m)[:3, 3] - (ik.ee_pose(s_, kit.q_now()) @ held)[:3, 3]))
            rel0 = inv(Ts_t0) @ GT(m_p0)
            out.append(f"      (truth at the first try, log only: {m_p0.rsplit('_', 1)[0]} peg over the {m_s0.rsplit('_', 1)[0]} socket: off {np.round(rel0[:2, 3] * 1000, 1)} mm, "
                       f"peg x at {np.degrees(np.arctan2(rel0[1, 0], rel0[0, 0])):.0f} deg; the estimate had the socket {np.linalg.norm(Ts[:2, 3] - Ts_t0[:2, 3]) * 1000:.1f} mm off; "
                       f"in the hand: est vs truth {np.round((held[:3, 3] - (inv(ik.ee_pose(s_, kit.q_now())) @ GT(m_p0))[:3, 3]) * 1000, 1)} mm)")
        def search(turn_, short):
            """A small search round the spot (a degree or two about the pin, then a few mm), from 3 cm up, each probe pin first. The new shortfall."""
            nonlocal q, n_try_, n_skip_
            for dxy_ in ((0, 0, 1.0), (0, 0, -1.0), (0, 0, 2.0), (0, 0, -2.0), (0.0015, 0, 0), (-0.0015, 0, 0), (0, 0.0015, 0), (0, -0.0015, 0),
                         (0.003, 0, 0), (-0.003, 0, 0), (0, 0.003, 0), (0, -0.003, 0)):   # a degree or two about the pin, then a few mm (more presses only push the socket)
                E_hi = motion_over(Ts, 0.030, turn_ + np.radians(dxy_[2])) @ inv(held)
                E_hi[:2, 3] += dxy_[:2]
                E_dn = motion_over(Ts, 0.017, turn_ + np.radians(dxy_[2])) @ inv(held)
                E_dn[:2, 3] += dxy_[:2]
                pth = kit.plan("straight", s_, q, ik.ee_pose(s_, q), E_hi, 0.005)
                pth2 = kit.plan("straight", s_, {**q, **(pth[-1] if pth else {})}, E_hi, E_dn, 0.001) if pth else None
                if not pth2:
                    n_skip_ += 1
                    continue
                n_try_ += 1
                q = kit.move(q, {s_: pth}, cl, {s_: tail[3]}, 0.4)
                q = kit.move(q, {s_: pth2}, cl, {s_: tail[3]}, 0.8)
                bench.advance(20)
                short = ik.ee_pose(s_, kit.q_now())[2, 3] - E_dn[2, 3]
                if short <= 0.004:
                    out.append(f"   {n}: in after a shift of {np.round(np.array(dxy_[:2]) * 1000, 1)} mm, {dxy_[2]:+.0f} deg")
                    break
            return short

        def spiral(turn_, short):
            """The pin resting on the rim: pressed lightly (soft arm, sent `d_off` against its sag) and slid along a spiral round the spot until it drops in.
            The arm's joints for a shift (dx, dy) are linear in it over a few mm (three IK solves), so the sweep is a stream of joint targets, one per tick,
            no planning. The new shortfall."""
            nonlocal q
            E0 = motion_over(Ts, 0.017, turn_) @ inv(held)
            E0[:3, 3] += d_off
            z_c = ik.ee_pose(s_, kit.q_now())[2, 3]                    # where the pin rests now
            press = float(job.get("peg_press_mm", 3.0)) / 1000
            r_max, pitch, v_ = (float(job.get(k_, d_)) / 1000 for k_, d_ in (("peg_spiral_mm", 6.0), ("peg_pitch_mm", 1.5), ("peg_spiral_v", 25.0)))
            def at(dx, dy, z):
                E_ = E0.copy()
                E_[:2, 3] += (dx, dy)
                E_[2, 3] = z
                return E_
            sols = []
            for E_ in (at(0, 0, z_c - press + d_off[2]), at(0.004, 0, z_c - press + d_off[2]), at(0, 0.004, z_c - press + d_off[2]), at(0, 0, E0[2, 3] - 0.002)):
                s0_ = ik.solve(s_, E_, q, iters=200)
                if s0_ is None:
                    out.append(f"      ({n}: spiral: no IK round the spot)")
                    return short
                sols.append(np.array([s0_[k] for k in kit.ARM[s_]]))
            qc_, qx_, qy_, qd_ = sols
            def qa(dx, dy, down=False):
                v2_ = (qd_ if down else qc_) + (qx_ - qc_) * dx / 0.004 + (qy_ - qc_) * dy / 0.004
                return {**q, **dict(zip(kit.ARM[s_], v2_))}
            t0_ = bench.ticks
            q = kit.drive(q, qa(0, 0), 6)                              # lighter press: only `press` below where it rests
            bench.advance(12)
            z_r = ik.ee_pose(s_, kit.q_now())[2, 3]
            th, k_, dropped, ds_, false_ = 0.0, 0, None, v_ / 120, 0
            while True:
                r_ = pitch * th / (2 * np.pi)
                if r_ > r_max:
                    break
                th += ds_ / max(r_, 0.0015)
                dx, dy = r_ * np.cos(th), r_ * np.sin(th)
                q = qa(dx, dy)
                kit._target(q)
                bench.advance(1)
                k_ += 1
                if k_ % 3 == 0:
                    kit.check()
                    if ik.ee_pose(s_, kit.q_now())[2, 3] < z_r - 0.0015:   # it gave way: the pin is over its hole (or a dip on the rim)
                        q = kit.drive(q, qa(dx, dy, down=True), 20)
                        bench.advance(30)
                        short = ik.ee_pose(s_, kit.q_now())[2, 3] - (E0[2, 3] - d_off[2])
                        if short <= 0.004 or false_ >= 3:
                            dropped = (dx, dy)
                            break
                        false_ += 1                                    # not in: back to the light press there, the spiral goes on
                        q = kit.drive(q, qa(dx, dy), 10)
                        bench.advance(8)
            if dropped is None:
                q = kit.drive(q, qa(0, 0), 6)
                out.append(f"      ({n}: spiral to {r_max * 1000:.0f} mm, pressed {(z_c - z_r) * 1000:.1f} mm, {k_} ticks, {(bench.ticks - t0_) / 120:.1f} s: no drop)")
                return ik.ee_pose(s_, kit.q_now())[2, 3] - (E0[2, 3] - d_off[2])
            out.append(f"   {n}: dropped in the spiral at a shift of {np.round(np.array(dropped) * 1000, 1)} mm after {k_} ticks "
                       f"({(bench.ticks - t0_) / 120:.1f} s, {false_} false dips): {short * 1000:+.1f} mm from the seat")
            return short

        def press_jam(short):
            """The pin caught part way in its hole (4-9 mm short: on the rim it stops ~10 mm up): let go, hand up, fingers shut, the plate's back pressed
            down by the fingertips (soft arm). True if the plate went down by about the shortfall after the fingertips met it."""
            nonlocal q
            z_j = ik.ee_pose(s_, kit.q_now())[2, 3]
            t0_ = bench.ticks
            q = kit.drive(q, {**q, **ajar(s_, width, 0.008)}, 20)
            bench.advance(15)
            HOLD.pop(n, None)
            E_ = ik.ee_pose(s_, q).copy()
            lift_p = float(job.get("peg_press_lift_mm", 30)) / 1000
            E_[2, 3] = z_j + lift_p
            sol_ = ik.solve(s_, E_, q, iters=150)
            if sol_ is None:
                return False
            q = kit.drive(q, {**q, **{k: sol_[k] for k in kit.ARM[s_]}}, 20)
            for _ in range(int(job.get("peg_press_wait_ticks", 60))):  # the fingers shut only once the hand is clear of the plate (>= 2 cm up): shut beside it they
                if ik.ee_pose(s_, kit.q_now())[2, 3] >= z_j + float(job.get("peg_press_clear_mm", 20)) / 1000:   # gripped the plate and the lift after pulled the
                    break                                              # seated peg back out (seen: a dual put in, then carried off across the table)
                bench.advance(1)
            q = kit.drive(q, {**q, **kit.closed(s_, 0.030)}, 20)
            E_[2, 3] = z_j + 0.022 - short - 0.004
            sol_ = ik.solve(s_, E_, q, iters=150)
            if sol_ is None:
                return False
            qa_ = np.array([q[k] for k in kit.ARM[s_]])
            qb_ = np.array([sol_[k] for k in kit.ARM[s_]])
            n_t = max(10, int((lift_p - 0.022 + short + 0.004) / (float(job.get("peg_press_v_mm", 35)) / 1000) * 120))
            z_hit = None
            for k_ in range(1, n_t + 1):
                q = {**q, **dict(zip(kit.ARM[s_], qa_ + (qb_ - qa_) * k_ / n_t))}
                kit._target(q)
                bench.advance(1)
                if k_ % 3 == 0:
                    kit.check()
                    z_a = ik.ee_pose(s_, kit.q_now())[2, 3]
                    if z_hit is None and z_a - ik.ee_pose(s_, q)[2, 3] > 0.002:
                        z_hit = z_a
            bench.advance(40)
            z_end = ik.ee_pose(s_, kit.q_now())[2, 3]
            went_ = (z_hit - z_end) if z_hit is not None else 0.0
            ok_ = z_hit is not None and went_ > short - 0.002
            out.append(f"   {n}: caught {short * 1000:.1f} mm up: let go and pressed the plate down with the fingertips: it went {went_ * 1000:.1f} mm "
                       f"after they met it ({'seated' if ok_ else 'not seated'}, {(bench.ticks - t0_) / 120:.1f} s)")
            return ok_

        asym_ = sh in ("keyed", "d_flat", "dual")                     # the other way round does not fit: a peg stopped well up (> 6 mm) is turned first, no pushing
        use_spiral_ = str(job.get("peg_spiral", "1")) != "0"
        jam_lo_ = 0.0008 if sh == "d_flat" else 0.004                  # d_flat stops a few mm short even when it counts as in (truth: 3 mm up): pressed too
        press_all_ = str(job.get("peg_press_all", "1")) != "0" and short <= jam_lo_   # counted in by the hand's depth: pressed anyway (a peg ~3 mm up in a slipped hold reads as in)
        if (jam_lo_ < short or press_all_) and short < float(job.get("peg_jam_mm", 9.0)) / 1000 and not odd_ and str(job.get("peg_press_jam", "1")) != "0":
            ok_j = press_jam(max(short, 0.0))
            peg_audit('pressed', n, s_, socket=f"{sh}_socket", seated=bool(ok_j))
            soft_arm(s_, False)
            E_up = ik.ee_pose(s_, q)
            E_up[2, 3] += 0.08
            pth = kit.plan("straight", s_, q, ik.ee_pose(s_, q), E_up)
            if str(job.get("peg_press_open_lift", "1")) != "0":       # the fingertips off the plate before the hand goes up (a pinch there lifts the peg out)
                q = kit.drive(q, {**q, **ajar(s_, width, 0.008)}, 15)
            if pth:
                q = kit.play(q, kit.plan("trajectory", q, {s_: pth}, None, kit.VMAX, 1.0 / 60, 0.6, False),
                             ajar(s_, width, 0.008) if str(job.get("peg_press_open_lift", "1")) != "0" else kit.closed(s_, 0.030))
            kit.obstacles([])
            if (str(job.get("peg_no_home", "0")) == "0" or max(abs(q.get(k_, 0.0) - RB.WORK.get(k_, 0.0)) for k_ in TORSO_KEYS) > float(job.get("peg_home_lean_rad", 0.05))):                 # the torso leaned to reach: home (swinging straight to the next pick from there swept a socket out)
                q, _ = kit.go(q, {k: RB.WORK[k] for k in kit.ARM[s_]}, op)
            peg_audit('result_in' if ok_j else 'result_jam', n, s_, socket=f"{sh}_socket")
            return "in"                                                # left in its socket either way: nothing else goes there
        wrong_turn_ = asym_ and short > float(job.get("peg_wrong_turn_mm", 14.0)) / 1000   # keyed / d_flat / dual stopped 12-16 mm up: the wrong turn (a pin on the rim stops ~10-12): turned, no spiral
        if use_spiral_ and short > 0.004 and not odd_ and not wrong_turn_:   # on the rim (a few mm off) or the wrong turn: the spiral first, it is cheap
            short = spiral(turn, short)
        elif short > 0.004 and not odd_ and not (asym_ and short > 0.006):
            short = search(turn, short)
        if n_try_ or n_skip_:
            out.append(f"      ({n}: search round the spot: {n_try_} probes, {n_skip_} without a straight path, {short * 1000:.1f} mm short after)")
        if short > 0.004 and not odd_ and sh in ("keyed", "d_flat", "dual"):   # the key / flat (or the dual pins, not quite centred) the other way: up, the turned pose solved afresh (the wrist cannot spin 180 in place), down
            pth = kit.plan("straight", s_, q, ik.ee_pose(s_, q), motion_over(Ts, 0.045, turn) @ inv(held), 0.015)
            if pth:
                q = kit.move(q, {s_: pth}, cl, {s_: tail[3]}, 0.8)
            E2 = motion_over(Ts, 0.045, turn + np.pi) @ inv(held)
            sol2 = None
            j6_ = kit.ARM[s_][-1]                                       # the wrist's last joint turned half a turn as a seed: the same arm pose, the peg the other way
            for seed2 in (q, {**q, j6_: q[j6_] - np.pi}, {**q, j6_: q[j6_] + np.pi}, {**q, **{k: RB.WORK[k] for k in kit.ARM[s_]}}):
                sol2 = ik.solve(s_, E2, seed2, iters=200)
                if sol2 is not None:
                    break
            ok2 = False
            prec_ = set(kit.precision_sides)                           # a large move to the turned pose: ordinary caps (the insert caps made it ~6 s)
            kit.precision_sides.clear()
            if sol2 is not None:
                q, ok2 = kit.go(q, {k: sol2[k] for k in kit.ARM[s_]}, cl, {s_: tail[3]})
            if not ok2:                                                # the whole-body planner's own IK and path, the held peg kept
                q, ok2 = kit.go_pose(q, s_, E2, cl, {s_: tail[3]})
            if not ok2:                                                # the torso leaning too (as the pick check allowed): cuRobo's whole-body IK, then a checked move there
                o_w = "right" if s_ == "left" else "left"
                q_h = {**q, **{k: RB.WORK[k] for k in HOME_KEYS}}
                sol_w = kit.wait(curobo_client.ik, q_h, {f"ee_{s_}": E2, f"ee_{o_w}": ik.ee_pose(o_w, q)})
                if sol_w is not None:
                    q, ok2 = kit.go(q, {k: sol_w[k] for k in kit.ARM[s_] + list(TORSO_KEYS) if k in sol_w}, cl, {s_: tail[3]})
                    if ok2:
                        out.append(f"   {n}: the turned pose reached with the torso leaning")
            kit.precision_sides.update(prec_)
            E2_from = E2
            if ok2 and str(job.get("peg_refit_turn", "1")) != "0":   # pressed on the rim (and spiralled), the peg may have slid in the fingers: measured again first
                held_r = hover_refine(s_, n, held)
                if held_r is not None and np.linalg.norm(held_r[:3, 3] - held[:3, 3]) < float(job.get("peg_refit_turn_max_mm", 25.0)) / 1000:
                    out.append(f"   {n}: its place in the hand measured again before the turned try: moved {np.round((held_r[:3, 3] - held[:3, 3]) * 1000, 1)} mm")
                    held = held_r
                    HOLD[n] = (s_, held)
                    E2_from = ik.ee_pose(s_, kit.q_now())
            pth = kit.plan("straight", s_, q, E2_from, motion_over(Ts, 0.017, turn + np.pi) @ inv(held), 0.001) if ok2 else None
            if pth:
                q = kit.move(q, {s_: pth}, cl, {s_: tail[3]}, 1.5)
                out.append(f"   {n}: turned 180 deg and tried again")
            bench.advance(30)
            short = ik.ee_pose(s_, kit.q_now())[2, 3] - (motion_over(Ts, 0.017, turn + np.pi) @ inv(held))[2, 3] if pth else 1.0
            if not pth and holding(s_, width):                         # the turn that fits is out of this hand's reach: the other hand puts it in that way
                soft_arm(s_, False)
                out.append(f"   {n}: the turned pose is out of the {s_} hand's reach: handed on to the other hand (turn {np.degrees(turn + np.pi):.0f})")
                return ("turn", turn + np.pi)
            if pth and short > 0.004:                                  # turned: now the small search round that pose
                short = spiral(turn + np.pi, short) if use_spiral_ else search(turn + np.pi, short)
            if n_try_ or n_skip_:
                out.append(f"      ({n}: search round the turned pose: {n_try_} probes in all, {short * 1000:.1f} mm short after)")
        soft_arm(s_, False)
        t_i('search and turns done')
        if PEG_DEADLINE[0] is not None and time.time() + 35 > PEG_DEADLINE[0]:
            retry = False                                              # no time left for a second measurement and try
        if fitted_ and str(job.get("peg_retry_after_fit", "0")) == "0":
            retry = False                                              # its place in the hand was measured over the socket already: measuring again rarely helps (a wrong label / turn does not change)
        if short > 0.004 and retry and holding(s_, width):             # not in: up, where it sits in the hand measured again by the head camera, one more go
            E_u = ik.ee_pose(s_, q)
            E_u[2, 3] += 0.06
            pth = kit.plan("straight", s_, q, ik.ee_pose(s_, q), E_u)
            if pth:
                q = kit.move(q, {s_: pth}, cl, {s_: tail[3]}, 0.6)
            out.append(f"   {n}: not in yet: its place in the hand measured again, then once more")
            peg_from_head(s_, n, None, width)
            if n in HOLD and holding(s_, width):
                held2 = HOLD[n][1]
                return insert_held_(s_, n, sh, held2, width, (held2 @ inv(held) @ box[0], box[1]), key_known, retry=False, force_turn=force_turn)
        if short > 0.004:                                          # still not in: never let go over the socket; up and set it down on the table
            m_s, Ts_t, _ = match_gt(Ts[:2, 3])                         # log only: how the real peg sits over the real socket
            m_p = min((m for m in kit.PARTS if m.endswith("_peg")), key=lambda m: np.linalg.norm(GT(m)[:3, 3] - (ik.ee_pose(s_, kit.q_now()) @ held)[:3, 3]))
            rel_t = inv(Ts_t) @ GT(m_p)
            out.append(f"      (truth, log only: {m_p.rsplit('_', 1)[0]} peg over the {m_s.rsplit('_', 1)[0]} socket: off {np.round(rel_t[:2, 3] * 1000, 1)} mm, "
                       f"peg x at {np.degrees(np.arctan2(rel_t[1, 0], rel_t[0, 0])):.0f} deg in the socket, {rel_t[2, 3] * 1000:.0f} mm up; the estimate had the socket "
                       f"{np.linalg.norm(Ts[:2, 3] - Ts_t[:2, 3]) * 1000:.1f} mm / {np.degrees(np.arctan2(*(inv(Ts_t)[:3, :3] @ Ts[:3, 0])[[1, 0]])):.0f} deg off)")
            out.append(f"   {n}: not in ({'the turned pose is out of reach' if not pth else f'{short * 1000:.1f} mm short'}): taken out, set down on the table")
            E_u = ik.ee_pose(s_, q)
            E_u[2, 3] += 0.08
            pth = kit.plan("straight", s_, q, ik.ee_pose(s_, q), E_u)
            if pth:
                q = kit.move(q, {s_: pth}, cl, {s_: tail[3]}, 0.6)
            others_ = [kit.true_T(m)[:2, 3] for m in kit.PARTS if m != n and abs(kit.true_T(m)[0, 3]) < 0.6]
            for xy_ in sorted(((x_s, y_s) for x_s in np.arange(0.38, 0.55, 0.03) for y_s in np.arange(-0.21, 0.22, 0.03)), key=lambda v: abs(v[1]) + 0.5 * abs(v[0] - 0.45)):
                if any(np.linalg.norm(np.array(xy_) - o) < 0.13 for o in others_):
                    continue
                T_w = ik.ee_pose(s_, kit.q_now()) @ held
                x_ = T_w[:3, 0] - T_w[2, 0] * np.array([0, 0, 1.0])
                x_ /= np.linalg.norm(x_)
                T_d = np.eye(4)
                T_d[:3, :3] = np.column_stack([x_, np.cross([0, 0, -1.0], x_), [0, 0, -1.0]])
                T_d[:3, 3] = [xy_[0], xy_[1], TABLE + 0.051]
                if set_back(s_, n, width, held, T_d):
                    break
            HOLD.pop(n, None)
            kit.obstacles([])
            q, _ = kit.go(q, {k: RB.WORK[k] for k in kit.ARM[s_]}, op)
            peg_audit('result_out', n, s_, socket=f"{sh}_socket")
            return "out"                                           # not in: set down, its socket stays empty
        op_r = ajar(s_, width, 0.008)                                  # just open: wide open the fingers would reach into the next socket
        q = kit.drive(q, {**q, **op_r}, 30)                            # let go (the fingertips stand proud of the plate: it drops the last mm)
        fs_ = [round(abs(kit.q_now()[f_]) * 1000, 1) for f_ in RB.FINGERS[s_]]
        if sum(fs_) / 1000 < width + 0.008:                            # the fingers did not open past the plate (wedged on it): opened wide, else it comes up with the hand
            op_r = kit.opened(s_)
            q = kit.drive(q, {**q, **op_r}, 30)
            out.append(f"   {n}: the fingers stayed at {fs_} mm after letting go: opened wide")
        HOLD.pop(n, None)
        E_up = ik.ee_pose(s_, q)
        E_up[2, 3] += 0.10
        pth = kit.plan("straight", s_, q, ik.ee_pose(s_, q), E_up)
        if pth:                                                        # straight up from where it let go: played without the check (it starts between the sockets)
            q = kit.play(q, kit.plan("trajectory", q, {s_: pth}, None, kit.VMAX, 1.0 / 60, 0.6, False), op_r)
        else:
            out.append(f"   {n}: no straight way up after letting go")
        kit.obstacles([])
        if (str(job.get("peg_no_home", "0")) == "0" or max(abs(q.get(k_, 0.0) - RB.WORK.get(k_, 0.0)) for k_ in TORSO_KEYS) > float(job.get("peg_home_lean_rad", 0.05))) or not pth:
            q, _ = kit.go(q, {k: RB.WORK[k] for k in kit.ARM[s_]}, op)
        peg_audit('result_in', n, s_, socket=f"{sh}_socket")
        return "in"

    def tip_peg(n, degs=(45, 55, 40)):
        """A peg on its side tipped pin up the way the sockets are: taken from above by the plate's two end faces (the pin stands out of the plate's
        middle, clear of the fingers), carried to a free spot, held 2 cm over the table, tilted 40 deg about the fingers (pin going up), let go: it
        falls onto its plate's back. True if it was let go so (the next look tells how it lies)."""
        nonlocal q
        head_consume(n)
        head_touch(n)
        T0 = EST[n]
        L_, h_ = PEG_SIDE_DIM.get(n, (0.072, 0.054))
        width = 0.054 if h_ > 0.063 else 0.072 if h_ < 0.045 else (0.072 if L_ > 0.063 else 0.054)   # the edge on top is the plate side that does not stand up (the height is the surer read)
        c = T0[:3, 0] - T0[2, 0] * np.array([0, 0, 1.0])
        c /= np.linalg.norm(c)
        mid_ = T0[:3, 3] + T0[:3, 2] * 0.0105                          # the plate's middle (the edge on top is above it)
        pads = np.array([mid_[0], mid_[1], TABLE + max(0.030, h_ - 0.018)])
        side = "right" if mid_[1] < 0 else "left"
        kit.obstacles([n])

        def tilt_ok_(side_t, sg_t):
            """Will this hand, holding it this way round, be able to tilt it (pin up) once lifted? The tilt's way is set by where the pin points; the
            wrist's joint limits decide whether a straight tilt exists for this grasp turn (6 straight-path failures in a row seen otherwise)."""
            Tg_t = grasp._ee(sg_t * c, np.array([0, 0, -1.0]), pads, 0.0)
            Tp_t = grasp._ee(sg_t * c, np.array([0, 0, -1.0]), pads, 0.08)
            sp_t = ik.solve(side_t, Tp_t, {**q, **{k: RB.WORK[k] for k in kit.ARM[side_t]}}, iters=150)
            if sp_t is None or ik.solve(side_t, Tg_t, {**q, **sp_t}, iters=150) is None:
                return None                                            # not even graspable this way
            held_t = inv(Tg_t) @ T0
            E_l0 = Tg_t.copy()
            E_l0[2, 3] += 0.06                                         # the lowered pose before the tilt (lifted 10, down 4)
            here_t = (E_l0 @ held_t)[:2, 3]
            sy_t = -1.0 if side_t == "right" else 1.0
            if (here_t[0] < float(job.get("tip_edge_x", 0.40)) or abs(here_t[1]) > float(job.get("tip_edge_y", 0.26))) and str(job.get("tip_to_middle", "1")) != "0":
                E_l0[:2, 3] += np.array([float(job.get("tip_mid_x", 0.46)), sy_t * float(job.get("tip_mid_y", 0.15))]) - here_t   # tilted in the middle (as it will be)
            psis_ = (0.0, 90.0, -90.0, 180.0) if str(job.get("tip_yaw_turn", "1")) != "0" else (0.0,)
            for psi_t in psis_:                                        # the pin turned about the vertical on the carry (the tilt's way turns with it)
                Rz_t = R.from_euler("z", psi_t, degrees=True).as_matrix()
                Pc_t = (E_l0 @ held_t)[:3, 3]
                E_l = E_l0.copy()
                E_l[:3, :3] = Rz_t @ E_l0[:3, :3]
                E_l[:3, 3] = Rz_t @ (E_l0[:3, 3] - Pc_t) + Pc_t
                if tilt_from_(side_t, E_l, held_t, sp_t):
                    return psi_t
            return False

        def tilt_from_(side_t, E_l, held_t, sp_t):
            P_t = E_l @ held_t
            zp_t, cax_t = P_t[:3, 2], E_l[:3, 0]
            sgn_t = 1.0 if np.cross(cax_t, zp_t)[2] >= 0 else -1.0
            ctr_t = P_t[:3, 3] + zp_t * 0.0105
            seed_t = {**q, **sp_t}
            for lift_t in (0.0, 0.04):
                for deg_t in tuple(degs) + (60.0, 70.0):
                    ok_t = True
                    for frac_t in (0.5, 1.0):                          # halfway and at the end (the straight tilt passes through both)
                        Rr_t = R.from_rotvec(cax_t * sgn_t * np.radians(deg_t * frac_t)).as_matrix()
                        E_t = np.eye(4)
                        E_t[:3, :3] = Rr_t @ E_l[:3, :3]
                        c_t = ctr_t + np.array([0, 0, lift_t])
                        E_t[:3, 3] = Rr_t @ (E_l[:3, 3] + np.array([0, 0, lift_t]) - c_t) + c_t
                        if ik.solve(side_t, E_t, seed_t, iters=150) is None:
                            ok_t = False
                            break
                    if ok_t:
                        return True
            return False

        cands_t, PSI_T = [], {}
        for side_c in (side, "left" if side == "right" else "right"):
            for sg_c in (1.0, -1.0):
                f_ = tilt_ok_(side_c, sg_c) if str(job.get("tip_precheck", "1")) != "0" else 0.0
                if f_ is not None:
                    ok_c = f_ is not False
                    PSI_T[(side_c, sg_c)] = float(f_) if ok_c else 0.0
                    cands_t.append((not ok_c, abs(PSI_T[(side_c, sg_c)]) > 0, len(cands_t), side_c, sg_c))
        cands_t.sort()
        if cands_t:
            out.append(f"      ({n}: tip grasps, tilt possible first: " + ", ".join(
                f"{sd_} {'+' if sg_ > 0 else '-'} " + ("no tilt" if bad_ else f"tilt ok{'' if not PSI_T[(sd_, sg_)] else ' turned %.0f deg' % PSI_T[(sd_, sg_)]}")
                for bad_, _, _, sd_, sg_ in cands_t) + ")")
        for side_, sg in [(sd_, sg_) for _, _, _, sd_, sg_ in cands_t]:
            for _tip_once in (0,):
                Tg = grasp._ee(sg * c, np.array([0, 0, -1.0]), pads, 0.0)
                Tp = grasp._ee(sg * c, np.array([0, 0, -1.0]), pads, 0.08)
                sp = ik.solve(side_, Tp, {**q, **{k: RB.WORK[k] for k in kit.ARM[side_]}}, iters=150)
                if sp is None or ik.solve(side_, Tg, {**q, **sp}, iters=150) is None:
                    continue
                kit.note = f"{side_}: tip {n} (on its side) pin up"
                q2, ok_ = kit.go(q, {k: sp[k] for k in kit.ARM[side_]}, kit.opened(side_))
                if not ok_:
                    continue
                q = q2
                q, ok_ = kit.straight(q, side_, Tp, Tg, kit.opened(side_), tmin=0.6)
                if not ok_:
                    continue
                kit.arrive(q, [side_])
                q = kit.drive(q, {**q, **kit.closed(side_, width)}, 25)
                bench.advance(30)
                if not holding(side_, width) and holding(side_, 0.126 - width):   # the fingers stopped on the plate's other side length (72 / 54): held all the same
                    width = 0.126 - width
                if not holding(side_, width):
                    out.append(f"   {n}: closed on nothing (tipping; fingers {[round(abs(kit.q_now()[f_]) * 2000, 1) for f_ in RB.FINGERS[side_]]} mm, width {width * 1000:.0f}, seen {L_ * 1000:.0f} x {h_ * 1000:.0f} mm)")
                    q = kit.drive(q, {**q, **kit.opened(side_)}, 10)
                    return False
                held = inv(ik.ee_pose(side_, kit.q_now())) @ EST[n]
                HOLD[n] = (side_, held)
                box_ = {side_: (held @ T_PBOX, PEG_BOX)}
                cl_ = kit.closed(side_, width)
                E_u = ik.ee_pose(side_, q)
                E_u[2, 3] += float(job.get("tip_lift", 0.10))          # well clear of the neighbours on the way to the tipping spot (6 cm swept them)
                q, ok_ = kit.straight(q, side_, ik.ee_pose(side_, q), E_u, cl_, box_, tmin=0.4)
                others_ = [(kit.true_T(m)[:2, 3], 0.03 if m.endswith("_socket") else 0.0) for m in kit.PARTS if m != n and abs(kit.true_T(m)[0, 3]) < 0.6]
                sy_ = -1.0 if side_ == "right" else 1.0
                here_ = (E_u @ held)[:2, 3]
                edge_ = here_[0] < float(job.get("tip_edge_x", 0.40)) or abs(here_[1]) > float(job.get("tip_edge_y", 0.26))   # near the robot / out at the side: the tilt
                ref_ = np.array([float(job.get("tip_mid_x", 0.46)), sy_ * float(job.get("tip_mid_y", 0.15))]) if edge_ and str(job.get("tip_to_middle", "1")) != "0" else here_   # there fails: the middle first
                if edge_ and ref_ is not here_:
                    out.append(f"      ({n}: lies at the table's edge {np.round(here_, 3)}: carried towards the middle before the tilt)")
                own_ = sorted(((x_s, sy_ * y_s) for x_s in np.arange(0.36, 0.53, 0.03) for y_s in np.arange(0.04, 0.31, 0.03)), key=lambda v: np.linalg.norm(np.array(v) - ref_))
                far_y0_ = float(job.get("tip_far_y0", 0.10))              # the other half of the table too (the left wrist sees it now): from 10 cm off the middle
                far_ = sorted(((x_s, -sy_ * y_s) for x_s in np.arange(0.36, 0.53, 0.03) for y_s in np.arange(far_y0_, 0.31, 0.03)), key=lambda v: np.linalg.norm(np.array(v) - here_))
                cands_ = [v for vs_, clr_ in ((own_, float(job.get("tip_clear", 0.18))), (own_, 0.15), (own_, 0.12), (far_, 0.15)) for v in vs_
                          if all(np.linalg.norm(np.array(v) - o) >= clr_ + e_ for o, e_ in others_)]   # its own side well clear, then less, then the far part of the other side (never the middle: the handovers are there)
                if edge_ and str(job.get("tip_to_middle", "1")) != "0":   # from the edge: every spot off the edge before any spot at the edge (whatever its room)
                    off_edge_ = lambda v: v[0] >= float(job.get("tip_edge_x", 0.40)) and abs(v[1]) <= float(job.get("tip_edge_y", 0.26))
                    cands_ = [v for v in cands_ if off_edge_(v)] + [v for v in cands_ if not off_edge_(v)]
                psi_c = PSI_T.get((side_, sg), 0.0)
                for xy_ in cands_:                                     # a free spot (it is picked from above next; it rolls a few cm as it falls)
                    E_s = E_u.copy()
                    E_s[:2, 3] += np.array(xy_) - here_
                    if psi_c:                                          # turned about the vertical through the peg on the way (the tilt then fits the wrist)
                        Rz_c = R.from_euler("z", psi_c, degrees=True).as_matrix()
                        Pc_c = (E_s @ held)[:3, 3]
                        E_s[:3, :3] = Rz_c @ E_s[:3, :3]
                        E_s[:3, 3] = Rz_c @ (E_s[:3, 3] - Pc_c) + Pc_c
                    q2_, ok_s = kit.straight(q, side_, E_u, E_s, cl_, box_, step=0.015, tmin=0.6)
                    if ok_s:
                        q, E_u = q2_, E_s
                        out.append(f"      ({n}: tipped at {np.round(xy_, 3)}, from {np.round(here_, 3)}; others at {[list(np.round(o, 3)) for o, _ in others_]})")
                        break
                E_lo = E_u.copy()
                E_lo[2, 3] -= 0.04                                     # its lowest point 2 cm over the table
                q, _ = kit.straight(q, side_, E_u, E_lo, cl_, box_, tmin=0.4)
                E_lo = ik.ee_pose(side_, q)
                zp_w = (E_lo @ held)[:3, 2]
                cax = E_lo[:3, 0]
                sgn_ = 1.0 if np.cross(cax, zp_w)[2] >= 0 else -1.0     # the turn that lifts the pin
                ctr_ = (E_lo @ held)[:3, 3] + zp_w * 0.0105
                tilted_ = False
                if h_ > 0.063 and degs[0] < 60:                        # standing on its end (72 mm up): tilted further or it falls back onto its side
                    degs = (65, 75, 55)
                for deg_ in degs:                                      # past its tipping point (30 deg left a peg on its side)
                    Rr = R.from_rotvec(cax * sgn_ * np.radians(deg_)).as_matrix()
                    E_t = np.eye(4)
                    E_t[:3, :3] = Rr @ E_lo[:3, :3]
                    E_t[:3, 3] = Rr @ (E_lo[:3, 3] - ctr_) + ctr_
                    q2_, ok_t = kit.straight(q, side_, E_lo, E_t, cl_, None, step=0.01, tmin=0.5)
                    if ok_t:
                        q, tilted_ = q2_, True
                        break
                if not tilted_ and str(job.get("tip_high_retry", "1")) != "0":   # no straight tilt this low (the table / the wrist): from 4 cm higher (it still falls onto its back)
                    E_hi = E_lo.copy()
                    E_hi[2, 3] += 0.04
                    q2_, ok_h = kit.straight(q, side_, E_lo, E_hi, cl_, box_, tmin=0.4)
                    if ok_h:
                        q = q2_
                        ctr_h = ctr_ + np.array([0, 0, 0.04])
                        for deg_ in degs:
                            Rr = R.from_rotvec(cax * sgn_ * np.radians(deg_)).as_matrix()
                            E_t = np.eye(4)
                            E_t[:3, :3] = Rr @ E_hi[:3, :3]
                            E_t[:3, 3] = Rr @ (E_hi[:3, 3] - ctr_h) + ctr_h
                            q2_, ok_t = kit.straight(q, side_, E_hi, E_t, cl_, None, step=0.01, tmin=0.5)
                            if ok_t:
                                q, tilted_ = q2_, True
                                ctr_ = ctr_h
                                out.append(f"   {n}: tilted {deg_} deg from 4 cm higher")
                                break
                if not tilted_:
                    out.append(f"   {n}: could not tilt it (set back down)")
                    set_back(side_, n, width, held, T0)
                    return False
                TIP_AT[n] = ctr_[:2].copy()                            # where it was let go (its name follows it there)
                q = kit.drive(q, {**q, **kit.opened(side_)}, int(job.get("tip_open_ticks", 25)))   # let go (slowly: a snapping finger flicked it): it falls onto its back
                bench.advance(60)
                HOLD.pop(n, None)
                EST[n] = ik.ee_pose(side_, q) @ held                   # roughly where it fell (the next look measures it)
                PEG_REST[n] = "?"
                E_up = ik.ee_pose(side_, q)
                E_up[2, 3] += float(job.get("tip_retreat_up", 0.08))    # straight up first (back along the tilted tool swept the fallen peg and its neighbours aside)
                q, ok_up = kit.straight(q, side_, ik.ee_pose(side_, q), E_up, kit.opened(side_), step=0.015, tmin=0.4)
                if not ok_up:
                    E_u2 = ik.ee_pose(side_, q)
                    E_u2[:3, 3] -= E_u2[:3, 2] * 0.06                  # no straight way up: back along the tool (the old way)
                    q, _ = kit.straight(q, side_, ik.ee_pose(side_, q), E_u2, kit.opened(side_), step=0.015, tmin=0.4)
                q, _ = kit.go(q, {k: RB.WORK[k] for k in kit.ARM[side_]}, kit.opened(side_))
                tr_ = min((m for m in kit.PARTS if m.endswith("_peg")), key=lambda m: np.linalg.norm(GT(m)[:2, 3] - EST[n][:2, 3]))
                out.append(f"   {n}: on its side -> tilted {deg_} deg and dropped by the {side_} hand (truth, log only: {tr_.rsplit('_', 1)[0]} pin "
                           f"{'up' if GT(tr_)[2, 2] > 0.9 else 'down' if GT(tr_)[2, 2] < -0.9 else 'side'})")
                return True
        out.append(f"   {n}: no hand can take it to tip it")
        return False

    def pick_peg_top(A, n):
        """A peg lying pin up taken from above by its plate (pads 28 mm up: the fingertips just clear the table, the pin stands between the fingers),
        on the 54 mm pair first (the taker then gets the 72 mm pair), lifted 12 cm. (width, held) or None."""
        nonlocal q
        head_consume(n)
        head_touch(n)
        T0 = EST[n]
        kit.obstacles([n])
        why_t = []
        if (T0[1, 3] > 0) != (A == "left"):                            # reaching over the other half: the other arm out of the way first
            o_ = "right" if A == "left" else "left"
            qp_ = other_home(q, A, park=True)
            if qp_ is not None:
                kit.note = f"{o_} arm out of the way"
                q, _ = kit.go(q, {k: qp_[k] for k in kit.ARM[o_]}, kit.opened(o_))
        for axis, off_ in [(a_, o_) for a_ in ("x", "y") for o_ in (0.0, 0.008, -0.008, 0.015, -0.015)]:   # the 72 mm pair first (it holds; on the 54 mm pair the
            #                                                          fingers stayed open); shifted along the faces (neighbours)
            c = T0[:3, :3] @ grasp.AXES[axis]
            c = c - c[2] * np.array([0, 0, 1.0])
            c /= np.linalg.norm(c)
            along_ = np.cross([0, 0, 1.0], c)
            for sg in (1.0, -1.0):
                pads = T0[:3, 3] + np.array([0, 0, 0.034]) + along_ * off_   # pads 34 mm up: the fingertips 9 mm over the table (at 3 mm they dragged on it and stayed open)
                Tg = grasp._ee(sg * c, np.array([0, 0, -1.0]), pads, 0.0)
                Tp = grasp._ee(sg * c, np.array([0, 0, -1.0]), pads, 0.08)
                sp, tq_ = None, {}
                for t_ in [None] + TORSOS:                             # the torso as it is first, then squatted / leaning (a peg near the edge)
                    tq_ = {} if t_ is None else {k: v for k, v in with_torso({}, t_).items() if k in TORSO_KEYS}
                    sp = ik.solve(A, Tp, {**q, **tq_, **{k: RB.WORK[k] for k in kit.ARM[A]}}, iters=150)
                    if sp is not None and ik.solve(A, Tg, {**q, **tq_, **sp}, iters=150) is not None:
                        break
                    sp = None
                if sp is None:
                    why_t.append(f"{axis}{off_ * 1000:+.0f}: no IK")
                    continue
                kit.note = f"{A}: pick {n} (pin up) on its {axis} pair"
                aj_ = ajar(A, grasp.WIDTH["peg"][axis], 0.010)          # fingers just open (neighbours close by)
                q2, ok_ = kit.go(q, {**tq_, **{k: sp[k] for k in kit.ARM[A]}}, aj_)
                if not ok_:
                    why_t.append(f"{axis}{off_ * 1000:+.0f}: no path over it ({kit.plan('last_hit')})")
                    continue
                q = q2
                settle_arm(A, q)                                       # the wrist turned before the fingers go down round the plate
                q, ok_ = kit.straight(q, A, Tp, Tg, aj_, tmin=0.6)
                if not ok_:
                    why_t.append(f"{axis}{off_ * 1000:+.0f}: descent blocked ({kit.plan('last_hit')})")
                    continue
                width = grasp.WIDTH["peg"][axis]
                kit.arrive(q, [A])
                grasp_audit('peg_preclose', A, n, Tg)
                q = kit.drive(q, {**q, **kit.closed(A, width)}, 25)
                bench.advance(30)
                o_ax = "y" if axis == "x" else "x"
                if not holding(A, width) and holding(A, grasp.WIDTH["peg"][o_ax]):   # the other pair between the fingers: the estimate was turned 90 deg about the pin
                    Rz_ = np.eye(4)
                    Rz_[:3, :3] = R.from_euler("z", 90, degrees=True).as_matrix()
                    EST[n] = EST[n] @ Rz_
                    out.append(f"   {n}: the fingers stopped on its {o_ax} pair, not the {axis} one: its estimate turned 90 deg about the pin")
                    axis, width = o_ax, grasp.WIDTH["peg"][o_ax]
                if not holding(A, width):
                    out.append(f"   {n}: closed on nothing (fingers {[round(abs(kit.q_now()[f_]) * 1000, 1) for f_ in RB.FINGERS[A]]} mm, half-width {width * 500:.0f} mm, {axis} pair, shift {off_ * 1000:.0f} mm)")
                    q = kit.drive(q, {**q, **kit.opened(A)}, 10)
                    return None
                held = inv(ik.ee_pose(A, kit.q_now())) @ EST[n]
                held[0, 3] += finger_centre(A) - held[0, 3]                # the plate's middle where the fingers say (an off-centre grip shows in them)
                HOLD[n] = (A, held)
                m_t = min((m for m in kit.PARTS if m.endswith("_peg")), key=lambda m: np.linalg.norm(GT(m)[:3, 3] - EST[n][:3, 3]))
                h_t = inv(ik.ee_pose(A, kit.q_now())) @ GT(m_t)
                out.append(f"      ({n} in the {A} hand on its {axis} pair: est vs truth (log only) {np.round((held[:3, 3] - h_t[:3, 3]) * 1000, 1)} mm, "
                           f"axis tilt {np.degrees(np.arccos(np.clip(held[:3, 2] @ h_t[:3, 2], -1, 1))):.0f} deg, fingers {[round(abs(kit.q_now()[f_]) * 2000, 1) for f_ in RB.FINGERS[A]]} mm)")
                E_l = ik.ee_pose(A, q)
                E_l[2, 3] += 0.12
                T_box = np.eye(4)
                T_box[2, 3] = 0.0255
                q, _ = kit.straight(q, A, ik.ee_pose(A, q), E_l, kit.closed(A, width), {A: (held @ T_box, (0.072, 0.054, 0.051))}, tmin=0.5)
                grasp_audit('peg_lift', A, n)
                return width, held
        out.append(f"   {n}: the {A} hand has no grasp from above on it [{'; '.join(why_t[:4])}]")
        return None

    def peg_phase():
        """1. pin-up pegs (their shape seen) whose socket is in the bin: taken from above, handed over (the taker turns the pin down), put in.
        2. pin-down pegs (shape unseen): picked by their plate's back, shown to the other wrist from below, put in if their socket is in the bin."""
        nonlocal q
        kit.socket_slow = False
        t_p = time.time()
        TICK_TAG[0] = 'pegs'
        kit.peg_clock = str(job.get("peg_clock", "1")) != "0"         # socket-phase smooth clocks for peg moves too
        kit.peg_compress = str(job.get("peg_compress", "1")) != "0"   # peg moves far below their caps played on a compressed clock
        kit.peg_retime = str(job.get("peg_retime", "1"))                 # peg moves (not the insertion itself) on a minimum-jerk clock over their arc length
        budget_ = float(job.get("peg_budget", 0))                      # peg-phase wall seconds (0: none): no new task that would not fit

        tot_b = float(job.get("total_budget", 0))                     # wall seconds for sockets + pegs, as graded (0: none)

        def over_budget(cost, what):
            el_ = time.time() - t_p
            el_r = time.time() - wall0
            if tot_b > 0 and el_r + cost > tot_b + float(job.get("total_slack", 10)):   # started if it may still just make it (the costs are rough; finishing late scores the same)
                out.append(f"   pegs: {what} not started: {el_r:.0f} s of the {tot_b:.0f} s total (wall) used, it takes ~{cost:.0f} s")
                return True
            if budget_ > 0 and el_ + cost > budget_:
                out.append(f"   pegs: {what} not started: {el_:.0f} s of the {budget_:.0f} s budget used, it takes ~{cost:.0f} s")
                return True
            return False
        if budget_ > 0:
            out.append(f"PEG BUDGET: {budget_:.0f} s")
            PEG_DEADLINE[0] = t_p + budget_
        out.append(f"PEG MOTION CLOCK: {'uniform + arc length (shorter)' if kit.peg_clock else 'uniform waypoint clock (old)'}")
        bin_identify()
        if not peg_look():
            return
        done_ = []
        empty_ = lambda: [m.rsplit("_", 1)[0] for m in in_bin if m.rsplit("_", 1)[0] + "_peg" not in done_ and m.rsplit("_", 1)[0] not in BAD_SOCKET]   # noqa: E731

        def back_row_(sh_b):
            """1 if this shape's socket sits in the bin's back (Top) row, 0 for the front row (done first: nothing reaches over a full front row to it)."""
            if str(job.get("peg_front_first", "1")) == "0" or f"{sh_b}_socket" not in EST:
                return 0
            return int(EST[f"{sh_b}_socket"][0, 3] > 0.72)

        def left_most_(sh_l):
            """The socket of this shape is the leftmost one in the bin (largest y, out on the left side): the right hand reaches it only leaning."""
            if str(job.get("peg_left_regrasp", "1")) == "0" or not sh_l or f"{sh_l}_socket" not in EST:
                return False
            ys_ = [EST[m][1, 3] for m in in_bin if m in EST]
            y_ = EST[f"{sh_l}_socket"][1, 3]
            return bool(ys_) and y_ >= max(ys_) - 0.01 and y_ > float(job.get("peg_left_regrasp_y", 0.08))

        def right_most_(sh_r):
            """The mirror case: the socket of this shape is the rightmost one in the bin (smallest y, out on the right side): the left hand reaches it only leaning."""
            if str(job.get("peg_left_regrasp", "1")) == "0" or not sh_r or f"{sh_r}_socket" not in EST:
                return False
            ys_ = [EST[m][1, 3] for m in in_bin if m in EST]
            y_ = EST[f"{sh_r}_socket"][1, 3]
            return bool(ys_) and y_ <= min(ys_) + 0.01 and y_ < -float(job.get("peg_left_regrasp_y", 0.08))

        def pair_done_(sh_p):
            """square looks like keyed, round like d_flat: once its look-alike is in its socket, the shape cannot be mistaken (no head check needed)."""
            if str(job.get("peg_pair_skip_show", "1")) == "0":
                return False
            return (sh_p == "square" and "keyed" in CONSUMED) or (sh_p == "round" and "d_flat" in CONSUMED)

        def known_peg_(n_k):
            """Its shape known: named by the head scan / held view, or (pin up / on its side: the pin shows) the CNN sure of it (a pin-down one waits for the look from below)."""
            if n_k not in PEG_UNKNOWN:
                return True
            pr_k = PEG_PRIOR.get(n_k)
            return (PEG_REST.get(n_k) in ("up", "side") and pr_k is not None and str(job.get("peg_cnn_known", "1")) != "0"
                    and float(pr_k.max()) >= 0.9 and shape_mod.SHAPES[int(np.argmax(pr_k))] == n_k.rsplit("_", 1)[0])

        def far_hand_(sh_f):
            """The hand a socket needs: the outermost front-row ones their own side; a back-row one the hand that reaches it with the torso upright
            (worked out once after the bin look); None: either."""
            if sh_f and f"{sh_f}_socket" in BACK_HAND and str(job.get("peg_back_hand", "1")) != "0":
                return BACK_HAND[f"{sh_f}_socket"]
            return "left" if left_most_(sh_f) else "right" if right_most_(sh_f) else None

        def back_hands_():
            """Each back-row socket: can each hand get a pin-down peg over it and down into it with the torso upright (arm IK only, the working torso)?
            One hand only: that hand puts it in. Both: the hand on its side (the middle one: either). Neither: either (the torso leans as before)."""
            BACK_HAND.clear()
            rows_ = []
            for m_ in [m_ for m_ in in_bin if m_ in EST and EST[m_][0, 3] > 0.72]:
                Ts_ = EST[m_]
                ok_ = {}
                for side_ in ("left", "right"):
                    ok_[side_] = False
                    for yaw_ in (0.0, np.pi, np.pi / 2, -np.pi / 2):
                        x_ = Ts_[:3, :3] @ np.array([np.cos(yaw_), np.sin(yaw_), 0.0])
                        x_[2] = 0.0
                        x_ /= max(1e-9, np.linalg.norm(x_))
                        z_ = np.array([0.0, 0.0, 1.0])                 # the tool (-z of the hand frame) straight down
                        good_ = True
                        for dz_ in (0.135, 0.075):                     # over it (the hover) and the pin down in it
                            E_ = np.eye(4)
                            E_[:3, :3] = np.column_stack([x_, np.cross(z_, x_), z_])
                            E_[:3, 3] = Ts_[:3, 3] + np.array([0.0, 0.0, dz_])
                            seed_ = {**q, **RB.WORK}
                            if ik.solve(side_, E_, seed_, iters=150) is None:
                                good_ = False
                                break
                        if good_:
                            ok_[side_] = True
                            break
                y_ = Ts_[1, 3]
                if ok_["left"] and not ok_["right"]:
                    BACK_HAND[m_] = "left"
                elif ok_["right"] and not ok_["left"]:
                    BACK_HAND[m_] = "right"
                elif ok_["left"] and ok_["right"]:
                    BACK_HAND[m_] = "left" if y_ > 0.02 else "right" if y_ < -0.02 else None
                else:
                    BACK_HAND[m_] = None
                rows_.append(f"{m_.rsplit('_', 1)[0]} (y {y_:+.3f}): left {'yes' if ok_['left'] else 'no'}, right {'yes' if ok_['right'] else 'no'} -> {BACK_HAND[m_] or 'either'}")
            if rows_:
                out.append("   back row, the hand that reaches it upright: " + "; ".join(rows_))
        if str(job.get("peg_back_hand", "1")) != "0":
            try:
                back_hands_()
            except Exception as e_:                                    # noqa: BLE001
                out.append(f"   (back row hands not worked out: {e_!r})")
        n_pass_ = int(job.get("peg_passes", 2 if tot_b <= 150 else 8))
        BACK_HELD, BACK_FREE, FRONT_RECHECK = [False], [False], [False]                        # back-row pegs held back while the front row fills; let go once it gets no further
        TIP_TRIED = set()                                              # pegs a tip was tried on (this peg phase)

        def front_stuck_():
            """No front-row peg can go in now: each empty front-row socket's peg lies on its side after a tip was tried on it (or is not seen),
            and no pin-up / pin-down peg is read as one of them."""
            fr_ = [e_ for e_ in empty_() if not back_row_(e_)]
            if not fr_:
                return False
            for m_ in EST:
                if not m_.endswith("_peg") or m_ in HOLD:
                    continue
                if PEG_REST.get(m_) in ("up", "down"):
                    sh_m = m_.rsplit("_", 1)[0]
                    pr_m = PEG_PRIOR.get(m_)
                    if sh_m in fr_ or (pr_m is not None and float(sum(pr_m[shape_mod.SHAPES.index(e_)] for e_ in fr_)) >= 0.3):
                        return False
            for e_ in fr_:
                p_ = f"{e_}_peg"
                if p_ in HOLD:
                    return False
                if p_ in EST and PEG_REST.get(p_) == "side" and p_ not in TIP_TRIED and p_ not in TIP_FAILS:
                    return False
            return True

        def back_ok_(sh_b):
            """A back-row socket's peg let in before the front row fills: a symmetric one (square / round: no key to turn), the front row stuck."""
            ok_ = sh_b in ("square", "round") and str(job.get("peg_back_sym", "1")) != "0" and front_stuck_()
            if ok_:
                out.append(f"   {sh_b}_peg: back row, but every front-row peg is stuck (on its side, tip tried) and it needs no turn: in now")
            return ok_
        prev_sig_ = [None]   # a long budget: passes again while time is left (a neighbour moved, a tip worked)
        for pass_ in range(n_pass_):                                   # a second go if sockets are still empty and the first one got somewhere (a neighbour moved away)
            for update in head_checkpoint():
                if update['name'].endswith('_peg'):
                    z = update['T'][2,2]
                    PEG_REST[update['name']] = 'up' if z>.9 else 'down' if z<-.9 else 'side'
            if pass_ >= 1:
                if not empty_() or over_budget(float(job.get("peg_pass2_cost", 10)), "second pass"):
                    break
                out.append(f"   pegs: pass {pass_ + 1} for {empty_()}")
                kit.obstacles([])
                if str(job.get("peg_skip_home_look", "0")) == "0":
                    q, _ = kit.go(q, {k: RB.WORK[k] for k in HOME_KEYS}, {**kit.opened("left"), **kit.opened("right")})
                if not peg_look():                                         # the wrist cannot look: the head looks again (a stale estimate, e.g. where a tipped
                    out.append("   pegs: no wrist look; the head camera looks again")   # peg was let go, blocks paths and the wrist pose itself)
                    if str(job.get("peg_head_relook", "1")) != "0":
                        kit.obstacles([])
                        look("pegs again (no wrist look)", cam="head")
                        for m_ in [m_ for m_ in EST if m_.endswith("_peg") and m_ not in HOLD]:
                            z_ = EST[m_][2, 2]
                            PEG_REST[m_] = "up" if z_ > .9 else "down" if z_ < -.9 else "side"
                sig_ = (len(done_), len(TIPPED), tuple(sorted((m_, PEG_REST.get(m_), tuple(np.round(EST[m_][:2, 3], 2))) for m_ in EST if m_.endswith("_peg"))))
                if sig_ == prev_sig_[0] and str(job.get("peg_stop_same", "1")) != "0":   # nothing in, nothing tipped, nothing moved since the last pass: the same tries fail the same way
                    if BACK_HELD[0] and not BACK_FREE[0] and not FRONT_RECHECK[0] and str(job.get("peg_front_recheck", "1")) != "0":
                        FRONT_RECHECK[0] = True                        # ...a front row that does not fill: first its pegs the CNN ruled out, picked and shown to the head
                        out.append("   pegs: the front row gets no further: its unplaced pegs picked and shown to the head once before the back row")
                    elif BACK_HELD[0] and not BACK_FREE[0]:            # ...but back-row pegs were held back for a front row that does not fill: their turn now
                        BACK_FREE[0] = True
                        out.append("   pegs: the front row gets no further: the back row's pegs now")
                    else:
                        out.append(f"   pegs: nothing changed since the last pass: no more passes ({time.time() - wall0:.0f} s)")
                        break
                prev_sig_[0] = sig_
            else:
                prev_sig_[0] = (len(done_), len(TIPPED), tuple(sorted((m_, PEG_REST.get(m_), tuple(np.round(EST[m_][:2, 3], 2))) for m_ in EST if m_.endswith("_peg"))))
            T_box = np.eye(4)
            T_box[2, 3] = 0.0255
            tip_now_ = pass_ >= 1 or (str(job.get("peg_tip_last", "1")) == "0" and not any(PEG_REST.get(m) == "down" for m in EST if m.endswith("_peg")))   # side pegs (the slowest: ~60 s) tipped after the pin-down and pin-up ones
            tip_tries_ = {}
            while tip_now_:                                                # one at a time, each looked at again before the next (it rolls, it knocks others)
                front_open_ = any(not back_row_(e_) for e_ in empty_()) and not BACK_FREE[0]   # a front-row socket still empty: no back-row peg tipped yet (the front row's pegs go in first)
                BACK_HELD[0] = BACK_HELD[0] or (front_open_ and any(PEG_REST.get(m_) == "side" and back_row_(m_.rsplit("_", 1)[0]) and m_.rsplit("_", 1)[0] in empty_()
                                                                    for m_ in EST if m_.endswith("_peg")))
                side_ = sorted([n for n in EST if n.endswith("_peg") and PEG_REST.get(n) == "side" and known_peg_(n)
                                and n.rsplit("_", 1)[0] in empty_() and tip_tries_.get(n, 0) < 2
                                and not (front_open_ and back_row_(n.rsplit("_", 1)[0]) and str(job.get("peg_front_first", "1")) != "0")],
                               key=lambda n_: back_row_(n_.rsplit("_", 1)[0]))   # the bin's front row first here too
                if not side_:
                    break
                side_ = [m_ for m_ in side_ if not (TIP_FAILS.get(m_, (0, None))[0] >= int(job.get("tip_fail_max", 2))
                                                     and TIP_FAILS[m_][1] is not None and np.linalg.norm(EST[m_][:2, 3] - TIP_FAILS[m_][1]) < 0.01)]
                if not side_:
                    break
                n = side_[0]
                if over_budget(float(job.get("peg_tip_cost", 25)), f"tipping {n}"):
                    break
                tip_tries_[n] = tip_tries_.get(n, 0) + 1
                TIP_TRIED.add(n)
                if tip_tries_[n] == 2:
                    out.append(f"   {n}: still on its side: tipped again, further")
                xy_tf = EST[n][:2, 3].copy()
                if not tip_peg(n, (45, 55, 40) if tip_tries_[n] == 1 else (60, 70, 50)):
                    tip_tries_[n] = 2
                    k_tf = TIP_FAILS.get(n, (0, None))
                    TIP_FAILS[n] = (k_tf[0] + 1 if k_tf[1] is not None and np.linalg.norm(EST[n][:2, 3] - k_tf[1]) < 0.01 else 1, EST[n][:2, 3].copy())
                    if TIP_FAILS[n][0] >= int(job.get("tip_fail_max", 2)):
                        out.append(f"   {n}: tipping failed {TIP_FAILS[n][0]} times where it lies: left alone until it moves")
                    continue
                TIPPED.add(n)
                known_ = {m for m in EST if m.endswith("_peg") and m not in PEG_UNKNOWN}   # where it lies now (and how) measured again, not taken from the hand
                peg_look()
                PEG_UNKNOWN.difference_update(known_ & set(EST))
            ups = sorted([n for n in EST if n.endswith("_peg") and PEG_REST.get(n) == "up" and known_peg_(n) and n.rsplit("_", 1)[0] in empty_()],
                         key=lambda n_: (back_row_(n_.rsplit("_", 1)[0]), SHAPE_EASE.get(n_.rsplit("_", 1)[0], 1)))   # the bin's front row first, then square / round first
            downs = [n for n in EST if n.endswith("_peg") and PEG_REST.get(n) == "down"]
            out.append(f"   pegs: pin up, shape seen, socket in the bin (handover): {ups}; pin down (shape read from below after the pick): {len(downs)}")
            downs_useful_ = [d_n for d_n in downs if PEG_PRIOR.get(d_n) is not None
                             and float(sum(PEG_PRIOR[d_n][shape_mod.SHAPES.index(sh_e)] for sh_e in empty_())) >= 0.5]
            front_up_ = any(not back_row_(n_.rsplit("_", 1)[0]) for n_ in ups)
            front_down_ = any(not back_row_(shape_mod.SHAPES[int(np.argmax(PEG_PRIOR[d_n]))]) for d_n in downs_useful_)
            if front_up_ and not front_down_ and str(job.get("peg_front_first", "1")) != "0":   # the pin-down ones all go to the back row: the front row's handovers first
                out.append(f"   pegs: the front row first: handovers {ups} before the pin-down pegs (back row) {downs_useful_}")
                downs_useful_ = []
            if pass_ == 0 and ups and downs_useful_ and str(job.get("peg_downs_first", "1")) != "0":   # pin-down pegs go straight in (no handover): those first
                out.append(f"   pegs: pin-down pegs with an empty socket first {downs_useful_}; handovers {ups} after them")
                ups = []
            for n in ups:                                                  # 1. known shapes first
                if over_budget(float(job.get("peg_ho_cost", 22)), f"handover of {n}"):
                    break
                sh = n.rsplit("_", 1)[0]
                if (back_row_(sh) and any(not back_row_(e_) for e_ in empty_()) and not BACK_FREE[0]
                        and str(job.get("peg_front_first", "1")) != "0" and not back_ok_(sh)):  # a front-row socket still empty: the back row waits (the next pass tries the front row again)
                    out.append(f"   {n}: its socket is in the back row and a front-row socket is still empty: later")
                    BACK_HELD[0] = True
                    continue
                need0_ = far_hand_(sh)
                A = (("left" if need0_ == "right" else "right") if need0_ is not None
                     else "left" if EST[f"{sh}_socket"][1, 3] < 0 else "right")   # the taker (B) is the hand its socket needs (else the one on its side); the giver picks it
                T_up0_ = EST[n].copy()
                r = pick_peg_top(A, n)
                if r is None and n not in HOLD and budget_ > 0 and str(job.get("peg_swap_handover", "0")) == "0":
                    out.append(f"   {n}: the {A} hand does not pick it; handed the other way the taker would be on the far side of its socket "
                               f"(it then did not reach it): not tried in the time budget")
                    continue
                if r is None and n not in HOLD:                            # out of this hand's reach: the other hand picks it (and hands it over the other way)
                    A0_ = A
                    A = "left" if A == "right" else "right"
                    q, _ = kit.go(q, {k: RB.WORK[k] for k in HOME_KEYS}, {**kit.opened("left"), **kit.opened("right")})
                    r = pick_peg_top(A, n)
                    need_s = far_hand_(sh)
                    if (r is not None and need_s is not None and need_s == A and str(job.get("peg_up_shift", "1")) != "0"):   # handed over this way the taker
                        sy_m = 1.0 if A0_ == "left" else -1.0          # would be on the far side of an outermost socket: set down pin up (as it was picked)
                        T_mid = T_up0_.copy()                          # in the middle, a little to the giver's side; the giver picks it there, hands it over the right way
                        placed_ = False
                        for xy_m in [(x_m, sy_m * y_m) for y_m in (0.06, 0.10, 0.03) for x_m in (0.45, 0.42, 0.48)]:
                            if any(np.linalg.norm(np.array(xy_m) - kit.true_T(m_)[:2, 3]) < 0.10 for m_ in kit.PARTS if m_ != n and abs(kit.true_T(m_)[0, 3]) < 0.6):
                                continue
                            T_mid[:2, 3] = xy_m
                            if set_back(A, n, r[0], r[1], T_mid):
                                placed_ = True
                                break
                        if placed_:
                            out.append(f"   {n}: picked by the {A} hand for the {'leftmost' if need_s == 'left' else 'rightmost'} socket: set down pin up in the middle, "
                                       f"the {A0_} hand picks it there and hands it over the right way")
                            q, _ = kit.go(q, {k: RB.WORK[k] for k in kit.ARM[A]}, kit.opened(A))
                            A = A0_
                            r = pick_peg_top(A, n)
                            if r is None and n not in HOLD:            # (not from there either: the other hand, the old way round)
                                A = "left" if A == "right" else "right"
                                r = pick_peg_top(A, n)
                if r is None:
                    continue
                hb = handover(n, r[0], r[1], A=A, kind="peg")
                if hb is None:                                             # still in A's hand: set back down where it stood (pin up), A home
                    out.append(f"   {n}: no handover")
                    if n in HOLD and not set_back(A, n, r[0], r[1], T_up0_):
                        out.append(f"   {n}: could not set it back down")
                    HOLD.pop(n, None)
                    q, _ = kit.go(q, {k: RB.WORK[k] for k in kit.ARM[A]}, kit.opened(A))
                    continue
                B = "right" if A == "left" else "left"
                w_b, held_b, lead = hb
                pa_, pb_ = lead.get(A) or [], lead.get(B) or []
                if (pa_ or pb_) and str(job.get("peg_ho_sequential", "1")) != "0":   # (overlapped: 5.6-5.7 s against ~3 s, the padded waypoints stall the shared clock)   # A backs off, then B turns the pin down: two one-arm moves on their own
                    if pa_:                                                # clocks (the overlapped pair played at ~0.2x of the caps: ~6 s)
                        q = kit.move(q, {A: pa_}, {**kit.opened(A), **kit.closed(B, w_b)}, {B: (held_b @ T_box, (0.072, 0.054, 0.051))}, 0.3)
                    if pb_:
                        q = kit.move(q, {B: pb_}, {**kit.opened(A), **kit.closed(B, w_b)}, {B: (held_b @ T_box, (0.072, 0.054, 0.051))}, 0.3)
                elif pa_ or pb_:                                           # A backs off, B turns the pin down (overlapped, as for the sockets)
                    m_ = len(pa_) // 3
                    n_ = max(len(pa_), m_ + len(pb_), 1)
                    segs = {}
                    if pa_:
                        segs[A] = pa_ + [pa_[-1]] * (n_ - len(pa_))
                    if pb_:
                        segs[B] = [dict(q)] * m_ + pb_ + [pb_[-1]] * (n_ - m_ - len(pb_))
                    q = kit.move(q, segs, {**kit.opened(A), **kit.closed(B, w_b)}, {B: (held_b @ T_box, (0.072, 0.054, 0.051))},
                                 float(job.get("peg_ho_overlap_t", 0.3)))
                sure_up_ = (n not in TIP_AT and PEG_PRIOR.get(n) is not None and str(job.get("peg_ho_show", "0")) == "0"
                            and float(PEG_PRIOR[n][shape_mod.SHAPES.index(sh)]) >= 0.95)   # seen pin up by the wrist, CNN sure: shape and key side known, no show pose (~6 s)
                show_ho_ = ((sh in ("keyed", "d_flat", "dual") and str(job.get("peg_show_asym", "1")) != "0")   # key / flat / two pins: always shown (outline: the turn)
                            or ((sh in ("keyed", "d_flat") or n in TIP_AT) and not sure_up_))   # the key / flat side matters, or it was tipped over
                if show_ho_ and sh in ("square", "round") and pair_done_(sh):   # its look-alike is in already: the name cannot be wrong, no head check
                    out.append(f"   {n}: its look-alike ({'keyed' if sh == 'square' else 'd_flat'}) is in already: not shown to the head")
                    show_ho_ = False
                need_e = far_hand_(sh)
                if show_ho_ and need_e is not None and need_e != B and str(job.get("peg_cross_first", "1")) != "0":   # the taker goes to set it down for the other hand:
                    out.append(f"   {n}: the {sh} socket is the {'leftmost' if need_e == 'left' else 'rightmost'}: set down first, checked once by the {need_e} hand")   # checked there, once
                    show_ho_ = False
                merge_home_ = show_ho_ and str(job.get("peg_ho_merge_home", "1")) != "0"   # the giver goes home on the taker's move to the show pose (one move, not two)
                if not merge_home_:
                    q, _ = kit.go(q, {k: RB.WORK[k] for k in kit.ARM[A]}, kit.opened(A))
                if show_ho_:                                               # (its name carried by where it fell):
                    HOLD[n] = (B, held_b)                                  # shown to the head first (B holds it pin down, pin along its tool: the held net's view)
                    seen_, p_s = peg_from_head(B, n, show_solve(B, held_b, kit.q_now()), w_b, other_home=A if merge_home_ else None)
                    if merge_home_ and max(abs(kit.q_now()[k] - RB.WORK[k]) for k in kit.ARM[A]) > 0.05:   # the show move did not take it home (no show pose): home now
                        q, _ = kit.go(q, {k: RB.WORK[k] for k in kit.ARM[A]}, kit.opened(A))
                    if seen_ is not None and seen_ != sh and p_s >= 0.9:  # the held view, sure and close up, wins over the name it had
                        m_ = f"{seen_}_peg"
                        out.append(f"   {n}: the head scan said {sh}, the held view says {seen_} ({p_s:.2f}): it is the {seen_} peg")
                        if m_ in EST:
                            EST[n], EST[m_] = EST[m_], EST[n]
                            PEG_REST[n], PEG_REST[m_] = PEG_REST.get(m_), PEG_REST.get(n)
                        mv_client.rename({n: m_, m_: n})
                        HOLD[m_] = HOLD.pop(n)
                        if n in PEG_SIDE:
                            PEG_SIDE[m_] = PEG_SIDE.pop(n)
                        if n in PEG_TURN_SEEN:
                            PEG_TURN_SEEN.discard(n)
                            PEG_TURN_SEEN.add(m_)
                        if n in SHOW_BACK:
                            SHOW_BACK[m_] = SHOW_BACK.pop(n)
                        n, sh = m_, seen_
                        if sh not in empty_():                             # its socket is not in the bin (or already full): not put in
                            out.append(f"   {n}: no empty {sh} socket in the bin -> set down on the table (not put in)")
                            T_w_ = ik.ee_pose(B, kit.q_now()) @ HOLD[n][1]
                            x_d = T_w_[:3, 0] - T_w_[2, 0] * np.array([0, 0, 1.0])
                            x_d /= np.linalg.norm(x_d)
                            T_dn = np.eye(4)
                            T_dn[:3, :3] = np.column_stack([x_d, np.cross([0, 0, -1.0], x_d), [0, 0, -1.0]])
                            T_dn[:3, 3] = [T_up0_[0, 3], T_up0_[1, 3], TABLE + 0.051]   # pin down where it stood
                            set_back(B, n, w_b, HOLD[n][1], T_dn)
                            HOLD.pop(n, None)
                            q, _ = kit.go(q, {k: RB.WORK[k] for k in kit.ARM[B]}, kit.opened(B))
                            continue
                    elif seen_ is not None and seen_ != sh:
                        out.append(f"   {n}: the head scan said {sh}, the held view says {seen_} ({p_s:.2f}, unsure): kept as {sh}")
                    held_b = HOLD[n][1]
                need_ = far_hand_(sh)
                cross_ = need_ is not None and need_ != B
                if cross_:                                             # handed the other way round (the near hand could not pick it): the taker is on the far side of an
                    out.append(f"   {n}: the {sh} socket is the {'leftmost' if need_ == 'left' else 'rightmost'} in the bin but the {B} hand holds it: "
                               f"set down pin down, taken up again by the {need_} hand")   # outermost socket: never leaned across, set down for that side's hand
                    HOLD[n] = (B, held_b)
                    ok_ = relay_insert(B, n, sh, w_b)
                else:
                    ok_ = insert_held(B, n, sh, held_b, w_b, (held_b @ T_box, (0.072, 0.054, 0.051)))
                if (ok_ is False or isinstance(ok_, tuple)) and not cross_ and n in HOLD:   # the taker does not reach that socket (or that turn): set down pin down, the other hand puts it in
                    ok_ = relay_insert(B, n, sh, w_b, ok_[1] if isinstance(ok_, tuple) else None)
                if ok_ == "in":
                    done_.append(n)
                    CONSUMED.add(n.rsplit("_", 1)[0])
            GRIP = grasp.WIDTH["peg"]["y"]                                 # the back grasp closes on the 54 mm pair
            kit.obstacles([])
            kit.note = "pegs: both hands home"
            if str(job.get("peg_skip_home_look", "0")) == "0":
                q, _ = kit.go(q, {k: RB.WORK[k] for k in HOME_KEYS}, {**kit.opened("left"), **kit.opened("right")})
            def use_p(n_):                                                 # CNN probability that this pin-down peg belongs to an empty bin socket
                pr_ = PEG_PRIOR.get(n_)
                return 1.0 if pr_ is None else float(sum(pr_[shape_mod.SHAPES.index(sh_e)] for sh_e in empty_()))
            def ease_(d_n):                                                # shape ease, plus the back (Top) row: the hand stops ~30-50 mm short over it in every run so far
                if PEG_PRIOR.get(d_n) is None:
                    return 1
                sh_e = shape_mod.SHAPES[int(np.argmax(PEG_PRIOR[d_n]))]
                far_ = f"{sh_e}_socket" in EST and EST[f"{sh_e}_socket"][0, 3] > 0.72
                return SHAPE_EASE.get(sh_e, 1) + (3 if far_ else 0)
            downs.sort(key=lambda d_n: (-round(use_p(d_n), 1), ease_(d_n)))
            i_d = -1
            while i_d + 1 < len(downs):                                    # 2. only while bin sockets are still empty: the most likely useful one first, looked at from below before it goes in
                i_d += 1
                downs[i_d:] = sorted(downs[i_d:], key=lambda d_n: (-round(use_p(d_n), 1), ease_(d_n)))
                n = downs[i_d]
                if not empty_() or over_budget(float(job.get("peg_down_cost", 15)), n):
                    break
                pr_n = PEG_PRIOR.get(n)
                recheck_ = False
                if pr_n is not None and (use_p(n) < 0.05 or (pass_ == 0 and use_p(n) < 0.1)):   # the CNN is sure its socket is not waiting: not picked
                    if FRONT_RECHECK[0] and not BACK_FREE[0] and any(not back_row_(e_) for e_ in empty_()):
                        recheck_ = True                                # (the front row stalled: picked all the same, its shape read by the head)
                        out.append(f"   {n}: CNN says {shape_mod.SHAPES[int(np.argmax(pr_n))]} ({float(pr_n.max()):.2f}), but the front row stalled: picked and shown to the head")
                    else:
                        out.append(f"   {n}: CNN says {shape_mod.SHAPES[int(np.argmax(pr_n))]} ({float(pr_n.max()):.2f}); no empty socket for it -> not picked")
                        continue
                guess_ = shape_mod.SHAPES[int(np.argmax(pr_n))] if pr_n is not None else None
                sh_plan_ = guess_ if guess_ in empty_() and float(pr_n.max()) >= 0.5 else empty_()[0]
                if recheck_:
                    sh_plan_ = next((e_ for e_ in empty_() if not back_row_(e_)), empty_()[0])
                    guess_ = None
                if (back_row_(sh_plan_) and any(not back_row_(e_) for e_ in empty_()) and not BACK_FREE[0]
                        and str(job.get("peg_front_first", "1")) != "0" and not back_ok_(sh_plan_)):  # the back row waits while a front-row socket is still empty
                    out.append(f"   {n}: (CNN {guess_}) its socket is in the back row and a front-row socket is still empty: later")
                    BACK_HELD[0] = True
                    continue
                out.append(f"   {n}: picked next (CNN {guess_} {float(pr_n.max()) if pr_n is not None else 0:.2f}, p(socket waiting) {use_p(n):.2f}); pick planned for the {sh_plan_} socket")
                T0_ = EST[n].copy()
                trust_ = (str(job.get("peg_trust_cnn", "1")) != "0" and pr_n is not None and float(pr_n.max()) >= 0.95 and guess_ in empty_())
                if not trust_ and pr_n is not None and guess_ in ("square", "round") and guess_ in empty_() and pair_done_(guess_):
                    trust_ = True                                      # its look-alike is in already: not shown to the head
                    out.append(f"   {n}: CNN {guess_} {float(pr_n.max()):.2f}; its look-alike ({'keyed' if guess_ == 'square' else 'd_flat'}) is in already: not shown to the head")
                r_ = None
                need_ = far_hand_(sh_plan_)
                if need_ is not None:                                  # its socket is the outermost one on that side of the bin: that side's hand picks it (the other reaches it only leaning)
                    out.append(f"   {n}: the {sh_plan_} socket is the {'leftmost' if need_ == 'left' else 'rightmost'} in the bin: the {need_} hand picks it")
                    r_ = pick_peg_back(n, sh_plan_, check_insp=not trust_, require_socket=trust_, all_turns=pass_ == 0, only=need_)
                if r_ is None:
                    r_ = pick_peg_back(n, sh_plan_, check_insp=not trust_, require_socket=trust_, all_turns=pass_ == 0)   # second pass: one reachable turn is enough (a 50/50 try beats none)
                if r_ is None:
                    continue
                need_d = far_hand_(guess_) if (pr_n is not None and guess_ in empty_()) else None
                if need_d is not None and need_d != r_[0] and str(job.get("peg_cross_first", "1")) != "0":   # the wrong hand for an outermost socket: no check here; set down at once,
                    s_, p_ = r_[0], r_[1]                                  # the socket's own hand picks it and checks it (once) before it goes in
                    pre_ = None
                    seen_, pb_ = guess_, float(pr_n.max())
                    out.append(f"   {n}: CNN {guess_} {pb_:.2f}, its socket the {'leftmost' if need_d == 'left' else 'rightmost'}: set down first, checked once by the {need_d} hand")
                elif trust_ and guess_ in ("keyed", "d_flat", "dual") and str(job.get("peg_show_asym", "1")) != "0":   # key / flat / two pins: always shown to the head
                    s_, p_ = r_[0], r_[1]                                  # (the outline fit there finds its place in the hand and the turn)
                    out.append(f"   {n}: CNN {guess_} {float(pr_n.max()):.2f}: shown to the head all the same (outline fit)")
                    seen_, pb_ = peg_from_head(s_, n, None)
                    if seen_ is None:
                        seen_, pb_ = guess_, float(pr_n.max())
                elif trust_:                                               # the fused multi-view CNN is sure: no show pose; the hold is fitted on the head stereo at the hover over the socket
                    s_, p_ = r_
                    pre_ = None
                    seen_, pb_ = guess_, float(pr_n.max())
                    out.append(f"   {n}: CNN {guess_} {pb_:.2f}: not shown to the head; its place in the hand is fitted over the socket")
                else:
                    s_, p_, pre_ = r_
                    seen_, pb_ = peg_from_head(s_, n, pre_)                # shown to the head camera; five classes, no candidate list
                if seen_ is None or seen_ not in empty_():                 # not known, or a shape the bin does not hold: never put in, back where it lay
                    why_ = "not recognised" if seen_ is None else f"{seen_}: no empty {seen_} socket in the bin"
                    out.append(f"   {n}: {why_} -> set down on the table (not put in)")
                    set_back(s_, n, GRIP, HOLD[n][1], T0_)
                    HOLD.pop(n, None)
                    q, _ = kit.go(q, {k: RB.WORK[k] for k in kit.ARM[s_]}, kit.opened(s_))
                    continue
                m_ = f"{seen_}_peg"
                if m_ != n:                                                # the label follows what was seen (the pegs still to come keep pointing at their own estimate)
                    if m_ in EST:
                        EST[n], EST[m_] = EST[m_], EST[n]
                        PEG_REST[n], PEG_REST[m_] = PEG_REST.get(m_), PEG_REST.get(n)
                        pa_, pb_ = PEG_PRIOR.pop(n, None), PEG_PRIOR.pop(m_, None)
                        if pb_ is not None:
                            PEG_PRIOR[n] = pb_
                        if pa_ is not None:
                            PEG_PRIOR[m_] = pa_
                        downs[i_d + 1:] = [n if d_n == m_ else d_n for d_n in downs[i_d + 1:]]
                        if m_ in PEG_UNKNOWN:
                            PEG_UNKNOWN.discard(m_)
                            PEG_UNKNOWN.add(n)
                    mv_client.rename({n: m_, m_: n})
                    HOLD[m_] = HOLD.pop(n)
                    if n in PEG_SIDE:
                        PEG_SIDE[m_] = PEG_SIDE.pop(n)
                    if n in PEG_TURN_SEEN:
                        PEG_TURN_SEEN.discard(n)
                        PEG_TURN_SEEN.add(m_)
                    if n in SHOW_BACK:
                        SHOW_BACK[m_] = SHOW_BACK.pop(n)
                    n = m_
                PEG_UNKNOWN.discard(n)
                need_ = far_hand_(seen_)
                regrasp_ = need_ is not None and s_ != need_
                if regrasp_:                                           # the other hand holds the outermost socket's peg: set down, that side's hand picks it again and puts it in
                    out.append(f"   {n}: in the {s_} hand for the {'leftmost' if need_ == 'left' else 'rightmost'} ({seen_}) socket: set down, taken up again by the {need_} hand")
                    ok_ = relay_insert(s_, n, seen_, GRIP)
                else:
                    ok_ = insert_held(s_, n, seen_, HOLD[n][1], GRIP, p_[3])
                if (ok_ is False or isinstance(ok_, tuple)) and not regrasp_ and n in HOLD:   # this hand does not reach that socket (or that turn): through the other hand
                    ok_ = relay_insert(s_, n, seen_, GRIP, ok_[1] if isinstance(ok_, tuple) else None)
                if ok_ == "in":
                    done_.append(n)
                    CONSUMED.add(n.rsplit("_", 1)[0])
        bench.advance(120)
        seat = skills.SOCKET_DEPTH + skills.PLATE
        res_ = []
        for m in [m for m in kit.PARTS if m.endswith("_socket") and GT(m)[2, 2] > 0.95 and GT(m)[0, 3] > 0.6]:   # each socket in the bin: is any peg seated in it?
            ok_m = any(abs((inv(GT(m)) @ GT(pg))[2, 3] - seat) < 0.003 and (inv(GT(m)) @ GT(pg))[2, 2] < -0.99
                       and np.linalg.norm((inv(GT(m)) @ GT(pg))[:2, 3]) < 0.006 for pg in kit.PARTS if pg.endswith("_peg"))
            pg_ = min((pg for pg in kit.PARTS if pg.endswith("_peg")), key=lambda pg: np.linalg.norm((inv(GT(m)) @ GT(pg))[:2, 3]))
            rl_ = inv(GT(m)) @ GT(pg_)
            res_.append(f"{m.rsplit('_', 1)[0]} {'SEATED' if ok_m else '-'} (nearest {pg_.rsplit('_', 1)[0]}: {rl_[2, 3] * 1000:.1f} mm up, seated {seat * 1000:.0f}, "
                        f"axis {rl_[2, 2]:+.2f}, off {np.linalg.norm(rl_[:2, 3]) * 1000:.1f} mm)")
        out.append(f"   PEG TRUTH (log only): {', '.join(res_)}; done {done_}; peg phase {time.time() - t_p:.0f} s wall")
        tick_report('pegs')

    slots_all = [tuple(v) for v in skills.SLOTS.values()]
    real = [m for m in kit.PARTS if m.endswith("_socket") and GT(m)[2, 2] > 0.95
            and any(np.linalg.norm(GT(m)[:2,3]-sl)<.015 and bin_slots.aligned(GT(m),sl) for sl in slots_all)]
    st = []
    for k_, (sx, sy) in skills.SLOTS.items():
        m_, Tt, dd = match_gt(np.array([sx, sy]))
        st.append(f"{k_}=" + ("EMPTY" if dd > 25 else f"{m_.rsplit('_', 1)[0]}({dd:.1f}mm,{'up' if Tt[2, 2] > 0.95 else 'DOWN!' if Tt[2, 2] < -0.9 else 'SIDE!'}{'' if bin_slots.aligned(Tt,(sx,sy)) else ',WRONG YAW!'})"))
    out.append(f"   TRUTH (evaluation only, names ignored): {len(real)} sockets upright in a bin slot; slots: " + " ".join(st))
    out.append("   PEGS (truth, log only): " + ", ".join(f"{m.rsplit('_', 1)[0]} pin {'up' if GT(m)[2, 2] > 0.9 else 'DOWN' if GT(m)[2, 2] < -0.9 else 'side'} at {np.round(GT(m)[:2, 3], 3)}"
                                                for m in kit.PARTS if m.endswith("_peg")))
    out.append("   " + kit.wait_report())
    tick_report('sockets')
    out.append(f"SOCKETS IN BIN {len(in_bin)}/{GOAL}: {in_bin}; robot time {(bench.ticks - t0) / 120:.1f} s, wall {time.time() - wall0:.0f} s; "
               f"blocked {len(kit.blocked)}, cuRobo {len(kit.cu_ms)} paths")
    kit.note = f"sockets in the bin: {len(in_bin)}"
    rviz_live.snapshot(bench, note=kit.note)
    ik.REMOTE_SOLVER = None       # acceleration is scoped to the socket phase
    actuator_scope.close()       # preserve existing peg/calibration timing
    kit.socket_phase = False      # peg caps change; limit-based timing remains enabled
    if head_watch is not None:
        head_watch.head_fs_iters = 32  # peg phase keeps the previous depth precision
    if camera_budget is not None:
        camera_budget.restore()  # wrist bin/peg scans use fresh images as before
    if kit.head_gaze is not None:
        measured=kit.q_now()
        q.update({n:measured[n] for n in ('head_0','head_1')})
        kit.head_gaze.close()
        out.append('HEAD GAZE finished: '+json.dumps(kit.head_gaze.status))
        kit.head_gaze=None
    if halted and in_bin and str(job.get("socket_drop_last", "1")) != "0":   # stopped holding a socket: let go of it over a free spot, the pegs go on for the sockets in
        for n_h, (s_h, _) in [(m_, v_) for m_, v_ in HOLD.items() if m_.endswith("_socket")]:
            if drop_last(s_h, n_h, float(job.get("drop_last_width", 0.066))):
                retries.blocked.add(n_h)
        if not any(m_.endswith("_socket") for m_ in HOLD):
            halted = False
    partial_ = bool(in_bin) and str(job.get("peg_partial", "1")) != "0"  # the socket phase ran out of options short of the goal: pegs for the sockets that are in
    if int(job.get("pegs", 1)) and (len(in_bin) >= GOAL or side_only_finish or partial_) and not halted:
        if len(in_bin) < GOAL and not side_only_finish:
            out.append(f"SOCKET PHASE -> PEGS: {len(in_bin)}/{GOAL} sockets in the bin, no socket option left; pegs for those")
        peg_phase()
    out.append(f"TOTAL (sockets + pegs): robot time {(bench.ticks - t0) / 120:.1f} s, wall {time.time() - wall0:.0f} s")
    return "\n".join(out)
