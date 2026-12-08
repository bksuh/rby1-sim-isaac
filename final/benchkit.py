"""Shared helpers for bench scripts (the dev server's bench): joint driving with sag compensation, settling, spline playback with RViz path ribbons,
planner calls that keep the simulator stepping, cuRobo free-space moves, obstacles from the parts' poses. One Kit per bench run."""
import pathlib
from contextlib import contextmanager
import threading
import time

import numpy as np
from scipy.spatial.transform import Rotation
import motion_profile as profile
import job_control


ABORT = pathlib.Path(__file__).with_name(".abort")   # touch this file to stop the running bench job at its next step


class Kit:
    VMAX = profile.ARM_V
    def __init__(self, bench, out):
        import ik
        import robot as RB
        import rviz_live
        from layout import PARTS
        self.bench, self.out, self.ik, self.RB, self.rviz, self.PARTS = bench, out, ik, RB, rviz_live, PARTS
        self.names = list(bench.names)
        self.comp = {}
        self.LOOP = [n for n in self.names if n.startswith(("torso", "left_arm", "right_arm"))]
        self.ARM = {s: [n for n in self.names if n.startswith(s + "_arm")] for s in ("left", "right")}
        self.note = ""
        self.cu_ms, self.blocked = [], []
        self.waited = {}                                               # seconds the robot stood waiting for a computation, per step (kit.note)
        self.compute_calls = {}
        import curobo_client
        self.scene_counts_start = curobo_client.scene_counts()
        self.loaded_sides = lambda: set()
        self.precision_sides = set()
        self.bin_exit_arms = set()
        self.socket_phase = False    # enabled by socketflow until the peg phase
        self.limit_based_timing = False  # omit caller duration floors; retain finite motion caps
        self.frame_hook = None
        self.head_gaze = None
        self._last_target = None
        ABORT.unlink(missing_ok=True)

    def check(self):
        try:
            job_control.check(self.note,getattr(self.bench,'ticks',None))
        except job_control.JobCancelled:
            self.bench.arm.set_joint_position_targets(self.bench.arm.get_joint_positions())
            raise
        if ABORT.exists():
            ABORT.unlink(missing_ok=True)
            raise RuntimeError("aborted (.abort)")

    def snapshot(self):
        hook = getattr(self, 'frame_hook', None)
        if hook is not None:
            hook(self.bench)
        self.rviz.snapshot(self.bench, note=self.note)

    # ---- basics
    def opened(self, side):
        a, b = self.RB.FINGERS[side]
        return {a: -0.049, b: 0.049}  # Turbo's settled-open gap: 98 mm.

    def closed(self, side, width):
        a, b = self.RB.FINGERS[side]
        return {a: -(width / 2 - 0.015), b: width / 2 - 0.015}

    # Encoder offsets estimated by calibration_mv are removed here, once: everything above this
    # boundary (IK, FK, held parts, cuRobo, camera poses from kit joints) works in corrected joints.
    # Code that reads the articulation directly (stereo_view, head_observer) gets raw encoder
    # values and corrects them itself through calibration_mv.camera_frames.
    @staticmethod
    def _bias():
        import calibration_mv
        return calibration_mv.BIAS

    def q_now(self):
        b = self._bias()
        return {n: float(v) - b.get(n, 0.0) for n, v in zip(self.names, self.bench.arm.get_joint_positions()[0])}

    def true_T(self, n):
        return np.array(self.rviz.truth([n])[n])

    def _target(self, qq):
        self._last_target = dict(qq)
        gaze = getattr(self,'head_gaze',None)
        if gaze is not None:
            qq = {**qq,**gaze.command(self.q_now,self.bench.world.current_time)}
        b = self._bias()
        target = np.array([qq.get(n, self.bench.home[i]) + self.comp.get(n, 0.0) + b.get(n, 0.0) for i, n in enumerate(self.names)],np.float32)
        self.bench.arm.set_joint_position_targets(target[None])
        trace = getattr(self,'finger_trace',None)
        if trace is not None:
            trace.command(target)

    def drive(self, q_from, q_to, ticks, learn=0.0, ease=True):
        trace = getattr(self,'finger_trace',None)
        if trace is not None and any('finger' in n and abs(v-q_from.get(n,v))>1e-8 for n,v in q_to.items()):
            with trace.window(q_to):
                return self._drive(q_from,q_to,ticks,learn,ease)
        return self._drive(q_from,q_to,ticks,learn,ease)

    def _drive(self, q_from, q_to, ticks, learn=0.0, ease=True):
        changed = [n for n in q_to if abs(q_to[n]-q_from.get(n, q_to[n])) > 1e-8]
        fingers_only = bool(changed) and all('finger' in n for n in changed)
        if (getattr(self,'socket_phase',False) or getattr(self,'limit_based_timing',False)) and changed and not fingers_only:
            ticks = 1  # arm/head motion is timed by its finite limits, not a caller's arbitrary tick floor
        moving_fingers = []
        if fingers_only:
            measured = self.q_now()
            q_from = {**q_from, **{n: measured[n] for n in changed}}
            seconds = 0.
            for side, pair in self.RB.FINGERS.items():
                if not any(n in changed for n in pair):
                    continue
                before = sum(abs(q_from[n]) for n in pair)
                after = sum(abs(q_to[n]) for n in pair)
                opening = after > before
                seconds = max(seconds, .15 if opening else .22, abs(after-before)/profile.GAP_RATE)
                moving_fingers.append((pair, opening, after))
            ticks = max(ticks, int(np.ceil(seconds*120)))
        if changed:
            v, a = self.motion_limits()
            points = [[q_from.get(n, q_to[n]) for n in changed], [q_to[n] for n in changed]]
            ticks = max(ticks, int(np.ceil(profile.duration(points, changed, v, a)*120)))
        stationary_learning = bool(learn and getattr(self,'socket_phase',False) and not changed)
        before_hold = self.q_now() if stationary_learning else None
        for k in range(1, ticks + 1):
            u = profile.smooth(k / ticks) if ease else k / ticks
            self._target({n: q_from.get(n, 0.0) + u * (q_to.get(n, q_from.get(n, 0.0)) - q_from.get(n, 0.0)) for n in set(q_from) | set(q_to)})
            self.bench.advance(1)
            self.check()
            if k % 8 == 0 or k == ticks:
                self.bench.world.render()
                self.snapshot()
        # Match Turbo's measured settling check; a timed command alone does not
        # mean the physically speed-limited jaws have released/grasped the part.
        for pair, opening, gap_target in moving_fingers:
            previous = sum(abs(self.q_now()[n]) for n in pair)
            calm = 0
            for _ in range(int((.9 if opening else .45)*30)):
                if opening and previous >= gap_target-.006:
                    break
                self.bench.advance(4)
                self.check()
                now = sum(abs(self.q_now()[n]) for n in pair)
                calm = calm+1 if abs(now-previous) < (.0004 if opening else .0005) else 0
                if calm >= (4 if opening else 3):
                    break
                previous = now
        qm = self.q_now()
        if learn and getattr(self,'socket_phase',False):
            import sag_compensation
            changes, skipped = sag_compensation.update(self.comp,q_to,before_hold,qm,self.LOOP,ticks/120,learn)
            self.comp.update(changes)
            if skipped and hasattr(self,'out'):
                self.out.append('SOCKET COMP SKIP ['+self.note+']: '+', '.join(
                    f'{n} error {np.degrees(e):+.1f} deg ({why})' for n,e,why in skipped))
        else:
            for n in self.LOOP:
                if learn and n in q_to:
                    self.comp[n] = float(np.clip(self.comp.get(n, 0.0) + learn * (q_to[n] - qm[n]), -0.15, 0.15))
        return dict(q_to)

    def settle(self, q, rounds=12, tol=np.radians(0.04)):
        for _ in range(rounds):
            self.drive(q, q, 30, learn=0.5)
            if max(abs(q[n] - self.q_now()[n]) for n in self.LOOP if n in q) < tol:
                break

    def arrive(self, q, sides, tol=0.003, rounds=8, learn=0.5):
        gap = 0.0
        for _ in range(rounds):
            qm = self.q_now()
            gap = max(np.linalg.norm(self.ik.ee_pose(s, qm)[:3, 3] - self.ik.ee_pose(s, q)[:3, 3]) for s in sides)
            if gap < tol:
                break
            self.drive(q, q, 15, learn=learn)
        return gap

    def wait(self, fn, *args):
        """Run fn(*args) in a thread while the simulator keeps stepping (the robot holds its targets)."""
        box = {}

        def work():
            try:
                box["r"] = fn(*args)
            except Exception as e:                                     # noqa: BLE001
                box["e"] = e
        th = threading.Thread(target=work, daemon=True)
        t_wait = time.time()
        th.start()
        k = 0
        t_r = time.time()
        try:
            while th.is_alive():
                self.check()
                gaze=getattr(self,'head_gaze',None)
                if gaze is not None and gaze.enabled and not gaze.suspended and self._last_target is not None:
                    self._target(self._last_target)  # head keeps tracking while existing RPCs run; arm targets stay held
                self.bench.advance(1)
                k += 1
                if th.is_alive() and time.time() - t_r > 0.1:          # short RPCs need no render; keep long waits live
                    self.bench.world.render()
                    hook = getattr(self, 'frame_hook', None)
                    if hook is not None:
                        hook(self.bench)
                    t_r = time.time()
        except job_control.JobCancelled:
            # Stop physics, then drain this RPC before another job reloads
            # the shared perception/planning clients.
            th.join()
            raise
        key = (self.note or "?").split(":")[0] + ":" + ((self.note or "?").split(":")[1].split(" on ")[0].split(" to ")[0] if ":" in (self.note or "") else "")
        elapsed = time.time()-t_wait
        self.waited[key] = self.waited.get(key, 0.0) + elapsed
        self.record_compute('wait:'+getattr(fn,'__module__','')+'.'+getattr(fn,'__qualname__',str(fn)),elapsed)
        self.check()
        if "e" in box:
            raise box["e"]
        return box.get("r")

    def solve_ik(self, side, target, q, **kwargs):
        """Use the planner's native FK/Jacobian without rendering for each IK."""
        import motion_client
        started = time.perf_counter()
        try:
            return motion_client.call('solve_ik', side, target, q, **kwargs)
        finally:
            elapsed = time.perf_counter()-started
            key = (self.note or '?').split(':')[0] + ': IK'
            self.waited[key] = self.waited.get(key, 0.)+elapsed
            self.record_compute('motion:solve_ik', elapsed)

    def wait_report(self, top=8):
        """Where the robot stood waiting for computations (IK, checks, planning, stereo), biggest first."""
        tot = sum(self.waited.values())
        items = sorted(self.waited.items(), key=lambda kv: -kv[1])[:top]
        return f"waiting for computations {tot:.1f} s: " + ", ".join(f"{k.strip()} {v:.1f}" for k, v in items)

    def record_compute(self, name, elapsed):
        row = self.compute_calls.setdefault(name,{'calls':0,'seconds':0.,'max_s':0.})
        row['calls'] += 1
        row['seconds'] += elapsed
        row['max_s'] = max(row['max_s'],elapsed)
        if not hasattr(self,'compute_phases'):
            self.compute_phases = {}
        phase = self.compute_phases.setdefault(self.note or '?',{'calls':0,'seconds':0.})
        phase['calls'] += 1
        phase['seconds'] += elapsed

    def save_compute_profile(self):
        path = getattr(self.out,'path',None)
        if path is not None:
            job_control.atomic_json(path.with_name('compute_profile.json'),{
                'scope':'Blocking service calls only; background inference and direct Python IK are not included',
                'total_s':sum(r['seconds'] for r in self.compute_calls.values()),
                'scene_cache':getattr(self,'scene_cache',{'requests':0,'reused':0}),
                'deferred_scene':{k:v-getattr(self,'scene_counts_start',{}).get(k,0)
                                  for k,v in __import__('curobo_client').scene_counts().items()},
                'phases':getattr(self,'compute_phases',{}),
                'calls':dict(sorted(self.compute_calls.items(),key=lambda row:-row[1]['seconds']))})

    def plan(self, fn, *args):
        """A call to the motion server (IK, checks, straight lines: milliseconds): called directly, not through wait()'s thread + stepping + rendering."""
        import motion_client
        t_ = time.time()
        r = motion_client.call(fn, *args)
        key = (self.note or "?").split(":")[0] + ": planning"
        elapsed = time.time()-t_
        self.waited[key] = self.waited.get(key, 0.0) + elapsed
        self.record_compute('motion:'+fn,elapsed)
        return r

    # ---- motion
    @contextmanager
    def normal_handover(self):
        previous = getattr(self,'_handover_normal_speed',False)
        self._handover_normal_speed = True
        try:
            yield
        finally:
            self._handover_normal_speed = previous

    def motion_limits(self, held=None):
        if self.precision_sides:
            return profile.INSERT_V, profile.INSERT_A
        if getattr(self, 'socket_slow', False):                       # a socket on its wide pair: the loaded caps (it slid out at the socket-phase caps)
            return profile.LOAD_V, profile.LOAD_A
        if getattr(self,'socket_phase',False) or getattr(self,'_handover_normal_speed',False):
            return profile.ARM_V, profile.ARM_A
        if held or self.loaded_sides():
            return profile.LOAD_V, profile.LOAD_A
        return profile.ARM_V, profile.ARM_A

    def _trajectory(self, q, segs, held=None, tmin=0., check=True, phase_breaks=(), normal_phases=()):
        try:
            return self._trajectory_(q, segs, held, tmin, check, phase_breaks, normal_phases)
        except RuntimeError as e:                                      # the planner could not retime a spline within the caps: no path (callers fall back), not a crash
            if 'Cannot retime' not in str(e):
                raise
            if hasattr(self, 'out'):
                self.out.append(f'   (no trajectory: the planner could not retime the spline within the caps) [{self.note}]')
            return None

    def _trajectory_(self, q, segs, held=None, tmin=0., check=True, phase_breaks=(), normal_phases=()):
        v, a = self.motion_limits(held)
        if getattr(self,'limit_based_timing',False):
            tmin = 0.
        if getattr(self,'socket_phase',False):
            return self.plan('trajectory',q,segs,held,v,1/60,0.,check,a,phase_breaks,normal_phases,True)
        if getattr(self,'peg_clock',False):
            # Peg phase: the same smooth clocks as sockets (uniform vs arc length on the
            # unchanged curve, shorter valid one). The uniform-only clock let one uneven
            # IK step slow a whole 2 rad carry to ~100 s.
            return self.plan('trajectory',q,segs,held,v,1/60,tmin,check,a,phase_breaks,normal_phases,True)
        if normal_phases:
            return self.plan('trajectory',q,segs,held,v,1/60,tmin,check,a,phase_breaks,normal_phases)
        if phase_breaks:
            return self.plan('trajectory',q,segs,held,v,1/60,tmin,check,a,phase_breaks)
        return self.plan('trajectory', q, segs, held, v, 1/60, tmin, check, a)

    def play(self, q, samples, extra, normal_speed=False):
        trace = getattr(self,'finger_trace',None)
        if trace is not None and any('finger' in n and abs(v-q.get(n,v))>1e-8 for n,v in extra.items()):
            with trace.window(extra):
                return self._play(q,samples,extra,normal_speed)
        return self._play(q,samples,extra,normal_speed)

    def _peg_retime(self, q, prepared, v, a):
        """The same path on minimum-jerk clocks over its cap-normalised arc length (peg phase), one clock per straight
        piece: split where the direction turns (> ~20 deg) or only other joints move (a corner gets a stop, as in the
        plan). The planner's uniform clock runs at constant speed with a velocity step at each end, which the
        acceleration cap holds to ~0.2x of the velocity caps. None if that is not shorter."""
        names = sorted(set().union(*(s_.keys() for s_ in prepared)))
        P = np.array([[q.get(n, prepared[0].get(n, 0.0)) for n in names]] + [[s_.get(n, q.get(n, 0.0)) for n in names] for s_ in prepared])
        vv, _ = profile.limits(names, v, a)
        D = np.diff(P, axis=0) / vv
        step = np.max(np.abs(D), axis=1)
        moving = step > 1e-7
        cut = [0]
        prev = None
        for i in range(len(D)):
            if not moving[i]:
                continue
            u_ = D[i] / np.linalg.norm(D[i])
            if prev is not None and float(u_ @ prev) < 0.94:
                cut.append(i)
            prev = u_
        cut.append(len(D))
        rows = []
        for i0, i1 in zip(cut, cut[1:]):
            seg = P[i0:i1 + 1]
            L = np.concatenate([[0.0], np.cumsum(step[i0:i1])])
            if L[-1] < 1e-7:
                continue
            T = profile.duration(seg, names, v, a)
            N = max(1, int(np.ceil(T * 60)))
            keep = np.r_[True, np.diff(L) > 1e-12]
            Lk, Pk = L[keep], seg[keep]
            u = profile.smooth(np.arange(1, N + 1) / N) * Lk[-1]
            rows.append(np.column_stack([np.interp(u, Lk, Pk[:, j]) for j in range(len(names))]))
        if not rows:
            return None
        R_ = np.vstack(rows)
        if len(R_) >= 0.9 * len(prepared):
            return None
        return [dict(zip(names, r_)) for r_ in R_]

    def _play(self, q, samples, extra, normal_speed=False):
        if not samples:
            return q
        planned_seconds = len(samples)/60
        prepared = []
        for i, sample in enumerate(samples):
            u = profile.smooth((i+1)/len(samples))
            commands = {n: q.get(n, value)+u*(value-q.get(n, value)) if 'finger' in n else value for n, value in extra.items()}
            prepared.append({**sample, **commands})
        v, a = (profile.ARM_V,profile.ARM_A) if normal_speed else self.motion_limits()
        if getattr(self,'peg_compress',False) and not getattr(self,'socket_phase',False) and len(prepared) > 30:
            # Peg phase: a path whose busiest joint never gets past a fraction of its caps (some
            # planner clocks give ~0.2x) is played on a uniformly compressed clock; limit_samples
            # below still slows it wherever a velocity / acceleration cap would be exceeded.
            names_c = sorted(n for n in set().union(*(s.keys() for s in prepared)) if '_arm_' in n or n.startswith('torso'))
            if names_c:
                P_c = np.array([[q.get(n, prepared[0].get(n, 0.0)) for n in names_c]] + [[s.get(n, q.get(n, 0.0)) for n in names_c] for s in prepared])
                vv_c, aa_c = profile.limits(names_c, v, a)
                r_v = float(np.max(np.abs(np.diff(P_c, axis=0)) * 60 / vv_c))
                r_a0 = float(np.max(np.abs(np.diff(P_c, 2, axis=0)) * 3600 / aa_c)) if len(P_c) > 2 else 0.0
                # The step from the present pose onto the path's first sample (a small offset between the
                # commanded and the planned start) reads as an acceleration spike near the cap and blocked
                # every compression; limit_samples below still eases that step.
                P_p = P_c[1:]
                r_a = float(np.max(np.abs(np.diff(P_p, 2, axis=0)) * 3600 / aa_c)) if len(P_p) > 2 else 0.0
                s_c = max(r_v / 0.85, np.sqrt(r_a / 0.85), 1e-3)
                self._last_sc = (round(r_v, 2), round(r_a, 2), round(r_a0, 2), len(prepared))
                rt_ = self._peg_retime(q, prepared, v, a) if str(getattr(self, 'peg_retime', '1')) != '0' and not self.precision_sides else None
                if rt_ is not None:
                    try:                                               # kept only if it still plays shorter once the caps are enforced
                        n_rt = len(profile.limit_samples(q, rt_, v=v, a=a))
                        n_or = len(profile.limit_samples(q, prepared, v=v, a=a))
                    except ValueError:
                        n_rt, n_or = 1, 0
                    self._last_sc = self._last_sc + (f'retimed {len(prepared)}->{len(rt_)}, limited {n_or}->{n_rt}',)
                    if n_rt >= n_or:
                        rt_ = None
                if rt_ is not None:
                    prepared = rt_
                elif s_c < 0.75:
                    n_new = max(2, int(np.ceil(len(prepared) * s_c)))
                    names_all = sorted(set().union(*(s.keys() for s in prepared)))
                    P_all = np.array([[s.get(n, q.get(n, 0.0)) for n in names_all] for s in prepared])
                    t_old = np.linspace(0, 1, len(prepared))
                    t_new = np.linspace(0, 1, n_new)
                    P_new = np.column_stack([np.interp(t_new, t_old, P_all[:, j]) for j in range(len(names_all))])
                    prepared = [dict(zip(names_all, row)) for row in P_new]
        samples = profile.limit_samples(q, prepared, v=v, a=a)
        play_start = time.perf_counter()
        tgt = dict(q)
        sides = [s for s in ("left", "right") if samples and any(k.startswith(s + "_arm") for k in samples[0])]
        self.rviz.write(paths={s: [self.ik.ee_pose(s, {**q, **smp})[:3, 3].round(4).tolist() for smp in samples[::3]] for s in sides}, progress=0)
        for i, smp in enumerate(samples):
            tgt = {**q, **smp}
            self._target(tgt)
            self.bench.advance(2)
            self.check()
            if i % 4 == 3 or i == len(samples) - 1:
                self.bench.world.render()
                hook = getattr(self, 'frame_hook', None)
                if hook is not None:
                    hook(self.bench)
            if i % 8 == 7:
                self.rviz.write(progress=i // 3)
                self.snapshot()
        self.rviz.write(paths={}, progress=0)
        if not getattr(self,'socket_phase',False) and hasattr(self,'out') and (len(samples) > max(90, 1.3*len(prepared)) or len(samples) > 240):
            # Diagnostic only: which joint forced a long or stretched peg-phase move.
            names_ = sorted(set().union(*(s.keys() for s in prepared)))
            P_ = np.array([[q.get(n, prepared[0].get(n, 0.0)) for n in names_]] + [[s.get(n, q.get(n, 0.0)) for n in names_] for s in prepared])
            vv_, _ = profile.limits(names_, v, a)
            ratio_ = np.max(np.abs(np.diff(P_, axis=0)) * 60 / vv_, axis=0)
            top_ = [f'{names_[j]} {ratio_[j]:.1f}x (first step {abs(P_[1, j]-P_[0, j]):.3f})' for j in np.argsort(-ratio_)[:3]]
            self.out.append(f'PEG PLAY [{self.note}]: caps {v:g}/{a:g}; planned {planned_seconds:.2f}s, played {len(samples)/60:.2f}s; fastest joints: {", ".join(top_)}; path {getattr(self, "_path_kind", "?")}; vel/acc ratio, samples {getattr(self, "_last_sc", None)}')
            self._last_sc = None
            self._path_kind = '?'

        if getattr(self,'socket_phase',False) and hasattr(self,'out'):
            self.out.append(f'SOCKET PLAY [{self.note}]: arm caps {v:g}/{a:g}; '
                            f'planned {planned_seconds:.3f}s, played {len(samples)/60:.3f}s, '
                            f'wall {time.perf_counter()-play_start:.3f}s')
        if getattr(self,'socket_phase',False):
            path=getattr(getattr(self,'out',None),'path',None)
            if path is not None:
                try:
                    import json
                    with path.with_name('motion_tracking.jsonl').open('a') as trace:
                        trace.write(json.dumps({'wall':time.time(),'phase':self.note,
                            'command':tgt,'measured':self.q_now(),'comp':dict(self.comp),
                            'ticks':self.bench.ticks})+'\n')
                except OSError:
                    pass
        return tgt

    def move(self, q, segs, extra, held=None, tmin=0.0, phase_breaks=(), normal_phases=()):
        """Waypoints {side: [q]} on one spline clock, collision checked; a part in the way blocks the motion (never driven into)."""
        segs = {s: w for s, w in segs.items() if w}
        if not segs:
            return q
        tr = self._trajectory(q, segs, held, tmin, phase_breaks=phase_breaks,normal_phases=normal_phases)
        if tr is not None:
            return self.play(q, tr, extra,normal_speed=bool(normal_phases))
        hit = self.plan("last_hit")
        if ("obst_" in hit or "held_" in hit) and not self.plan("get_tight"):   # inside a part's 15 mm margin: clear by 5 mm (no real touch)? then go
            self.plan("set_tight", True)
            tr = self._trajectory(q, segs, held, tmin, phase_breaks=phase_breaks,normal_phases=normal_phases)
            self.plan("set_tight", False)
            if tr is not None:
                self.out.append(f"   (inside the 15 mm margin of a part but clear by 5 mm: went on) [{self.note}]")
                return self.play(q, tr, extra,normal_speed=bool(normal_phases))
            hit = self.plan("last_hit")
        if "obst_" in hit or "held_" in hit:
            self.out.append(f"   BLOCKED [{self.note}]: {hit}")
            self.blocked.append(hit)
            return q
        return self.play(q, self._trajectory(q, segs, held, tmin, False, phase_breaks,normal_phases), extra,normal_speed=bool(normal_phases))

    def straight(self, q, side, A, B, extra, held=None, step=0.01, tmin=0.6):
        pth = self.plan("straight", side, q, A, B, step)
        if pth is None:
            self.out.append(f"   no straight path for the {side} hand")
            return q, False
        q2 = self.move(q, {side: pth}, extra, held, tmin)
        return q2, q2 is not q                                         # blocked: not done

    def slot_route(self, q, goal, held):
        """Socket transport: checked local path first, global planning on demand."""
        v,a = self.motion_limits(held)
        started = time.perf_counter()
        path = self.plan('slot_transport',q,goal,held,v,a)
        if path is None:
            hit = self.plan('last_hit')
            if ('obst_' in hit or 'held_' in hit) and not self.plan('get_tight'):
                self.plan('set_tight',True)
                try:
                    path = self.plan('slot_transport',q,goal,held,v,a)
                finally:
                    self.plan('set_tight',False)
        if path is not None:
            self.out.append(f'SLOT ROUTE local: full mesh/held-object check {(time.perf_counter()-started)*1000:.1f} ms; no GPU route search')
            return path
        self.out.append('SLOT ROUTE global fallback: '+self.plan('last_hit'))
        return self.route(q,goal)

    def route(self, q, goal):
        """A cuRobo joint path from q to joint values `goal` (both arms' waypoints, not played), or None. The planner is randomised: two tries."""
        import curobo_client
        r = self.wait(curobo_client.plan_js, q, goal)                   # one call (it makes several attempts itself)
        if r is None:
            v = self.wait(curobo_client.valid, [q, {**q, **goal}])
            hit = ("" if v and v[1] else f", our checker at the goal: {self.plan('hits', {**q, **goal})}") + ("" if v and v[0] else f", at the start: {self.plan('hits', q)}")
            self.out.append(f"   (cuRobo found no path [{self.note}]: start {'free' if v and v[0] else 'IN COLLISION'}, goal {'free' if v and v[1] else 'IN COLLISION'}{hit})")
            if v and not v[0]:
                self.out.append(f"      (cuRobo start collision with: {self.cu_why(q)})")
            self.out.append(f"      (cuRobo says: {({k: v_ for k, v_ in curobo_client.LAST.items() if k not in ('pos',)})}; goal {({k: round(float(v_), 2) for k, v_ in goal.items()})}; start {({k: round(float(q[k]), 2) for k in goal})})")
            return None
        names_, dt_, P, ms = r
        self.cu_ms.append(ms)
        # cuRobo's trajectory also carries its LOCKED joints (head, torso_0/4/5, fingers, wheels) at the
        # work.json values; copying those made the head/fingers jump on the first sample and the motion
        # limiter then stretched the whole path ~16x. Only the joints cuRobo plans are taken.
        planned = set(self.ARM["left"] + self.ARM["right"] + ["torso_1", "torso_2", "torso_3"])
        cols = [i for i, n in enumerate(names_) if n in planned]
        pick = lambda row: {names_[i]: float(row[i]) for i in cols}
        return [{**q, **pick(row)} for row in P[::max(1, len(P) // 60)]] + [{**q, **pick(P[-1])}]   # dense: the spline stays on the planned path

    def cu_why(self, q):
        """DEBUG: what cuRobo's start collision is with: 'self/table' (no parts), else the parts that each alone make it collide."""
        import curobo_client
        poses, ign = getattr(self, "_scene", ({}, []))
        curobo_client.scene({}, [])
        why = [] if curobo_client.valid([q])[0] else ["self/table"]
        if not why:
            for m, T in poses.items():
                if m in ign:
                    continue
                curobo_client.scene({m: T}, [])
                if not curobo_client.valid([q])[0]:
                    why.append(m)
        curobo_client.scene(poses, ign)
        return why

    def escape(self, q, up=0.06):
        """Both hands straight up `up` metres, played without the collision check (to get out of a part's margin)."""
        segs = {}
        for s in ("left", "right"):
            E = self.ik.ee_pose(s, q)
            E2 = E.copy()
            E2[2, 3] += up
            pth = self.plan("straight", s, q, E, E2, 0.01)
            if pth:
                segs[s] = pth
        if not segs:
            return q
        self.out.append("   (out of a part's margin: hands lifted)")
        return self.play(q, self._trajectory(q, segs, None, 0.4, False), {})

    def traj(self, q, goal):
        """cuRobo's own time-parameterised joint trajectory q -> goal resampled at the play rate (1/60 s), or None. Two tries (the planner is randomised)."""
        import curobo_client
        r = self.wait(curobo_client.plan_js, q, goal)
        if r is None:
            v = self.wait(curobo_client.valid, [q, {**q, **goal}])
            hit = ("" if v and v[1] else f", our checker at the goal: {self.plan('hits', {**q, **goal})}") + ("" if v and v[0] else f", at the start: {self.plan('hits', q)}")
            self.out.append(f"   (cuRobo found no path [{self.note}]: start {'free' if v and v[0] else 'IN COLLISION'}, goal {'free' if v and v[1] else 'IN COLLISION'}{hit})")
            return None
        names_, dt_, P, ms = r
        self.cu_ms.append(ms)
        P = np.asarray(P, float)
        # cuRobo includes locked joints at its fixed WORK configuration in
        # get_interpolated_plan(). They are not planned motion: importing a
        # head_1 jump (e.g. .8 -> .36) can stretch a .27 s path to 63 s during
        # acceleration limiting. Keep the controller's current locked joints.
        active = set(self.ARM['left']+self.ARM['right']+['torso_1','torso_2','torso_3'])
        columns = [i for i,n in enumerate(names_) if n in active]
        names_ = [names_[i] for i in columns]
        P = P[:,columns]
        if getattr(self,'peg_clock',False) and not self.socket_phase and len(P) > 2:
            # Peg phase: cuRobo's own timing runs at ~0.2x of the caps (a 6 s handover approach).
            # Same path, one uniform time scale so the busiest joint meets the velocity / acceleration caps.
            v_cap, a_cap = profile.limits(names_, *self.motion_limits())
            vel = np.abs(np.diff(P, axis=0)) / float(dt_)
            acc = np.abs(np.diff(P, 2, axis=0)) / float(dt_) ** 2
            s = max(float(np.max(vel / (0.9 * v_cap))), float(np.sqrt(np.max(acc / (0.9 * a_cap)))) if len(acc) else 0.0, 1e-3)
            if s < 1.0:
                dt_ = float(dt_) * s
        t_src = np.arange(len(P)) * float(dt_)
        t_new = np.arange(0.0, t_src[-1] + 1e-9, 1.0 / 60)
        if getattr(self,'peg_clock',False) and not self.socket_phase and len(P) > 2:
            # Linear interpolation between cuRobo's knots steps the velocity at every knot; the
            # sampled acceleration check then stretched whole moves ~5x. A shape-preserving
            # C1 interpolation of the same knots keeps the velocity continuous.
            from scipy.interpolate import PchipInterpolator
            cols = PchipInterpolator(t_src, P, axis=0)(t_new)
        else:
            cols = np.stack([np.interp(t_new, t_src, P[:, j]) for j in range(P.shape[1])], 1)
        return [{**q, **dict(zip(names_, row))} for row in cols] + [{**q, **dict(zip(names_, P[-1]))}]

    def go(self, q, goal, extra, held=None):
        """Free-space move to joint values `goal` along cuRobo's own trajectory (played as planned, no re-splining), checked again by our checker
        (a part's 15 mm margin re-checked at 5 mm); by way of home when there is no direct path; out of a part's margin first if it starts inside one."""
        import curobo_client
        import robot as RB_
        if self.socket_phase:
            import bin_departure
            q = bin_departure.leave(self,q,goal,extra,held)
        v = self.wait(curobo_client.valid, [q])
        if v and not v[0]:
            q = self.escape(q)
        h0 = self.plan("hits", q, held)
        if h0 and any("obst_" in h or "table" in h for h in h0) and not (v and not v[0]):   # in a part's margin by our checker (cuRobo let it be): hands up first
            q = self.escape(q)
            h0 = self.plan("hits", q, held)
        if h0 and all("obst_" not in h and "table" not in h and "held_" not in h for h in h0):   # the arm itself sagged into the body: out along the way to the goal first
            q_out = {k: q[k] + 0.15 * (goal[k] - q[k]) if k in goal else q[k] for k in q}
            self.out.append(f"   (started in a self-contact {h0[0]}: eased out towards the goal) [{self.note}]")
            q = self.play(q, self._trajectory(q, {"left": [q_out], "right": [q_out]}, None, 0.3, False), extra)
        direct = self._trajectory(q, {"left": [{**q, **goal}], "right": [{**q, **goal}]}, held)
        if direct is not None:                                         # a straight line in joint space is clear: the plainest motion, no detour
            self._path_kind = 'direct'
            return self.play(q, direct, extra), True
        self._path_kind = 'curobo'

        smp = self.traj(q, goal)
        if smp is None:
            v = self.wait(curobo_client.valid, [{**q, **goal}])
            if v and not v[0]:                                         # the goal itself collides: no detour helps
                return q, False
            home = {k: RB_.WORK[k] for k in goal if k in RB_.WORK}
            if max(abs(q[k] - home[k]) for k in home) > 0.05 and max(abs(goal[k] - home[k]) for k in home) > 0.05:   # the goal is home already: the same try again
                s1 = self.traj(q, home)
                s2 = self.traj({**q, **home}, goal) if s1 else None
                if s1 and s2:
                    self.out.append("   (no direct path: went by way of home)")
                    smp = s1 + s2
        if smp is None:
            return q, False
        ok = self.plan("check", smp, held)
        if not ok and not self.plan("get_tight"):
            self.plan("set_tight", True)
            ok = self.plan("check", smp, held)
            self.plan("set_tight", False)
            if ok:
                self.out.append(f"   (inside the 15 mm margin of a part but clear by 5 mm: went on) [{self.note}]")
        if not ok:
            hit = self.plan("last_hit")
            self.out.append(f"   BLOCKED [{self.note}]: {hit}")
            self.blocked.append(hit)
            return q, False
        return self.play(q, smp, extra), True

    def go_pose(self, q, side, E, extra, held=None):
        """Move one hand to pose E (the other hand kept where it is) by a cuRobo path: global IK for both hands, then a joint-space path."""
        import curobo_client
        other = "right" if side == "left" else "left"
        goals = {f"ee_{side}": E, f"ee_{other}": self.ik.ee_pose(other, q)}
        sol = self.wait(curobo_client.ik, q, goals)
        if sol is None:
            self.out.append(f"   (cuRobo IK: no pose for the {side} hand)")
            return q, False
        return self.go(q, {k: sol[k] for k in self.ARM["left"] + self.ARM["right"] + ["torso_1", "torso_2", "torso_3"] if k in sol}, extra, held)

    def obstacles(self, ignore=()):
        """Every part where it lies now as an obstacle (our checker and cuRobo); RViz shows each part's 6D pose."""
        import curobo_client
        poses = {m: self.true_T(m) for m in self.PARTS}
        self._scene = (poses, list(ignore))
        self.plan("set_obstacles", poses, list(ignore))
        # Socket paths use the current local mesh checker immediately. GPU
        # scene updates coalesce until a cuRobo IK/valid/plan actually needs it.
        response = (curobo_client.stage_scene(poses, list(ignore))
                    if self.socket_phase else self.wait(curobo_client.scene, poses, list(ignore)))
        if not hasattr(self,'scene_cache'):
            self.scene_cache = {'requests':0,'reused':0}
        self.scene_cache['requests'] += 1
        self.scene_cache['reused'] += int(bool(response and response.get('cached')))
        show, labels = {}, {}
        for m, T in poses.items():
            if abs(T[0, 3]) > 1.5:
                continue
            r_, p_, y_ = Rotation.from_matrix(T[:3, :3]).as_euler("xyz", degrees=True)
            show[f"{m}:pose"] = T
            labels[f"{m}:pose"] = f"{m}|({T[0, 3] * 1000:.0f},{T[1, 3] * 1000:.0f},{T[2, 3] * 1000:.0f})mm|rpy({r_:.0f},{p_:.0f},{y_:.0f})"
        self.rviz.write(est=show, labels=labels)
        return poses
