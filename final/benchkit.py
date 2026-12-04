"""Shared helpers for bench scripts (the dev server's bench): joint driving with sag compensation, settling, spline playback with RViz path ribbons,
planner calls that keep the simulator stepping, cuRobo free-space moves, obstacles from the parts' poses. One Kit per bench run."""
import pathlib
import threading
import time

import numpy as np
from scipy.spatial.transform import Rotation


ABORT = pathlib.Path(__file__).with_name(".abort")   # touch this file to stop the running bench job at its next step


class Kit:
    VMAX = 2.0                                                         # joint speed limit of every played spline [rad/s] (was 1.0)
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
        ABORT.unlink(missing_ok=True)

    def check(self):
        if ABORT.exists():
            ABORT.unlink(missing_ok=True)
            raise RuntimeError("aborted (.abort)")

    # ---- basics
    def opened(self, side):
        a, b = self.RB.FINGERS[side]
        return {a: -0.05, b: 0.05}

    def closed(self, side, width):
        a, b = self.RB.FINGERS[side]
        return {a: -(width / 2 - 0.015), b: width / 2 - 0.015}

    def q_now(self):
        return dict(zip(self.names, [float(v) for v in self.bench.arm.get_joint_positions()[0]]))

    def true_T(self, n):
        return np.array(self.rviz.truth([n])[n])

    def _target(self, qq):
        self.bench.arm.set_joint_position_targets(np.array([qq.get(n, self.bench.home[i]) + self.comp.get(n, 0.0) for i, n in enumerate(self.names)],
                                                           np.float32)[None])

    def drive(self, q_from, q_to, ticks, learn=0.0, ease=True):
        for k in range(1, ticks + 1):
            u = 0.5 - 0.5 * np.cos(np.pi * k / ticks) if ease else k / ticks
            self._target({n: q_from.get(n, 0.0) + u * (q_to.get(n, q_from.get(n, 0.0)) - q_from.get(n, 0.0)) for n in set(q_from) | set(q_to)})
            self.bench.advance(1)
            self.check()
            if k % 8 == 0 or k == ticks:
                self.bench.world.render()
                self.rviz.snapshot(self.bench, note=self.note)
        qm = self.q_now()
        for n in self.LOOP:
            if n in q_to:
                self.comp[n] = float(np.clip(self.comp.get(n, 0.0) + learn * (q_to[n] - qm[n]), -0.15, 0.15))
        return dict(q_to)

    def settle(self, q, rounds=12, tol=np.radians(0.04)):
        for _ in range(rounds):
            self.drive(q, q, 30, learn=0.5)
            if max(abs(q[n] - self.q_now()[n]) for n in self.LOOP if n in q) < tol:
                break

    def arrive(self, q, sides, tol=0.003, rounds=8):
        gap = 0.0
        for _ in range(rounds):
            qm = self.q_now()
            gap = max(np.linalg.norm(self.ik.ee_pose(s, qm)[:3, 3] - self.ik.ee_pose(s, q)[:3, 3]) for s in sides)
            if gap < tol:
                break
            self.drive(q, q, 15, learn=0.5)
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
        t_r = 0.0
        while th.is_alive():
            self.bench.advance(1)
            k += 1
            if time.time() - t_r > 0.1:                                # render at most every 0.1 s while waiting
                self.bench.world.render()
                t_r = time.time()
        key = (self.note or "?").split(":")[0] + ":" + ((self.note or "?").split(":")[1].split(" on ")[0].split(" to ")[0] if ":" in (self.note or "") else "")
        self.waited[key] = self.waited.get(key, 0.0) + (time.time() - t_wait)
        self.check()
        if "e" in box:
            raise box["e"]
        return box.get("r")

    def wait_report(self, top=8):
        """Where the robot stood waiting for computations (IK, checks, planning, stereo), biggest first."""
        tot = sum(self.waited.values())
        items = sorted(self.waited.items(), key=lambda kv: -kv[1])[:top]
        return f"waiting for computations {tot:.1f} s: " + ", ".join(f"{k.strip()} {v:.1f}" for k, v in items)

    def plan(self, fn, *args):
        """A call to the motion server (IK, checks, straight lines: milliseconds): called directly, not through wait()'s thread + stepping + rendering."""
        import motion_client
        t_ = time.time()
        r = motion_client.call(fn, *args)
        key = (self.note or "?").split(":")[0] + ": planning"
        self.waited[key] = self.waited.get(key, 0.0) + (time.time() - t_)
        return r

    # ---- motion
    def play(self, q, samples, extra):
        tgt = dict(q)
        sides = [s for s in ("left", "right") if samples and any(k.startswith(s + "_arm") for k in samples[0])]
        self.rviz.write(paths={s: [self.ik.ee_pose(s, {**q, **smp})[:3, 3].round(4).tolist() for smp in samples[::3]] for s in sides}, progress=0)
        for i, smp in enumerate(samples):
            tgt = {**q, **smp, **extra}
            self._target(tgt)
            self.bench.advance(2)
            self.check()
            if i % 4 == 3 or i == len(samples) - 1:
                self.bench.world.render()
            if i % 8 == 7:
                self.rviz.write(progress=i // 3)
                self.rviz.snapshot(self.bench, note=self.note)
        self.rviz.write(paths={}, progress=0)
        return tgt

    def move(self, q, segs, extra, held=None, tmin=0.0):
        """Waypoints {side: [q]} on one spline clock, collision checked; a part in the way blocks the motion (never driven into)."""
        segs = {s: w for s, w in segs.items() if w}
        if not segs:
            return q
        tr = self.plan("trajectory", q, segs, held, self.VMAX, 1.0 / 60, tmin)
        if tr is not None:
            return self.play(q, tr, extra)
        hit = self.plan("last_hit")
        if ("obst_" in hit or "held_" in hit) and not self.plan("get_tight"):   # inside a part's 15 mm margin: clear by 5 mm (no real touch)? then go
            self.plan("set_tight", True)
            tr = self.plan("trajectory", q, segs, held, self.VMAX, 1.0 / 60, tmin)
            self.plan("set_tight", False)
            if tr is not None:
                self.out.append(f"   (inside the 15 mm margin of a part but clear by 5 mm: went on) [{self.note}]")
                return self.play(q, tr, extra)
            hit = self.plan("last_hit")
        if "obst_" in hit or "held_" in hit:
            self.out.append(f"   BLOCKED [{self.note}]: {hit}")
            self.blocked.append(hit)
            return q
        return self.play(q, self.plan("trajectory", q, segs, held, self.VMAX, 1.0 / 60, tmin, False), extra)

    def straight(self, q, side, A, B, extra, held=None, step=0.01, tmin=0.6):
        pth = self.plan("straight", side, q, A, B, step)
        if pth is None:
            self.out.append(f"   no straight path for the {side} hand")
            return q, False
        q2 = self.move(q, {side: pth}, extra, held, tmin)
        return q2, q2 is not q                                         # blocked: not done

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
        return [{**q, **dict(zip(names_, row))} for row in P[::max(1, len(P) // 60)]] + [{**q, **dict(zip(names_, P[-1]))}]   # dense: the spline stays on the planned path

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
        return self.play(q, self.plan("trajectory", q, segs, None, self.VMAX, 1.0 / 60, 0.4, False), {})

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
        t_src = np.arange(len(P)) * float(dt_)
        t_new = np.arange(0.0, t_src[-1] + 1e-9, 1.0 / 60)
        cols = np.stack([np.interp(t_new, t_src, P[:, j]) for j in range(P.shape[1])], 1)
        return [{**q, **dict(zip(names_, row))} for row in cols] + [{**q, **dict(zip(names_, P[-1]))}]

    def go(self, q, goal, extra, held=None):
        """Free-space move to joint values `goal` along cuRobo's own trajectory (played as planned, no re-splining), checked again by our checker
        (a part's 15 mm margin re-checked at 5 mm); by way of home when there is no direct path; out of a part's margin first if it starts inside one."""
        import curobo_client
        import robot as RB_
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
            q = self.play(q, self.plan("trajectory", q, {"left": [q_out], "right": [q_out]}, None, self.VMAX, 1.0 / 60, 0.3, False), extra)
        direct = self.plan("trajectory", q, {"left": [{**q, **goal}], "right": [{**q, **goal}]}, held, self.VMAX, 1.0 / 60, 0.0)
        if direct is not None:                                         # a straight line in joint space is clear: the plainest motion, no detour
            return self.play(q, direct, extra), True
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
        self.wait(curobo_client.scene, poses, list(ignore))
        show, labels = {}, {}
        for m, T in poses.items():
            if abs(T[0, 3]) > 1.5:
                continue
            r_, p_, y_ = Rotation.from_matrix(T[:3, :3]).as_euler("xyz", degrees=True)
            show[f"{m}:pose"] = T
            labels[f"{m}:pose"] = f"{m}|({T[0, 3] * 1000:.0f},{T[1, 3] * 1000:.0f},{T[2, 3] * 1000:.0f})mm|rpy({r_:.0f},{p_:.0f},{y_:.0f})"
        self.rviz.write(est=show, labels=labels)
        return poses
