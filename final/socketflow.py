"""Bench script: the socket phase on the full ten-part table, as the seed lays it. Scan (truth poses for now); face-up sockets go straight into the bin's
left slots by the left arm; when two are not in yet, a face-down socket is passed to the right arm in front of the chest (frontal handover) and set in a
right slot. Picks open the fingers only a little wider than the block and check the way down against the neighbours. Pegs are not touched.
  python3 final/dev_job.py final/socketflow.py --bench --arg seed=1"""
import importlib
import json
import os
import pathlib
import time

import numpy as np


def run(bench, job):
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
    for m in (benchkit, curobo_client, grasp, ik, motion_client, rviz_live, skills):
        importlib.reload(m)
    from layout import TABLE
    from scipy.spatial.transform import Rotation as R
    inv = np.linalg.inv
    seed = int(job.get("seed", 1))
    dev_run.reset(bench, seed, test=True)
    out = []
    kit = benchkit.Kit(bench, out)
    rviz_live.write(targets={}, stations={})                           # nothing left over from earlier benches in RViz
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
    import stereo_view
    importlib.reload(stereo_view)
    import sam_client as sam_client_
    importlib.reload(sam_client_)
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
    GT = kit.true_T                                                    # the simulator's truth: ONLY to log how far the estimates are off
    EST, HOLD, PLACED = {}, {}, set()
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
        return width - 0.006 < sum(f_) < width + 0.008 and max(f_) < 0.048   # the opening (both fingers: they move apart, a part off-centre stops them unevenly)
        #                                                                     matches the part's width; neither finger left wide open

    def finger_centre(side):
        """Where the part between the fingers sits along the closing axis (hand x), from where each finger stopped [m]."""
        fa_, fb_ = RB.FINGERS[side]
        qn_ = kit.q_now()
        return (abs(qn_[fa_]) - abs(qn_[fb_])) / 2                       # (sign checked against the truth: finger a closes from hand +x)

    def est_T(n):
        if n in HOLD:
            s_, h_ = HOLD[n]
            return ik.ee_pose(s_, kit.q_now()) @ h_
        return EST.get(n, FAR)
    kit.true_T = est_T                                                 # every planning step reads the estimates from here on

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
                        q2_, ok_ = kit.go(q, {**{k: sol_[k] for k in kit.ARM[side]}, **goal_o_}, {})
                        if ok_:
                            q = q2_
                            return True
        out.append(f"      (no {cam} wrist pose over the sockets at {np.round(c_, 3)}, {h_:.2f} m up)")
        return False

    def look(why, clear=None, cam="head"):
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
        left, right, _, K, T_cam = stereo_view.capture(bench, cam=cam)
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
        f_d = ex_.submit(stereo_client.depth, left, right, K, STEREO[cam])
        f_m = ex_.submit(sam_client.parts, small)
        if cam != "head":                                              # meanwhile the looking hand goes home: the next plans start from there
            kit.note = f"stereo: {why}: {cam} hand home"
            q, _ = kit.go(q, {k: RB.WORK[k] for k in kit.ARM[cam]}, {})
        depth, inst = kit.wait(lambda: (f_d.result(), f_m.result()))
        ex_.shutdown(wait=False)
        rviz_live.cloud(depth, left, K, T_cam)
        if cam == "head":                                              # free spots are chosen in the head's (wide) view: a wrist goes to look wherever they are
            LAST_CAM[:] = [K, T_cam, left.shape[1], left.shape[0]]
        import part_net
        preds = kit.wait(sam_client.classify, [part_net.crop(small, d["mask"]) for d in inst])   # part_net: which way each part's mating axis points (camera frame)
        dets = []
        for d, pr in zip(inst, preds):
            ax_w = T_cam[:3, :3] @ np.asarray(pr["axis"], float)
            ax_w /= max(1e-9, np.linalg.norm(ax_w))
            if cam != "head" and d["kind"] == "peg":                    # a wrist look is for the sockets: the pegs keep the head's estimates
                continue
            mk = cv2.erode(cv2.resize(d["mask"].astype(np.uint8), (WW_, HH_), interpolation=cv2.INTER_NEAREST), np.ones((5, 5), np.uint8)) > 0
            pts = stereo6d.cloud(depth, K, T_cam, mk)
            pts = pts[(pts[:, 2] > TABLE + 0.003) & (pts[:, 2] < TABLE + 0.15)]
            if len(pts) < 50:
                continue
            z_top = float(np.percentile(pts[:, 2], 97))
            top = pts[pts[:, 2] > z_top - 0.006]
            (cx, cy), (w_, l_), ang = cv2.minAreaRect((top[:, :2] * 1000).astype(np.float32))
            if d["kind"] == "peg":                                     # pegs: obstacles only (a box where it lies)
                a_ = np.radians(ang)
                ex = np.array([np.cos(a_), np.sin(a_), 0.0]) if w_ >= l_ else np.array([-np.sin(a_), np.cos(a_), 0.0])
                T = np.eye(4)
                T[:3, :3] = np.column_stack([ex, np.cross([0, 0, 1.0], ex), [0, 0, 1.0]])
                T[:3, 3] = [cx / 1000, cy / 1000, TABLE]
                dets.append(("peg", T, "?", pr["probs"]))
                continue
            # how it lies: the box's three sizes (39 / 66 / 84 mm tall) as candidates, each fitted both ways round; the best fit wins
            h = z_top - TABLE
            HALF = {0.039: (0.042, 0.033, 0.0195), 0.066: (0.042, 0.0195, 0.033), 0.084: (0.033, 0.0195, 0.042)}   # along (long footprint, short footprint, up)
            ambig = (0.047 <= h <= 0.058) or (0.070 <= h <= 0.080)      # only real borderline heights get two candidates (stereo: +-3 mm)
            Hs = sorted((0.039, 0.066, 0.084), key=lambda v_: abs(v_ - h))[:2 if ambig else 1]
            if min(w_, l_) / 1000 < 0.048 and 0.039 in Hs and len(Hs) > 1:
                Hs.remove(0.039)                                       # a top face under 48 mm wide is no flat socket's (84 x 66)
            if Hs == [0.039] and h > 0.05 and abs(ax_w[2]) < 0.3:      # part_net sees the opening sideways: on its side
                Hs = [0.066]
            from scipy.optimize import least_squares
            c_top = np.array([cx / 1000, cy / 1000])
            seen_ = {0: w_ / 1000, 1: l_ / 1000}                       # the top face's extent along the rectangle's two sides
            a0 = np.radians(ang)

            def fit_box(body_, H_, c0):
                half_ = np.array(HALF[H_])
                w_c = (1.0 if H_ > 0.04 else 0.15) * np.sqrt(len(body_))   # standing / on its side: the top face (seen whole) fixes the centre; flat: a moderate pull

                def resid(x_):
                    cxx, cyy, yw = x_
                    Rz = np.array([[np.cos(yw), -np.sin(yw), 0], [np.sin(yw), np.cos(yw), 0], [0, 0, 1.0]])
                    q_ = np.abs((body_ - [cxx, cyy, TABLE + H_ / 2]) @ Rz) - half_
                    dist = np.linalg.norm(np.maximum(q_, 0.0), axis=1) + np.minimum(q_.max(axis=1), 0.0)
                    return np.r_[np.clip(np.abs(dist), 0, 0.008), w_c * (np.array([cxx, cyy]) - c0)]
                out_ = []
                for k_, yw0 in enumerate((a0, a0 + np.pi / 2)):        # both ways round
                    r_ = least_squares(resid, [c0[0], c0[1], yw0], loss="huber", f_scale=0.003, max_nfev=60,
                                       bounds=([c0[0] - 0.05, c0[1] - 0.05, -np.inf], [c0[0] + 0.05, c0[1] + 0.05, np.inf]))
                    along_ex, along_ey = (seen_[0], seen_[1]) if k_ == 0 else (seen_[1], seen_[0])
                    over = max(0.0, along_ex - 2 * half_[0] - 0.006) + max(0.0, along_ey - 2 * half_[1] - 0.006)   # seen longer than this box: wrong way round
                    rms_ = float(np.sqrt(np.mean(r_.fun[:-2] ** 2)))
                    # scoring the candidates (not the fit): residuals capped at 25 mm (a box 18 mm off shows), the height mismatch,
                    # and points whose nearest box face looks away from the camera (a box slid one thickness behind its seen face)
                    cxx, cyy, yw = r_.x
                    Rz = np.array([[np.cos(yw), -np.sin(yw), 0], [np.sin(yw), np.cos(yw), 0], [0, 0, 1.0]])
                    loc = (body_ - [cxx, cyy, TABLE + H_ / 2]) @ Rz
                    q_f = np.abs(loc) - half_
                    d_f = np.abs(np.linalg.norm(np.maximum(q_f, 0.0), axis=1) + np.minimum(q_f.max(axis=1), 0.0))
                    score = float(np.mean(np.minimum(d_f, 0.025) ** 2))
                    face = np.argmax(np.abs(loc) / half_, axis=1)      # the box face each point is nearest to (in the box frame)
                    n_loc = np.zeros_like(loc)
                    n_loc[np.arange(len(loc)), face] = np.sign(loc[np.arange(len(loc)), face])
                    n_w = n_loc @ Rz.T
                    back = float(np.mean(np.einsum("ij,ij->i", n_w, cam_ - body_) < 0))   # on a face turned away from the camera: cannot be seen
                    h_err = max(0.0, abs(H_ - h) - 0.004)
                    out_.append((score + over ** 2 + h_err ** 2 + (0.01 * back) ** 2, r_.x, rms_, H_))
                return min(out_, key=lambda f_: f_[0])

            body = pts[pts[:, 2] > TABLE + 0.008]
            cam_ = T_cam[:3, 3]
            best_ = min((fit_box(body, H_, c_top) for H_ in Hs), key=lambda f_: f_[0])
            if max(w_, l_) / 1000 > 0.105 or best_[2] > 0.005:          # the mask took in a neighbour too: only the points near the top face, fitted again
                near_ = body[np.linalg.norm(body[:, :2] - c_top, axis=1) < 0.055]
                if len(near_) > 50:
                    best_ = min((fit_box(near_, H_, c_top) for H_ in Hs), key=lambda f_: f_[0])
            _, (cxx, cyy, yw), fit_rms, H = best_
            half = HALF[H]
            ex, ey = np.array([np.cos(yw), np.sin(yw), 0.0]), np.array([-np.sin(yw), np.cos(yw), 0.0])
            c = np.array([cxx, cyy, 0.0])
            T = np.eye(4)
            if H == 0.039:                                             # flat: opening up or down
                rel = (pts[:, :2] - c[:2]) @ np.column_stack([ex[:2], ey[:2]])
                core = pts[(np.abs(rel[:, 0]) < 0.025) & (np.abs(rel[:, 1]) < 0.018)]
                deep = float(np.mean(core[:, 2] < TABLE + 0.028)) if len(core) > 20 else 0.05
                rim = pts[(np.abs(rel[:, 0]) < 0.040) & (np.abs(rel[:, 1]) < 0.031) & ~((np.abs(rel[:, 0]) < 0.025) & (np.abs(rel[:, 1]) < 0.018))]
                fill = (len(core) / 0.0018) / max(1.0, len(rim) / 0.00316)  # point density in the middle vs the rim: a dark hole drops out of stereo
                if (deep > 0.15 and fit_rms < 0.003) or fill < 0.5:
                    hole, how_f = True, "hole in depth" if deep > 0.15 else "middle missing"   # a hole seen in the depth, or the middle gone (dark): open
                elif deep < 0.02 and fit_rms < 0.003 and fill > 0.8:
                    hole, how_f = False, "solid top"                   # a solid, filled top: sure
                else:
                    hole = ax_w[2] > 0 if abs(ax_w[2]) > 0.3 else deep > 0.06   # part_net decides the unclear ones
                    how_f = "part_net"
                gt_f = min((m for m in kit.PARTS if m.endswith("_socket")), key=lambda m: np.linalg.norm(GT(m)[:2, 3] - c[:2]))
                if (GT(gt_f)[2, 2] > 0) != hole:
                    out.append(f"      (flat socket at {np.round(c[:2], 3)} read {'up' if hole else 'down'} by [{how_f}: deep {deep:.2f} fill {fill:.2f} rms {fit_rms * 1000:.1f}]; truth (log only): WRONG)")
                z = np.array([0, 0, 1.0 if hole else -1.0])
                T[:3, :3] = np.column_stack([ex, np.cross(z, ex), z])
                T[:3, 3] = [c[0], c[1], TABLE if hole else TABLE + 0.039]
                rest_ = "up" if hole else "down"
            else:                                                      # on its side (66 tall: socket y up) or standing (84 tall: socket x up)
                up = np.array([0, 0, 1.0])
                cands = []
                for sgn in (1.0, -1.0):
                    z = sgn * ey                                       # the opening axis along the short (39 mm) side of the footprint
                    if H == 0.066:
                        x_, y_ = ex, np.cross(z, ex)
                        if y_ @ up < 0:
                            x_, y_ = -ex, np.cross(z, -ex)
                    else:
                        y_, x_ = ex, np.cross(ex, z)
                        if x_ @ up < 0:
                            y_, x_ = -ex, np.cross(-ex, z)
                    Tc = np.eye(4)
                    Tc[:3, :3] = np.column_stack([x_, y_, z])
                    Tc[:3, 3] = c + np.array([0, 0, TABLE + H / 2]) - 0.0195 * z
                    cands.append(Tc)
                pick_, how_ = None, "none"
                dk = [scan.opening_darkness(small, Tc, Ks, T_cam) for Tc in cands]   # the image: a dark hole or a solid face turned to the camera
                for i_, Tc in enumerate(cands):                        # depth first: points inside a candidate opening face turned to the camera = the hole
                    n_o = Tc[:3, 2]
                    f_c = Tc[:3, 3] + 0.039 * n_o                      # that face's centre
                    if n_o @ (T_cam[:3, 3] - f_c) <= 0:
                        continue
                    rel_ = (pts - f_c) @ Tc[:3, :3]                    # in the socket frame, origin on that face
                    inface = (np.abs(rel_[:, 0]) < 0.030) & (np.abs(rel_[:, 1]) < 0.022)
                    if inface.sum() > 20:
                        hole_ = inface & (rel_[:, 2] > -0.035) & (rel_[:, 2] < -0.008)   # inside the body only (not a neighbour or the back)
                        solid_ = (np.abs(rel_[:, 0]) < 0.010) & (np.abs(rel_[:, 1]) < 0.008) & (np.abs(rel_[:, 2]) < 0.005)   # the face's middle really there
                        frac = float(hole_.sum() / inface.sum())
                        how_ = f"depth face{i_} hole {frac:.2f} solid {int(solid_.sum())} dark {dk[i_]}"
                        if frac > 0.10:
                            pick_ = i_
                        elif frac < 0.02 and solid_.sum() >= 10 and (dk[i_] is None or dk[i_] > 0.94):
                            pick_ = 1 - i_                             # a solid middle (no missing points: a dark hole drops out of stereo) and not dark
                        break
                for i_ in ((0, 1) if pick_ is None else ()):
                    if dk[i_] is not None and dk[i_] < 0.94:
                        pick_, how_ = i_, how_ + f"; dark face{i_} {dk[i_]:.3f}"   # the hole is seen on that face: the opening is there
                    elif dk[i_] is not None and dk[i_] > 0.98 and pick_ is None:
                        pick_, how_ = 1 - i_, how_ + f"; solid face{i_} {dk[i_]:.3f}"                                 # that face is seen solid: the opening is on the other side
                if pick_ is None:                                      # neither face in view: part_net's axis
                    pick_ = 0 if cands[0][:3, 2] @ ax_w >= cands[1][:3, 2] @ ax_w else 1
                    how_ += "; part_net"
                T = cands[pick_]
                rest_ = "side" if H == 0.066 else "standing"
                gt_ = min(kit.PARTS, key=lambda m: np.linalg.norm((GT(m)[:3, 3] + GT(m)[:3, 2] * 0.0195 - T[:3, 3] - T[:3, 2] * 0.0195)[:2]))
                out.append(f"      (opening of the {rest_} socket at {np.round(T[:2, 3], 3)}: picked face{pick_} by [{how_}]; truth (log only): {'right' if T[:3, 2] @ GT(gt_)[:3, 2] > 0 else 'FLIPPED'})")
            dets.append(("socket", T, rest_, pr["probs"]))
        # names: kept from the last look by position; new parts named by part_net's shape (one name each, best total); unseen ones dropped (no ghosts)
        from scipy.optimize import linear_sum_assignment
        seen_now = set()
        for kind in (("socket", "peg") if cam == "head" else ("socket",)):
            free_names = [f"{sh}_{kind}" for sh in shape_mod.SHAPES if f"{sh}_{kind}" not in HOLD and f"{sh}_{kind}" not in PLACED]   # placed ones keep their pose
            prev = {n: EST[n] for n in free_names if n in EST}
            taken, new_ = set(), []
            for kd, T, rest_, probs_ in sorted(dets, key=lambda d_: d_[1][0, 3]):
                if kd != kind or T[0, 3] > 0.60:                       # in the bin (its floor is not the table: a table fit there is wrong): not this look's business
                    continue
                near = sorted(((np.linalg.norm(Tp[:2, 3] - T[:2, 3]), n) for n, Tp in prev.items() if n not in taken))
                if near and near[0][0] < 0.05:
                    taken.add(near[0][1])
                    seen_now.add(near[0][1])
                    EST[near[0][1]] = T
                else:
                    new_.append((T, probs_))
            open_ = [m for m in free_names if m not in taken and m not in PLACED]           # a known name not matched here is stale (that part moved): free again
            if new_ and open_:
                cost = np.array([[-np.log(max(1e-6, pr_[part_net.CLASSES.index(m)])) for m in open_] for _, pr_ in new_])
                for i_, j_ in zip(*linear_sum_assignment(cost)):
                    seen_now.add(open_[j_])
                    EST[open_[j_]] = new_[i_][0]
        known_ = [n for n in EST if n not in HOLD and n not in PLACED and (cam == "head" or n.endswith("_socket"))]
        if len(seen_now) >= 0.5 * len(known_):                         # a look that saw far fewer parts than known (view blocked) deletes nothing
            for n in [n for n in known_ if n not in seen_now]:
                del EST[n]
        else:
            out.append(f"      (this look saw only {len(seen_now)} of {len(known_)} known parts: the old estimates are kept)")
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
            np.save("/tmp/rt758_dev/head.tmp.npy", img)
            os.replace("/tmp/rt758_dev/head.tmp.npy", "/tmp/rt758_dev/head.npy")
            os.makedirs("/tmp/rt758_dev/looks", exist_ok=True)                # every look kept per seed, to look back at a misfit
            cv2.imwrite(f"/tmp/rt758_dev/looks/seed{seed}_{time.strftime('%H%M%S')}_{cam}_{why.replace(' ', '_')[:30]}.png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        except Exception as e_:                                        # noqa: BLE001
            out.append(f"      (head image not saved: {e_})")
        out.append(f"   (stereo: {why}: {len(dets)} parts in {time.time() - t_:.1f} s; vs the truth (log only): xy median {np.median(errs) if errs else float('nan'):.1f} mm, "
                   f"max {max(errs) if errs else float('nan'):.1f} mm, socket rest wrong {flips}, names right {named}/{len(errs)})")

    kp0, kd0 = (np.asarray(v, np.float32).ravel() for v in bench.arm.get_gains())
    eff0 = np.asarray(bench.arm.get_max_efforts(), np.float32).ravel()
    fi_ = [kit.names.index(f) for sd in ("left", "right") for f in RB.FINGERS[sd]]
    if eff0[fi_[0]] > 100:                                             # back to the scene's finger force (3x pressed the fingers into the part: read as empty)
        eff1 = eff0.copy()
        eff1[fi_] /= 3.0
        bench.arm.set_max_efforts(eff1[None])
    try:                                                               # grippier fingers (sim parameter, allowed by the TA): a peg pushed into its socket slid / tipped in the grip
        import omni.usd
        from pxr import PhysxSchema, UsdPhysics
        g_ = omni.usd.get_context().get_stage().GetPrimAtPath("/World/Grip")
        UsdPhysics.MaterialAPI(g_).GetStaticFrictionAttr().Set(2.5)
        UsdPhysics.MaterialAPI(g_).GetDynamicFrictionAttr().Set(2.2)
        PhysxSchema.PhysxMaterialAPI.Apply(g_).CreateFrictionCombineModeAttr().Set("max")   # finger-part contact takes the finger's friction
    except Exception as e_:                                            # noqa: BLE001
        out.append(f"   (finger friction not raised: {e_})")
    SOFT_KX = float(job.get("soft", "1.5"))                             # the inserting arm's stiffness factor (the rest stay stiff)
    KP_X = {"arm": 5.0, "torso": 4.0}                                  # stiffer joint drives (allowed by the TA): the arm sags ~5x less under its own and the part's weight
    kx = np.array([KP_X["arm"] if "_arm_" in n else KP_X["torso"] if n.startswith("torso") else 1.0 for n in kit.names], np.float32)
    if kp0[kit.names.index("left_arm_0")] >= 2000:                     # stiffened by an earlier job (the sim stays open): back to the scene's own gains
        kp0, kd0 = kp0 / kx, kd0 / np.sqrt(kx)
    if job.get("stiff", "1") != "0":
        bench.arm.set_gains(kps=(kp0 * kx)[None], kds=(kd0 * np.sqrt(kx))[None])
    curobo_client.start()
    names = kit.names
    HEAD = {k: v for k, v in RB.SCAN.items() if k.startswith("head")}  # the head pitched down at the table the whole time (stereo looks)
    full = np.array([{**RB.WORK, **RB.SCAN, **HEAD}.get(n, bench.home[k]) for k, n in enumerate(names)], np.float32)[None]   # start in the scan posture: the first look needs no move
    bench.arm.set_joint_positions(full)
    bench.arm.set_joint_position_targets(full)
    bench.advance(30)
    t0, wall0 = bench.ticks, time.time()
    q = kit.q_now()
    look("scan")                                                       # the head: every part (the pegs stay from this)
    if not PEGTEST:
        look("scan", cam="left")                                       # the left wrist straight over the sockets: no slant, no hiding
    TORSOS = [(sq, lean) for lean in (0.2, 0.35, 0.5, 0.65) for sq in (0.85, 0.75, 0.6)]
    TORSO_KEYS = ("torso_1", "torso_2", "torso_3")
    HOME_KEYS = kit.ARM["left"] + kit.ARM["right"] + list(TORSO_KEYS)   # home means the torso too (arm joints alone on a leaning torso hit the table parts)
    SLOTS = {sd: [tuple(skills.SLOTS[sd]), tuple(skills.SLOTS[sd + "2"])] for sd in ("left", "right")}   # each hand's two slots, the inner one first
    GOAL = 4
    HO_AXES = tuple(job.get("ho_axes", "yx"))                          # the pair A takes for a handover (B gets the other)           # the same slots RViz draws as guides (skills.SLOTS)
    used = []

    def free_of(sd, width=None):
        """Free slots for hand sd (all four; its own side first); held on its 66 mm pair (fingers across the row) only slots with both neighbours empty (the fingers go into the gaps)."""
        all_ = [sl for v in SLOTS.values() for sl in v]
        mine_ = SLOTS[sd] + [sl for v in SLOTS.values() for sl in v if sl not in SLOTS[sd]]   # any slot it reaches (its own side first)
        ok_ = [sl for sl in mine_ if sl not in used and
               (width is None or width > 0.07 or all(nb not in used for nb in all_ if nb != sl and abs(nb[1] - sl[1]) < 0.09))]

        def keep66(sl):                                                # slots still open to a 66 mm grip after this one is filled
            u_ = set(used) | {sl}
            return sum(1 for s2 in all_ if s2 not in u_ and all(nb not in u_ for nb in all_ if nb != s2 and abs(nb[1] - s2[1]) < 0.09))
        return sorted(ok_, key=lambda sl: -keep66(sl))                 # the slot that spoils the fewest others first (an outer one before an inner one)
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

    def grasp_plan(side, name, qb, torsos=None, quiet=False, axes=("x", "y"), skip=()):
        """A top grasp for `side` on `name` from joint values qb (the other arm as in qb): (axis, width, Tg, Tp, q_pre, off) or None. Nothing moves."""
        T0 = kit.true_T(name)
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

        kit.plan("set_ignore", [name])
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
        if not quiet and rejected and choice is None:
            out.append(f"   {name}: grasps rejected (neighbours): " + "; ".join(rejected))
        if not quiet and choice is None:
            out.append(f"   {name}: no grasp from above that clears the neighbours")
        return choice

    def pick(side, name, other_goal=None, axes=("x", "y"), to_slot=False, first=None, lift_to=None):
        nonlocal q
        kit.obstacles([name])
        o_ = "right" if side == "left" else "left"
        other_goal = other_goal or {k: RB.WORK[k] for k in kit.ARM[o_]}   # the other arm goes home on the same move (no separate trip)
        skip = set()
        for attempt in range(3):                                       # a grasp the hand is physically stopped on: the next candidate (off-centre / other pair)
            if attempt:
                kit.obstacles([name])                                  # a stopped try may have nudged a part
            choice = first if (attempt == 0 and first is not None) else grasp_plan(side, name, {**q, **other_goal}, axes=axes, skip=skip, quiet=attempt > 0)
            while choice is not None and to_slot and not place_ok(side, name, choice):   # a grasp it could not then set in a slot: not that one
                skip.add((choice[0], round(choice[5], 3)))
                choice = grasp_plan(side, name, {**q, **other_goal}, axes=axes, skip=skip, quiet=True)
            if choice is None:
                return None
            axis, width, Tg, Tp, q_pre, off = choice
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
            kit.plan("set_tight", True)
            q, ok = kit.straight(q, side, Tp, Tg, ajar(side, width, PICK_GAP), tmin=0.35)
            kit.arrive(q, [side], rounds=2)                            # a short touch-up only: pushing on (offsets winding up) would shove a part it rests on
            short = np.linalg.norm(ik.ee_pose(side, kit.q_now())[:3, 3] - Tg[:3, 3])
            if short > 0.005:
                T_s = kit.true_T(name)
                out.append(f"   {name}: hand stopped {short * 1000:.0f} mm short of the grasp (not closing), trying another grasp "
                           f"[socket axis z {T_s[2, 2]:+.3f}, base {(T_s[2, 3] - TABLE) * 1000:+.1f} mm, hand off {np.round((ik.ee_pose(side, kit.q_now())[:3, 3] - Tg[:3, 3]) * 1000, 1)}]")
                kit.comp.clear()
                E_b = ik.ee_pose(side, q)
                E_b[2, 3] = Tp[2, 3]
                q, _ = kit.straight(q, side, ik.ee_pose(side, q), E_b, ajar(side, width, PICK_GAP), step=0.015)
                kit.plan("set_tight", False)
                skip.add((axis, round(off, 3)))
                continue
            q = kit.drive(q, {**q, **kit.closed(side, width)}, 10)
            bench.advance(6)
            held_g = inv(ik.ee_pose(side, kit.q_now())) @ est_T(name)   # the part in the hand, from its estimated pose at the grasp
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
                HOLD[name] = (side, held_g)
                return axis, width, held_g
            fa_, fb_ = RB.FINGERS[side]
            out.append(f"   {name}: slipped out on its {axis} pair, trying the other grasp "
                       f"[hand at the grasp was {short * 1000:.1f} mm off, fingers closed to {abs(kit.q_now()[fa_]) * 1000:.0f}/{abs(kit.q_now()[fb_]) * 1000:.0f} mm (part half-width {width * 500:.0f})]")   # let go, the next candidate
            SLIPPED.add((name, axis))
            q = kit.drive(q, {**q, **kit.opened(side)}, 10)
            E_off = ik.ee_pose(side, q)
            E_off[2, 3] += 0.08
            q, _ = kit.straight(q, side, ik.ee_pose(side, q), E_off, kit.opened(side), step=0.015)
            skip |= {(axis, round(o_, 3)) for o_ in (0.0, 0.012, -0.012, 0.015, -0.015, 0.025, -0.025)}   # that whole pair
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
    ROUTES_F = pathlib.Path(__file__).with_name("canned") / "place_routes.json"
    ROUTES = json.loads(ROUTES_F.read_text()) if ROUTES_F.exists() else {}     # routes that worked before: replayed, not planned again

    def place(side, name, width, held, other_goal=None, lead=None, tag="direct", also_held=()):
        nonlocal q
        if other_goal is None and not also_held:                       # the other hand goes home on the same move (as can_place assumed)
            other_goal = {k: RB.WORK[k] for k in kit.ARM["right" if side == "left" else "left"]}
        kit.obstacles([name, *also_held])                              # what the hands hold is not an obstacle
        if not holding(side, width):                                   # it slipped out on the way: nothing to place, no slot taken
            out.append(f"   {name}: not in the {side} hand any more (lost on the way)")
            HOLD.pop(name, None)
            EST.pop(name, None)
            return False
        free = free_of(side, width)                                    # any free slot (its own side first); a 66 mm grip needs empty neighbours

        yaws = (0.0, np.pi)                                            # the socket's long side (84 mm) always along base x: fingers fit whichever pair is held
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
        cands = []
        for slot in free:
            per = []
            for yaw in yaws:
                T_slot = np.eye(4)
                T_slot[:3, :3] = R.from_euler("z", yaw).as_matrix()
                T_slot[:3, 3] = [slot[0], slot[1], skills.BIN_FLOOR + RELEASE_UP]
                E_pl = T_slot @ inv(held)
                E_pl[:3, 3] += SAG                                     # the hand ends this much off its target at the bottom (gravity sag, frozen while moving)
                key = f"{side}|{slot[0]:.3f},{slot[1]:.3f}|{yaw:.2f}|{tag}"
                c = ROUTES.get(key)
                if c and max(abs(c["start"][k] - q_s[k]) for k in c["start"]) < 0.1:
                    E_end = ik.ee_pose(side, {**q_s, **c["down"][-1]})     # a saved route only if it ends where THIS grip puts the hand (it does not know the grip)
                    if np.linalg.norm(E_end[:3, 3] - E_pl[:3, 3]) < 0.005 and np.degrees(np.arccos(np.clip((np.trace(E_end[:3, :3].T @ E_pl[:3, :3]) - 1) / 2, -1, 1))) < 5:
                        per.append((0.0, slot, yaw, T_slot, E_pl, key, None))
                        continue
                sol, tabled = None, False
                tabs_ = [t_ for yk_ in (0.0, np.pi) for cl_ in ("x", "y") for t_ in [SLOT_IK.get(f"{side}|{slot[0]:.3f},{slot[1]:.3f}|{yk_:.2f}|{cl_}")] if t_]
                tabs_.sort(key=lambda t_: -float(ik.ee_pose(side, {**q_s, **t_})[:3, 0] @ E_pl[:3, 0]))   # the table pose whose fingers close the same way first
                for t_ in tabs_[:2]:                                   # the table's pose for this slot first: a solved pose a few mm away always converges
                    if sol is not None:
                        continue
                    seed_ = {**q_s, **(other_goal or {}), **t_}
                    sol = ik.solve(side, E_pl, seed_, iters=150)
                    if sol is not None:
                        q_pl = other_home({**seed_, **sol}, side) or other_home({**seed_, **sol}, side, park=True)   # home hand pose, else parked out of the way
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
                per.append((travel, slot, yaw, T_slot, E_pl, key, q_pl))
            cands += sorted(per, key=lambda c_: c_[0])                 # own slot first; within it the yaw that turns the arm least
        for travel, slot, yaw, T_slot, E_pl, key, q_pl in cands:
            E_pp = E_pl.copy()
            E_pp[2, 3] += 0.10
            c = ROUTES.get(key)
            if q_pl is None:
                wps = [{**q_s, **w} for w in c["wps"]]
                down = [{**q_s, **w} for w in c["down"]]
                dn = kit.plan("straight", side, wps[-1], ik.ee_pose(side, wps[-1]), E_pl, 0.01)   # this grip's own way down from the replayed top
                if dn:
                    down = dn
                fresh = False
                out.append(f"      (slot {slot}: saved route replayed)")
            else:
                up = kit.plan("straight", side, q_pl, E_pl, E_pp, 0.01)    # the vertical descent, worked out before moving (never let go in the air)
                if up is None:
                    out.append(f"      (slot {slot} yaw {np.degrees(yaw):.0f}: no straight descent)")
                    continue
                keys = kit.ARM["left"] + kit.ARM["right"] + list(TORSO_KEYS)
                wps = kit.route(q_s, {k: up[-1][k] for k in keys})
                via_ = False
                if wps is None:                                        # no direct path: by way of home (both arms and the torso at WORK), the held part kept
                    mid_ = {k: RB.WORK[k] for k in keys}
                    w1_ = kit.route(q_s, mid_)
                    w2_ = kit.route({**q_s, **mid_}, {k: up[-1][k] for k in keys}) if w1_ else None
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
            segs = {s_: lead.get(s_, []) + wps for s_ in ("left", "right")}   # lead-in and transfer on one spline: no stop in between
            T_box = np.eye(4)
            T_box[2, 3] = 0.0195
            q2 = kit.move(q, segs, {**kit.closed(side, width), **(kit.opened(other) if lead else {})}, {side: (held @ T_box, (0.084, 0.066, 0.039))})   # the socket in the hand checked too
            if q2 is q:
                ROUTES.pop(key, None)
                continue
            kit.arrive(q2, [side], tol=0.0015, rounds=3)               # a short closed-loop touch-up over the slot: the descent then lands within ~1 mm
            q = kit.move(q2, {side: down}, kit.closed(side, width), None, 0.4)
            if fresh:
                arm_keys = kit.ARM["left"] + kit.ARM["right"] + list(TORSO_KEYS)
                ROUTES[key] = {"start": {k: q_s[k] for k in arm_keys}, "wps": [{k: w[k] for k in arm_keys} for w in wps],
                               "down": [{k: w[k] for k in arm_keys} for w in down]}
                ROUTES_F.write_text(json.dumps(ROUTES))
            if np.linalg.norm(ik.ee_pose(side, q)[:3, 3] - E_pl[:3, 3]) > 0.02:
                out.append(f"   {name}: descent into slot {slot} blocked, trying the next")
                continue
            Ts_ = kit.true_T(name)
            off = max(np.linalg.norm(Ts_[:2, 3] - T_slot[:2, 3]), Ts_[2, 3] - T_slot[2, 3])
            if off > 0.02:                                             # the socket is not over its slot (hand pushed or stopped): lift back, never let go off the slot
                out.append(f"   {name}: hand stopped {off * 1000:.0f} mm short of slot {slot} "
                           f"({np.round((ik.ee_pose(side, kit.q_now())[:3, 3] - E_pl[:3, 3]) * 1000, 0)} mm, socket {np.round((kit.true_T(name)[:3, 3] - T_slot[:3, 3]) * 1000, 0)}), lifting back")
                q = kit.move(q, {side: down[::-1][1:]}, kit.closed(side, width), None, 0.8)
                ROUTES.pop(key, None)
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
            T_rel = est_T(name).copy()                                 # where the hand lets it go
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
        return None                                                    # still in the hand

    # ---- both arms at once: two face-up sockets, one per hand, picked and set in the two slots together
    def pick_both(nl, nr):
        """Plan both grasps on one torso pose (nothing moves unless both work), then reach, close and lift together. {side: (name, width, held)} or None."""
        nonlocal q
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
        q, ok = kit.go(q, {k: q_pre[k] for k in HOME_KEYS}, both_open)
        if not ok:
            return None
        kit.comp.clear()
        kit.arrive(q, ["left", "right"], tol=0.004, rounds=4)
        kit.plan("set_tight", True)
        kit.plan("set_ignore", [nl, nr])
        pl = kit.plan("straight", "left", q, cl[3], cl[2], 0.01)
        pr = kit.plan("straight", "right", q, cr[3], cr[2], 0.01)
        if pl and pr:
            q = kit.move(q, {"left": pl, "right": pr}, both_open, None, 0.35)
        kit.arrive(q, ["left", "right"])
        qm = kit.q_now()
        offs_ = {s_: (ik.ee_pose(s_, qm)[:3, 3] - c_[2][:3, 3]) * 1000 for s_, c_ in (("left", cl), ("right", cr))}
        if pl is None or pr is None or max(np.linalg.norm(ik.ee_pose(s_, qm)[:3, 3] - c_[2][:3, 3]) for s_, c_ in (("left", cl), ("right", cr))) > 0.005:
            out.append(f"   both hands: did not get down onto {nl} / {nr} (not closing)")
            ups = {s_: kit.plan("straight", s_, q, ik.ee_pose(s_, q), c_[3], 0.015) for s_, c_ in (("left", cl), ("right", cr))}
            q = kit.move(q, {s_: p_ for s_, p_ in ups.items() if p_}, both_open, None, 0.8)
            kit.plan("set_tight", False)
            return None
        shut = {**kit.closed("left", cl[1]), **kit.closed("right", cr[1])}
        q = kit.drive(q, {**q, **shut}, 10)
        bench.advance(6)
        held_g = {s_: inv(ik.ee_pose(s_, kit.q_now())) @ est_T(n_) for s_, n_ in (("left", nl), ("right", nr))}   # each part in its hand, from its estimate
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
        for s_, n_, c_ in (("left", nl, cl), ("right", nr, cr)):
            if not lifts.get(s_) or not holding(s_, c_[1]):
                fa_, fb_ = RB.FINGERS[s_]
                qn_ = kit.q_now()
                out.append(f"   {n_}: slipped out on its {c_[0]} pair (not that pair again) [hand at the grasp {np.round(offs_[s_], 1)} mm off, "
                           f"fingers {abs(qn_[fa_]) * 1000:.0f}/{abs(qn_[fb_]) * 1000:.0f} mm (part half-width {c_[1] * 500:.0f}), grasp {c_[5] * 1000:+.0f} mm off centre]")
                SLIPPED.add((n_, c_[0]))
                empty.append(s_)
                continue
            HOLD[n_] = (s_, held_g[s_])
            got[s_] = (n_, c_[1], held_g[s_])
        if empty and got:                                              # the empty hand opens and goes home, out of the way of the one still holding
            q = kit.drive(q, {**q, **{k: v for s_ in empty for k, v in kit.opened(s_).items()}}, 10)
            kit.obstacles([v[0] for v in got.values()])
            kit.note = f"{empty[0]} hand home (empty)"
            q, _ = kit.go(q, {k: RB.WORK[k] for s_ in empty for k in kit.ARM[s_]},
                          {**{k: v for s_ in empty for k, v in kit.opened(s_).items()}, **{k: v for s_, v_ in got.items() for k, v in kit.closed(s_, v_[1]).items()}})
        return got

    def place_both(got):
        """Both held sockets into their own slots on one move: the yaw that turns each arm least, one route, down together, let go together.
        {side: True / False (released) }, or None if no joint move was found (nothing moved, both still held)."""
        nonlocal q
        kit.obstacles([v[0] for v in got.values()])
        kit.plan("set_ignore", [v[0] for v in got.values()])           # the sockets in the hands are not obstacles
        sides = list(got)
        T_slots, E_pls = {}, {}
        slot_of = {}
        for side in sides:
            n_, w_, held_ = got[side]
            if not free_of(side):
                return None
            slot = slot_of[side] = free_of(side)[-1]                   # both hands: the outer slots (the inner pair puts the two wrists together)
            for yaw in (0.0, np.pi):
                T_slot = np.eye(4)
                T_slot[:3, :3] = R.from_euler("z", yaw).as_matrix()
                T_slot[:3, 3] = [slot[0], slot[1], skills.BIN_FLOOR + RELEASE_UP]
                E_pl = T_slot @ inv(held_)
                E_pl[:3, 3] += SAG
                T_slots[(side, yaw)], E_pls[(side, yaw)] = T_slot, E_pl
        best = None
        combos = [dict(zip(sides, ys)) for ys in ([(0.0,), (np.pi,)] if len(sides) == 1 else [(a_, b_) for a_ in (0.0, np.pi) for b_ in (0.0, np.pi)])]
        for yw in combos:
            from_table = False
            tab_both = dict(q)
            for s_ in sides:
                for cl_ in ("x", "y"):
                    t_ = SLOT_IK.get(f"{s_}|{slot_of[s_][0]:.3f},{slot_of[s_][1]:.3f}|{yw[s_]:.2f}|{cl_}")
                    if t_:
                        tab_both.update({k: v for k, v in t_.items() if k in kit.ARM[s_]})
                        tab_both.update({k: t_[k] for k in TORSO_KEYS})
                        break
            for base_ in (tab_both, dict(q), {**q, **{k: RB.WORK[k] for k in TORSO_KEYS}}):   # the table's poses first, then local (the picking lean, the home torso)
                q_pl = dict(base_)
                for side in sides:
                    sol = ik.solve(side, E_pls[(side, yw[side])], q_pl, iters=150)
                    if sol is None:
                        break
                    q_pl.update(sol)
                else:
                    sol = True
                if sol is not None:
                    from_table = base_ is tab_both
                    break
            if sol is None:                                            # one IK for both hands, torso free (the picking lean may not reach the bin)
                sol = kit.wait(curobo_client.ik, q, {f"ee_{s_}": E_pls[(s_, yw[s_])] for s_ in sides}
                               | ({} if len(sides) == 2 else {f"ee_{o_}": ik.ee_pose(o_, q) for o_ in ("left", "right") if o_ not in sides}))
                if sol is None:
                    continue
                q_pl = {**q, **{k: v for k, v in sol.items() if k in q}}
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
            if best is None or travel < best[0]:
                best = (travel, yw, q_pl, ups)
        if best is None:
            out.append("      (both hands: no slot pose for both)")
            return None
        _, yw, q_pl, ups = best
        aims = {s_: T_slots[(s_, yw[s_])] for s_ in sides}
        q_top = {**q_pl, **{k: v for s_ in sides for k, v in ups[s_][-1].items() if k in kit.ARM[s_]}}
        downs = {}
        for s_ in sides:                                               # each hand down its own straight line, the other hand at its top until the end
            downs[s_] = [{**q_top, **{k: w[k] for k in kit.ARM[s_]}} for w in ups[s_][::-1][1:]] + [{**q_top, **{k: q_pl[k] for k in kit.ARM[s_]}}]
        held_shut = {k: v for s_, (n_, w_, h_) in got.items() for k, v in kit.closed(s_, w_).items()}
        kit.note = "both hands: to the slots"
        wps = kit.route(q, {k: q_top[k] for k in HOME_KEYS})
        if wps is None:
            return None
        q2 = kit.move(q, {"left": wps, "right": wps}, held_shut)
        if q2 is q:
            return None
        kit.arrive(q2, sides, tol=0.0015, rounds=3)                    # short closed-loop touch-up over the slots
        q = kit.move(q2, downs, held_shut, None, 0.4)
        res = {}
        for side, (n_, w_, h_) in got.items():                        # a socket not over its slot is not let go
            Ts_ = kit.true_T(n_)
            if max(np.linalg.norm(Ts_[:2, 3] - aims[side][:2, 3]), Ts_[2, 3] - aims[side][2, 3]) > 0.02:
                out.append(f"   {n_}: not over its slot, kept in the {side} hand")
        let = {s_: v for s_, v in got.items() if max(np.linalg.norm(kit.true_T(v[0])[:2, 3] - aims[s_][:2, 3]), kit.true_T(v[0])[2, 3] - aims[s_][2, 3]) <= 0.02}
        loose = {k: v for s_, (n_, w_, h_) in let.items() for k, v in ajar(s_, w_, 0.006).items()}
        T_rel = {s_: est_T(v[0]).copy() for s_, v in let.items()}     # where each hand lets go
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
        for s_ in got:
            if s_ not in let:
                res[s_] = None                                         # kept in the hand (not over its slot)
        return res

    # ---- frontal handover: A (left) holds it, B (right) takes it level and turns the opening up
    PART_GEOM = {"socket": ((0.084, 0.066, 0.039), 0.0195, 0.0195),   # box, its centre along the part's z, where B's pads go along z
                 "peg": ((0.072, 0.054, 0.051), 0.0255, 0.0105)}      # peg: B's pads across the middle of the plate (the back grasp's place)

    def handover(name, width_a, held_a, turn=-90, A="left", kind="socket"):
        """A gives, B takes. A left: B is the right hand (y -). A right: everything mirrored in y. A socket face-down (opening along A's tool) and a peg pin up
        (pin against A's tool) both come out of B's -90 deg turn the way they go in: opening up / pin down."""
        nonlocal q
        dims_, zc_, mid_ = PART_GEOM[kind]
        B = "right" if A == "left" else "left"
        sy = 1.0 if A == "left" else -1.0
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
        E_Bw = grasp._ee(np.array([0, 0, 1.0]), np.array([0, sy, 0]), H, 0.22)        # B waits well back so A can turn the socket freely (and carry it in)
        sBw = ik.solve(B, E_Bw, {**q, **torso, **sA}, iters=150)
        goal = {**torso, **{k: sA[k] for k in kit.ARM[A]}}
        if sBw:
            goal.update({k: sBw[k] for k in kit.ARM[B]})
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
        Tn = kit.true_T(name)
        ctr = Tn[:3, 3] + Tn[:3, :3] @ np.array([0, 0, mid_])
        E_B = grasp._ee(np.array([0, 0, 1.0]), np.array([0, sy, 0]), ctr, 0.0)
        q, ok = kit.straight(q, B, ik.ee_pose(B, q), E_B, {**kit.closed(A, width_a), **kit.opened(B)}, tmin=0.45)   # straight in from the wait pose, no stop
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
            HOLD[name] = (A, HOLD[name][1] @ Rz90) if name in HOLD and HOLD[name][0] == A else HOLD.get(name)
            w_b = w_other
        q = kit.drive(q, {**q, **kit.closed(B, w_b)}, 6)
        f_B = [abs(kit.q_now()[f_]) for f_ in RB.FINGERS[B]]
        if not (min(f_B) > w_b / 2 - 0.008 and max(f_B) < 0.048):      # B closed on nothing (shut past it, or left open): A still has it; B lets go and backs off
            #                                                              (on a peg's 54 mm pair B's fingers read ~39 mm and hold: the opening rule alone is too strict here)
            out.append(f"   {name}: {B} hand closed on nothing at the handover, {A} keeps it (fingers {[round(abs(kit.q_now()[f_]) * 1000, 1) for f_ in RB.FINGERS[B]]} mm, part half-width {w_b * 500:.0f} mm)")
            q = kit.drive(q, {**q, **kit.opened(B)}, 8)
            E_bk = ik.ee_pose(B, q)
            E_bk[1, 3] += -sy * 0.12
            q, _ = kit.straight(q, B, ik.ee_pose(B, q), E_bk, {**kit.closed(A, width_a), **kit.opened(B)}, step=0.015, tmin=0.3)
            return None
        q = kit.drive(q, {**q, **kit.opened(A)}, 10)
        E_aw = ik.ee_pose(A, q)
        E_aw[1, 3] += sy * 0.15
        held_b = inv(ik.ee_pose(B, kit.q_now())) @ est_T(name)        # B's grip is known now (from A's): it turns the opening up on its way to the slot (place)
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
        for axes_ in (("x", "y"), ("y",), ("x",)):                     # the best grasp first; if its pair has no free slot (a 66 mm grip needs empty neighbours), each pair alone
            ch = grasp_plan(side, name, {**q, **{k: RB.WORK[k] for k in kit.ARM[o_]}}, quiet=True, axes=axes_)
            if ch is not None and place_ok(side, name, ch):
                return ch                                              # the grasp itself (the pick reuses it)
        return None

    def place_ok(side, name, ch):
        """With grasp `ch`, would `side` reach a free slot? (IK only)"""
        o_ = "right" if side == "left" else "left"
        held_ = inv(ch[2]) @ kit.true_T(name)                          # the socket in the hand as it will be held
        for slot in free_of(side, ch[1]):                              # any free slot (a 66 mm grip: neighbours empty)
            for yaw in (0.0, np.pi):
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
                        return True
        for slot in free_of(side, ch[1]):                              # last: the global IK, as placing itself does
            for yaw in (0.0, np.pi):
                T_slot = np.eye(4)
                T_slot[:3, :3] = R.from_euler("z", yaw).as_matrix()
                T_slot[:3, 3] = [slot[0], slot[1], skills.BIN_FLOOR + RELEASE_UP]
                q_h = {**q, **{k: RB.WORK[k] for k in HOME_KEYS}}
                sol_ = kit.wait(curobo_client.ik, q_h, {f"ee_{side}": T_slot @ inv(held_), f"ee_{o_}": ik.ee_pose(o_, q_h)})
                if sol_ is not None and max(abs(sol_.get(k, ch[4][k]) - ch[4][k]) for k in kit.ARM[side]) <= 2.0:
                    return True
        return False

    # ---- put a held socket back where it lay (a step after the pick failed)
    def set_back(side, name, width, held, T_rest, also_held=()):
        nonlocal q
        E_rest = T_rest @ inv(held)
        E_rest[2, 3] += 0.005
        E_above = E_rest.copy()
        E_above[2, 3] += 0.12
        kit.obstacles([name, *also_held])
        kit.note = f"{side}: set {name} back down"
        q2, ok = kit.go_pose(q, side, E_above, kit.closed(side, width))
        if not ok:
            return False
        q = q2
        kit.plan("set_tight", True)
        q, ok = kit.straight(q, side, E_above, E_rest, kit.closed(side, width), tmin=0.5)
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

    # ---- a socket on its side / standing: grip the horizontal pair that is not its axis, turn it 90 deg about the fingers, drop it from 2 cm
    def flip_drop(name):
        """Plan first, then move: for each hand, a grasp, the lift and a tilt that lands it face-up (face-down only if no hand can tip it face-up).
        Only a plan that works end to end is executed (no picking up just to put it back)."""
        nonlocal q
        T_rest = kit.true_T(name)
        Rm = T_rest[:3, :3]
        ax = "x" if abs(Rm[2, 0]) < abs(Rm[2, 1]) else "y"            # the more horizontal of the socket's x / y: turning about it stands the axis up
        near = "left" if T_rest[1, 3] > 0 else "right"
        if free_of("left") and not free_of("right"):                   # the hand that will put it in: it tips it over, on its own side
            near = "left"
        elif free_of("right") and not free_of("left"):
            near = "right"
        arms = (near, "right" if near == "left" else "left")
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
                    arms[1]: sorted(free_spots, key=lambda v_: np.linalg.norm(v_ - np.array([0.48, 0.0])))[:8]}   # the other hand: the middle (the placing hand reaches it)
        spots = spots_of[near]
        plan_ = None
        why_flip = []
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
        if plan_ is None:
            out.append(f"   {name}: no hand can pick it and tip it over (left where it is) [{'; '.join(why_flip[:6])}; {len(spots)} free spots]")
            for s_ in ("left", "right"):                               # why: each hand's grasp search, reasons logged
                if grasp_plan(s_, name, q) is None:
                    out.append(f"      ({s_}: no grasp at all)")
            return False
        side, want_up, deg, sgn, d_, ch_, lift_ = plan_
        r = pick(side, name, axes=(ax,), first=ch_, lift_to=lift_)      # lifted exactly as planned: the tilt starts where it was worked out
        if r is None:
            out.append(f"   {name}: the planned pick did not work")
            return False
        width = r[1]
        if d_.any():                                                   # carry it to the free spot at the same height
            E0 = ik.ee_pose(side, q)
            E1 = E0.copy()
            E1[:3, 3] += d_
            kit.note = f"{side}: carry {name} to a free spot"
            q, ok = kit.straight(q, side, E0, E1, kit.closed(side, width), step=0.015, tmin=0.5)
            out.append(f"   {name}: carried {np.linalg.norm(d_) * 100:.0f} cm to a free spot to tip it over")
        E = ik.ee_pose(side, q)
        Tn = kit.true_T(name)
        ctr = Tn[:3, 3] + Tn[:3, :3] @ np.array([0, 0, grasp.MID["socket"]])
        for deg_, sgn_ in [(deg, sgn)] + [(d_, s_) for d_ in (40, 55, 70) for s_ in (1.0, -1.0) if (d_, s_) != (deg, sgn)]:
            E_t, zz = tilt_of(E, deg_, sgn_, Tn, ctr)
            if (zz > 0) != want_up or abs(zz) < np.sin(np.radians(deg_)) - 0.05:
                continue
            kit.note = f"{side}: tilt {name} {deg_} deg and drop it"
            q2, ok = kit.straight(q, side, E, E_t, kit.closed(side, width), step=0.01, tmin=0.6)   # local only: a global IK here crossed the arms
            if not ok or q2 is q:
                continue
            q = q2
            q = kit.drive(q, {**q, **kit.opened(side)}, 10)
            HOLD.pop(name, None)
            EST.pop(name, None)                                        # fell: where it lies now is measured by the next look
            bench.advance(40)
            E_u = ik.ee_pose(side, q)
            E_u[2, 3] += 0.08                                          # straight up first (open fingers pass the fallen socket), then away
            q, _ = kit.straight(q, side, ik.ee_pose(side, q), E_u, kit.opened(side), step=0.015)
            E_b = ik.ee_pose(side, q)
            E_b[:3, 3] -= 0.06 * (E_b[:3, :3] @ np.array([0, 0, 1.0]))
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
    # ---- the flow
    socks = [n for n in kit.PARTS if n.endswith("_socket")]          # all five (dual too); the bin takes four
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
        used.extend(tuple(v) for v in skills.SLOTS.values())
        PLACED.update(in_bin)
    halted = False                                                     # a socket is stuck in a hand: nothing more this phase
    tried = set()
    flips = 0
    for pass_ in range(1, 8):                                          # after pass 1: turn ONE over, put it straight in, again only while a slot is free
        if pass_ > 1:
            todo = [n for n in socks if n not in in_bin and n not in tried and n in EST and rest_of(kit.true_T(n)) in ("side", "standing")]
            if halted or len(in_bin) >= GOAL or not todo or flips >= 6:
                break
            turned = False
            for n in todo:
                flips += 1
                if flip_drop(n):
                    turned = True
                    break
            if not turned:                                             # nothing could be turned over: the table is as it was, the same tries would fail again
                break
            look("after turning one over", clear=LAST_TILT[0], cam="left")
            rest = {n: rest_of(kit.true_T(n)) if (n in EST or n in HOLD) else "unseen" for n in socks}
            out.append("after turning over: " + ", ".join(f"{n.rsplit('_', 1)[0]} {r}" for n, r in rest.items() if n not in in_bin))
        ups_ = [n for n in socks if rest[n] == "up"]
        tried = set()
        while not halted and free_of("left") and free_of("right"):         # 0. two face-up: one per hand, both at once (if both grasps and the two arms clear)
            left_ = [n_ for n_ in ups_ if n_ not in in_bin and n_ not in tried]
            if len(left_) < 2:
                break
            got = None
            rests_ = {n_: kit.true_T(n_) for n_ in left_}
            for nl in sorted(left_, key=lambda n_: -kit.true_T(n_)[1, 3]):   # the left hand from the left side of the table
                for nr in sorted([n_ for n_ in left_ if n_ != nl], key=lambda n_: kit.true_T(n_)[1, 3]):
                    got = pick_both(nl, nr)
                    if got is not None:
                        break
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
                if stuck:
                    kit.note = "both home"
                    q, _ = kit.go(q, {k: RB.WORK[k] for k in HOME_KEYS},
                                  {**kit.opened("left"), **kit.opened("right"), **{k: v for s_, v_ in stuck.items() for k, v in kit.closed(s_, v_[1]).items()}})
                    out.append(f"   {[v[0] for v in stuck.values()]}: still in hand, socket phase stopped")
                    halted = True
        for n in [n for n in socks if rest[n] == "up" and n not in in_bin and n not in tried and not halted]:   # 1. face-up: straight in, one hand
            if len(in_bin) >= GOAL:
                break
            T_rest1 = kit.true_T(n)
            first = "left" if free_of("left") else "right"             # the arm on a free slot's side first
            r = None
            for arm in (first, "right" if first == "left" else "left"):
                ch_ = can_place(arm, n)                                # plan first: a hand that could not then reach a free slot does not pick it up
                if ch_ is None:
                    continue
                r = pick(arm, n, to_slot=True, first=ch_)
                if r is not None:
                    break
            if r is None:                                              # neither hand both picks it and reaches a free slot: moved to the middle by the one that picks it,
                for g_ in ("left", "right"):                           # then put in by the one that reaches the slot
                    o_r = "right" if g_ == "left" else "left"
                    if not free_of(o_r) or grasp_plan(g_, n, q, quiet=True) is None:
                        continue
                    T_r0 = kit.true_T(n).copy()
                    r_g = pick(g_, n)
                    if r_g is None:
                        out.append(f"   {n}: relay: the {g_} hand could not pick it")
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
                        set_back(g_, n, r_g[1], r_g[2], T_r0)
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
            elif res is None:                                              # still held: never drop it on the way home
                q, _ = kit.go(q, {k: RB.WORK[k] for k in HOME_KEYS}, {**kit.opened("left" if arm == "right" else "right"), **kit.closed(arm, width_h)})
                out.append(f"   {n}: still in the {arm} hand (no slot reachable), socket phase stopped")
                halted = True
                break
        for n in [n for n in socks if rest[n] == "down" and n not in in_bin and n not in tried]:                  # 2. not enough: face-down by the frontal handover
            if len(in_bin) >= GOAL or halted:
                break
            T_rest_ = kit.true_T(n)
            fr_ = free_of("left") or free_of("right") or []
            A_ = "right" if fr_ and np.mean([v[1] for v in fr_]) > 0 else "left"   # B is the hand on the side of the free slots (it reaches them); A gives
            r, relay = None, False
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
                    A_ = A_try
                    r = pick(A_, n, axes=HO_AXES, first=ch_)           # A on the y pair if it can, so B gets the x pair (fingers along the row in the bin)
                    break
                if r is not None:
                    break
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
            if res is None and hb:                                     # B holds it opening up: set it down so where it lay (face-up next pass)
                kit.obstacles([n])
                kit.note = f"{A_} hand away from the handover spot"     # A is still right at B's hand (its back-off was not played): move it home first
                pa_ = hb[2].get(A_) or []
                if pa_:
                    q = kit.move(q, {A_: pa_}, {**kit.opened(A_), **kit.closed(B_, hb[0])}, None, 0.5)
                q, _ = kit.go(q, {k: RB.WORK[k] for k in kit.ARM[A_]}, {**kit.opened(A_), **kit.closed(B_, hb[0])})
                Tb_ = kit.true_T(n)
                held_b_ = inv(ik.ee_pose(B_, kit.q_now())) @ Tb_
                sA_ = 1.0 if A_ == "left" else -1.0
                others_ = [kit.true_T(m)[:2, 3] for m in kit.PARTS if m != n and abs(kit.true_T(m)[0, 3]) < 1.5]
                downs_ = ([np.array([x_, sA_ * y_]) for y_ in (0.0, 0.05, 0.10) for x_ in (0.45, 0.40, 0.50)] if relay else []) + [T_rest_[:2, 3]]
                downs_ = [d_ for d_ in downs_ if all(np.linalg.norm(d_ - o_) > 0.11 for o_ in others_)] or [T_rest_[:2, 3]]
                put_ = False
                for d_ in downs_:                                      # relay: the middle (both hands reach), else where it lay
                    T_up_ = np.eye(4)
                    T_up_[:3, :3] = Tb_[:3, :3]
                    T_up_[:3, 3] = [d_[0], d_[1], TABLE]
                    if set_back(B_, n, hb[0], held_b_, T_up_):
                        put_ = True
                        break
                if put_ and relay:                                     # now face-up in the middle: A takes it straight into its slot
                    ch_r = can_place(A_, n)
                    r_r = pick(A_, n, to_slot=True, first=ch_r) if ch_r is not None else None
                    res_r = place(A_, n, r_r[1], r_r[2]) if r_r is not None else None
                    if res_r:
                        in_bin.append(n)
                        continue
                    if r_r is not None and res_r is None:
                        set_back(A_, n, r_r[1], r_r[2], T_up_)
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
    if not halted:                                                     # one trip home at the end (none between sockets: each pick takes the other arm home)
        kit.note = "both home"
        q, _ = kit.go(q, {k: RB.WORK[k] for k in HOME_KEYS}, {**kit.opened("left"), **kit.opened("right")})
    # ---- pegs: which socket sits in which slot (left wrist over the bin, part_net per top face), the pegs measured by the right wrist (rest, plate pose,
    #      shape), then pin-down pegs straight onto the socket of their shape (back grasp, carry, pin-first descent; keyed / d_flat: the other turn if short)
    from scipy.optimize import linear_sum_assignment
    PEG_REST = {}
    PEG_UNKNOWN = set()                                                # pegs whose shape is not known yet (pin down: only the plate's back shows)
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

    def bin_identify():
        nonlocal q, in_bin
        import part_net
        bin_ = list(in_bin)
        if not wrist_over("left", [EST[n][:2, 3] for n in bin_]):
            return
        kit.note = "pegs: which socket is where (left wrist over the bin)"
        img, img_r, K_, T_ = snap_wrist("left")
        f_d = None
        from concurrent.futures import ThreadPoolExecutor
        ex_ = ThreadPoolExecutor(1)
        f_d = ex_.submit(stereo_client.depth, img, img_r, K_, STEREO["left"])
        q, _ = kit.go(q, {k: RB.WORK[k] for k in kit.ARM["left"]}, {})
        depth = kit.wait(f_d.result)
        ex_.shutdown(wait=False)
        rviz_live.cloud(depth, img, K_, T_)
        for n in bin_:                                                 # each socket's top face measured: centre and yaw (the placement put it there to a few mm)
            T_n = EST[n]
            P_ = (T_n @ np.array([[sx * 0.042, sy * 0.033, 0.039, 1.0] for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]).T).T[:, :3]
            pc_ = (inv(T_) @ np.c_[P_, np.ones(4)].T).T[:, :3]
            uv_ = np.c_[K_[0, 0] * pc_[:, 0] / pc_[:, 2] + K_[0, 2], K_[1, 1] * pc_[:, 1] / pc_[:, 2] + K_[1, 2]].astype(np.int32)
            m_ = np.zeros(img.shape[:2], np.uint8)
            cv2.fillConvexPoly(m_, uv_, 1)
            m_ = cv2.dilate(m_, np.ones((21, 21), np.uint8)) > 0       # a margin round the estimate: the real top may sit a few mm aside
            pts = stereo6d.cloud(depth, K_, T_, m_)
            z_top = skills.BIN_FLOOR + 0.039
            top = pts[np.abs(pts[:, 2] - z_top) < 0.004]
            if len(top) < 200:
                out.append(f"      ({n}: {len(top)} top points in the bin: the placed pose kept)")
                continue
            T_m, w_, l_ = T_n.copy(), 0.0, 0.0
            for wide_ in (0.0, 0.03):                                  # not one clean top in its own rect: once more in a wider one (a socket ~3 cm off its slot)
              if wide_ and 80 <= max(w_, l_) <= 89 and 62 <= min(w_, l_) <= 71:
                  break
              T_m = T_n.copy()
              for it_ in range(4):                                         # this top only: its points within the current estimate's top face (+6 mm), measured again (a socket 2 cm off its slot: followed in steps)
                  rel_ = (top - T_m[:3, 3]) @ T_m[:3, :3]
                  near = top[(np.abs(rel_[:, 0]) < 0.048 + wide_) & (np.abs(rel_[:, 1]) < 0.039 + wide_)]
                  if len(near) < 200:
                      break
                  (cx_, cy_), (w_, l_), ang_ = cv2.minAreaRect((near[:, :2] * 1000).astype(np.float32))
                  a_ = np.radians(ang_)
                  ex_m = np.array([np.cos(a_), np.sin(a_), 0.0]) if w_ >= l_ else np.array([-np.sin(a_), np.cos(a_), 0.0])   # along the 84 mm side
                  if ex_m @ T_n[:3, 0] < 0:                              # the box alone is the same either way round: keep the side it was placed with
                      ex_m = -ex_m
                  T_m = np.eye(4)
                  T_m[:3, :3] = np.column_stack([ex_m, np.cross([0, 0, 1.0], ex_m), [0, 0, 1.0]])
                  T_m[:3, 3] = [cx_ / 1000, cy_ / 1000, skills.BIN_FLOOR]
            if not (80 <= max(w_, l_) <= 89 and 62 <= min(w_, l_) <= 71):   # not one clean top: keep the placed pose
                out.append(f"      ({n}: top measured {max(w_, l_):.0f} x {min(w_, l_):.0f} mm: not a clean top, the placed pose kept)")
                continue
            m_t = match_gt(T_m[:2, 3])
            out.append(f"      ({n}: top measured {max(w_, l_):.0f} x {min(w_, l_):.0f} mm, moved {np.linalg.norm(T_m[:2, 3] - T_n[:2, 3]) * 1000:.1f} mm; "
                       f"truth (log only): {m_t[2]:.1f} mm off, was {np.linalg.norm(GT(m_t[0])[:2, 3] - T_n[:2, 3]) * 1000:.1f})")
            EST[n] = T_m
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
        bin_net = os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "part_net_bin.pt"))
        preds = kit.wait(sam_client.classify, crops, "bin" if bin_net else "part")   # the net trained on this view (bingen.py): shape and key / flat side
        shp = list(shape_mod.SHAPES)
        cost = np.array([[-np.log(max(1e-6, pr_["probs"][part_net.CLASSES.index(f"{sh}_socket")])) for sh in shp] for pr_ in preds])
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
        PLACED.clear()
        PLACED.update(in_bin)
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
            np.save("/tmp/rt758_dev/head.tmp.npy", vis)
            os.replace("/tmp/rt758_dev/head.tmp.npy", "/tmp/rt758_dev/head.npy")
            cv2.imwrite(f"/tmp/rt758_dev/looks/seed{seed}_{time.strftime('%H%M%S')}_left_bin.png", cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
        except Exception as e_:                                        # noqa: BLE001
            out.append(f"      (bin image not saved: {e_})")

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
        q, _ = kit.go(q, {k: RB.WORK[k] for k in kit.ARM["right"]}, {})
        depth, inst = kit.wait(lambda: (f_d.result(), f_m.result()))
        ex_.shutdown(wait=False)
        rviz_live.cloud(depth, img, K_, T_)
        inst = [d for d in inst if d["kind"] == "peg"]
        preds = kit.wait(sam_client.classify, [part_net.crop(img, d["mask"]) for d in inst])
        dets_ = []
        for d, pr in zip(inst, preds):
            mk = cv2.erode(d["mask"].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            pts = stereo6d.cloud(depth, K_, T_, mk)
            pts = pts[(pts[:, 2] > TABLE + 0.003) & (pts[:, 2] < TABLE + 0.12)]
            if len(pts) < 50:
                continue
            z_top = float(np.percentile(pts[:, 2], 97))
            h = z_top - TABLE
            top = pts[pts[:, 2] > z_top - 0.006]
            (cx, cy), (w_, l_), ang = cv2.minAreaRect((top[:, :2] * 1000).astype(np.float32))
            if cx / 1000 > 0.59 and abs(cy / 1000) < 0.20:             # in the bin: already put in
                continue
            if h > 0.040 and min(w_, l_) > 40:                         # the plate's back on top (72 x 54): pin down
                rest_, zc, up_ = "down", TABLE + 0.051, False
            elif h > 0.040 and max(w_, l_) > 45:                       # a long narrow top (the plate's edge, 72 or 54 x 21): on its side
                rest_, zc, up_ = "side", TABLE, True
            elif h > 0.040:                                            # a small top (the pin's end, ~27 mm): the plate lies on the table, pin up
                plate = pts[(pts[:, 2] > TABLE + 0.012) & (pts[:, 2] < TABLE + 0.026)]
                if len(plate) > 30:
                    (cx, cy), (w_, l_), ang = cv2.minAreaRect((plate[:, :2] * 1000).astype(np.float32))
                rest_, zc, up_ = "up", TABLE, True
            else:
                rest_, zc, up_ = "side", TABLE, True
            a_ = np.radians(ang)
            ex = np.array([np.cos(a_), np.sin(a_), 0.0]) if w_ >= l_ else np.array([-np.sin(a_), np.cos(a_), 0.0])
            z = np.array([0, 0, 1.0 if up_ else -1.0])
            T = np.eye(4)
            T[:3, :3] = np.column_stack([ex, np.cross(z, ex), z])
            T[:3, 3] = [cx / 1000, cy / 1000, zc]
            if rest_ == "side":                                        # on its side: x along the plate's edge on top, the pin level, to the side its points reach out to
                ey_ = np.cross([0, 0, 1.0], ex)
                rel_ = (pts[:, :2] - np.array([cx, cy]) / 1000) @ ey_[:2]
                far_p, far_n = int((rel_ > 0.018).sum()), int((rel_ < -0.018).sum())   # beyond half the plate's thickness (10.5 mm) from its mid-plane: only the pin
                sgn_ = 1.0 if far_p >= far_n else -1.0
                zp_ = ey_ * sgn_
                T[:3, :3] = np.column_stack([ex, np.cross(zp_, ex), zp_])
                T[:3, 3] = np.array([cx / 1000, cy / 1000, TABLE + h / 2]) - zp_ * 0.0105   # the plate's back face centre (the edge on top is mid-thickness)
                PEG_SIDE_DIM[len(dets_)] = (max(w_, l_) / 1000, h)
            dets_.append((T, rest_, pr["probs"]))
        side_dims = dict(PEG_SIDE_DIM)
        PEG_SIDE_DIM.clear()
        if not dets_:
            out.append("   pegs: the right wrist saw none")
            return False
        shp = list(shape_mod.SHAPES)
        head_ = {n: EST[n][:2, 3] for n in EST if n.endswith("_peg") and n not in PEG_UNKNOWN}   # named by the head scan (part_net on its view) or seen held; never a placeholder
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
        left_names = [f"{sh}_peg" for sh in shp if f"{sh}_peg" not in used_]
        for i in range(len(dets_)):                                    # pin down (or no head name): a placeholder name, the shape read from below later
            if names_d[i] is None and left_names:
                names_d[i] = left_names.pop(0)
                PEG_UNKNOWN.add(names_d[i])
        for n in [n for n in EST if n.endswith("_peg")]:
            del EST[n]
        rows_ = []
        for i, n in enumerate(names_d):
            if n is None:
                continue
            j = shp.index(n.rsplit("_", 1)[0])
            EST[n], PEG_REST[n] = dets_[i][0], dets_[i][1]
            if i in side_dims:
                PEG_SIDE_DIM[n] = side_dims[i]
            m_ = min((m for m in kit.PARTS if m.endswith("_peg")), key=lambda m: np.linalg.norm(GT(m)[:2, 3] - dets_[i][0][:2, 3]))
            Tt = GT(m_)
            out.append(f"      (peg {n}: est origin {np.round(dets_[i][0][:3, 3], 3)} z {np.round(dets_[i][0][:3, 2], 2)} x {np.round(dets_[i][0][:3, 0], 2)}; "
                       f"truth {m_}: origin {np.round(Tt[:3, 3], 3)} z {np.round(Tt[:3, 2], 2)} x {np.round(Tt[:3, 0], 2)})")
            rows_.append(f"{shp[j]} {dets_[i][1]} ({'right' if m_ == n else 'is ' + m_.rsplit('_', 1)[0]}, {np.linalg.norm(Tt[:2, 3] - dets_[i][0][:2, 3]) * 1000:.0f} mm, "
                         f"pin {'up' if Tt[2, 2] > 0.9 else 'down' if Tt[2, 2] < -0.9 else 'side'})")
        out.append("   pegs seen by the right wrist [truth, log only]: " + "; ".join(rows_))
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

    def fit_held(s_, n, left_, right_, K_, T_, m_half, T_now):
        """The held peg's place in the hand from the head's stereo: the plate's points (in the estimated peg frame, below the pin) fitted with the
        plate box (72 x 54 x 21 mm) by a shift; the held transform corrected by it (it slips along the fingers). None if too few points."""
        from scipy.optimize import least_squares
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
        held_new = HOLD[n][1] @ Toff
        T_tr = GT(min((m for m in kit.PARTS if m.endswith("_peg")), key=lambda m: np.linalg.norm(GT(m)[:3, 3] - T_now[:3, 3])))
        h_tr = inv(ik.ee_pose(s_, kit.q_now())) @ T_tr                # log only
        out.append(f"      ({n}: plate fitted to {len(plate)} stereo points: shift {np.round(off[:3] * 1000, 1)} mm, turn {np.degrees(off[3]):+.1f} deg, rms {np.sqrt(np.mean(r_.fun ** 2)) * 1000:.1f} mm; "
                   f"truth (log only): hand estimate off {np.round((HOLD[n][1][:3, 3] - h_tr[:3, 3]) * 1000, 1)} mm -> {np.round((held_new[:3, 3] - h_tr[:3, 3]) * 1000, 1)} mm)")
        return held_new

    def peg_from_head(s_, n, pre=None, width=0.054):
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
        for view_ in range(1):                                         # one view: turned 90 deg about the pin for a second one the peg slipped out of the fingers
            pre_ = pre if view_ == 0 and pre and not kit.plan("hits", {**q, **{k: RB.WORK[k] for k in TORSO_KEYS}, **pre[0]}, box_) else show_solve(s_, held, {**q, **q_back}, skip=used)
            if pre_ is None:
                out.append(f"   {n}: no {'' if view_ == 0 else 'second '}pose that shows it to the head camera")
                break
            sol_, vis_, ci_ = pre_
            used.append(ci_)
            out.append(f"      ({n}: view {view_ + 1}, its pin {np.degrees(np.arccos(np.clip(vis_, -1, 1))):.0f} deg off the camera's line of sight)")
            kit.note = f"pegs: {n} shown to the head camera (view {view_ + 1})"
            q, ok_ = kit.go(q, {**{k: sol_[k] for k in kit.ARM[s_]}, **{k: RB.WORK[k] for k in TORSO_KEYS}}, kit.closed(s_, width), box_)
            bad_ = [sol_]
            while not ok_ and len(bad_) < 4:                           # its way blocked (a part on the table under the arm): another show pose
                alt_ = show_solve(s_, held, {**q, **q_back}, skip=used[:-1], bad=bad_)
                if alt_ is None:
                    break
                sol_, vis_, _ = alt_
                bad_.append(sol_)
                q, ok_ = kit.go(q, {**{k: sol_[k] for k in kit.ARM[s_]}, **{k: RB.WORK[k] for k in TORSO_KEYS}}, kit.closed(s_, width), box_)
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
            small_ = left_.reshape(480, 2, 640, 2, 3).mean(axis=(1, 3)).astype(np.uint8)
            T_now = ik.ee_pose(s_, kit.q_now()) @ held
            truth_ = min((m for m in kit.PARTS if m.endswith("_peg")), key=lambda m: np.linalg.norm(GT(m)[:3, 3] - T_now[:3, 3]))   # log only
            inst = kit.wait(sam_client.parts, small_)
            m_peg = part_net.peg_mask([d0["mask"] for d0 in inst], K_, T_, T_now, 0.5)   # SAM's pieces of the held peg joined (plate + pins)
            if m_peg is None:
                out.append(f"   {n}: no mask on the held peg in the head view")
                continue
            crop_ = part_net.crop(small_, m_peg)
            pr = kit.wait(sam_client.classify, [crop_], "held")[0]    # the net trained on this view (showgen.py)
            side_w = T_[:3, :3] @ np.asarray(pr["axis"], float)        # the held net's second output: where the key / flat side (peg +x) points
            side_votes.append(float(side_w @ T_now[:3, 0]))
            if view_ == 0:                                             # where the peg really sits in the hand: the plate (72 x 54 x 21) fitted to the head's stereo points
                h_fit = fit_held(s_, n, left_, right_, K_, T_, m_peg, T_now)
                held = held if h_fit is None else h_fit
                box_ = {s_: (held @ T_PBOX, PEG_BOX)}
            pv = np.array([pr["probs"][part_net.CLASSES.index(f"{sh}_peg")] for sh in shape_mod.SHAPES])   # all five peg classes
            pv = pv / max(1e-9, pv.sum())
            comb = pv if comb is None else comb * pv / max(1e-12, (comb * pv).sum())
            best = shape_mod.SHAPES[int(np.argmax(comb))]
            out.append(f"   {n}: view {view_ + 1}: " + ", ".join(f"{sh} {v:.2f}" for sh, v in sorted(zip(shape_mod.SHAPES, pv), key=lambda kv: -kv[1]))
                       + f"; together: {best} {comb.max():.2f} (truth, log only: {truth_.rsplit('_', 1)[0]})")
            try:
                os.makedirs("/tmp/rt758_dev/showdata", exist_ok=True)
                np.savez_compressed(f"/tmp/rt758_dev/showdata/s{seed}_{time.strftime('%H%M%S')}_{truth_}.npz", crop=crop_, label=truth_)
                vis = cv2.resize(left_.copy(), (960, 720))
                cv2.putText(vis, f"view {view_ + 1}: {best} {comb.max():.2f}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 40, 40), 3)
                np.save("/tmp/rt758_dev/head.tmp.npy", vis)
                os.replace("/tmp/rt758_dev/head.tmp.npy", "/tmp/rt758_dev/head.npy")
                cv2.imwrite(f"/tmp/rt758_dev/looks/seed{seed}_{time.strftime('%H%M%S')}_head_shown{view_ + 1}_{n}.png", cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
            except Exception as e_:                                    # noqa: BLE001
                out.append(f"      (show image not saved: {e_})")
            if comb.max() >= 0.8:
                break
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
        return (best if comb.max() >= 0.8 else None), float(comb.max())   # unsure: not put in

    def pick_peg_back(n, sh_plan, check_insp=False, only=None):
        """A pin-down peg picked by its plate's back (deep back grasp), lifted. Its socket is not known before the look: the pick is planned against an
        empty bin socket this hand reaches, else against a spot in the middle of the table (only the pick and the lift are used). (side, plan) or None."""
        nonlocal q
        kit.note = f"pegs: pick {n} (pin down)"
        T_mid = np.eye(4)                                              # a stand-in target right where it lies (the carry is not used: whoever picks it reaches it)
        T_mid[:3, :3] = R.from_euler("z", np.arctan2(EST[n][1, 0], EST[n][0, 0])).as_matrix()
        T_mid[:3, 3] = [EST[n][0, 3], EST[n][1, 3], TABLE]
        targets_ = [(sh_e, EST[f"{sh_e}_socket"]) for sh_e in [sh_plan] + [m.rsplit("_", 1)[0] for m in in_bin if m.rsplit("_", 1)[0] != sh_plan]] + [(sh_plan, T_mid)]
        ph = None
        q_aj = {**q, **ajar("left", grasp.WIDTH["peg"]["y"], 0.010), **ajar("right", grasp.WIDTH["peg"]["y"], 0.010)}   # planned with the fingers just open (neighbours close by)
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
                    p_t = kit.plan("peg_pick", s_t, q_aj, EST[n])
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
        q, ok_ = kit.go(q, {k: v for k, v in p_[0][0].items() if k.startswith(s_ + "_arm") or k.startswith("torso")}, op)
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
        HOLD[n] = (s_, p_[1])
        q = kit.move(q, {s_: p_[0][1][1]}, cl, {s_: p_[3]}, 0.8)      # lifted
        kit.settle(q)
        return (s_, p_, pre_) if check_insp else (s_, p_)

    def relay_insert(s_, n, sh, width, force_turn=None):
        """Hand s_ holds peg n (pin down, shape known) but does not reach its socket: set down pin down in the middle, the other hand takes it by its
        plate's back and puts it in."""
        nonlocal q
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
        tries_ = [(xy_, yaw_, True) for xy_ in free_[:4] for yaw_ in (0, 90, -90, 180)] + [(xy_, yaw_, False) for xy_ in free_ for yaw_ in (0, 90, -90, 180)]
        for xy_, yaw_, need_other in tries_:                           # first a way it lies that the other hand can take into the socket, else any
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
            if ok_d:
                PEG_REST[n] = "down"
                q, _ = kit.go(q, {k: RB.WORK[k] for k in kit.ARM[s_]}, kit.opened(s_))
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
            k_[[kit.names.index(j) for j in kit.ARM[side]]] = SOFT_KX
        bench.arm.set_gains(kps=(kp0 * k_)[None], kds=(kd0 * np.sqrt(k_))[None])

    def insert_held(s_, n, sh, held, width, box, key_known=False, retry=True, force_turn=None):
        """Hand s_ holds peg n pin down (`held`): carried over the socket of shape `sh`, pin first down, the other turn if it stops short (keyed / d_flat),
        let go, hand up and home. True if it went in."""
        nonlocal q
        Ts = EST[f"{sh}_socket"]
        cl, op = kit.closed(s_, width), kit.opened(s_)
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
        tail = kit.plan("peg_tail", s_, q, held, Ts, turns, box)
        if tail is None:
            kit.plan("set_tight", True)
            tail = kit.plan("peg_tail", s_, q, held, Ts, turns, box)
            kit.plan("set_tight", False)
        if tail is None:                                               # the arm is on an IK branch that does not reach (after a handover): over the socket by the
            why_ = kit.plan("pt_why")                                  # whole-body planner's own IK first, then the rest from there
            for turn_ in turns[:2]:                                    # one move over the socket (not one per turn: a round peg has 12), then every turn from there
                q2_, ok_ = kit.go_pose(q, s_, motion_over(Ts, 0.12, turn_) @ inv(held), cl, {s_: box})
                if not ok_:
                    continue
                q = q2_
                tail = kit.plan("peg_tail", s_, q, held, Ts, turns, box)
                if tail is not None:
                    out.append(f"   {n}: over its socket by a fresh arm pose first (turn {np.degrees(turn_):.0f})")
                break
        if tail is None:
            out.append(f"   {n}: the {s_} hand has no way to the {sh} socket ({why_})")
            return False
        q = kit.move(q, {s_: tail[0][1][0] + tail[0][1][1] + tail[0][1][2]}, cl, {s_: tail[3]})   # carry, turn, over the socket
        kit.settle(q)
        held, turn = tail[1], tail[2]
        pth = kit.plan("straight", s_, q, motion_over(Ts, 0.045, turn) @ inv(held), motion_over(Ts, 0.017, turn) @ inv(held), 0.001)
        kit.obstacles([n] + list(in_bin))                              # the last 28 mm straight down: the plate (72 x 54) stays over this socket's top (84 x 66)
        soft_arm(s_, True)                                             # pin first in a compliant arm: a pin on the rim gives way, it does not shove the socket
        bench.advance(20)
        kit.arrive(q, [s_], tol=0.001, rounds=6)                       # a closed-loop touch-up over the socket in that softer arm (it sags more), as the sockets get over their slots
        if pth:
            q = kit.move(q, {s_: pth}, cl, {s_: tail[3]}, 1.5)        # pin first, slow
        bench.advance(30)
        short = ik.ee_pose(s_, kit.q_now())[2, 3] - (motion_over(Ts, 0.017, turn) @ inv(held))[2, 3]
        out.append(f"   {n}: hand {short * 1000:+.1f} mm from where it was sent (turn {np.degrees(turn):.0f})")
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

        asym_ = sh in ("keyed", "d_flat", "dual")                     # the other way round does not fit: a peg stopped well up (> 6 mm) is turned first, no pushing
        if short > 0.004 and not (asym_ and short > 0.006):
            short = search(turn, short)
        if n_try_ or n_skip_:
            out.append(f"      ({n}: search round the spot: {n_try_} probes, {n_skip_} without a straight path, {short * 1000:.1f} mm short after)")
        if short > 0.004 and sh in ("keyed", "d_flat", "dual"):       # the key / flat (or the dual pins, not quite centred) the other way: up, the turned pose solved afresh (the wrist cannot spin 180 in place), down
            pth = kit.plan("straight", s_, q, ik.ee_pose(s_, q), motion_over(Ts, 0.045, turn) @ inv(held), 0.015)
            if pth:
                q = kit.move(q, {s_: pth}, cl, {s_: tail[3]}, 0.8)
            E2 = motion_over(Ts, 0.045, turn + np.pi) @ inv(held)
            sol2 = None
            for seed2 in (q, {**q, **{k: RB.WORK[k] for k in kit.ARM[s_]}}):
                sol2 = ik.solve(s_, E2, seed2, iters=200)
                if sol2 is not None:
                    break
            ok2 = False
            if sol2 is not None:
                q, ok2 = kit.go(q, {k: sol2[k] for k in kit.ARM[s_]}, cl, {s_: tail[3]})
            if not ok2:                                                # the whole-body planner's own IK and path, the held peg kept
                q, ok2 = kit.go_pose(q, s_, E2, cl, {s_: tail[3]})
            pth = kit.plan("straight", s_, q, E2, motion_over(Ts, 0.017, turn + np.pi) @ inv(held), 0.001) if ok2 else None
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
                short = search(turn + np.pi, short)
            if n_try_ or n_skip_:
                out.append(f"      ({n}: search round the turned pose: {n_try_} probes in all, {short * 1000:.1f} mm short after)")
        soft_arm(s_, False)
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
                return insert_held(s_, n, sh, held2, width, (held2 @ inv(held) @ box[0], box[1]), key_known, retry=False, force_turn=force_turn)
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
            return "out"                                           # not in: set down, its socket stays empty
        op_r = ajar(s_, width, 0.008)                                  # just open: wide open the fingers would reach into the next socket
        q = kit.drive(q, {**q, **op_r}, 30)                            # let go (the fingertips stand proud of the plate: it drops the last mm)
        HOLD.pop(n, None)
        E_up = ik.ee_pose(s_, q)
        E_up[2, 3] += 0.10
        pth = kit.plan("straight", s_, q, ik.ee_pose(s_, q), E_up)
        if pth:                                                        # straight up from where it let go: played without the check (it starts between the sockets)
            q = kit.play(q, kit.plan("trajectory", q, {s_: pth}, None, kit.VMAX, 1.0 / 60, 0.6, False), op_r)
        else:
            out.append(f"   {n}: no straight way up after letting go")
        kit.obstacles([])
        q, _ = kit.go(q, {k: RB.WORK[k] for k in kit.ARM[s_]}, op)
        return "in"

    def tip_peg(n, degs=(45, 55, 40)):
        """A peg on its side tipped pin up the way the sockets are: taken from above by the plate's two end faces (the pin stands out of the plate's
        middle, clear of the fingers), carried to a free spot, held 2 cm over the table, tilted 40 deg about the fingers (pin going up), let go: it
        falls onto its plate's back. True if it was let go so (the next look tells how it lies)."""
        nonlocal q
        T0 = EST[n]
        L_, h_ = PEG_SIDE_DIM.get(n, (0.072, 0.054))
        width = 0.054 if h_ > 0.063 else 0.072 if h_ < 0.045 else (0.072 if L_ > 0.063 else 0.054)   # the edge on top is the plate side that does not stand up (the height is the surer read)
        c = T0[:3, 0] - T0[2, 0] * np.array([0, 0, 1.0])
        c /= np.linalg.norm(c)
        mid_ = T0[:3, 3] + T0[:3, 2] * 0.0105                          # the plate's middle (the edge on top is above it)
        pads = np.array([mid_[0], mid_[1], TABLE + max(0.030, h_ - 0.018)])
        side = "right" if mid_[1] < 0 else "left"
        kit.obstacles([n])
        for side_ in (side, "left" if side == "right" else "right"):
            for sg in (1.0, -1.0):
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
                E_u[2, 3] += 0.06
                q, ok_ = kit.straight(q, side_, ik.ee_pose(side_, q), E_u, cl_, box_, tmin=0.4)
                others_ = [(kit.true_T(m)[:2, 3], 0.03 if m.endswith("_socket") else 0.0) for m in kit.PARTS if m != n and abs(kit.true_T(m)[0, 3]) < 0.6]
                sy_ = -1.0 if side_ == "right" else 1.0
                here_ = (E_u @ held)[:2, 3]
                own_ = sorted(((x_s, sy_ * y_s) for x_s in np.arange(0.36, 0.53, 0.03) for y_s in np.arange(0.04, 0.31, 0.03)), key=lambda v: np.linalg.norm(np.array(v) - here_))
                far_ = sorted(((x_s, -sy_ * y_s) for x_s in np.arange(0.36, 0.53, 0.03) for y_s in np.arange(0.18, 0.31, 0.03)), key=lambda v: np.linalg.norm(np.array(v) - here_))
                cands_ = [v for vs_, clr_ in ((own_, 0.15), (own_, 0.12), (far_, 0.15)) for v in vs_
                          if all(np.linalg.norm(np.array(v) - o) >= clr_ + e_ for o, e_ in others_)]   # its own side well clear, then less, then the far part of the other side (never the middle: the handovers are there)
                for xy_ in cands_:                                     # a free spot (it is picked from above next; it rolls a few cm as it falls)
                    E_s = E_u.copy()
                    E_s[:2, 3] += np.array(xy_) - here_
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
                if not tilted_:
                    out.append(f"   {n}: could not tilt it (set back down)")
                    set_back(side_, n, width, held, T0)
                    return False
                TIP_AT[n] = ctr_[:2].copy()                            # where it was let go (its name follows it there)
                q = kit.drive(q, {**q, **kit.opened(side_)}, 10)       # let go: it falls onto its back
                bench.advance(60)
                HOLD.pop(n, None)
                EST[n] = ik.ee_pose(side_, q) @ held                   # roughly where it fell (the next look measures it)
                PEG_REST[n] = "?"
                E_u2 = ik.ee_pose(side_, q)
                E_u2[:3, 3] -= E_u2[:3, 2] * 0.06                      # back along the tool (the hand is tilted: straight up could turn the wrist into the body)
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
                q, ok_ = kit.straight(q, A, Tp, Tg, aj_, tmin=0.6)
                if not ok_:
                    why_t.append(f"{axis}{off_ * 1000:+.0f}: descent blocked ({kit.plan('last_hit')})")
                    continue
                width = grasp.WIDTH["peg"][axis]
                kit.arrive(q, [A])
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
                return width, held
        out.append(f"   {n}: the {A} hand has no grasp from above on it [{'; '.join(why_t[:4])}]")
        return None

    def peg_phase():
        """1. pin-up pegs (their shape seen) whose socket is in the bin: taken from above, handed over (the taker turns the pin down), put in.
        2. pin-down pegs (shape unseen): picked by their plate's back, shown to the other wrist from below, put in if their socket is in the bin."""
        nonlocal q
        t_p = time.time()
        bin_identify()
        if not peg_look():
            return
        done_ = []
        empty_ = lambda: [m.rsplit("_", 1)[0] for m in in_bin if m.rsplit("_", 1)[0] + "_peg" not in done_]   # noqa: E731
        for pass_ in range(2):                                         # a second go if sockets are still empty and the first one got somewhere (a neighbour moved away)
            if pass_ == 1:
                if not empty_():
                    break
                out.append(f"   pegs: second pass for {empty_()}")
                kit.obstacles([])
                q, _ = kit.go(q, {k: RB.WORK[k] for k in HOME_KEYS}, {**kit.opened("left"), **kit.opened("right")})
                if not peg_look():
                    break
            T_box = np.eye(4)
            T_box[2, 3] = 0.0255
            tip_now_ = pass_ == 1 or not any(PEG_REST.get(m) == "down" for m in EST if m.endswith("_peg"))   # side pegs tipped once the others are in (a crowded table: tipping knocks them about)
            tip_tries_ = {}
            while tip_now_:                                                # one at a time, each looked at again before the next (it rolls, it knocks others)
                side_ = [n for n in EST if n.endswith("_peg") and PEG_REST.get(n) == "side" and n not in PEG_UNKNOWN
                         and n.rsplit("_", 1)[0] in empty_() and tip_tries_.get(n, 0) < 2]
                if not side_:
                    break
                n = side_[0]
                tip_tries_[n] = tip_tries_.get(n, 0) + 1
                if tip_tries_[n] == 2:
                    out.append(f"   {n}: still on its side: tipped again, further")
                if not tip_peg(n, (45, 55, 40) if tip_tries_[n] == 1 else (60, 70, 50)):
                    tip_tries_[n] = 2
                    continue
                TIPPED.add(n)
                known_ = {m for m in EST if m.endswith("_peg") and m not in PEG_UNKNOWN}   # where it lies now (and how) measured again, not taken from the hand
                peg_look()
                PEG_UNKNOWN.difference_update(known_ & set(EST))
            ups = [n for n in EST if n.endswith("_peg") and PEG_REST.get(n) == "up" and n not in PEG_UNKNOWN and n.rsplit("_", 1)[0] in empty_()]
            downs = [n for n in EST if n.endswith("_peg") and PEG_REST.get(n) == "down"]
            out.append(f"   pegs: pin up, shape seen, socket in the bin (handover): {ups}; pin down (shape read from below after the pick): {len(downs)}")
            for n in ups:                                                  # 1. known shapes first
                sh = n.rsplit("_", 1)[0]
                A = "left" if EST[f"{sh}_socket"][1, 3] < 0 else "right"   # the taker (B) is the hand on its socket's side; the giver picks it (else the other way)
                T_up0_ = EST[n].copy()
                r = pick_peg_top(A, n)
                if r is None and n not in HOLD:                            # out of this hand's reach: the other hand picks it (and hands it over the other way)
                    A = "left" if A == "right" else "right"
                    q, _ = kit.go(q, {k: RB.WORK[k] for k in HOME_KEYS}, {**kit.opened("left"), **kit.opened("right")})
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
                if pa_ or pb_:                                             # A backs off, B turns the pin down (overlapped, as for the sockets)
                    m_ = len(pa_) // 3
                    n_ = max(len(pa_), m_ + len(pb_), 1)
                    segs = {}
                    if pa_:
                        segs[A] = pa_ + [pa_[-1]] * (n_ - len(pa_))
                    if pb_:
                        segs[B] = [dict(q)] * m_ + pb_ + [pb_[-1]] * (n_ - m_ - len(pb_))
                    q = kit.move(q, segs, {**kit.opened(A), **kit.closed(B, w_b)}, {B: (held_b @ T_box, (0.072, 0.054, 0.051))}, 0.6)
                q, _ = kit.go(q, {k: RB.WORK[k] for k in kit.ARM[A]}, kit.opened(A))
                if sh in ("keyed", "d_flat") or n in TIP_AT:              # the key / flat side matters, or it was tipped over (its name carried by where it fell):
                    HOLD[n] = (B, held_b)                                  # shown to the head first (B holds it pin down, pin along its tool: the held net's view)
                    seen_, p_s = peg_from_head(B, n, show_solve(B, held_b, kit.q_now()), w_b)
                    if seen_ is not None and seen_ != sh and p_s >= 0.9:  # the held view, sure and close up, wins over the name it had
                        m_ = f"{seen_}_peg"
                        out.append(f"   {n}: the head scan said {sh}, the held view says {seen_} ({p_s:.2f}): it is the {seen_} peg")
                        if m_ in EST:
                            EST[n], EST[m_] = EST[m_], EST[n]
                            PEG_REST[n], PEG_REST[m_] = PEG_REST.get(m_), PEG_REST.get(n)
                        HOLD[m_] = HOLD.pop(n)
                        if n in PEG_SIDE:
                            PEG_SIDE[m_] = PEG_SIDE.pop(n)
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
                ok_ = insert_held(B, n, sh, held_b, w_b, (held_b @ T_box, (0.072, 0.054, 0.051)))
                if ok_ is False or isinstance(ok_, tuple):                 # the taker does not reach that socket (or that turn): set down pin down, the other hand puts it in
                    ok_ = relay_insert(B, n, sh, w_b, ok_[1] if isinstance(ok_, tuple) else None)
                if ok_ == "in":
                    done_.append(n)
            GRIP = grasp.WIDTH["peg"]["y"]                                 # the back grasp closes on the 54 mm pair
            kit.obstacles([])
            kit.note = "pegs: both hands home"
            q, _ = kit.go(q, {k: RB.WORK[k] for k in HOME_KEYS}, {**kit.opened("left"), **kit.opened("right")})
            i_d = -1
            while i_d + 1 < len(downs):                                    # 2. only while bin sockets are still empty: pick an unknown one, look at it
                i_d += 1
                n = downs[i_d]
                if not empty_():
                    break
                T0_ = EST[n].copy()
                r_ = pick_peg_back(n, empty_()[0], check_insp=True)       # only picked if the inspection poses work from the lift (no pick just to put back)
                if r_ is None:
                    continue
                s_, p_, pre_ = r_
                seen_, pb_ = peg_from_head(s_, n, pre_)                    # shown to the head camera; five classes, no candidate list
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
                        downs[i_d + 1:] = [n if d_n == m_ else d_n for d_n in downs[i_d + 1:]]
                        if m_ in PEG_UNKNOWN:
                            PEG_UNKNOWN.discard(m_)
                            PEG_UNKNOWN.add(n)
                    HOLD[m_] = HOLD.pop(n)
                    if n in PEG_SIDE:
                        PEG_SIDE[m_] = PEG_SIDE.pop(n)
                    n = m_
                PEG_UNKNOWN.discard(n)
                ok_ = insert_held(s_, n, seen_, HOLD[n][1], GRIP, p_[3])
                if ok_ is False or isinstance(ok_, tuple):                 # this hand does not reach that socket (or that turn): through the other hand
                    ok_ = relay_insert(s_, n, seen_, GRIP, ok_[1] if isinstance(ok_, tuple) else None)
                if ok_ == "in":
                    done_.append(n)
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

    slots_all = [tuple(v) for v in skills.SLOTS.values()]
    real = [m for m in kit.PARTS if m.endswith("_socket") and GT(m)[2, 2] > 0.95 and abs(GT(m)[0, 0]) > 0.97   # upright, long side along x (as the slot)
            and min(np.hypot(GT(m)[0, 3] - sx, GT(m)[1, 3] - sy) for sx, sy in slots_all) < 0.015]
    st = []
    for k_, (sx, sy) in skills.SLOTS.items():
        m_, Tt, dd = match_gt(np.array([sx, sy]))
        st.append(f"{k_}=" + ("EMPTY" if dd > 25 else f"{m_.rsplit('_', 1)[0]}({dd:.1f}mm,{'up' if Tt[2, 2] > 0.95 else 'DOWN!' if Tt[2, 2] < -0.9 else 'SIDE!'}{'' if abs(Tt[0, 0]) > 0.97 else ',TURNED 90!'})"))
    out.append(f"   TRUTH (evaluation only, names ignored): {len(real)} sockets upright in a bin slot; slots: " + " ".join(st))
    out.append("   PEGS (truth, log only): " + ", ".join(f"{m.rsplit('_', 1)[0]} pin {'up' if GT(m)[2, 2] > 0.9 else 'DOWN' if GT(m)[2, 2] < -0.9 else 'side'} at {np.round(GT(m)[:2, 3], 3)}"
                                                for m in kit.PARTS if m.endswith("_peg")))
    out.append("   " + kit.wait_report())
    out.append(f"SOCKETS IN BIN {len(in_bin)}/{GOAL}: {in_bin}; robot time {(bench.ticks - t0) / 120:.1f} s, wall {time.time() - wall0:.0f} s; "
               f"blocked {len(kit.blocked)}, cuRobo {len(kit.cu_ms)} paths")
    kit.note = f"sockets in the bin: {len(in_bin)}"
    rviz_live.snapshot(bench, note=kit.note)
    if int(job.get("pegs", 1)) and len(in_bin) >= GOAL and not halted:
        peg_phase()
    out.append(f"TOTAL (sockets + pegs): robot time {(bench.ticks - t0) / 120:.1f} s, wall {time.time() - wall0:.0f} s")
    return "\n".join(out)
