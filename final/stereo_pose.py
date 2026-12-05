"""Image/depth-only StereoPose geometry shared by foreground and head rechecks.

No controller state, simulator API, or object ground truth is read here.
"""
import cv2
import numpy as np
from pose_geometry import fit_peg


def _finish_pose(T, pred, axis_world, rule, refine, args, confidence):
    """Return the original estimator result plus diagnostic-only stage copies."""
    prior = T.copy()
    fp = {'status':'not_configured' if refine is None else 'low_shape_confidence',
          'accepted':False, 'candidate':None, 'shape_confidence':float(confidence)}
    if refine is not None and confidence >= .85:
        T = refine(*args, T, fp)
    return T, {'cnn_raw':pred.get('raw_axis'), 'cnn_input_z':axis_world.copy(),
        'cnn_source':pred.get('axis_source','legacy_service'), 'track_id':pred.get('tid'),
        'depth_pose':prior, 'depth_rule':rule, 'fp':fp, 'final_pose':T.copy()}


def _quality(mask, pred, pixels, points, rms):
    border = bool(pixels[:2].any() or pixels[-2:].any() or pixels[:, :2].any() or pixels[:, -2:].any())
    return {"points": points, "fit_rms": rms, "border": border,
            "mask_score": float(mask.get("score", 1.)), "visibility": float(pred.get("vis", 1.)),
            "yaw_resolved": False}  # box geometry + CNN mating axis cannot resolve a 180-degree yaw


def socket_silhouette(mask, T, K, T_cam):
    """Image support for the known outer box; no truth or previous pose used."""
    h,w=mask.shape
    corners=np.array([[x,y,z,1.] for x in (-.042,.042) for y in (-.033,.033) for z in (0.,.039)])
    p=(np.linalg.inv(T_cam)@T@corners.T)[:3]
    if np.any(p[2]<=.02):return {'coverage':0.,'iou':0.}
    uv=((K@p)[:2]/p[2]).T
    if not np.isfinite(uv).all():return {'coverage':0.,'iou':0.}
    projected=np.zeros((h,w),np.uint8)
    cv2.fillConvexPoly(projected,cv2.convexHull(np.rint(uv).astype(np.int32)),1)
    projected=projected>0
    overlap=int((projected&mask).sum());union=int((projected|mask).sum())
    return {'coverage':overlap/max(1,int(projected.sum())),'iou':overlap/max(1,union)}


def fit_instances(left, depth, K, T_cam, inst, preds, cam="head", table_z=.780, refine=None, include_pegs=False,
                  socket_axis="cnn"):
    if socket_axis not in ('cnn','depth'):
        raise ValueError('socket_axis must be cnn or depth')
    import scan
    import stereo6d
    import shape as shape_mod
    TABLE = table_z
    HH_, WW_ = left.shape[:2]
    small = cv2.resize(left, (WW_//2, HH_//2), interpolation=cv2.INTER_AREA) if WW_ == 1280 else left
    Ks = K.copy()
    if WW_ == 1280:
        Ks[:2] /= 2
        Ks[:2, 2] = (K[:2, 2]+.5)/2-.5
    quality = []
    dets = []
    if len(inst)!=len(preds):
        raise ValueError('Each instance must have a CNN result or an explicit rejection')
    for detection_index, (d, pr) in enumerate(zip(inst, preds)):
        if pr is None:
            continue  # insufficient measured depth: no invented pose or CNN evidence
        ax_w = T_cam[:3, :3] @ np.asarray(pr["axis"], float)
        ax_w /= max(1e-9, np.linalg.norm(ax_w))
        if d['kind']=='socket' and socket_axis=='cnn' and (not np.isfinite(ax_w).all() or np.linalg.norm(ax_w)<.5):
            continue  # no signed CNN evidence: keep the old estimate instead of inventing a direction
        if cam != "head" and d["kind"] == "peg" and not include_pegs:  # foreground wrist scans keep their socket-only contract
            continue
        mk = cv2.erode(cv2.resize(d["mask"].astype(np.uint8), (WW_, HH_), interpolation=cv2.INTER_NEAREST), np.ones((5, 5), np.uint8)) > 0
        pts = stereo6d.cloud(depth, K, T_cam, mk)
        pts = pts[(pts[:, 2] > TABLE + 0.003) & (pts[:, 2] < TABLE + 0.15)]
        if len(pts) < 50:
            continue
        z_top = float(np.percentile(pts[:, 2], 97))
        top = pts[pts[:, 2] > z_top - 0.006]
        (cx, cy), (w_, l_), ang = cv2.minAreaRect((top[:, :2] * 1000).astype(np.float32))
        if d["kind"] == "peg":
            T, peg_rest, _ = fit_peg(pts, TABLE, ax_w)
            j_fp = int(np.argmax(pr["probs"][:5]))
            name = f"{getattr(shape_mod, 'SHAPES', ('round','square','d_flat','keyed','dual'))[j_fp]}_peg"
            T, trace = _finish_pose(T, pr, ax_w, {'decision':'peg_geometry_with_cnn', 'rest':peg_rest},
                                   refine, (left, depth, K, T_cam, mk, name), pr['probs'][j_fp])
            trace.update(detection_index=detection_index, predicted_part=name)
            dets.append(("peg", T, peg_rest, pr["probs"]))
            quality.append({**_quality(d, pr, mk, len(pts), None), 'axis_trace':trace})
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

            from socket_box_fit import BoxResidual
            objective = BoxResidual(body_,half_,H_,TABLE,c0,w_c)
            resid = objective.residual
            out_ = []
            for k_, yw0 in enumerate((a0, a0 + np.pi / 2)):        # both ways round
                r_ = least_squares(resid, [c0[0], c0[1], yw0], jac=objective.jacobian, loss="huber", f_scale=0.003, max_nfev=60,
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
            if socket_axis == 'cnn':
                hole, how_f = bool(ax_w[2] > 0), 'fa_multiview_only'
            elif (deep > 0.15 and fit_rms < 0.003) or fill < 0.5:
                hole, how_f = True, "hole in depth" if deep > 0.15 else "middle missing"   # a hole seen in the depth, or the middle gone (dark): open
            elif deep < 0.02 and fit_rms < 0.003 and fill > 0.8:
                hole, how_f = False, "solid top"                   # a solid, filled top: sure
            else:
                hole = ax_w[2] > 0 if abs(ax_w[2]) > 0.3 else deep > 0.06   # fa_multiview decides the unclear ones
                how_f = "fa_multiview"
            z = np.array([0, 0, 1.0 if hole else -1.0])
            T[:3, :3] = np.column_stack([ex, np.cross(z, ex), z])
            T[:3, 3] = [c[0], c[1], TABLE if hole else TABLE + 0.039]
            rest_ = "up" if hole else "down"
            rule = {'decision':how_f, 'deep_fraction':deep, 'core_rim_density':fill}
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
            if socket_axis == 'cnn':
                pick_ = 0 if cands[0][:3,2] @ ax_w >= cands[1][:3,2] @ ax_w else 1
                how_ = 'fa_multiview_only'
            dk = ([scan.opening_darkness(small, Tc, Ks, T_cam) for Tc in cands]
                  if socket_axis == 'depth' else [None,None])
            for i_, Tc in (enumerate(cands) if socket_axis == 'depth' else ()):  # legacy opening-face rule, opt-in only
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
                how_ += "; fa_multiview"
            T = cands[pick_]
            rest_ = "side" if H == 0.066 else "standing"
            rule = {'decision':how_, 'selected_face':pick_, 'darkness':dk}
        j_fp = int(np.argmax(pr["probs"][5:]))
        name = f"{shape_mod.SHAPES[j_fp]}_socket"
        T, trace = _finish_pose(T, pr, ax_w, {**rule, 'axis_policy':socket_axis, 'rest':rest_, 'height_m':H, 'fit_rms_m':fit_rms},
                               refine, (left, depth, K, T_cam, mk, name), pr['probs'][j_fp+5])
        trace.update(detection_index=detection_index, predicted_part=name)
        dets.append(("socket", T, rest_, pr["probs"]))
        full_mask=cv2.resize(d['mask'].astype(np.uint8),(WW_,HH_),interpolation=cv2.INTER_NEAREST)>0
        quality.append({**_quality(d, pr, mk, len(pts), fit_rms), 'axis_trace':trace,
                        'silhouette':socket_silhouette(full_mask,T,K,T_cam)})
    return dets, quality
