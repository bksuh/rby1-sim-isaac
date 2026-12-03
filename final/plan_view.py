"""Shows an offline plan in RViz (rviz/live.py) without the simulator: a list of joint dicts played as an animation, with parts carried by a hand (CAD mesh at
hand pose x grasp) or fixed, ghost targets and a status line. Offline python (numpy, kin); writes the live JSON that rviz_live.py also writes.
  from plan_view import play; play(frames, fixed={"round_socket": T}, carried=("right", "round_peg", held), targets={...}, note="...")"""
import time

import numpy as np

import ik
import rviz_live
import skills


def play(frames, fixed=None, carried=None, targets=None, note="", fps=15.0, hold=1.0):
    """frames: [q dict]; carried: (side, part name, held 4x4 in the hand frame, first frame index it is held from) or None."""
    slots = {k: [x, y, skills.BIN_FLOOR] for k, (x, y) in skills.SLOTS.items()}
    for i, q in enumerate(frames):
        parts = {k: np.asarray(v).tolist() for k, v in (fixed or {}).items()}
        if carried is not None:
            side, name, held, start = carried
            if i >= start:
                parts[name] = (ik.ee_pose(side, q) @ held).tolist()
        rviz_live.write(q={k: float(v) for k, v in q.items()}, parts=parts, slots=slots, est={},
                        targets={k: np.asarray(v).tolist() for k, v in (targets or {}).items()}, note=f"{note}  [{i + 1}/{len(frames)}]")
        time.sleep(1.0 / fps)
    time.sleep(hold)
