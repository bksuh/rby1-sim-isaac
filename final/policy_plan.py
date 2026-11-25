"""Dev policy: the whole pairing loop. Scan (SAM 3 + part_net + CAD fit), then the planner (planner.py) decides and the skills (skills.py) act until the planner is done or
the clock runs out: pick (both arms at once when it can), look only at unknown shapes, swap / put back on a mismatch, pair -> (stand-in) into the bin. Dashboard shows it all."""
import numpy as np

import kin
import planner as PL
import sam_client
import scan
import skills
import viz
from robot import SCAN, WORK, Robot, together

sam_client.start()
ROBOT = Robot()
RESULT = {"events": []}
BUDGET = 115.0                                 # [s] of the 120 s attempt


def log(msg):
    RESULT["events"].append(f"t={ROBOT.obs['time']:5.1f}s {msg}")
    viz.event(msg, ROBOT.obs["time"])


def to_planner(found):
    """Scan estimates -> planner parts: graspable when the back faces up (mating axis down); shape probabilities from part_net (this kind's five, renormalised)."""
    parts = []
    for d in found:
        probs = None
        if "probs" in d:
            k = 0 if d["kind"] == "peg" else 5
            pr = np.array(d["probs"][k:k + 5])
            probs = pr / pr.sum()
        p = PL.Part(len(parts), d["kind"], T=d["T"], probs=probs, graspable=bool(d["T"][2, 2] < -0.8))
        parts.append(p)
    return parts


def publish(parts):
    q = ROBOT.q_est()
    import ik
    viz.parts([{"kind": p.kind, "T": (ik.ee_pose(p.where, q) @ p.held) if p.where in ("right", "left") else p.T, "face": "", "shape": p.shape or "",
                "where": {"table": "table", "done": "done"}.get(p.where, p.where + " hand")} for p in parts if p.where != "done"])


def flow():
    yield from ROBOT.move(dict(WORK), steps=90, settle=10)
    yield from ROBOT.calibrate(12)
    yield from ROBOT.move(dict(SCAN), steps=60, settle=20)
    rgb = ROBOT.obs["rgb"]["head"]
    found = scan.scan(rgb, ROBOT.obs["K"]["head"], kin.camera_pose("head", ROBOT.q_est()), instances=sam_client.parts(rgb))
    parts = to_planner(found)
    RESULT["parts"] = parts
    log("scan: " + ", ".join(map(repr, parts)))
    publish(parts)
    yield from ROBOT.move(dict(WORK), steps=45, settle=5)
    pl = PL.Planner(parts)
    while ROBOT.obs["time"] < BUDGET:
        a = pl.next()
        log(f"plan: {a[0]} " + (str({s: repr(p) for s, p in a[1].items()}) if a[0] == "pick" else str(a[1:]) if len(a) > 1 else ""))
        if a[0] == "done":
            break
        if a[0] == "pick":
            sides = list(a[1])
            oks = yield from together(*(skills.pick(ROBOT, s, a[1][s], log) for s in sides))
            for s, ok in zip(sides, oks):
                pl.picked(s, a[1][s], bool(ok))
        elif a[0] == "look":
            got = yield from skills.look(ROBOT, {s: pl.held(s) for s in a[1]}, log)
            for s in a[1]:
                pl.seen(s, got.get(s))
        elif a[0] == "put_down":
            yield from skills.put_down(ROBOT, a[1], pl.held(a[1]), log)
            pl.put(a[1])
        elif a[0] == "assemble":
            yield from skills.stash(ROBOT, log)
            pl.assembled()
        publish(parts)
    RESULT["pairs"] = sum(p.where == "done" for p in parts) // 2
    log(f"finished: {RESULT['pairs']} pairs")
    yield {}


GEN = flow()


def act(obs):
    ROBOT.obs = obs
    viz.cameras(obs, ROBOT.q_est())
    try:
        return next(GEN)
    except StopIteration:
        return {"__done__": True}


def report(truth, out):
    lines = list(RESULT["events"])
    if "parts" in RESULT:                          # what the scan said vs the truth (nearest true part of the kind)
        for p in RESULT["parts"]:
            if p.T is None or p.where != "table" or hasattr(p, "T_grasp"):      # moved (in a hand, in the bin, put back): the nearest part to its old spot says nothing
                lines.append(f"  {p!r}: moved")
                continue
            name = min((n for n in truth["parts"] if n.endswith(p.kind)), key=lambda n: np.linalg.norm(np.array(truth["parts"][n]["pos"][:2]) - p.T[:2, 3]))
            lines.append(f"  {p!r}: true {name}" + ("" if p.shape is None else " RIGHT" if name.startswith(p.shape + "_") else " WRONG"))
    return "\n".join(lines)
