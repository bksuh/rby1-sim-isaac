"""Robot skills the planner (planner.py) calls, as generators on a Robot (robot.py): pick a part by its back, look at what the hands hold, put a part back where it was
picked, and a stand-in for assembly (both parts dropped into the bin: the in-air insertion is not written yet). Each returns its result as the generator's value."""
import json
import os

import numpy as np

import grasp
import ik
import kin
import shape
from robot import FINGERS, R_SIDE, WORK, together

MEET = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "meet_pose.json")))
OBSERVER = {"right": "left", "left": "right"}          # the camera that looks at what a hand holds
BIN = {"right": (0.70, -0.07, 1.00), "left": (0.70, 0.07, 1.00)}       # above the bin (inner X 0.60-0.81, Y +-0.17), each hand on its half


def gap(robot, side):
    """Distance between the two fingers from their encoders [m]."""
    a, b = FINGERS[side]
    return robot.obs["q"][b] - robot.obs["q"][a]


def holding(robot, side, kind):
    """The fingers stopped on the part (about its width apart), not closed on air."""
    return gap(robot, side) > grasp.SPEC[kind]["width"] - 0.015


def pick(robot, side, part, log):
    """Back grasp of `part` (planner.Part with T): fingers open on the way above it, down, close, check, lift 12 cm, check. Keeps the grasp pose (put_down returns the part
    there) and the part in the hand (part.held = T_ee^-1 T_part). Returns True when the part is held."""
    kind = part.kind
    for T_pre, T_grasp in zip(grasp.back_grasp(kind, part.T, standoff=0.08), grasp.back_grasp(kind, part.T)):
        seed = None
        for start in (None, WORK):                                 # IK from where the arm is, else from the working posture
            q = {**robot.q_est(), **(start or {})}
            pre = ik.solve(side, T_pre, q)
            if pre is not None and ik.solve(side, T_grasp, {**q, **pre}) is not None:
                seed = pre
                break
        if seed is None:
            continue
        yield from together(robot.grip(side, 0.045, steps=10), robot.reach(side, T_pre, settle=10, seed=seed))
        yield from robot.reach(side, T_grasp, steps=35, settle=15)
        yield from robot.grip(side, 0.0, steps=25)
        if not holding(robot, side, kind):
            log(f"{side}: {part} missed (fingers closed to {gap(robot, side) * 1000:.0f} mm)")
            yield from together(robot.grip(side, 0.045, steps=10), robot.reach(side, T_pre, settle=5))
            return False
        part.T_grasp = T_grasp
        part.held = np.linalg.inv(ik.ee_pose(side, robot.q_est())) @ part.T
        T_lift = T_grasp.copy()
        T_lift[2, 3] += 0.12
        yield from robot.reach(side, T_lift, steps=35, settle=10)
        if not holding(robot, side, kind):
            log(f"{side}: {part} dropped while lifting")
            return False
        return True
    log(f"{side}: {part} out of reach")
    return False


def classify(robot, side, part, log):
    """Shape of the part `side` holds, from the other hand's camera; None when not identified. Refines the part's pose in the hand."""
    cam, q = OBSERVER[side], robot.q_est()
    r = shape.classify(robot.obs["rgb"][cam], robot.obs["K"][cam], kin.camera_pose(cam, q), part.kind, ik.ee_pose(side, q) @ part.held, name=f"shape_{part.kind}")
    if r is None or r["shape"] is None:
        log(f"{side}: {part} not identified ({'not in view' if r is None else 'mating face not seen'})")
        return None
    part.held = np.linalg.inv(ik.ee_pose(side, q)) @ r["T"]
    log(f"{side}: {part.kind} is {r['shape']} (scores {r['scores']})")
    return r["shape"]


def look(robot, held, log):
    """held = {side: part} whose shapes are wanted. The socket reads square-on at the meet pose (right camera), the peg at the second pose (left camera); only the poses
    needed are visited, both hands moving together. Returns {side: shape or None}."""
    out = {}
    for pose, side in ((MEET, "left"), (MEET["second_look"], "right")):
        if side not in held:
            continue
        yield from together(*(robot.reach(s, np.array(pose[s]), settle=20, seed=pose["q"]) for s in ("right", "left")))
        out[side] = classify(robot, side, held[side], log)
    return out


def put_down(robot, side, part, log):
    """The part back where it was picked (its grasp pose), fingers open, hand up."""
    T_pre = part.T_grasp.copy()
    T_pre[2, 3] += 0.10
    T_place = part.T_grasp.copy()
    T_place[2, 3] += 0.003                                     # a hair above: let it settle rather than push it into the table
    yield from robot.reach(side, T_pre, settle=10)
    yield from robot.reach(side, T_place, steps=30, settle=10)
    yield from robot.grip(side, 0.045, steps=15)
    yield from robot.reach(side, T_pre, steps=25, settle=5)
    log(f"{side}: {part} put back")
    return True


def stash(robot, log):
    """Stand-in for assembly + bin: both hands over the bin, fingers open (the parts drop in). To be replaced by the in-air insertion."""
    targets = {}
    for side, pos in BIN.items():
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R_SIDE[side], pos
        targets[side] = T
    yield from together(*(robot.reach(s, targets[s], settle=10) for s in ("right", "left")))
    yield from together(robot.grip("right", 0.045, steps=15), robot.grip("left", 0.045, steps=15))
    log("pair dropped into the bin (stand-in for the insertion)")
    return True
