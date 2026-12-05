"""Bounded, nonblocking placement IK supply during handover.

One private IK module owns its Pinocchio Data. It never calls Kit, shared motion
RPCs, perception or the simulator. Results are seeds only: the consumer solves
against the actual held transform and validates its complete trajectory.
"""
from concurrent.futures import ThreadPoolExecutor
import importlib.util
from pathlib import Path
import time
import threading

import numpy as np
import bin_slots


def private_ik():
    spec = importlib.util.spec_from_file_location('_placement_private_ik',Path(__file__).with_name('ik.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def solve_seeds(ik, side, q, held, slots, table, home, deadline=None, stop=None):
    begin = time.monotonic()
    result = []
    for slot in slots:
        for yaw in bin_slots.yaws(slot):
            if (stop is not None and stop.is_set()) or (deadline is not None and time.monotonic()>deadline):
                return result
            target = bin_slots.pose(slot,yaw) @ np.linalg.inv(held)
            saved = [t for axis in ('x','y') for t in [table.get(f'{side}|{slot[0]:.3f},{slot[1]:.3f}|{yaw:.2f}|{axis}')] if t]
            seeds = [{**q,**t} for t in saved]+[q,{**q,**home}]
            for seed in seeds:
                if (stop is not None and stop.is_set()) or (deadline is not None and time.monotonic()>deadline):
                    return result
                sol = ik.solve(side,target,seed,iters=100)
                if sol is None:
                    continue
                goal = {**seed,**sol}
                result.append({'slot':tuple(slot),'yaw':yaw,'q':goal,
                               'seconds':bin_slots.travel_seconds(q,goal),
                               'ms':(time.monotonic()-begin)*1000})
                break
    return sorted(result,key=lambda row:row['seconds'])


class PlacementPrefetch:
    def __init__(self, ik=None):
        self.ik = private_ik() if ik is None else ik
        self.pool = ThreadPoolExecutor(max_workers=1,thread_name_prefix='slot_ik')
        self.stop = threading.Event()
        self.future = None
        self.key = None

    def submit(self, name, side, q, held, slots, table, home):
        if self.future is not None and not self.future.done():
            return False  # no queue of stale snapshots, no wait on the control path
        self.key = (name,side)
        self.future = self.pool.submit(solve_seeds,self.ik,side,dict(q),np.array(held,copy=True),
            tuple(slots),{k:dict(v) for k,v in table.items()},dict(home),time.monotonic()+.8,self.stop)
        return True

    def take(self, name, side):
        if self.key != (name,side) or self.future is None or not self.future.done():
            return []
        future,self.future = self.future,None
        try:
            return future.result()
        except Exception:
            return []  # opportunistic seeds; normal planning remains available

    def close(self):
        self.stop.set()
        self.pool.shutdown(wait=True,cancel_futures=True)
