"""Pairing planner, the user's strategy: pick, learn the shape (from the head scan when it shows it, else by looking at the held part with the other wrist camera), pair it, and
remember every shape seen so nothing is looked at twice.
  - A pair whose shapes are both known: both arms pick at once, no look.
  - Otherwise both arms pick at once the peg + socket most likely to match (part_net's shape probabilities), one look reveals both shapes.
  - A mismatch: if the partner of one held part is known, put the other part down and pick that partner; if neither is known, put one down (its shape remembered) and try the
    next unknown part of that kind.
Pure decisions on a world model (no robot); skills.py carries out the actions and reports back with update_*.
  python3 final/planner.py        simulated scenes: pairs made, time used (rough action durations), never stuck"""
import numpy as np

SHAPES = ("round", "square", "d_flat", "keyed", "dual")
HAND = {"peg": "right", "socket": "left"}          # each arm works its own zone
KIND = {v: k for k, v in HAND.items()}
EASE = {"round": 0, "square": 1, "d_flat": 2, "keyed": 3, "dual": 4}     # easiest insertion first: round needs no turn about the axis, dual two pins at once
TARGET = ("round", "keyed")                            # team strategy: two sets per attempt, the easy shapes only; never the dual-hole pair
KNOWN = 0.9                                         # a head-scan shape probability above this counts as known


class Part:
    def __init__(self, pid, kind, T=None, probs=None, graspable=True):
        self.id, self.kind, self.T = pid, kind, T
        self.probs = np.full(5, 0.2) if probs is None else np.asarray(probs, float)
        self.shape = SHAPES[int(np.argmax(self.probs))] if self.probs.max() > KNOWN else None
        self.graspable = graspable                  # back grasp possible (back face up); face-up / side parts need a regrasp first (not done yet)
        self.where = "table"                        # table / right / left / done

    def __repr__(self):
        return f"{self.kind}{self.id}({self.shape or '?'}{'' if self.graspable else ',no grasp'},{self.where})"


class Planner:
    def __init__(self, parts):
        self.parts = list(parts)
        self.log = []

    # ---- world queries
    def held(self, side):
        return next((p for p in self.parts if p.where == side), None)

    def on_table(self, kind):
        return [p for p in self.parts if p.kind == kind and p.where == "table" and p.graspable]

    def match_prob(self, part, shape):
        """Chance that `part` has `shape`: 1 / 0 when known; else its probabilities with the shapes already known elsewhere in its kind taken out."""
        if part.shape is not None:
            return float(part.shape == shape)
        taken = {p.shape for p in self.parts if p.kind == part.kind and p.shape is not None}
        pr = np.array([0.0 if s in taken else part.probs[i] for i, s in enumerate(SHAPES)])
        return float(pr[SHAPES.index(shape)] / pr.sum()) if pr.sum() > 0 else 0.0

    def pair_prob(self, peg, sock):
        return sum(self.match_prob(peg, s) * self.match_prob(sock, s) for s in TARGET)

    def best_for(self, held):
        """The table part of the other kind most likely to be `held`'s partner (None when no candidate can still be it)."""
        if held.shape not in TARGET:
            return None
        cands = [(self.match_prob(p, held.shape), p) for p in self.on_table("socket" if held.kind == "peg" else "peg")]
        cands = [c for c in cands if c[0] > 0]
        return max(cands, key=lambda c: c[0])[1] if cands else None

    # ---- the decision
    def next(self):
        """("pick", {side: part}) / ("look", [sides]) / ("put_down", side) / ("assemble",) / ("done", why)."""
        r, l = self.held("right"), self.held("left")
        for side, p in (("right", r), ("left", l)):
            if p is not None and p.shape is None and not p.graspable:          # a look failed (held the wrong way round): back on the table, not tried again
                return ("put_down", side)
        unknown = [s for s, p in (("right", r), ("left", l)) if p is not None and p.shape is None]
        if unknown:
            return ("look", unknown)
        for side, p in (("right", r), ("left", l)):
            if p is not None and p.shape not in TARGET:                       # not one of our two shapes: back on the table
                return ("put_down", side)
        if r and l:
            if r.shape == l.shape:
                return ("assemble",)
            if self.best_for(r) is not None and self.best_for(r).shape == r.shape:      # the peg's socket is known: swap the socket
                return ("put_down", "left")
            if self.best_for(l) is not None and self.best_for(l).shape == l.shape:      # the socket's peg is known: swap the peg
                return ("put_down", "right")
            # neither partner known: keep the part whose partner is more likely among the unknowns next in line, put the other down
            pr = self.best_for(r)
            pl = self.best_for(l)
            keep_peg = (self.match_prob(pr, r.shape) if pr else 0) >= (self.match_prob(pl, l.shape) if pl else 0)
            return ("put_down", "left" if keep_peg else "right")
        if r or l:
            held = r or l
            other = HAND["socket" if held.kind == "peg" else "peg"]
            target = self.best_for(held)
            if target is None:                                                           # its partner cannot be reached: put it back, go on with others
                return ("put_down", HAND[held.kind]) if self.any_pair_left(exclude=held) else ("done", f"no reachable partner for {held}")
            return ("pick", {other: target})
        pegs, socks = self.on_table("peg"), self.on_table("socket")
        if not pegs or not socks:
            return ("done", "no graspable peg / socket left")
        def likely(ps):                                         # the shape this pair most likely shares
            return max(SHAPES, key=lambda sh: self.match_prob(ps[0], sh) * self.match_prob(ps[1], sh))
        p, s = max(((p, s) for p in pegs for s in socks), key=lambda ps: (round(self.pair_prob(*ps), 2), -EASE[likely(ps)], ps[0].shape is not None, ps[1].shape is not None))
        if self.pair_prob(p, s) == 0:
            return ("done", "no graspable pair can match")
        return ("pick", {"right": p, "left": s})

    def any_pair_left(self, exclude=None):
        pegs = [p for p in self.on_table("peg") if p is not exclude]
        socks = [p for p in self.on_table("socket") if p is not exclude]
        return any(self.pair_prob(p, s) > 0 for p in pegs for s in socks)

    # ---- results reported by the skills
    def picked(self, side, part, ok):
        if ok:
            part.where = side
        else:
            part.graspable = False                  # missed / dropped: do not try it again (its pose is no longer trusted)
        self.log.append(f"pick {side} {part} {'ok' if ok else 'failed'}")

    def seen(self, side, shape):
        """Look result for the part `side` holds: its shape, or None (mating face not seen: held the wrong way round, it goes back and is not tried again)."""
        p = self.held(side)
        if shape is None:
            p.graspable, p.shape = False, None
            p.probs = np.zeros(5)
            self.log.append(f"look {side}: {p} not identified")
            return
        p.shape, p.probs = shape, np.eye(5)[SHAPES.index(shape)]
        self.log.append(f"look {side}: {p}")

    def put(self, side, T=None):
        p = self.held(side)
        p.where = "table"
        if T is not None:
            p.T = T
        self.log.append(f"put down {side} {p}")

    def assembled(self):
        for side in ("right", "left"):
            self.held(side).where = "done"
        self.log.append("pair assembled")


# ------------------------------------------------------------------ offline check
DUR = {"pick": 4.0, "look": 3.0, "put_down": 3.0, "assemble": 12.0}       # rough seconds per action (both arms together count once)


def simulate(rng, p_down=1 / 3, p_up=1 / 3, scan_known_side=0.5, start=15.0, budget=120.0, fail_look=0.0, all_graspable=False):
    """One random scene: true shapes permuted per kind, each part down (graspable, shape hidden) / up (shape seen, not graspable yet) / side (half the time seen; not
    graspable). Returns (pairs made, pairs possible, seconds used, actions)."""
    truth, parts = {}, []
    for kind in ("peg", "socket"):
        for i, s in enumerate(rng.permutation(SHAPES)):
            u = rng.random()
            face = "down" if u < p_down else "up" if u < p_down + p_up else "side"
            seen = face == "up" or (face == "side" and rng.random() < scan_known_side)
            probs = np.eye(5)[SHAPES.index(s)] * 0.98 + 0.004 if seen else None
            part = Part(len(parts), kind, probs=probs, graspable=all_graspable or face == "down")
            part.fails = rng.random() < fail_look                # this part's look always fails (as a part held the wrong way round does)
            truth[part.id] = s
            parts.append(part)
    possible = sum(1 for s in SHAPES if all(p.graspable for p in parts if truth[p.id] == s))
    pl = Planner(parts)
    t, n = start, 0
    while n < 100:
        a = pl.next()
        n += 1
        if a[0] == "done":
            break
        t += DUR[a[0]]
        if t > budget:
            break
        if a[0] == "pick":
            for side, p in a[1].items():
                pl.picked(side, p, True)
        elif a[0] == "look":
            for side in a[1]:
                pl.seen(side, None if pl.held(side).fails else truth[pl.held(side).id])
        elif a[0] == "put_down":
            pl.put(a[1])
        elif a[0] == "assemble":
            assert truth[pl.held("right").id] == truth[pl.held("left").id]
            pl.assembled()
    assert n < 100, "planner stuck: " + "; ".join(pl.log[-6:])
    return sum(p.where == "done" for p in parts) // 2, possible, t, n


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    for name, kw in (("every part graspable, nothing known from the scan", dict(p_down=1.0, p_up=0.0)),
                     ("every part graspable (regrasp done), the scan sees the shapes it can (~1/2)", dict(all_graspable=True)),
                     ("as the layouts come (1/3 down / up / side), only face-down graspable", dict()),
                     ("as the layouts come, 10 % of the looks fail", dict(fail_look=0.1))):
        res = [simulate(rng, budget=1e9, **kw) for _ in range(2000)]
        made, possible, t, n = (np.array(v, float) for v in zip(*res))
        print(f"{name}: pairs {made.mean():.2f} of {possible.mean():.2f} possible, all possible made in {np.mean(made == possible) * 100:.0f} %, "
              f"time {t.mean():.0f} s (max {t.max():.0f}), {n.mean():.1f} actions")
    for kw in (dict(p_down=1.0, p_up=0.0), dict(all_graspable=True)):
        res = [simulate(rng, budget=120.0, **kw) for _ in range(2000)]
        made = np.array([m for m, _, _, _ in res])
        print(f"  within 120 s ({kw}): pairs {made.mean():.2f}, all five in {np.mean(made == 5) * 100:.0f} %")
    res = [simulate(rng, p_down=1.0, p_up=0.0, budget=1e9) for _ in range(500)]
    assert all(m == len(TARGET) for m, _, _, _ in res), "with every part graspable every target pair must be made"
    print("ok")
