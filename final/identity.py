"""Inventory exclusion without turning an uninformative crop into certainty."""
import numpy as np

SHAPES = ('round', 'square', 'd_flat', 'keyed', 'dual')


def choose(probs, consumed=(), min_raw=0.15, confidence=0.8):
    p = np.asarray(probs, float).copy()
    if p.shape != (5,) or not np.isfinite(p).all() or (p < 0).any() or p.sum() <= 0:
        return None, 0.0, np.zeros(5)
    p /= p.sum()
    remaining = np.array([s not in consumed for s in SHAPES])
    mass = p[remaining].sum()
    if mass <= 0:
        return None, 0.0, np.zeros(5)
    posterior = np.where(remaining, p / mass, 0)
    j = int(posterior.argmax())
    # Already-consumed strong contradictory evidence must not be erased.
    accepted = p[j] >= min_raw and mass >= 0.25 and posterior[j] >= confidence
    return SHAPES[j] if accepted else None, float(posterior[j]), posterior
