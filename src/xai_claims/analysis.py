"""Analytical helpers.

:func:`certainty_equivalent` computes the point r_j at which a comparison reading changes sign for a model that
is monotone in feature j (Proposition 1 of the accompanying work): for such a model the comparison verdict and
the sensitivity verdict are opposite exactly when the case's value lies below r_j, whatever the direction of
the effect.
"""
from __future__ import annotations

import numpy as np

from .readings import get_reading


def certainty_equivalent(verifier, x, feature, reading: str = "COND", tol: float = 1e-6, max_iter: int = 100):
    """Value r of ``feature`` with f(x with feature=r) equal to the mean score over the reading's replacements.

    Only the feature itself is varied; the case's other values are kept. Returns ``nan`` when the score is not
    monotone between the smallest and largest reference value (no unique r), or when the reading does not
    replace ``feature`` on its own (it belongs to a meaning unit with other features).
    """
    v = verifier
    x = v._vector(x)
    j = v._index(feature)
    r = get_reading(reading)
    rng = np.random.default_rng([v.seed, 1])
    des = [d for d in r.designs(v, x, rng) if j in d.features]
    if not des or len(des[0].features) != 1:
        return float("nan")
    vals = des[0].rows[:, j]

    def phi(t):
        z = np.repeat(x[None, :], np.size(t), axis=0)
        z[:, j] = t
        return v.f(z)

    target = float(phi(vals).mean())
    lo, hi = float(vals.min()), float(vals.max())
    plo, phi_ = float(phi(lo)[0]), float(phi(hi)[0])
    if not (min(plo, phi_) - 1e-12 <= target <= max(plo, phi_) + 1e-12) or plo == phi_:
        return float("nan")
    inc = phi_ > plo
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        pm = float(phi(mid)[0])
        if (pm < target) == inc:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol * max(1.0, abs(mid)):
            break
    return 0.5 * (lo + hi)
