"""Readings: the comparisons under which a direction claim can be true.

A direction claim says "the value of feature j pushes this prediction up (or down)". The sentence has no
foil. A *reading* supplies one and turns the claim into an intervention on the model:

========  =====================================================================  ==========================
Reading   Question                                                               Intervention
========  =====================================================================  ==========================
REF       Is the score higher than with the value of a typical reference case?   replace with background
COND      Is it higher than with the value of comparable cases?                  replace with neighbours
SLOPE     Would a slightly higher value raise the score?                         central differences
BIN       Is it higher than with a value outside the current interval/category?  replace with other bins
========  =====================================================================  ==========================

Each reading is a :class:`Reading` subclass. A reading produces *designs* (rows to score and the features
they test) and summarises the scores into an effect and a standard error per feature. New readings can be
added by subclassing :class:`Reading` and calling :func:`register_reading`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Sequence

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    from .verifier import Verifier


@dataclass
class Design:
    """Rows to score and the features (one meaning unit, or one feature) whose effect they measure."""

    rows: np.ndarray
    features: Sequence[int]


class Reading:
    """Base class. Subclasses implement :meth:`designs` and may override :meth:`summarise`."""

    name: str = "READING"
    comparison: bool = True  # True: effect = f(x) - mean f(x'); False: the subclass computes the effect

    def designs(self, v: "Verifier", x: np.ndarray, rng: np.random.Generator) -> List[Design]:
        raise NotImplementedError

    def summarise(self, v: "Verifier", fx: float, design: Design, p: np.ndarray):
        """Return (effect, standard error) for the features of ``design`` from the scores ``p``."""
        dl = fx - p
        se = float(dl.std(ddof=1) / np.sqrt(len(dl))) if len(dl) > 1 else 0.0
        return float(dl.mean()), se


class REF(Reading):
    """Replace the meaning unit with the values of background (reference) rows."""

    name = "REF"

    def designs(self, v, x, rng):
        out = []
        for g in v.units:
            R = np.repeat(x[None, :], len(v.background), axis=0)
            R[:, g] = v.background[:, g]
            out.append(Design(R, g))
        return out


class COND(Reading):
    """Replace the meaning unit with the values of the ``k`` reference rows most similar on the other features.

    Similarity is the Euclidean distance between standardised values of all features outside the unit. This is
    the comparison of analytical procedures: how does the case differ from cases that resemble it?
    """

    name = "COND"

    def designs(self, v, x, rng):
        out = []
        zx = v.standardise(x)
        for gi, g in enumerate(v.units):
            keep, nn = v.neighbour_index(gi)
            if nn is None:  # a single-unit model: no other features to condition on
                idx = rng.choice(len(v.X), min(v.k_cond, len(v.X)), replace=False)
            else:
                idx = nn.kneighbors(zx[keep].reshape(1, -1), n_neighbors=min(v.k_cond, len(v.X)))[1][0]
            R = np.repeat(x[None, :], len(idx), axis=0)
            R[:, g] = v.X[idx][:, g]
            out.append(Design(R, g))
        return out


class SLOPE(Reading):
    """Local sensitivity: mean central difference at +-0.25 and +-0.5 standard deviations.

    For integer-valued features the steps are rounded to whole numbers (at least 1). Steps are clipped to the
    range of the reference data, but never past the case itself. Categorical features have no slope.
    """

    name = "SLOPE"
    comparison = False

    def designs(self, v, x, rng):
        out = []
        for j in v.numeric:
            if v.discrete[j]:
                steps = (max(1.0, np.round(0.25 * v.sd[j])), max(1.0, np.round(0.5 * v.sd[j])))
            else:
                steps = (0.25 * v.sd[j], 0.5 * v.sd[j])
            rows = []
            for h in steps:
                up, dn = x.copy(), x.copy()
                up[j] = min(x[j] + h, max(v.xmax[j], x[j]))
                dn[j] = max(x[j] - h, min(v.xmin[j], x[j]))
                rows += [up, dn]
            out.append(Design(np.array(rows), [j]))
        return out

    def summarise(self, v, fx, design, p):
        return float(np.mean(p[0::2] - p[1::2])), 0.0


class BIN(Reading):
    """Replace the value with values from outside its quartile bin (numeric) or its category (categorical)."""

    name = "BIN"

    def designs(self, v, x, rng):
        out = []
        for j in range(v.d):
            col = v.X[:, j]
            if j in v.categorical:
                pool = col[col != x[j]]
            else:
                pool = col[v.bin_index[j] != v.bin_of(j, x[j])]
            if len(pool) == 0:
                continue
            R = np.repeat(x[None, :], v.n_bin, axis=0)
            R[:, j] = rng.choice(pool, v.n_bin, replace=True)
            out.append(Design(R, [j]))
        return out


_REGISTRY: Dict[str, Reading] = {}


def register_reading(reading: Reading) -> None:
    """Make a reading available by name to :meth:`Verifier.verify`."""
    if not isinstance(reading, Reading):
        raise TypeError("reading must be an instance of xai_claims.Reading")
    _REGISTRY[reading.name] = reading


def get_reading(name: str) -> Reading:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown reading {name!r}; available: {sorted(_REGISTRY)}") from None


def available_readings() -> List[str]:
    return list(_REGISTRY)


for _r in (REF(), COND(), SLOPE(), BIN()):
    register_reading(_r)

#: The reading each common explanation output answers by construction (its *native* reading).
NATIVE_READING = {
    "SHAP": "REF",         # KernelSHAP / interventional SHAP with a background sample
    "dalex": "REF",        # break-down: change of the mean prediction over a background sample
    "EBM": "REF",          # explainable boosting machine terms, centred on the training mean
    "LIME": "BIN",         # default LIME: weight of the quartile-bin indicator
    "LIME-C": "SLOPE",     # LIME with continuous features: weights of a local linear surrogate
    "hermai": "SLOPE",     # hermai 0.1.x narrative: sign of a local surrogate's slope
}
