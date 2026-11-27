"""Claims and the compilers that extract them from explanation outputs.

An explanation output is compiled into explicit claims:

* :class:`Claim` -- direction: "the value of feature j pushes this prediction up (sign +1) or down (-1)";
* :class:`CounterfactualClaim` -- "the case x' receives the other class";
* :class:`RuleClaim` -- "if these conditions hold, the model predicts class c with precision >= p".

The compilers below accept the objects that common libraries return, but none of those libraries is imported:
any object with the same shape works. For other libraries, use :func:`claims_from_attribution` on the
attribution vector.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np

from .readings import NATIVE_READING

Feature = Union[int, str]


@dataclass(frozen=True)
class Claim:
    """Direction claim about one feature of one prediction."""

    feature: Feature
    sign: int
    source: str = "unknown"
    rank: int = 1
    native_reading: Optional[str] = None

    def __post_init__(self):
        if self.sign not in (-1, 1):
            raise ValueError("sign must be +1 or -1")


@dataclass(frozen=True)
class CounterfactualClaim:
    """Claim that ``counterfactual`` receives the other class than the case (at ``threshold``)."""

    counterfactual: Sequence[float]
    source: str = "unknown"
    threshold: float = 0.5


@dataclass(frozen=True)
class RuleClaim:
    """Claim that the model predicts ``predicted_class`` wherever all conditions ``lo < x_j <= hi`` hold."""

    conditions: Tuple[Tuple[Feature, float, float], ...]
    predicted_class: int
    claimed_precision: Optional[float] = None
    source: str = "unknown"
    threshold: float = 0.5
    text: List[str] = field(default_factory=list)


def claims_from_attribution(attribution, feature_names: Optional[Sequence[str]] = None, k: int = 3,
                            source: str = "unknown", by: str = "abs", native_reading: Optional[str] = None
                            ) -> List[Claim]:
    """Direction claims for the ``k`` features with the largest attribution.

    ``by="abs"`` takes the largest absolute attributions with their signs (what a ranked list of drivers
    states); ``by="positive"`` takes the largest positive attributions only (red flags: "this raises the
    score"). Zero attributions make no claim.
    """
    a = np.asarray(attribution, float).reshape(-1)
    if by == "abs":
        order = np.argsort(-np.abs(a), kind="stable")
    elif by == "positive":
        order = [j for j in np.argsort(-a, kind="stable") if a[j] > 0]
    else:
        raise ValueError("by must be 'abs' or 'positive'")
    native = native_reading if native_reading is not None else NATIVE_READING.get(source)
    out = []
    for j in order:
        if a[j] == 0 or len(out) == k:
            continue
        feat = feature_names[j] if feature_names is not None else int(j)
        out.append(Claim(feat, int(np.sign(a[j])), source, len(out) + 1, native))
    return out[:k]


# ---------------------------------------------------------------------------------------------- adapters
def from_shap(explanation, feature_names: Optional[Sequence[str]] = None, k: int = 3, index: int = 0,
              output: int = 1, source: str = "SHAP", by: str = "abs") -> List[Claim]:
    """Claims from SHAP values: a ``shap.Explanation``, an array of shape (d,), (n, d) or (n, d, classes)."""
    vals = getattr(explanation, "values", explanation)
    if feature_names is None:
        feature_names = getattr(explanation, "feature_names", None)
    a = np.asarray(vals, float)
    if a.ndim == 3:
        a = a[index, :, output]
    elif a.ndim == 2:
        a = a[index]
    return claims_from_attribution(a, feature_names, k, source, by)


def from_lime(explanation, feature_names: Sequence[str], k: int = 3, label: int = 1, source: str = "LIME"
              ) -> List[Claim]:
    """Claims from a ``lime`` explanation, in the order LIME presents its conditions.

    Use ``source="LIME-C"`` for LIME with continuous features (``discretize_continuous=False``): its weights are
    local slopes, so its native reading is SLOPE instead of BIN.
    """
    pairs = explanation.as_map()[label]
    native = NATIVE_READING.get(source)
    out = []
    for j, w in pairs:
        if w == 0:
            continue
        out.append(Claim(feature_names[int(j)], int(np.sign(w)), source, len(out) + 1, native))
        if len(out) == k:
            break
    return out


def from_dalex(break_down, feature_names: Sequence[str], k: int = 3, source: str = "dalex", by: str = "abs"
               ) -> List[Claim]:
    """Claims from a dalex break-down (the object returned by ``predict_parts`` or its ``result`` frame)."""
    df = getattr(break_down, "result", break_down)
    a = np.zeros(len(feature_names))
    for name, contrib in zip(df["variable_name"], df["contribution"], strict=False):
        if name in feature_names:
            a[list(feature_names).index(name)] = contrib
    return claims_from_attribution(a, feature_names, k, source, by)


def from_ebm(ebm, x, feature_names: Sequence[str], k: int = 3, source: str = "EBM", by: str = "abs"
             ) -> List[Claim]:
    """Claims from the main-effect terms of an interpret ``ExplainableBoostingClassifier`` for case ``x``."""
    contrib = ebm.eval_terms(np.asarray(x, float).reshape(1, -1))[0]
    a = np.zeros(len(feature_names))
    for term, v in zip(ebm.term_features_, contrib, strict=False):
        if len(term) == 1:
            a[term[0]] = v
    return claims_from_attribution(a, feature_names, k, source, by)


_HERMAI = re.compile(r"Feature '(.+?)' (increases|decreases) the probability")


def from_hermai(narrative: str, feature_names: Sequence[str], k: int = 3, source: str = "hermai") -> List[Claim]:
    """Claims from the narrative sentences of a hermai 0.1.x local explanation."""
    out = []
    for name, verb in _HERMAI.findall(narrative):
        if name in feature_names:
            out.append(Claim(name, 1 if verb == "increases" else -1, source, len(out) + 1,
                             NATIVE_READING.get(source)))
        if len(out) == k:
            break
    return out


_NUM = r"(-?\d+(?:\.\d+)?(?:e-?\d+)?)"


def parse_condition(text: str, feature_names: Sequence[str]) -> Optional[Tuple[str, float, float]]:
    """Parse a condition such as ``"age <= 40"``, ``"1.5 < x <= 3"`` or ``"x > 2"`` into (feature, lo, hi)."""
    s = text.strip()
    m = re.fullmatch(_NUM + r" < (.+?) <= " + _NUM, s)
    if m and m.group(2) in feature_names:
        return m.group(2), float(m.group(1)), float(m.group(3))
    m = re.fullmatch(r"(.+?) <= " + _NUM, s)
    if m and m.group(1) in feature_names:
        return m.group(1), -np.inf, float(m.group(2))
    m = re.fullmatch(r"(.+?) > " + _NUM, s)
    if m and m.group(1) in feature_names:
        return m.group(1), float(m.group(2)), np.inf
    m = re.fullmatch(r"(.+?) = " + _NUM, s)
    if m and m.group(1) in feature_names:
        v = float(m.group(2))
        return m.group(1), np.nextafter(v, -np.inf), v
    return None


def from_anchor(anchor_explanation, feature_names: Sequence[str], predicted_class: int, source: str = "Anchors"
                ) -> Optional[RuleClaim]:
    """Rule claim from an Anchors explanation (``names()`` and ``precision()``); None if a condition is unparsable."""
    names = list(anchor_explanation.names())
    conds = [parse_condition(t, feature_names) for t in names]
    if any(c is None for c in conds):
        return None
    return RuleClaim(tuple(conds), int(predicted_class), float(anchor_explanation.precision()), source, text=names)
