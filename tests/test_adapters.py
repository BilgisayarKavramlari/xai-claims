import numpy as np
import pandas as pd

import xai_claims as xc

NAMES = ["a", "b", "c", "d"]


def test_claims_from_attribution_abs_and_positive():
    a = np.array([0.1, -0.5, 0.0, 0.3])
    c = xc.claims_from_attribution(a, NAMES, k=3, source="SHAP")
    assert [(x.feature, x.sign, x.rank) for x in c] == [("b", -1, 1), ("d", 1, 2), ("a", 1, 3)]
    assert all(x.native_reading == "REF" for x in c)
    p = xc.claims_from_attribution(a, NAMES, k=3, by="positive")
    assert [x.feature for x in p] == ["d", "a"]


def test_from_shap_shapes():
    class Expl:
        values = np.array([[[0, 0.2], [0, -0.4], [0, 0.0], [0, 0.1]]])
        feature_names = NAMES
    c = xc.from_shap(Expl(), k=2)
    assert [(x.feature, x.sign) for x in c] == [("b", -1), ("a", 1)]
    c2 = xc.from_shap(np.array([0.2, -0.4, 0.0, 0.1]), NAMES, k=1)
    assert c2[0].feature == "b"


def test_from_lime_keeps_lime_order():
    class Expl:
        def as_map(self):
            return {1: [(3, 0.2), (0, -0.3), (1, 0.05)]}
    c = xc.from_lime(Expl(), NAMES, k=2)
    assert [(x.feature, x.sign) for x in c] == [("d", 1), ("a", -1)]
    assert c[0].native_reading == "BIN"
    assert xc.from_lime(Expl(), NAMES, source="LIME-C")[0].native_reading == "SLOPE"


def test_from_dalex():
    df = pd.DataFrame({"variable_name": ["intercept", "a", "b", "", "c"],
                       "contribution": [0.3, 0.1, -0.2, 0.0, 0.05]})
    c = xc.from_dalex(df, NAMES, k=2)
    assert [(x.feature, x.sign) for x in c] == [("b", -1), ("a", 1)]


def test_from_ebm():
    class EBM:
        term_features_ = [(0,), (1,), (2,), (3,), (0, 1)]

        def eval_terms(self, X):
            return np.array([[0.1, -0.6, 0.2, 0.0, 9.9]])
    c = xc.from_ebm(EBM(), np.zeros(4), NAMES, k=2)
    assert [(x.feature, x.sign) for x in c] == [("b", -1), ("c", 1)]


def test_from_hermai():
    text = ("Model predicted class 1 with 80% confidence.\n- Feature 'b' increases the probability.\n"
            "- Feature 'a' decreases the probability.\n- Feature 'zzz' increases the probability.")
    c = xc.from_hermai(text, NAMES)
    assert [(x.feature, x.sign) for x in c] == [("b", 1), ("a", -1)]
    assert c[0].native_reading == "SLOPE"


def test_parse_condition_and_anchor():
    assert xc.parse_condition("a <= 2.5", NAMES) == ("a", -np.inf, 2.5)
    assert xc.parse_condition("1 < b <= 3", NAMES) == ("b", 1.0, 3.0)
    assert xc.parse_condition("c > -1", NAMES) == ("c", -1.0, np.inf)
    assert xc.parse_condition("unknown > 1", NAMES) is None

    class Anchor:
        def names(self):
            return ["a <= 2.5", "c > 0"]

        def precision(self):
            return 0.97
    r = xc.from_anchor(Anchor(), NAMES, predicted_class=1)
    assert r.conditions == (("a", -np.inf, 2.5), ("c", 0.0, np.inf)) and r.claimed_precision == 0.97
