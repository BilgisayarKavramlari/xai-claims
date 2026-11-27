import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

import xai_claims as xc


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    n = 600
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n), "c": rng.integers(0, 3, n).astype(float)})
    X["a_copy"] = X["a"] * 2.0 + rng.normal(scale=0.01, size=n)        # near-duplicate of a
    logit = 1.5 * X["a"] - 1.0 * X["b"] + 0.5 * (X["c"] == 2)
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return X, y


@pytest.fixture(scope="module")
def lr(data):
    X, y = data
    return LogisticRegression(max_iter=1000).fit(X, y)


def test_meaning_units_group_duplicates(data, lr):
    X, _ = data
    v = xc.Verifier(lr, X, categorical=["c"])
    names = v.feature_names
    assert v.unit_of[names.index("a")] == v.unit_of[names.index("a_copy")]
    assert v.unit_of[names.index("a")] != v.unit_of[names.index("b")]
    assert len(xc.Verifier(lr, X, rho_unit=None).units) == X.shape[1]


def test_effects_shape_and_verdict_rule(data, lr):
    X, _ = data
    v = xc.Verifier(lr, X, categorical=["c"], eps=0.01)
    E = v.effects(X.iloc[0])
    assert list(E.index) == list(X.columns)
    for r in ("REF", "COND", "SLOPE", "BIN"):
        eff, se, ver = E[f"{r}_effect"], E[f"{r}_se"].fillna(0), E[f"{r}_verdict"]
        decisive = eff.abs() >= np.maximum(0.01, 1.96 * se)
        assert ((ver != 0) == decisive.fillna(False)).all()
        assert (ver[decisive.fillna(False)] == np.sign(eff[decisive.fillna(False)])).all()
    assert np.isnan(E.loc["c", "SLOPE_effect"]) and E.loc["c", "SLOPE_verdict"] == 0   # categorical: no slope


def test_reproducible(data, lr):
    X, _ = data
    a = xc.Verifier(lr, X, seed=3).effects(X.iloc[5])
    b = xc.Verifier(lr, X, seed=3).effects(X.iloc[5])
    pd.testing.assert_frame_equal(a, b)


def test_slope_sign_matches_logistic_coefficient(data, lr):
    X, _ = data
    v = xc.Verifier(lr, X, categorical=["c"], rho_unit=None)
    E = v.effects(X.iloc[1])
    for j, name in enumerate(X.columns):
        if name == "c" or E.loc[name, "SLOPE_verdict"] == 0:
            continue
        assert E.loc[name, "SLOPE_verdict"] == np.sign(lr.coef_[0][j])


@pytest.mark.parametrize("reading", ["REF", "COND"])
def test_proposition_conflict_iff_below_certainty_equivalent(data, reading):
    """For a model monotone in each feature, comparison and sensitivity conflict exactly below r_j."""
    X, y = data
    Xs = X[["a", "b"]]
    m = LogisticRegression(max_iter=1000).fit(Xs, y)
    v = xc.Verifier(m, Xs, rho_unit=None, eps=0.0)
    n_checked = 0
    for i in range(40):
        x = Xs.iloc[i]
        E = v.effects(x, readings=(reading, "SLOPE"))
        for name in ("a", "b"):
            vc, vs = E.loc[name, f"{reading}_verdict"], E.loc[name, "SLOPE_verdict"]
            if vc == 0 or vs == 0:
                continue
            r = xc.certainty_equivalent(v, x, name, reading=reading)
            assert np.isfinite(r)
            assert (vc * vs == -1) == (x[name] < r)
            n_checked += 1
    assert n_checked > 20


def test_verify_direction_claims(data, lr):
    X, _ = data
    v = xc.Verifier(lr, X, categorical=["c"])
    claims = [xc.Claim("a", +1, "test", 1, "REF"), xc.Claim("b", -1, "test", 2, "REF")]
    rep = v.verify(X.iloc[2], claims)
    assert list(rep["feature"]) == ["a", "b"]
    for r in ("REF", "COND", "SLOPE", "BIN"):
        assert (rep[f"holds_{r}"] == (rep[f"{r}_verdict"] == rep["claimed_sign"])).all()
    assert "holds_native" in rep


def test_counterfactual_and_rule(data, lr):
    X, _ = data
    v = xc.Verifier(lr, X, categorical=["c"])
    x = X.iloc[0].to_numpy()
    cf = x.copy()
    step = 25.0 if v.f(x)[0] < 0.5 else -25.0
    cf[0], cf[3] = x[0] + step, x[3] + 2 * step
    rep = v.verify(x, [xc.CounterfactualClaim(cf, "test")])
    assert bool(rep.loc[0, "valid"]) and not bool(rep.loc[0, "on_horizon"])
    rule = xc.RuleClaim((("a", 1.0, np.inf),), predicted_class=1, claimed_precision=0.9, source="test")
    rr = v.verify(x, [rule]).iloc[0]
    assert 0 < rr["coverage"] < 1 and rr["precision"] > 0.8


def test_tree_model_and_plain_function(data):
    X, y = data
    rf = RandomForestClassifier(n_estimators=50, random_state=0).fit(X, y)
    v1 = xc.Verifier(rf, X)
    v2 = xc.Verifier(lambda A: rf.predict_proba(A)[:, 1], X)
    pd.testing.assert_frame_equal(v1.effects(X.iloc[3]), v2.effects(X.iloc[3]))


def test_custom_reading(data, lr):
    X, _ = data

    class MEDIAN(xc.Reading):
        name = "MEDIAN"

        def designs(self, v, x, rng):
            out = []
            for j in range(v.d):
                R = x[None, :].copy()
                R[0, j] = np.median(v.X[:, j])
                out.append(xc.Design(R, [j]))
            return out

    xc.register_reading(MEDIAN())
    v = xc.Verifier(lr, X)
    E = v.effects(X.iloc[0], readings=("MEDIAN",))
    assert E["MEDIAN_effect"].notna().all()
    assert "MEDIAN" in xc.available_readings()
    with pytest.raises(KeyError):
        xc.get_reading("NOPE")


def test_input_validation(data, lr):
    X, _ = data
    Xn = X.copy()
    Xn.iloc[0, 0] = np.nan
    with pytest.raises(ValueError):
        xc.Verifier(lr, Xn)
    v = xc.Verifier(lr, X)
    with pytest.raises(ValueError):
        v.effects(np.zeros(2))
    with pytest.raises(ValueError):
        xc.Claim("a", 0)
