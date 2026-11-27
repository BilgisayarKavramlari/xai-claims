"""The verifier: tests claims about one prediction by intervening on the model."""
from __future__ import annotations

import zlib
from typing import Callable, Iterable, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from .claims import Claim, CounterfactualClaim, RuleClaim
from .readings import get_reading

ArrayLike = Union[np.ndarray, pd.DataFrame]


def _as_score_fn(model) -> Callable[[np.ndarray], np.ndarray]:
    """Turn a model or a function into ``f(X) -> P(class 1)`` for a 2-d float array."""
    fn = model.predict_proba if hasattr(model, "predict_proba") else model
    if not callable(fn):
        raise TypeError("model must have predict_proba or be a callable returning scores")

    cols = getattr(model, "feature_names_in_", None)

    def f(X):
        A = np.atleast_2d(np.asarray(X, float))
        p = np.asarray(fn(pd.DataFrame(A, columns=cols) if cols is not None else A), float)
        if p.ndim == 2:
            p = p[:, 1] if p.shape[1] >= 2 else p[:, 0]
        return p.reshape(-1)

    return f


class Verifier:
    """Test what an explanation claims about a model's prediction.

    Parameters
    ----------
    model
        A fitted classifier with ``predict_proba`` (the score is the probability of class 1), or any callable
        that maps a 2-d array of feature values to scores. The verifier only queries the model.
    X
        Reference data (typically the training data) as a DataFrame or array, with the columns in the order the
        model expects. All values must be numeric; encode categories as numbers.
    categorical
        Names or indices of categorical features. They get no SLOPE reading and BIN uses other categories.
    feature_names
        Needed only when ``X`` is an array.
    eps
        Minimum absolute effect for a decisive verdict, on the score scale (default 0.01).
    n_background, k_cond, n_bin
        Sizes of the REF background, the COND neighbour set and the BIN replacement sample.
    rho_unit
        Features whose absolute correlation in ``X`` exceeds this value form one *meaning unit* and are replaced
        together by REF and COND (default 0.9). Set to ``None`` to treat every feature on its own.
    seed
        Seed of all random choices; results are reproducible for a fixed seed.
    """

    def __init__(self, model, X: ArrayLike, categorical: Optional[Iterable] = None,
                 feature_names: Optional[Sequence[str]] = None, eps: float = 0.01, n_background: int = 100,
                 k_cond: int = 30, n_bin: int = 30, rho_unit: Optional[float] = 0.9, seed: int = 0,
                 horizon_k: int = 10, horizon_alpha: float = 0.05):
        if isinstance(X, pd.DataFrame):
            self.feature_names = [str(c) for c in X.columns]
            Xa = X.to_numpy(dtype=float)
        else:
            Xa = np.asarray(X, float)
            self.feature_names = list(feature_names) if feature_names is not None else [f"x{j}" for j in
                                                                                       range(Xa.shape[1])]
        if Xa.ndim != 2 or len(self.feature_names) != Xa.shape[1]:
            raise ValueError("X must be 2-d and match feature_names")
        if not np.isfinite(Xa).all():
            raise ValueError("X contains missing or infinite values")
        self.f = _as_score_fn(model)
        self.X, self.d = Xa, Xa.shape[1]
        self.eps, self.k_cond, self.n_bin, self.seed = float(eps), int(k_cond), int(n_bin), int(seed)
        self.categorical = sorted(self._index(c) for c in (categorical or []))
        self.numeric = [j for j in range(self.d) if j not in self.categorical]
        self.mu, self.sd = Xa.mean(0), Xa.std(0)
        self.sd[self.sd == 0] = 1.0
        self.xmin, self.xmax = Xa.min(0), Xa.max(0)
        self.discrete = np.array([np.allclose(Xa[:, j], np.round(Xa[:, j])) for j in range(self.d)])
        rng = np.random.default_rng(seed)
        self.background = Xa[rng.choice(len(Xa), min(n_background, len(Xa)), replace=False)]
        self.units = self._meaning_units(rho_unit)
        self.unit_of = np.zeros(self.d, int)
        for gi, g in enumerate(self.units):
            self.unit_of[g] = gi
        self._nn = {}
        self.bins = {j: np.percentile(Xa[:, j], [25, 50, 75]) for j in self.numeric}
        self.bin_index = {j: np.searchsorted(self.bins[j], Xa[:, j], side="left") for j in self.numeric}
        # data horizon for counterfactuals (split-conformal k-NN novelty test)
        perm = rng.permutation(len(Xa))
        cut = max(horizon_k + 1, int(0.75 * len(Xa)))
        Zf, Zc = self.standardise(Xa[perm[:cut]]), self.standardise(Xa[perm[cut:]])
        self._hk, self._ha = horizon_k, horizon_alpha
        self._hnn = NearestNeighbors(n_neighbors=horizon_k).fit(Zf)
        self._hcal = np.sort(self._hnn.kneighbors(Zc, n_neighbors=horizon_k)[0][:, -1]) if len(Zc) else None

    # ------------------------------------------------------------------ helpers
    def _index(self, c) -> int:
        if isinstance(c, (int, np.integer)):
            return int(c)
        return self.feature_names.index(str(c))

    def standardise(self, X) -> np.ndarray:
        return (np.asarray(X, float) - self.mu) / self.sd

    def bin_of(self, j: int, value: float) -> int:
        return int(np.searchsorted(self.bins[j], value, side="left"))

    def _meaning_units(self, rho) -> List[List[int]]:
        if rho is None or self.d == 1:
            return [[j] for j in range(self.d)]
        from scipy.cluster.hierarchy import fcluster, linkage
        from scipy.spatial.distance import squareform
        with np.errstate(invalid="ignore", divide="ignore"):
            C = np.nan_to_num(np.abs(np.corrcoef(self.X, rowvar=False)))
        D = np.clip(1.0 - C, 0, None)
        np.fill_diagonal(D, 0.0)
        lab = fcluster(linkage(squareform(D, checks=False), method="average"), t=1.0 - rho, criterion="distance")
        return [list(map(int, np.where(lab == g)[0])) for g in np.unique(lab)]

    def neighbour_index(self, gi: int):
        if gi not in self._nn:
            keep = [i for i in range(self.d) if i not in self.units[gi]]
            nn = NearestNeighbors().fit(self.standardise(self.X)[:, keep]) if keep else None
            self._nn[gi] = (keep, nn)
        return self._nn[gi]

    def _vector(self, x) -> np.ndarray:
        if isinstance(x, pd.Series):
            x = x[self.feature_names].to_numpy(dtype=float)
        elif isinstance(x, pd.DataFrame):
            x = x[self.feature_names].to_numpy(dtype=float).reshape(-1)
        x = np.asarray(x, float).reshape(-1)
        if len(x) != self.d:
            raise ValueError(f"x has {len(x)} values, expected {self.d}")
        return x

    def on_horizon(self, X) -> np.ndarray:
        """True for rows that lie within the reference data (conformal k-NN test and observed ranges/types)."""
        X = np.atleast_2d(np.asarray(X, float))
        ok = np.ones(len(X), bool)
        if self._hcal is not None and len(self._hcal):
            s = self._hnn.kneighbors(self.standardise(X), n_neighbors=self._hk)[0][:, -1]
            cnt = len(self._hcal) - np.searchsorted(self._hcal, s, side="left")
            ok &= (1.0 + cnt) / (len(self._hcal) + 1.0) > self._ha
        if self.discrete.any():
            Dd = X[:, self.discrete]
            ok &= (np.abs(Dd - np.round(Dd)) <= 1e-6 * np.maximum(1.0, np.abs(Dd))).all(axis=1)
        tol = 1e-9 + 1e-6 * np.abs(self.xmax - self.xmin)
        ok &= ((X >= self.xmin - tol) & (X <= self.xmax + tol)).all(axis=1)
        return ok

    # ------------------------------------------------------------------ readings
    def effects(self, x, readings: Sequence[str] = ("REF", "COND", "SLOPE", "BIN")) -> pd.DataFrame:
        """Effect, standard error and verdict of every feature under every reading, for one case.

        Returns a DataFrame indexed by feature name with columns ``<R>_effect``, ``<R>_se`` and ``<R>_verdict``
        for each reading R. The verdict is +1 or -1 when the effect is decisive, |effect| >= max(eps, 1.96 SE),
        and 0 (undecided) otherwise; features a reading does not cover have a missing effect and verdict 0.
        All designs are scored in one call to the model.
        """
        x = self._vector(x)
        rng = np.random.default_rng([self.seed, zlib.crc32(x.tobytes())])
        fx = float(self.f(x)[0])
        plan: List[tuple] = []
        for name in readings:
            r = get_reading(name)
            for des in r.designs(self, x, rng):
                plan.append((name, r, des))
        if plan:
            p_all = self.f(np.vstack([des.rows for _, _, des in plan]))
        out = {}
        for name in readings:
            out[f"{name}_effect"] = np.full(self.d, np.nan)
            out[f"{name}_se"] = np.full(self.d, np.nan)
            out[f"{name}_verdict"] = np.zeros(self.d, int)
        pos = 0
        for name, r, des in plan:
            p = p_all[pos:pos + len(des.rows)]
            pos += len(des.rows)
            eff, se = r.summarise(self, fx, des, p)
            v = int(np.sign(eff)) if abs(eff) >= max(self.eps, 1.96 * se) else 0
            for j in des.features:
                out[f"{name}_effect"][j], out[f"{name}_se"][j], out[f"{name}_verdict"][j] = eff, se, v
        df = pd.DataFrame(out, index=pd.Index(self.feature_names, name="feature"))
        df.attrs["score"] = fx
        return df

    # ------------------------------------------------------------------ claims
    def verify(self, x, claims: Sequence[Union[Claim, CounterfactualClaim, RuleClaim]],
               readings: Sequence[str] = ("REF", "COND", "SLOPE", "BIN"), X_test: Optional[ArrayLike] = None
               ) -> pd.DataFrame:
        """Verify claims about the prediction for case ``x``.

        Direction claims get a verdict and a ``holds_<R>`` flag (verdict equals the claimed sign) for every
        reading. Counterfactual claims are checked for validity (the class changes) and plausibility (the
        counterfactual lies within the reference data). Rule claims are checked for precision on ``X_test``
        (default: the reference data).
        """
        x = self._vector(x)
        rows = []
        direction = [c for c in claims if isinstance(c, Claim)]
        if direction:
            E = self.effects(x, readings)
            for c in direction:
                j = self._index(c.feature)
                row = dict(kind="direction", source=c.source, rank=c.rank, feature=self.feature_names[j],
                           unit=int(self.unit_of[j]), claimed_sign=int(c.sign), native_reading=c.native_reading)
                for r in readings:
                    v = int(E[f"{r}_verdict"].iloc[j])
                    row[f"{r}_effect"] = float(E[f"{r}_effect"].iloc[j])
                    row[f"{r}_verdict"] = v
                    row[f"holds_{r}"] = bool(v == c.sign)
                if c.native_reading in readings:
                    row["holds_native"] = row[f"holds_{c.native_reading}"]
                rows.append(row)
        for c in claims:
            if isinstance(c, CounterfactualClaim):
                rows.append(self._check_cf(x, c))
            elif isinstance(c, RuleClaim):
                rows.append(self._check_rule(c, X_test))
        return pd.DataFrame(rows)

    def _check_cf(self, x, c: CounterfactualClaim) -> dict:
        cf = self._vector(c.counterfactual)
        p_x, p_cf = self.f(np.vstack([x, cf]))
        valid = (p_cf >= c.threshold) != (p_x >= c.threshold)
        changed = [self.feature_names[j] for j in np.where(~np.isclose(cf, x))[0]]
        return dict(kind="counterfactual", source=c.source, valid=bool(valid),
                    on_horizon=bool(self.on_horizon(cf)[0]), n_changed=len(changed), changed=changed,
                    score_x=float(p_x), score_cf=float(p_cf))

    def _check_rule(self, c: RuleClaim, X_test) -> dict:
        Xt = self.X if X_test is None else (X_test[self.feature_names].to_numpy(float)
                                            if isinstance(X_test, pd.DataFrame) else np.asarray(X_test, float))
        mask = np.ones(len(Xt), bool)
        for feat, lo, hi in c.conditions:
            j = self._index(feat)
            mask &= (Xt[:, j] > lo) & (Xt[:, j] <= hi)
        n = int(mask.sum())
        prec = float(((self.f(Xt[mask]) >= c.threshold).astype(int) == c.predicted_class).mean()) if n else np.nan
        return dict(kind="rule", source=c.source, coverage=n / len(Xt), precision=prec,
                    claimed_precision=c.claimed_precision,
                    holds=bool(n and prec >= (c.claimed_precision if c.claimed_precision is not None else 0.95)))
