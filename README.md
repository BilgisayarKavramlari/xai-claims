# xai-claims

[![tests](https://github.com/BilgisayarKavramlari/xai-claims/actions/workflows/ci.yml/badge.svg)](https://github.com/BilgisayarKavramlari/xai-claims/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24593226.svg)](https://doi.org/10.5281/zenodo.24593226)

**Compile explanation outputs into explicit claims and test each claim by intervening on the model.**

An explanation of a prediction says things like *"worst radius pushes this prediction up"*. The sentence has no
foil: up compared with what? The typical case, comparable cases, a slightly different value, or a value outside
the current interval are all legitimate meanings, and they can give opposite answers for the same feature of
the same prediction. `xai-claims` makes the intended comparison, the **reading**, an explicit object and returns
a verdict for every claim under every reading.

```text
P(malignant) = 0.480
source  rank  feature              claimed  native  REF  COND  SLOPE  BIN
SHAP    1     worst radius         +1       REF     +1   0     +1     +1
SHAP    2     mean concave points  -1       REF     -1   0     +1     0     <- true vs the typical case,
LIME    1     mean texture         +1       BIN     +1   +1    0      +1       false as a sensitivity
```

The package works with any classifier (it only calls `predict_proba` or a scoring function) and with the outputs
of common explanation libraries, without importing them.

## Install

```bash
pip install xai-claims                 # core: numpy, pandas, scipy, scikit-learn
pip install "xai-claims[explainers]"   # also shap, lime, dalex and interpret for the examples
```

## Use

```python
import xai_claims as xc

verifier = xc.Verifier(model, X_train, categorical=["sex", "region"], seed=0)

claims = xc.from_shap(shap_values, X_train.columns, k=3)          # or from_lime, from_dalex, from_ebm, ...
report = verifier.verify(x, claims)                               # one row per claim
report[["feature", "claimed_sign", "REF_verdict", "COND_verdict", "SLOPE_verdict", "BIN_verdict"]]
```

`examples/quickstart.py` runs SHAP and LIME on a random forest and verifies both.

## Readings

| Reading | The claim "j pushes the prediction up" means | Intervention on the model |
|---|---|---|
| `REF` | the score is higher than with the value of a typical reference case | replace j with 100 background values |
| `COND` | the score is higher than with the value of comparable cases | replace j with the values of the 30 cases most similar on the other features |
| `SLOPE` | a slightly higher value would raise the score | central differences at ±0.25 and ±0.5 SD |
| `BIN` | the score is higher than with a value outside j's quartile bin or category | replace j with 30 values from other bins |

A verdict is +1 or −1 when the effect is decisive, |effect| ≥ max(ε, 1.96 SE) with ε = 0.01 by default, and 0
(undecided) otherwise. Features whose absolute correlation exceeds 0.9 form one *meaning unit* and are replaced
together by `REF` and `COND`, so that the model is not evaluated on combinations of values that do not occur.

Each library answers one reading by construction, its **native reading** (`xc.NATIVE_READING`): SHAP, dalex and
EBM terms answer `REF`; default LIME answers `BIN`; LIME with continuous features and hermai's narrative answer
`SLOPE`. A claim can be checked in its native reading (does the library do what it says?) and in the reading a
decision needs (is the claim true in the sense the reader will take it?).

### Your own reading

```python
class MEDIAN(xc.Reading):
    """Is the score higher than with the feature at its median?"""
    name = "MEDIAN"

    def designs(self, v, x, rng):
        out = []
        for j in range(v.d):
            row = x[None, :].copy()
            row[0, j] = np.median(v.X[:, j])
            out.append(xc.Design(row, [j]))
        return out

xc.register_reading(MEDIAN())
verifier.verify(x, claims, readings=("REF", "MEDIAN"))
```

## Other claims

```python
verifier.verify(x, [xc.CounterfactualClaim(x_cf, source="DiCE")])   # valid? within the data horizon?
verifier.verify(x, [xc.from_anchor(anchor_exp, names, predicted_class=1)], X_test=X_test)   # rule precision
```

## Analytical result

For a model that is monotone in feature j, the comparison readings (`REF`, `COND`) and `SLOPE` give opposite
verdicts exactly when the case's value lies below the certainty equivalent r_j of the reference values, whatever
the direction of the effect. `xc.certainty_equivalent(verifier, x, "feature")` computes r_j; the test suite
checks the result on logistic regression.

## Verifying hermai explanations

[hermai](https://github.com/BilgisayarKavramlari/hermai) (`pip install hermai`) produces local explanations with a
narrative ("Feature 'X' increases the probability") and a counterfactual. Its sentences describe the local slope of a
surrogate model, so their native reading is `SLOPE`. `xai-claims` reads the narrative directly:

```python
from hermai.perturbations.tabular import TabularPerturbationGenerator
from hermai.explainers import LocalExplainer
import xai_claims as xc

generator = TabularPerturbationGenerator()
generator.fit(X_train)
explanation = LocalExplainer(model, generator).explain(x)

claims = xc.from_hermai(explanation.narrative(), list(X_train.columns), k=3)
verifier = xc.Verifier(model, X_train, seed=0)
verifier.verify(x, claims)                                                   # verdict under each reading
verifier.verify(x, [xc.CounterfactualClaim(explanation.counterfactual[X_train.columns], "hermai")])
```

The two packages are independent: hermai explains, xai-claims verifies, and xai-claims treats hermai like any other
library. The Claim Verification Rate of the Hermeneutic Circle Test (Şeker, 2026, *Machine Learning and Knowledge
Extraction* 8(11), 381, https://doi.org/10.3390/make8110381) is the `COND` reading of this package; xai-claims
generalises it to several readings and libraries.

## Scope and limitations

Tabular data and binary classification (the score is the probability of class 1, or any score passed as a
function). Categorical features must be numerically encoded. Verdicts are statements about the model, not about
the world.

## Citation

If you use `xai-claims`, please cite the software: Şeker, Ş. E. (2026). *xai-claims: compiling explanation outputs
into testable claims*. Zenodo. https://doi.org/10.5281/zenodo.24593226 (all versions; each release also has its own
DOI, e.g. v0.1.0: https://doi.org/10.5281/zenodo.24593227). See also `CITATION.cff`.

## License

MIT
