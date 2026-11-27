# Changelog

## 0.1.1 (2026-11-27)

- README: verifying hermai explanations (narrative and counterfactual), relation to the Hermeneutic Circle Test.
- No change to the library code.

## 0.1.0 (2026-11-27)

First public release.

- `Verifier`: model-agnostic verification of claims about one prediction; meaning units; reproducible seeds.
- Readings `REF`, `COND`, `SLOPE`, `BIN`, and a registry for user-defined readings.
- Claim compilers for SHAP, LIME (default and continuous), dalex, EBM, hermai narratives, Anchors rules, and
  generic attribution vectors; counterfactual checks (validity, data horizon) and rule precision.
- `certainty_equivalent` for the comparison-versus-sensitivity result on monotone models.
- Verdicts agree with the research code of the accompanying audit in 93–100% of features per reading
  (breast cancer data, logistic regression and random forest; differences come from random background draws).
