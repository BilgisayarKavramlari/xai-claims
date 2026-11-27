"""Quick start: what do SHAP and LIME claim about one prediction, and under which reading is it true?

    pip install xai-claims shap lime
    python quickstart.py
"""
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

import xai_claims as xc

data = load_breast_cancer(as_frame=True)
X = data.data
y = (data.target == 0).astype(int)                      # 1 = malignant
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
model = RandomForestClassifier(n_estimators=200, random_state=0).fit(X_tr, y_tr)
p_te = model.predict_proba(X_te)[:, 1]
x = X_te.iloc[int(np.argmin(np.abs(p_te - 0.5)))]   # a borderline case
names = list(X.columns)

# 1. Explain the prediction with two common libraries.
background = shap.kmeans(X_tr.to_numpy(), 10)
shap_values = shap.KernelExplainer(lambda A: model.predict_proba(A)[:, 1], background).shap_values(
    x.to_numpy(), nsamples=500, silent=True)
lime_exp = LimeTabularExplainer(X_tr.to_numpy(), feature_names=names, mode="classification",
                                random_state=0).explain_instance(x.to_numpy(), model.predict_proba,
                                                                 num_features=len(names), labels=(1,))

# 2. Compile each output into direction claims ("feature j pushes the prediction up/down").
claims = xc.from_shap(shap_values, names, k=3) + xc.from_lime(lime_exp, names, k=3)

# 3. Test every claim under four readings by intervening on the model.
verifier = xc.Verifier(model, X_tr, seed=0)
report = verifier.verify(x, claims)

cols = ["source", "rank", "feature", "claimed_sign", "native_reading",
        "REF_verdict", "COND_verdict", "SLOPE_verdict", "BIN_verdict", "holds_native"]
with pd.option_context("display.width", 160, "display.max_columns", 20):
    print(f"P(malignant) = {verifier.f(x.to_numpy())[0]:.3f}\n")
    print(report[cols].to_string(index=False))
    print("\nShare of claims that hold under each reading:")
    print(report[[c for c in report if c.startswith("holds_")]].mean().round(2).to_string())
