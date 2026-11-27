"""xai-claims: compile explanation outputs into explicit claims and test them by intervening on the model.

Quick start::

    from xai_claims import Verifier, from_shap

    v = Verifier(model, X_train)                  # any classifier with predict_proba, or a scoring function
    claims = from_shap(shap_values, X_train.columns, k=3)
    report = v.verify(x, claims)                  # verdict of every claim under REF, COND, SLOPE and BIN
"""
from .analysis import certainty_equivalent
from .claims import (
                     Claim,
                     CounterfactualClaim,
                     RuleClaim,
                     claims_from_attribution,
                     from_anchor,
                     from_dalex,
                     from_ebm,
                     from_hermai,
                     from_lime,
                     from_shap,
                     parse_condition,
)
from .readings import (
                     BIN,
                     COND,
                     NATIVE_READING,
                     REF,
                     SLOPE,
                     Design,
                     Reading,
                     available_readings,
                     get_reading,
                     register_reading,
)
from .verifier import Verifier

__version__ = "0.1.1"

__all__ = [
    "Verifier", "Claim", "CounterfactualClaim", "RuleClaim", "claims_from_attribution", "from_shap", "from_lime",
    "from_dalex", "from_ebm", "from_hermai", "from_anchor", "parse_condition", "Reading", "Design", "REF", "COND",
    "SLOPE", "BIN", "NATIVE_READING", "register_reading", "get_reading", "available_readings",
    "certainty_equivalent", "__version__",
]
