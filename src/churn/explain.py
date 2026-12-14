"""SHAP-based reason codes -> retention actions. SHAP values of one-hot columns are summed back
to the raw feature so reasons read like 'Contract = Month-to-month', not 'Contract_Month-to-month'."""
from __future__ import annotations
import numpy as np
import pandas as pd
import shap
from .features import raw_feature_of

# Domain playbook (telco). Keys: raw feature name or (feature, value). Extend per dataset.
ACTIONS = {
    "telco": {
        ("Contract", "Month-to-month"): "Offer a discounted 12-month contract",
        ("TechSupport", "No"): "Bundle free tech support for 3 months",
        ("OnlineSecurity", "No"): "Offer a free online-security trial",
        ("InternetService", "Fiber optic"): "Check fibre service quality; offer speed/price review",
        ("PaymentMethod", "Electronic check"): "Incentivise switching to automatic payment",
        "MonthlyCharges": "Review plan for a cheaper bundle",
        "tenure": "Run a new-customer onboarding / loyalty touchpoint",
    },
    "bank": {
        ("IsActiveMember", 0): "Launch re-engagement campaign (app / card usage)",
        "NumOfProducts": "Cross-sell a complementary product with fee waiver",
        "Age": "Offer age-appropriate savings/retirement product",
        "Balance": "Offer a relationship-manager call / higher-yield account",
    },
    "orange": {
        "Customer service calls": "Escalate to a retention specialist; resolve open issues",
        ("International plan", "Yes"): "Review international-plan pricing",
        "Total day minutes": "Offer an unlimited-day-minutes plan",
    },
}


class Explainer:
    def __init__(self, bundle, dataset: str):
        self.bundle, self.dataset = bundle, dataset
        self.pre, self.model = bundle.pipeline.named_steps["pre"], bundle.pipeline.named_steps["model"]
        self.names = list(self.pre.get_feature_names_out())
        self.raw_cols = list(bundle.reference.columns)
        self.map = [raw_feature_of(n, self.raw_cols) for n in self.names]
        self.explainer = shap.TreeExplainer(self.model)

    def shap_by_feature(self, X: pd.DataFrame) -> pd.DataFrame:
        Z = self.pre.transform(X)
        sv = self.explainer.shap_values(Z)
        sv = sv[1] if isinstance(sv, list) else sv
        df = pd.DataFrame(sv, columns=self.map).T.groupby(level=0).sum().T
        df.index = X.index
        return df

    def reasons(self, X: pd.DataFrame, top_k: int = 3) -> list[list[dict]]:
        S = self.shap_by_feature(X)
        playbook = ACTIONS.get(self.dataset, {})
        out = []
        for i in range(len(X)):
            row, s = X.iloc[i], S.iloc[i]
            items = []
            for f in s[s > 0].sort_values(ascending=False).index[:top_k]:
                val = row[f]
                action = playbook.get((f, val)) or playbook.get((f, str(val))) or playbook.get(f)
                items.append(dict(feature=f, value=val.item() if hasattr(val, "item") else val,
                                  shap=round(float(s[f]), 4), action=action or f"Review '{f}' with the customer"))
            out.append(items)
        return out
