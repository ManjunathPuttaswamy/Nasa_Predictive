from typing import Optional

import numpy as np
import pandas as pd

try:
    import shap
except Exception:
    shap = None


class Explainer:
    def __init__(self):
        self.feature_importance_: Optional[pd.DataFrame] = None
        self.shap_values_: Optional[np.ndarray] = None

    def feature_importance(self, model, X: pd.DataFrame) -> Optional[pd.DataFrame]:
        if hasattr(model, 'feature_importances_'):
            imp = pd.DataFrame({
                'feature': X.columns,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False).reset_index(drop=True)
            self.feature_importance_ = imp
            return imp
        return None

    def shap_values(self, model, X: pd.DataFrame, max_samples: int = 1000) -> Optional[np.ndarray]:
        if shap is None:
            print("[WARN] SHAP not installed.")
            return None
        try:
            sample = X.iloc[:min(max_samples, len(X))].copy()
            try:
                explainer = shap.TreeExplainer(model)
                vals = explainer.shap_values(sample)
            except Exception:
                explainer = shap.Explainer(model, sample)
                vals = explainer(sample).values
            self.shap_values_ = np.array(vals)
            return self.shap_values_
        except Exception as e:
            print(f"[WARN] SHAP failed: {e}")
            return None
