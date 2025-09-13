from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, f_oneway


class HypothesisTester:
    def __init__(self, alpha: float = 0.05):
        self.alpha = alpha

    def rq1_ensembles_vs_baseline(self, baseline_abs_err: np.ndarray, ensemble_abs_err: np.ndarray) -> Dict:
        t, p = ttest_rel(baseline_abs_err, ensemble_abs_err)
        return {
            'H0': 'Ensembles do not outperform baseline',
            'H1': 'Ensembles significantly outperform baseline',
            't_stat': float(t), 'p_value': float(p),
            'reject_H0': bool(p < self.alpha)
        }

    def rq2_ops_conditions(self, df_with_oc: pd.DataFrame) -> Dict:
        groups = df_with_oc.groupby('operating_condition')['RUL'].apply(lambda s: s.values)
        if len(groups) > 1:
            f, p = f_oneway(*groups)
        else:
            f, p = 0.0, 1.0
        return {
            'H0': 'Operating conditions have no effect on degradation (RUL)',
            'H1': 'Operating conditions significantly affect degradation (RUL)',
            'anova_F': float(f), 'p_value': float(p),
            'reject_H0': bool(p < self.alpha)
        }

    def rq3_dl_vs_ml(self, ml_abs_err: np.ndarray, dl_abs_err: np.ndarray) -> Dict:
        t, p = ttest_rel(ml_abs_err, dl_abs_err)
        return {
            'H0': 'DL provides no improvement over ML',
            'H1': 'DL significantly improves predictions',
            't_stat': float(t), 'p_value': float(p),
            'reject_H0': bool(p < self.alpha)
        }
