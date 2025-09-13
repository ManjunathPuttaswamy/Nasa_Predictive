# src/fd004/pipeline.py
import json
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import joblib

from .config import Settings
from .data import DataProcessor
from .ml import Trainer, ModelResult
from .dl import SequenceBuilder, DLTrainer, DL_AVAILABLE
from .stats import HypothesisTester
from .business import BusinessAnalyzer

from src.fd004.config import Settings
from src.fd004.data import DataProcessor
from src.fd004.ml import Trainer, ModelResult
from src.fd004.dl import SequenceBuilder, DLTrainer, DL_AVAILABLE
from src.fd004.stats import HypothesisTester
from src.fd004.business import BusinessAnalyzer



# -------------------- utilities --------------------
def seed_everything(seed: int = 42):
    import random
    random.seed(seed)
    np.random.seed(seed)


def ensure_dirs():
    for d in ['data/raw/FD004', 'data/processed', 'data/results', 'models/production', 'reports', 'logs']:
        os.makedirs(d, exist_ok=True)


# -------------------- pipeline --------------------
class Pipeline:
    def __init__(self, cfg: Settings):
        seed_everything(cfg.seed)
        ensure_dirs()
        self.cfg = cfg

        self.dp = DataProcessor()
        self.trainer = Trainer(cfg.seed)
        self.ht = HypothesisTester()
        self.ba = BusinessAnalyzer()

    # ---- helpers ----
    @staticmethod
    def _unit_holdout_split(df: pd.DataFrame, test_size=0.2, seed=42):
        from sklearn.model_selection import train_test_split
        units = df['unit_id'].unique()
        tr_u, va_u = train_test_split(units, test_size=test_size, random_state=seed)
        return df[df.unit_id.isin(tr_u)].copy(), df[df.unit_id.isin(va_u)].copy()

    @staticmethod
    def _last_cycle_per_unit(df: pd.DataFrame) -> pd.DataFrame:
        idx = df.groupby('unit_id')['time_cycles'].idxmax()
        return df.loc[idx].sort_values('unit_id').reset_index(drop=True)

    def _prep_features(self, df: pd.DataFrame, fit: bool = False) -> Tuple[pd.DataFrame, List[str]]:
        """OC dummies + rolling + degradation + (fit/transform) scale & PCA. Fit only on train."""
        df = self.dp.add_operating_conditions(df)
        df = self.dp.rolling_features(df)
        df = self.dp.degradation_features(df)
        if fit:
            df_scaled, feats = self.dp.fit_scale_pca(df)
            return df_scaled, feats
        else:
            df_scaled = self.dp.transform_scale_pca(df)
            return df_scaled, self.dp.feature_cols_

    def _eval_official_test(self, model, feats: List[str], test_df: pd.DataFrame, rul_truth: pd.Series) -> Dict:
        """Evaluate a tabular model on official FD004 test (last cycle per unit)."""
        test_df = test_df.copy()
        test_df = self.dp.add_operating_conditions(test_df)
        test_df = self.dp.rolling_features(test_df)
        test_df = self.dp.degradation_features(test_df)
        test_df = self.dp.transform_scale_pca(test_df)

        last = self._last_cycle_per_unit(test_df)
        X_last = last[feats]
        y_pred_last = model.predict(X_last)
        y_true_last = rul_truth.values.astype(float)
        y_pred_last = np.clip(y_pred_last, 0, 125)

        # manual r2 to avoid 0-division
        ss_res = float(np.sum((y_true_last - y_pred_last) ** 2))
        ss_tot = float(np.sum((y_true_last - float(np.mean(y_true_last))) ** 2)) + 1e-9
        r2 = 1.0 - (ss_res / ss_tot)

        return {
            'official_test_rmse': float(np.sqrt(np.mean((y_true_last - y_pred_last) ** 2))),
            'official_test_mae':  float(np.mean(np.abs(y_true_last - y_pred_last))),
            'official_test_r2':   float(r2),
            'y_true_last': y_true_last.tolist(),
            'y_pred_last': y_pred_last.tolist(),
            'last_df': last[['unit_id']].assign(true_RUL=y_true_last, pred_RUL=y_pred_last)
        }

    def _eval_official_test_dl(self, model, feats: List[str], test_df: pd.DataFrame, rul_truth: pd.Series) -> Dict:
        """Evaluate a DL sequence model on official FD004 test (last cycle per unit)."""
        if model is None:
            return {'official_test_rmse': np.nan, 'official_test_mae': np.nan, 'official_test_r2': np.nan,
                    'y_true_last': [], 'y_pred_last': [], 'last_df': pd.DataFrame()}
        sb = SequenceBuilder(window=self.cfg.sequence_window)
        test_df = test_df.copy()
        test_df = self.dp.add_operating_conditions(test_df)
        test_df = self.dp.rolling_features(test_df)
        test_df = self.dp.degradation_features(test_df)
        test_df = self.dp.transform_scale_pca(test_df)
        test_df['RUL'] = 0.0  # dummy for builder API

        X_last, _, idx = sb.make(test_df, feats, last_cycle_only=True)
        if X_last.size == 0:
            return {'official_test_rmse': np.nan, 'official_test_mae': np.nan, 'official_test_r2': np.nan,
                    'y_true_last': [], 'y_pred_last': [], 'last_df': pd.DataFrame()}

        y_pred = model.predict(X_last, verbose=0).ravel()
        y_pred = np.clip(y_pred, 0, 125)
        y_true = rul_truth.values.astype(float)

        ss_res = float(np.sum((y_true - y_pred) ** 2))
        ss_tot = float(np.sum((y_true - float(np.mean(y_true))) ** 2)) + 1e-9
        r2 = 1.0 - (ss_res / ss_tot)

        return {
            'official_test_rmse': float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
            'official_test_mae':  float(np.mean(np.abs(y_true - y_pred))),
            'official_test_r2':   float(r2),
            'y_true_last': y_true.tolist(),
            'y_pred_last': y_pred.tolist(),
            'last_df': pd.DataFrame({'unit_id': [i[0] for i in idx], 'true_RUL': y_true, 'pred_RUL_DL': y_pred})
        }

    def _save_artifacts(self, model, val_results, off_metrics, rq1, rq2, report: str, dl_model=None, off_dl=None, rq3=None):
        meta = {
            'feature_cols': self.dp.feature_cols_,
            'scaler': 'standard',
            'pca_components': int(self.dp.pca.n_components_) if self.dp.pca else 0,
            'validation_results': {k: {
                'train_rmse': v.train_rmse, 'test_rmse': v.test_rmse,
                'test_mae': v.test_mae, 'test_r2': v.test_r2
            } for k, v in val_results.items()},
            'official_test_ml': {k: v for k, v in off_metrics.items() if k != 'last_df'},
            'official_test_dl': ({k: v for k, v in off_dl.items() if k != 'last_df'} if off_dl is not None else None),
            'rq1': rq1, 'rq2': rq2, 'rq3': rq3
        }
        joblib.dump(model, 'models/production/fd004_best_ml_model.joblib')
        joblib.dump(self.dp.scaler, 'models/production/fd004_scaler.joblib')
        if self.dp.pca:
            joblib.dump(self.dp.pca, 'models/production/fd004_pca.joblib')
        if dl_model is not None and DL_AVAILABLE:
            try:
                dl_model.save('models/production/fd004_best_dl_model.keras')
            except Exception as e:
                print('[WARN] Could not save DL Keras model:', e)
        with open('models/production/fd004_metadata.json', 'w') as f:
            json.dump(meta, f, indent=2)
        with open('reports/fd004_business_report.txt', 'w') as f:
            f.write(report)
        print("Artifacts saved under models/production and reports/")

    @staticmethod
    def _make_synthetic():
        """Tiny synthetic dataset for smoke tests (no FD004 files required)."""
        rng = np.random.default_rng(42)
        rows = []
        unit_lengths = [30, 35, 28]
        for uid, L in enumerate(unit_lengths, start=1):
            for t in range(1, L + 1):
                s1 = 50 + t * 0.2 + rng.normal(0, 1)
                s2 = 30 - t * 0.15 + rng.normal(0, 0.8)
                s3 = 100 + rng.normal(0, 0.5)
                settings = [rng.normal(0, 1), rng.normal(0, 1), rng.normal(0, 1)]
                other = list(rng.normal(0, 1, 18))
                row = [uid, t] + settings + [s1, s2, s3] + other
                row += list(rng.normal(0, 1, (26 - len(row))))
                rows.append(row[:26])
        df = pd.DataFrame(rows, columns=[
            'unit_id', 'time_cycles', 'setting_1', 'setting_2', 'setting_3',
            'sensor_1', 'sensor_2', 'sensor_3', 'sensor_4', 'sensor_5', 'sensor_6', 'sensor_7',
            'sensor_8', 'sensor_9', 'sensor_10', 'sensor_11', 'sensor_12', 'sensor_13',
            'sensor_14', 'sensor_15', 'sensor_16', 'sensor_17', 'sensor_18', 'sensor_19', 'sensor_20', 'sensor_21'
        ])
        train = df.copy()
        test = train.groupby('unit_id').apply(lambda g: g.iloc[int(len(g) * 0.5):]).reset_index(drop=True)
        max_c = test.groupby('unit_id')['time_cycles'].max()
        last_c = test.groupby('unit_id')['time_cycles'].max()
        rul_truth = (max_c - last_c + 10).abs()
        return train, test, pd.Series(rul_truth.values)

    # ---- main entry ----
    def run(self) -> Dict:
        # 1) Load data
        try:
            train, test, rul_truth = self.dp.load_official_fd004(self.cfg.data_dir)
            print(f"Loaded FD004: train={train.shape}, test={test.shape}, rul_truth={rul_truth.shape}")
        except FileNotFoundError as e:
            print(f"[WARN] {e}\nGenerating synthetic sample for a smoke test...")
            train, test, rul_truth = self._make_synthetic()

        # 2) Split + label
        tr_df, va_df = self._unit_holdout_split(train, test_size=0.2, seed=self.cfg.seed)
        tr_df = self.dp.add_rul_train(tr_df)
        va_df = self.dp.add_rul_train(va_df)

        # 3) Features (fit on train)
        tr_feat, feats = self._prep_features(tr_df, fit=True)
        va_feat, _ = self._prep_features(va_df, fit=False)

        # 4) ML training
        X_tr, y_tr = tr_feat[feats], tr_feat['RUL']
        X_va, y_va = va_feat[feats], va_feat['RUL']
        res_lin = self.trainer.train_linear(X_tr, y_tr, X_va, y_va)
        res_rf  = self.trainer.train_rf(X_tr, y_tr, X_va, y_va)
        res_xgb = self.trainer.train_xgb(X_tr, y_tr, X_va, y_va)
        ml_results = {'linear': res_lin, 'rf': res_rf, 'xgb': res_xgb}
        best_ml_key = min(ml_results, key=lambda k: ml_results[k].test_rmse)
        best_ml_model = self.trainer.models['xgb' if best_ml_key == 'xgb' else ('rf' if best_ml_key == 'rf' else 'linear')]

        # 5) DL training (optional via config)
        dl_metrics, best_dl_key, best_dl_model = {}, None, None
        try:
            if DL_AVAILABLE and self.cfg.dl_enabled:
                sb = SequenceBuilder(window=self.cfg.sequence_window)
                Xtr, ytr, _ = sb.make(tr_feat, feats, last_cycle_only=False)
                Xva, yva, _ = sb.make(va_feat, feats, last_cycle_only=False)
                Xva_last, yva_last, _ = sb.make(va_feat, feats, last_cycle_only=True)
                if Xtr.size and Xva.size and Xva_last.size:
                    dl = DLTrainer(input_shape=(Xtr.shape[1], Xtr.shape[2]))
                    preferred = (self.cfg.dl_model or "lstm").lower()
                    order = [preferred] + [m for m in ["lstm", "gru"] if m != preferred]
                    for kind in order:
                        model = dl.fit(
                            Xtr, ytr, Xva, yva,
                            kind=kind, epochs=self.cfg.dl_epochs, batch_size=self.cfg.dl_batch
                        )
                        eval_res = DLTrainer.evaluate(model, Xva_last, yva_last)
                        dl_metrics[kind] = eval_res
                    best_dl_key = min(dl_metrics, key=lambda k: dl_metrics[k]['rmse'])
                    best_dl_model = dl.models[best_dl_key]
                else:
                    print("[INFO] Not enough sequence data for DL; check sequence_window.")
            elif not self.cfg.dl_enabled:
                print("[INFO] DL disabled in config; skipping.")
            else:
                print("[INFO] TensorFlow not available; skipping DL.")
        except Exception as e:
            print("[INFO] Skipping DL due to error:", e)

        # 6) Hypothesis tests
        rq1 = self.ht.rq1_ensembles_vs_baseline(
            baseline_abs_err=np.abs(res_lin.y_true - res_lin.y_pred),
            ensemble_abs_err=np.abs(ml_results[best_ml_key].y_true - ml_results[best_ml_key].y_pred)
        )
        rq2 = self.ht.rq2_ops_conditions(self.dp.add_rul_train(self.dp.add_operating_conditions(train)))
        rq3 = None
        if best_dl_model is not None:
            va_last = self._last_cycle_per_unit(va_feat)
            ml_abs = np.abs(va_last['RUL'].values - best_ml_model.predict(va_last[feats]))
            dl_abs = np.abs(np.array(dl_metrics[best_dl_key]['y_true']) - np.array(dl_metrics[best_dl_key]['y_pred']))
            rq3 = self.ht.rq3_dl_vs_ml(ml_abs_err=ml_abs, dl_abs_err=dl_abs)

        # 7) Official test (ML & DL)
        off_ml = self._eval_official_test(best_ml_model, feats, test, rul_truth)
        off_dl = self._eval_official_test_dl(best_dl_model, feats, test, rul_truth) if best_dl_model is not None else None

        # 8) Export predictions & comparison
        pred_df = off_ml['last_df']
        if off_dl is not None and not off_dl['last_df'].empty:
            pred_df = pred_df.merge(off_dl['last_df'][['unit_id', 'pred_RUL_DL']], on='unit_id', how='left')
        pred_df.to_csv('data/results/fd004_official_test_predictions.csv', index=False)

        # 9) Final model for business impact
        final_label = best_ml_key
        final_mae = off_ml['official_test_mae']
        if off_dl is not None and off_dl['official_test_rmse'] < off_ml['official_test_rmse']:
            final_label = f"DL-{best_dl_key}"
            final_mae = off_dl['official_test_mae']

        final_like = ModelResult(final_label, np.nan, np.nan, final_mae, np.nan, np.array([]), np.array([]))
        biz = self.ba.compute(final_like, fleet_size=len(rul_truth))
        report = self.ba.executive_report()
        with open('reports/fd004_business_report.txt', 'w') as f:
            f.write(report)

        # 10) Model comparison CSV
        rows = []
        for name, res in ml_results.items():
            rows.append({'model': name, 'val_rmse': res.test_rmse, 'val_mae': res.test_mae, 'val_r2': res.test_r2,
                         'official_test_rmse': off_ml['official_test_rmse'] if name == best_ml_key else np.nan})
        if best_dl_model is not None:
            rows.append({'model': f'DL-{best_dl_key}', 'val_rmse': dl_metrics[best_dl_key]['rmse'],
                         'val_mae': dl_metrics[best_dl_key]['mae'], 'val_r2': dl_metrics[best_dl_key]['r2'],
                         'official_test_rmse': off_dl['official_test_rmse']})
        pd.DataFrame(rows).to_csv('data/results/model_comparison.csv', index=False)

        # 11) Save artifacts
        if self.cfg.save_artifacts:
            self._save_artifacts(best_ml_model, ml_results, off_ml, rq1, rq2, report,
                                 dl_model=best_dl_model, off_dl=off_dl, rq3=rq3)

        # 12) Return summary
        return {
            'validation_results': {k: vars(v) for k, v in ml_results.items()},
            'best_ml_key': best_ml_key,
            'official_test_ml': {k: v for k, v in off_ml.items() if k != 'last_df'},
            'best_dl_key': best_dl_key,
            'official_test_dl': ({k: v for k, v in off_dl.items() if k != 'last_df'} if off_dl else None),
            'rq1': rq1, 'rq2': rq2, 'rq3': rq3,
            'business': biz, 'final_model_for_business': final_label
        }


# -------------------- CLI --------------------
if __name__ == "__main__":
    import argparse
    from .config import Settings

    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default=None, help="Path to YAML config")

    # Optional overrides (None = use YAML value)
    parser.add_argument('--data_dir', type=str, default=None)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--save', action='store_true')
    parser.add_argument('--no-save', action='store_true')
    parser.add_argument('--window', type=int, default=None)
    parser.add_argument('--dl_enabled', type=str, default=None, help="true/false")
    parser.add_argument('--dl_model', type=str, default=None, choices=['lstm', 'gru'])
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--batch', type=int, default=None)
    parser.add_argument('--units', type=int, default=None)
    parser.add_argument('--dropout', type=float, default=None)
    args = parser.parse_args()

    # Load YAML, then override with CLI (CLI wins)
    cfg = Settings.from_yaml(args.config)

    # booleans handling
    dl_enabled = None
    if args.dl_enabled is not None:
        dl_enabled = args.dl_enabled.lower() in ("1", "true", "yes", "y")

    # save_artifacts from --save / --no-save flags
    save_artifacts = None
    if args.save and not args.no_save:
        save_artifacts = True
    elif args.no_save and not args.save:
        save_artifacts = False

    cfg.override(
        data_dir=args.data_dir,
        seed=args.seed,
        save_artifacts=save_artifacts,
        sequence_window=args.window,
        dl_enabled=dl_enabled,
        dl_model=args.dl_model,
        dl_epochs=args.epochs,
        dl_batch=args.batch,
        dl_units=args.units,
        dl_dropout=args.dropout,
    )

    out = Pipeline(cfg).run()
    print(json.dumps({
        'best_ml_key': out.get('best_ml_key'),
        'best_dl_key': out.get('best_dl_key'),
        'final_model_for_business': out.get('final_model_for_business'),
        'official_test_ml': {k: v for k, v in (out.get('official_test_ml') or {}).items() if not k.startswith('y_')},
        'official_test_dl': ({k: v for k, v in (out.get('official_test_dl') or {}).items() if not k.startswith('y_')}
                             if out.get('official_test_dl') else None)
    }, indent=2))
