import os
import re
from typing import Tuple, List, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


class DataProcessor:
    """Load + preprocess FD004 data without leakage."""
    def __init__(self):
        self.column_names = [
            'unit_id', 'time_cycles', 'setting_1', 'setting_2', 'setting_3',
            'sensor_1','sensor_2','sensor_3','sensor_4','sensor_5','sensor_6','sensor_7',
            'sensor_8','sensor_9','sensor_10','sensor_11','sensor_12','sensor_13',
            'sensor_14','sensor_15','sensor_16','sensor_17','sensor_18','sensor_19',
            'sensor_20','sensor_21'
        ]
        self.scaler: Optional[StandardScaler] = None
        self.pca: Optional[PCA] = None
        self.pca_components = 3

        # >>> NEW: record which columns we scale and which full feature set we expect later
        self.scale_cols_: List[str] = []
        self.feature_cols_: List[str] = []

    # ---------- Loaders ----------
    def _read_fd_file(self, path: str) -> pd.DataFrame:
        df = pd.read_csv(path, sep=r'\s+', header=None)
        df = df.iloc[:, :26]
        df.columns = self.column_names
        return df.sort_values(['unit_id', 'time_cycles']).reset_index(drop=True)

    def load_official_fd004(self, data_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
        train_path = os.path.join(data_dir, 'train_FD004.txt')
        test_path  = os.path.join(data_dir, 'test_FD004.txt')
        rul_path   = os.path.join(data_dir, 'RUL_FD004.txt')
        if not (os.path.exists(train_path) and os.path.exists(test_path) and os.path.exists(rul_path)):
            raise FileNotFoundError(
                f"FD004 files not found under {data_dir}. Expect train_FD004.txt, test_FD004.txt, RUL_FD004.txt"
            )
        train = self._read_fd_file(train_path)
        test  = self._read_fd_file(test_path)
        rul_truth = pd.read_csv(rul_path, sep=r'\s+', header=None)[0]
        return train, test, rul_truth

    # ---------- Labels ----------
    @staticmethod
    def add_rul_train(df: pd.DataFrame) -> pd.DataFrame:
        max_cycles = df.groupby('unit_id')['time_cycles'].max().rename('max_cycles')
        df = df.merge(max_cycles, on='unit_id', how='left')
        df['RUL'] = df['max_cycles'] - df['time_cycles']
        df['RUL'] = df['RUL'].clip(upper=125)
        return df

    # ---------- Operating conditions ----------
    @staticmethod
    def add_operating_conditions(df: pd.DataFrame) -> pd.DataFrame:
        oc = (
            df['setting_1'].round(0).astype(int).astype(str) + '_' +
            df['setting_2'].round(1).astype(str) + '_' +
            df['setting_3'].round(0).astype(int).astype(str)
        )
        df = df.assign(operating_condition=oc)
        dummies = pd.get_dummies(df['operating_condition'], prefix='condition')
        return pd.concat([df, dummies], axis=1)

    # ---------- Feature Engineering ----------
    @staticmethod
    def rolling_features(df: pd.DataFrame, windows=(5, 10, 20)) -> pd.DataFrame:
        sensor_cols = [c for c in df.columns if c.startswith('sensor_') and df[c].dtype != 'O']
        for w in windows:
            for col in sensor_cols:
                grp = df.groupby('unit_id')[col]
                df[f'{col}_roll_mean_{w}'] = grp.transform(lambda x: x.rolling(w, min_periods=1).mean())
                df[f'{col}_roll_std_{w}']  = grp.transform(lambda x: x.rolling(w, min_periods=1).std().fillna(0))
                df[f'{col}_roll_rng_{w}']  = (
                    grp.transform(lambda x: x.rolling(w, min_periods=1).max()) -
                    grp.transform(lambda x: x.rolling(w, min_periods=1).min())
                )
        return df

    @staticmethod
    def degradation_features(df: pd.DataFrame) -> pd.DataFrame:
        sensor_cols = [c for c in df.columns if c.startswith('sensor_') and 'roll_' not in c]
        for col in sensor_cols:
            df[f'{col}_delta_init'] = df.groupby('unit_id')[col].transform(lambda x: x - x.iloc[0])
            df[f'{col}_rate']       = df.groupby('unit_id')[col].transform(lambda x: x.diff().fillna(0))
        return df

    # ---------- Scale + PCA (fit on train only) ----------
    def fit_scale_pca(self, df_train: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
        # choose base sensor columns (remove near-constant)
        sensor_cols = [c for c in df_train.columns if c.startswith('sensor_') and df_train[c].dtype != 'O']
        if sensor_cols:
            variances = df_train[sensor_cols].var()
            keep = variances[variances >= 1e-2].index.tolist()
        else:
            keep = []

        # we only scale sensors + engineered numeric features (NOT condition_ dummies)
        engineered = [c for c in df_train.columns if re.search(r'roll_|delta_init|_rate$', c)]
        cols_for_scale = sorted(set(keep + engineered))

        self.scaler = StandardScaler()
        df_scaled = df_train.copy()

        if cols_for_scale:
            df_scaled[cols_for_scale] = self.scaler.fit_transform(df_scaled[cols_for_scale])

        # PCA on base sensors
        self.pca = None
        if len(keep) >= 2:
            self.pca = PCA(n_components=min(self.pca_components, len(keep)), random_state=42)
            pcs = self.pca.fit_transform(df_scaled[keep])
            for i in range(pcs.shape[1]):
                df_scaled[f'health_indicator_{i+1}'] = pcs[:, i]

        # build the FULL feature set we expect later (everything except identifiers/targets/strings)
        drop_cols = {'unit_id', 'time_cycles', 'RUL', 'max_cycles', 'operating_condition'}
        self.feature_cols_ = [c for c in df_scaled.columns if c not in drop_cols and df_scaled[c].dtype != 'O']

        # >>> NEW: remember exactly which columns were scaled during fit
        self.scale_cols_ = cols_for_scale

        return df_scaled, self.feature_cols_

    def transform_scale_pca(self, df: pd.DataFrame) -> pd.DataFrame:
        """Align columns to train schema and apply transform on the SAME scaled columns."""
        df_t = df.copy()

        # 1) Ensure ALL training one-hot/feature columns exist in df_t
        for c in self.feature_cols_:
            if c not in df_t.columns:
                df_t[c] = 0.0  # safe default for missing engineered/one-hot

        # 2) Drop any extra columns that were not present during training feature build (keeps pipeline stable)
        #    BUT keep id/time/targets (they may be needed by downstream code)
        keep_always = {'unit_id', 'time_cycles', 'RUL', 'max_cycles', 'operating_condition'}
        known = set(self.feature_cols_).union(keep_always)
        extra_cols = [c for c in df_t.columns if c not in known]
        # Do not drop here if you prefer to keep raw columns; they are ignored anyway when selecting X=feats.
        # Leaving as no-op for safety:
        # df_t = df_t.drop(columns=extra_cols)

        # 3) Scale ONLY the columns we fit on
        if self.scaler is not None and self.scale_cols_:
            # some scale cols may be missing (shouldn't now, but guard anyway)
            for c in self.scale_cols_:
                if c not in df_t.columns:
                    df_t[c] = 0.0
            df_t[self.scale_cols_] = self.scaler.transform(df_t[self.scale_cols_])

        # 4) PCA on the base sensors used at fit time
        if self.pca is not None:
            base_sensors = [c for c in self.scale_cols_ if c.startswith('sensor_') and c in df_t.columns]
            if base_sensors:
                pcs = self.pca.transform(df_t[base_sensors])
                for i in range(self.pca.n_components_):
                    df_t[f'health_indicator_{i+1}'] = pcs[:, i]

        return df_t
