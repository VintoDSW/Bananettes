"""Pembungkus model ML BanaPlan, dipakai saat pelatihan dan di layanan API.

Dua cara memprediksi (`mode_target`):
- "langsung": model menebak jumlah terjual secara langsung.
- "koreksi" : model menebak SELISIH terhadap rata-rata 7 hari buka (fitur `rata7`),
              lalu prediksi = rata7 + koreksi. Model hanya perlu belajar kapan harus
              menaikkan atau menurunkan tebakan baseline.

`batas_kuantil` memotong nilai target yang ekstrem (misalnya pesanan borongan sesekali)
HANYA pada data latih, per produk, agar model tidak terlalu mengikuti lonjakan langka.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .preprocessing import FITUR

KATEGORI = ["produk_idx", "hari_ke"]
NUMERIK = [f for f in FITUR if f not in KATEGORI]


def _buat_estimator(jenis: str, param: dict, seed: int):
    if jenis == "LightGBM":
        import lightgbm as lgb
        return lgb.LGBMRegressor(
            objective=param["objective"], n_estimators=param["n_estimators"],
            learning_rate=param["learning_rate"], num_leaves=param["num_leaves"],
            min_child_samples=param["min_child_samples"], random_state=seed,
            deterministic=True, force_row_wise=True, verbose=-1)
    if jenis == "MLP":
        from sklearn.compose import ColumnTransformer
        from sklearn.neural_network import MLPRegressor
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler
        pra = ColumnTransformer([
            ("kategori", OneHotEncoder(categories=[[0, 1, 2], list(range(7))], handle_unknown="ignore"), KATEGORI),
            ("numerik", StandardScaler(), NUMERIK),
        ])
        mlp = MLPRegressor(hidden_layer_sizes=tuple(param["hidden"]), alpha=param["alpha"],
                           learning_rate_init=0.001, max_iter=3000, random_state=seed)
        return Pipeline([("pra", pra), ("mlp", mlp)])
    raise ValueError(f"jenis model tidak dikenal: {jenis}")


class ModelBanaPlan:
    def __init__(self, jenis: str, param: dict, mode_target: str = "langsung",
                 batas_kuantil: float | None = None, seeds: tuple[int, ...] = (42,)):
        self.jenis, self.param = jenis, dict(param)
        self.mode_target, self.batas_kuantil, self.seeds = mode_target, batas_kuantil, tuple(seeds)
        self.batas_atas_: dict[int, float] = {}
        self.estimator_: list = []

    def _target(self, X: pd.DataFrame, y: pd.Series) -> np.ndarray:
        y = np.asarray(y, dtype=float).copy()
        if self.batas_kuantil is not None:
            for idx in np.unique(X["produk_idx"]):
                m = (X["produk_idx"] == idx).to_numpy()
                batas = float(np.quantile(y[m], self.batas_kuantil))
                self.batas_atas_[int(idx)] = batas
                y[m] = np.minimum(y[m], batas)
        if self.mode_target == "koreksi":
            y = y - X["rata7"].to_numpy(dtype=float)
        return y

    def fit(self, X: pd.DataFrame, y) -> "ModelBanaPlan":
        X = X[FITUR]
        target = self._target(X, y)
        self.estimator_ = []
        for s in self.seeds:
            est = _buat_estimator(self.jenis, self.param, s)
            if self.jenis == "LightGBM":
                est.fit(X, target, categorical_feature=["produk_idx"])
            else:
                est.fit(X, target)
            self.estimator_.append(est)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X = X[FITUR]
        pred = np.mean([est.predict(X) for est in self.estimator_], axis=0)
        if self.mode_target == "koreksi":
            pred = pred + X["rata7"].to_numpy(dtype=float)
        return np.clip(pred, 0, None)

    def deskripsi(self) -> dict:
        return {"jenis": self.jenis, "param": {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.param.items()},
                "mode_target": self.mode_target, "batas_kuantil": self.batas_kuantil, "jumlah_seed": len(self.seeds)}
