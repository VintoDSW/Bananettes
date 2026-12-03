"""Logika prediksi /v1/forecast.

Model utama: LightGBM (dipilih di notebook AE-02, MAE validasi Agu–Sep terendah).
Cadangan: baseline B2 rata-rata 7 hari buka, dipakai bila
- model tidak bisa dimuat atau gagal memprediksi,
- nama produk tidak dikenali sebagai salah satu dari 3 produk yang dilatih, atau
- variabel lingkungan AE_MODEL=baseline.

Fitur dihitung dengan modul yang sama dengan pelatihan (`preprocessing.py`).
"""
from __future__ import annotations

import logging
import math
import os
from collections import defaultdict
from datetime import date
from functools import lru_cache
from pathlib import Path
from uuid import UUID

import pandas as pd

from . import preprocessing as pp
from .errors import AEError
from .schemas import ForecastItem, ForecastRequest, ForecastResponse

log = logging.getLogger("ae")

VERSI_LGBM = "lightgbm-v1"
VERSI_BASELINE = "baseline-mean7-v0"
RULE_VERSION = "rule-round-v1"
FILE_MODEL = Path(__file__).resolve().parents[1] / "model" / "lightgbm.joblib"


# ------------------------------------------------------------------ model

def mode_model() -> str:
    return os.getenv("AE_MODEL", "lightgbm").strip().lower()


@lru_cache(maxsize=1)
def muat_model():
    """Memuat model sekali. Mengembalikan None bila gagal, sehingga layanan tetap jalan dengan baseline."""
    try:
        import joblib
        model = joblib.load(FILE_MODEL)
        log.info("Model LightGBM dimuat dari %s", FILE_MODEL.name)
        return model
    except Exception:  # noqa: BLE001
        log.exception("Model LightGBM gagal dimuat, memakai baseline")
        return None


def versi_aktif() -> str:
    if mode_model() == "lightgbm" and muat_model() is not None:
        return VERSI_LGBM
    return VERSI_BASELINE


# ------------------------------------------------------------------ aturan rekomendasi

def aturan_rekomendasi(predicted_demand: float) -> int:
    """rule-round-v1: bulatkan ke bilangan bulat terdekat (0,5 dibulatkan ke atas), minimal 0.

    Dipilih di model/analisis_aturan.py: dibanding bulat ke atas, ke bawah, +10%, dan +1 cadangan,
    aturan ini menghasilkan jumlah sisa + kekurangan paling kecil pada validasi Agustus–September.
    Pesanan pre-order yang sudah masuk ditambahkan sendiri oleh pemilik."""
    if not math.isfinite(predicted_demand) or predicted_demand <= 0:
        return 0
    return int(math.floor(predicted_demand + 0.5))


# ------------------------------------------------------------------ history

def susun_seri(req: ForecastRequest) -> tuple[list[date], dict[UUID, dict[date, int]]]:
    """Validasi semantik history lalu kembalikan (hari_buka, penjualan per produk).

    Hari buka = tanggal yang punya catatan untuk produk mana pun. Pada hari buka,
    produk tanpa catatan dihitung 0 terjual. Tanggal tanpa catatan sama sekali tidak
    diisi nol (kontrak: missing_dates "omitted")."""
    ids = [p.product_id for p in req.products]
    if len(set(ids)) != len(ids):
        raise AEError(400, "INVALID_INPUT", "product_id duplikat di products")
    terdaftar = set(ids)

    jual: dict[UUID, dict[date, int]] = defaultdict(dict)
    w = req.history_window
    for row in req.history:
        if row.product_id not in terdaftar:
            raise AEError(400, "INVALID_INPUT", f"history memuat produk yang tidak ada di products: {row.product_id}")
        if not (w.start_date <= row.sale_date <= w.end_date):
            raise AEError(400, "INVALID_INPUT", f"sale_date {row.sale_date} di luar history_window")
        if row.sale_date in jual[row.product_id]:
            raise AEError(400, "INVALID_INPUT", f"history duplikat untuk produk {row.product_id} tanggal {row.sale_date}")
        jual[row.product_id][row.sale_date] = row.quantity_sold

    for pid in ids:
        if not jual.get(pid):
            raise AEError(400, "INVALID_INPUT", f"history kosong untuk produk {pid}")

    hari_buka = sorted({d for seri in jual.values() for d in seri})
    return hari_buka, jual


# ------------------------------------------------------------------ validasi respons

def validasi_respons(req: ForecastRequest, resp: ForecastResponse) -> None:
    """Cek ulang aturan 'Validasi oleh Back-end' sebelum respons dikirim, agar AE
    tidak pernah mengirim jawaban yang akan ditolak sebagai AI_BAD_RESPONSE."""
    diminta = [p.product_id for p in req.products]
    dijawab = [i.product_id for i in resp.items]
    if sorted(map(str, diminta)) != sorted(map(str, dijawab)):
        raise AssertionError("produk di respons tidak sama persis dengan request")
    if resp.target_date != req.target_date or not resp.model_version or not resp.recommendation_rule_version:
        raise AssertionError("target_date atau versi tidak valid")
    for it in resp.items:
        if not (math.isfinite(it.predicted_demand) and it.predicted_demand >= 0):
            raise AssertionError(f"predicted_demand tidak valid: {it.predicted_demand}")
        if it.recommended_quantity < 0:
            raise AssertionError("recommended_quantity negatif")
        lo, hi = it.predicted_lower, it.predicted_upper
        if (lo is None) != (hi is None):
            raise AssertionError("predicted_lower/upper harus sama-sama null atau sama-sama terisi")
        if lo is not None and not (lo <= it.predicted_demand <= hi):
            raise AssertionError("harus lower <= demand <= upper")


# ------------------------------------------------------------------ utama

def jalankan_forecast(req: ForecastRequest) -> ForecastResponse:
    _, jual = susun_seri(req)
    ids = [p.product_id for p in req.products]
    panel = pp.panel_dari_history(
        [(pid, d, q) for pid in ids for d, q in jual[pid].items()], kolom=ids)
    t = pd.Timestamp(req.target_date)
    model = muat_model() if mode_model() == "lightgbm" else None

    items, sumber = [], set()
    for p in req.products:
        seri = panel[p.product_id]
        demand = pp.rata7(seri, t)
        dipakai = VERSI_BASELINE
        nama = pp.petakan_produk(p.name)
        if model is not None and nama in pp.PRODUK:
            try:
                fitur = pd.DataFrame([pp.fitur_satu(seri, t, pp.PRODUK.index(nama))])
                demand = float(model.predict(fitur)[0])
                dipakai = VERSI_LGBM
            except Exception:  # noqa: BLE001
                log.exception("Prediksi LightGBM gagal untuk %s, memakai baseline", p.product_id)
        sumber.add(dipakai)
        demand = round(max(0.0, demand), 2)
        items.append(ForecastItem(
            product_id=p.product_id,
            predicted_demand=demand,
            recommended_quantity=aturan_rekomendasi(demand),
            predicted_lower=None,
            predicted_upper=None,
        ))

    model_version = "+".join(v for v in (VERSI_LGBM, VERSI_BASELINE) if v in sumber)
    resp = ForecastResponse(
        target_date=req.target_date,
        model_version=model_version,
        recommendation_rule_version=RULE_VERSION,
        items=items,
    )
    validasi_respons(req, resp)
    return resp
