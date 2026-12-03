"""Preprocessing bersama untuk notebook pelatihan dan layanan API.

Satu modul ini dipakai di dua tempat agar fitur yang dilihat model saat pelatihan
sama persis dengan fitur saat prediksi online (Project Plan: preprocessing
"dijalankan dengan cara yang sama di layanan API").

Alur:
1. Data DS (per varian) -> `panel_dari_data_ds` -> panel harian 3 produk.
   Data dari Back-end (history kontrak) -> `panel_dari_history` -> panel yang sama bentuknya.
2. Panel -> `buat_fitur` -> satu baris fitur per (tanggal target, produk).

Aturan penting:
- Hari buka = tanggal yang punya catatan apa pun. Produk tanpa catatan di hari buka = 0.
  Tanggal tanpa catatan sama sekali tidak diisi nol (kontrak: missing_dates "omitted").
- Fitur untuk tanggal t hanya memakai data SEBELUM t (tidak ada kebocoran data).
"""
from __future__ import annotations

from datetime import date
from functools import lru_cache
from typing import Iterable

import holidays
import numpy as np
import pandas as pd

PRODUK = ["Banana Strudel", "Banana Nugget", "Banana Cake"]
DIKECUALIKAN = {"Banana Cake Pcs"}

FITUR = [
    "produk_idx",        # 0 Strudel, 1 Nugget, 2 Cake
    "hari_ke",           # 0 Senin ... 6 Minggu
    "akhir_pekan",       # 1 bila Sabtu/Minggu
    "libur_nasional",    # 1 bila hari libur nasional Indonesia
    "jeda_hari",         # jarak hari kalender dari hari buka terakhir
    "lag1",              # penjualan hari buka terakhir
    "lag7",              # penjualan hari yang sama minggu lalu (mundur sampai 4 minggu)
    "rata7",             # rata-rata 7 hari buka terakhir
    "rata_hari_sama4",   # rata-rata hari yang sama, 4 minggu terakhir
    "rata28",            # rata-rata hari buka dalam 28 hari kalender terakhir
    "maks7",             # penjualan tertinggi dalam 7 hari buka terakhir
    "persen_nol28",      # porsi hari tanpa penjualan dalam 28 hari terakhir
]


# ---------------------------------------------------------------- panel harian

def petakan_produk(nama: str, kategori: str = "Reguler") -> str | None:
    """Varian -> salah satu dari 3 produk kontrak, atau None bila tidak dihitung."""
    if kategori != "Reguler" or nama in DIKECUALIKAN:
        return None
    for p in PRODUK:
        if nama.startswith(p):
            return p
    return None


def panel_dari_data_ds(df: pd.DataFrame) -> pd.DataFrame:
    """CSV DS (tanggal_transaksi, nama_produk, kategori_order, jumlah_terjual) -> panel 3 produk."""
    df = df.copy()
    df["tanggal_transaksi"] = pd.to_datetime(df["tanggal_transaksi"])
    hari_buka = pd.DatetimeIndex(sorted(df["tanggal_transaksi"].unique()))
    df["produk"] = [petakan_produk(n, k) for n, k in zip(df["nama_produk"], df["kategori_order"])]
    panel = (df.dropna(subset=["produk"])
               .groupby(["tanggal_transaksi", "produk"])["jumlah_terjual"].sum()
               .unstack().reindex(index=hari_buka, columns=PRODUK).fillna(0).astype(int))
    panel.index.name = "tanggal"
    panel.columns.name = None
    return panel


def panel_dari_history(baris: Iterable[tuple[str, date, int]], kolom: list[str]) -> pd.DataFrame:
    """History kontrak [(product_id, sale_date, quantity_sold)] -> panel (kolom = product_id)."""
    data = list(baris)
    hari_buka = pd.DatetimeIndex(sorted({pd.Timestamp(d) for _, d, _ in data}))
    panel = pd.DataFrame(0, index=hari_buka, columns=kolom, dtype=int)
    for pid, d, qty in data:
        panel.loc[pd.Timestamp(d), pid] = int(qty)
    panel.index.name = "tanggal"
    return panel


# ---------------------------------------------------------------- statistik dasar

def rata7(seri: pd.Series, t: pd.Timestamp) -> float:
    lalu = seri[seri.index < t].tail(7)
    return float(lalu.mean()) if len(lalu) else 0.0


def lag7(seri: pd.Series, t: pd.Timestamp) -> float:
    for k in (1, 2, 3, 4):
        t_lalu = t - pd.Timedelta(days=7 * k)
        if t_lalu in seri.index:
            return float(seri[t_lalu])
    return rata7(seri, t)


def rata_hari_sama4(seri: pd.Series, t: pd.Timestamp) -> float:
    nilai = [seri[t - pd.Timedelta(days=7 * k)] for k in (1, 2, 3, 4)
             if t - pd.Timedelta(days=7 * k) in seri.index]
    return float(np.mean(nilai)) if nilai else rata7(seri, t)


def rata28(seri: pd.Series, t: pd.Timestamp) -> float:
    jendela = seri[(seri.index < t) & (seri.index >= t - pd.Timedelta(days=28))]
    return float(jendela.mean()) if len(jendela) else rata7(seri, t)


@lru_cache(maxsize=8)
def _libur(tahun: int):
    return holidays.country_holidays("ID", years=tahun)


# ---------------------------------------------------------------- fitur

def fitur_satu(seri: pd.Series, t: pd.Timestamp, produk_idx: int) -> dict:
    """Fitur untuk satu produk pada tanggal target t. Hanya memakai data sebelum t."""
    lalu = seri[seri.index < t]
    tujuh = lalu.tail(7)
    jendela28 = lalu[lalu.index >= t - pd.Timedelta(days=28)]
    return {
        "produk_idx": produk_idx,
        "hari_ke": t.weekday(),
        "akhir_pekan": int(t.weekday() >= 5),
        "libur_nasional": int(t.date() in _libur(t.year)),
        "jeda_hari": int((t - lalu.index.max()).days) if len(lalu) else 0,
        "lag1": float(lalu.iloc[-1]) if len(lalu) else 0.0,
        "lag7": lag7(seri, t),
        "rata7": rata7(seri, t),
        "rata_hari_sama4": rata_hari_sama4(seri, t),
        "rata28": rata28(seri, t),
        "maks7": float(tujuh.max()) if len(tujuh) else 0.0,
        "persen_nol28": float((jendela28 == 0).mean()) if len(jendela28) else 0.0,
    }


def buat_fitur(panel: pd.DataFrame, tanggal: Iterable[pd.Timestamp], kolom: list | None = None,
               dengan_target: bool = True) -> pd.DataFrame:
    """Tabel fitur: satu baris per (tanggal, produk). `kolom` urutannya menentukan produk_idx."""
    kolom = list(kolom or panel.columns)
    baris = []
    for t in tanggal:
        t = pd.Timestamp(t)
        for i, k in enumerate(kolom):
            rec = {"tanggal": t, "produk": k, **fitur_satu(panel[k], t, i)}
            if dengan_target:
                rec["aktual"] = int(panel.loc[t, k])
            baris.append(rec)
    return pd.DataFrame(baris)


def tanggal_layak(panel: pd.DataFrame, minimal_riwayat: int = 7) -> list[pd.Timestamp]:
    """Tanggal yang sudah punya minimal `minimal_riwayat` hari buka sebelumnya."""
    return list(panel.index[minimal_riwayat:])
