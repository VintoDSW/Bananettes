"""Fitur kalender yang dihitung AE dari target_date + timezone (kontrak: Back-end tidak mengirim event)."""
from __future__ import annotations

from datetime import date
from functools import lru_cache

import holidays

NAMA_HARI = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]


@lru_cache(maxsize=8)
def _libur_indonesia(tahun: int) -> holidays.HolidayBase:
    return holidays.country_holidays("ID", years=tahun)


def fitur_kalender(target: date, timezone: str) -> dict:
    """target_date sudah berupa tanggal lokal (timezone toko), jadi timezone hanya
    dicatat; dipakai bila nanti perlu konversi jam (misal batas jam tutup)."""
    libur = _libur_indonesia(target.year)
    return {
        "timezone": timezone,
        "hari_ke": target.weekday(),          # 0 = Senin
        "nama_hari": NAMA_HARI[target.weekday()],
        "akhir_pekan": target.weekday() >= 5,
        "libur_nasional": target in libur,
        "nama_libur": libur.get(target),
        "tanggal_dalam_bulan": target.day,
        "bulan": target.month,
    }
