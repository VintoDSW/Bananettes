"""Penjelasan rekomendasi lewat Gemini (POST /v1/explanations).

Aturan kontrak: Gemini tidak boleh mengubah angka; teks kosong atau > 1.500 karakter
dianggap rusak; kuota habis -> 429 EXPLANATION_QUOTA_EXCEEDED. Batas waktu Back-end
20 detik, jadi panggilan Gemini dibatasi di bawah itu (default 15 detik).
"""
from __future__ import annotations

import asyncio
import os
import re
import time

import httpx

from .errors import AEError
from .schemas import ExplanationRequest

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
MAKS_KARAKTER = 1500
MODEL_DEFAULT = "gemini-3.5-flash-lite"
NAMA_HARI = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
NAMA_BULAN = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli",
              "Agustus", "September", "Oktober", "November", "Desember"]


def _tgl(d) -> str:
    return f"{NAMA_HARI[d.weekday()]}, {d.day} {NAMA_BULAN[d.month - 1]} {d.year}"


def label_tren(predicted_demand: float, avg_sold: float | None) -> str:
    """Arah permintaan besok dibanding rata-rata 7 hari terakhir: naik, turun, atau stabil.

    Dihitung di kode (bukan oleh Gemini) supaya penjelasan selalu sesuai angka.
    Perubahan dianggap berarti bila >= 15% DAN >= 0,5 unit; selain itu stabil."""
    if avg_sold is None:
        return "tidak diketahui"
    selisih = predicted_demand - avg_sold
    if abs(selisih) < 0.5:
        return "stabil"
    if avg_sold == 0:
        return "naik" if selisih > 0 else "stabil"
    rasio = selisih / avg_sold
    if rasio >= 0.15:
        return "naik"
    if rasio <= -0.15:
        return "turun"
    return "stabil"


def _blok_data(req: ExplanationRequest) -> str:
    """Data terstruktur untuk satu permintaan penjelasan (format sama dengan contoh few-shot)."""
    rata = {r.product_name.strip().lower(): r for r in req.context.recent_7_days}
    baris = []
    for i in req.items:
        r = rata.get(i.product_name.strip().lower())
        avg_sold = r.avg_sold if r else None
        avg_waste = r.avg_waste if r else None
        teks = (f"- {i.product_name}: rekomendasi {i.recommended_quantity} {i.unit_label}; "
                f"perkiraan permintaan {i.predicted_demand:g}; "
                f"rata-rata terjual 7 hari {avg_sold if avg_sold is not None else '-'}; "
                f"rata-rata sisa 7 hari {avg_waste if avg_waste is not None else '-'}; "
                f"tren: {label_tren(i.predicted_demand, avg_sold)}")
        baris.append(teks)
    akhir_pekan = req.target_date.weekday() >= 5
    return (f"Tanggal produksi: {_tgl(req.target_date)} ({'akhir pekan' if akhir_pekan else 'hari kerja'})\n"
            f"Data penjualan: {req.context.history_start_date} sampai {req.context.history_end_date}\n"
            + "\n".join(baris))


# Contoh few-shot: satu per skenario (naik, turun, stabil). Angka contoh sengaja berbeda dari data asli.
CONTOH_FEW_SHOT = [
    ("""Tanggal produksi: Sabtu, 7 November 2026 (akhir pekan)
Data penjualan: 2026-09-12 sampai 2026-11-06
- Banana Strudel: rekomendasi 9 pcs; perkiraan permintaan 8.6; rata-rata terjual 7 hari 6.1; rata-rata sisa 7 hari 0.4; tren: naik""",
     "Besok hari Sabtu dan perkiraan permintaan Banana Strudel naik dibanding rata-rata seminggu terakhir "
     "yang sekitar 6 pcs per hari. Karena itu disarankan membuat 9 pcs. Sisa minggu ini sedikit, "
     "jadi jumlah ini masih aman."),
    ("""Tanggal produksi: Selasa, 10 November 2026 (hari kerja)
Data penjualan: 2026-09-15 sampai 2026-11-09
- Banana Strudel: rekomendasi 3 pcs; perkiraan permintaan 3.2; rata-rata terjual 7 hari 5.8; rata-rata sisa 7 hari 1.6; tren: turun
- Banana Cake: rekomendasi 1 pcs; perkiraan permintaan 0.7; rata-rata terjual 7 hari 1.1; rata-rata sisa 7 hari -; tren: stabil""",
     "Permintaan Banana Strudel besok diperkirakan turun dibanding minggu ini, dan sisa rata-ratanya masih "
     "sekitar 2 pcs per hari. Jadi cukup buat 3 pcs supaya tidak banyak tersisa. Banana Cake cenderung stabil, "
     "cukup 1 pcs. Kalau ada pesanan pre-order, tambahkan di luar angka ini."),
    ("""Tanggal produksi: Kamis, 12 November 2026 (hari kerja)
Data penjualan: 2026-09-17 sampai 2026-11-11
- Banana Strudel: rekomendasi 5 pcs; perkiraan permintaan 5.1; rata-rata terjual 7 hari 5.0; rata-rata sisa 7 hari 0.3; tren: stabil
- Banana Nugget: rekomendasi 0 pcs; perkiraan permintaan 0.2; rata-rata terjual 7 hari 0.3; rata-rata sisa 7 hari -; tren: stabil""",
     "Penjualan minggu ini cukup stabil, jadi besok disarankan membuat 5 pcs Banana Strudel, sama seperti "
     "rata-rata harian belakangan. Banana Nugget jarang terjual, jadi rekomendasinya 0 pcs; cukup dibuat "
     "kalau ada pesanan masuk."),
]


def susun_prompt(req: ExplanationRequest) -> str:
    """Prompt terstruktur: peran + aturan (template) + 3 contoh (few-shot) + data permintaan ini."""
    contoh = "\n\n".join(f"### Contoh {n}\nDATA:\n{d}\nJAWABAN:\n{j}"
                         for n, (d, j) in enumerate(CONTOH_FEW_SHOT, start=1))
    return (
        "Kamu membantu pemilik UMKM kue pisang Bananettes memahami rekomendasi produksi untuk besok.\n"
        "ATURAN:\n"
        f"1. Bahasa Indonesia sehari-hari, maksimal {req.max_words} kata, satu paragraf, tanpa markdown dan tanpa daftar.\n"
        "2. Sebutkan angka rekomendasi setiap produk PERSIS seperti di data, lengkap dengan satuannya. "
        "Jangan mengubah, membulatkan ulang, atau menambah angka rekomendasi.\n"
        "3. Ikuti label tren di data (naik, turun, stabil). Jangan menebak tren sendiri.\n"
        "4. Hanya pakai fakta dari data. Jangan mengarang cuaca, acara, promo, atau alasan lain.\n"
        "5. Nada ramah dan meyakinkan, seperti asisten yang membantu pemilik toko.\n\n"
        f"{contoh}\n\n"
        f"### Sekarang\nDATA:\n{_blok_data(req)}\nJAWABAN:\n"
    )


def _angka_di_teks(teks: str) -> set[int]:
    return {int(x) for x in re.findall(r"\d+", teks.replace(".", ""))}


def periksa_teks(teks: str, req: ExplanationRequest) -> str:
    teks = re.sub(r"[*_#`]+", "", teks).strip()
    teks = re.sub(r"\s+", " ", teks)
    if not teks:
        raise AEError(502, "EXPLANATION_BAD_RESPONSE", "Gemini mengembalikan teks kosong")
    if len(teks) > MAKS_KARAKTER:
        raise AEError(502, "EXPLANATION_BAD_RESPONSE", f"Teks penjelasan {len(teks)} karakter, batas {MAKS_KARAKTER}")
    angka = _angka_di_teks(teks)
    hilang = [i for i in req.items if i.recommended_quantity not in angka]
    if hilang:
        nama = ", ".join(i.product_name for i in hilang)
        raise AEError(502, "EXPLANATION_BAD_RESPONSE", f"Angka rekomendasi tidak muncul utuh untuk: {nama}")
    return teks


async def panggil_gemini(prompt: str) -> str:
    kunci = os.getenv("GEMINI_API_KEY", "").strip()
    if not kunci:
        raise AEError(503, "EXPLANATION_UNAVAILABLE", "GEMINI_API_KEY belum diset di layanan AI")
    # gemini-2.5-flash tidak lagi tersedia untuk akun baru (per Desember 2026); Google menyarankan gemini-3.5-flash-lite.
    model = os.getenv("GEMINI_MODEL", MODEL_DEFAULT)
    batas = float(os.getenv("GEMINI_TIMEOUT_S", "15"))
    body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.3, "maxOutputTokens": 512},
    }
    if model.startswith("gemini-2.5"):
        body["generationConfig"]["thinkingConfig"] = {"thinkingBudget": 0}
    mulai = time.monotonic()
    try:
        async with httpx.AsyncClient(timeout=batas) as client:
            r = await client.post(GEMINI_URL.format(model=model), json=body, headers={"x-goog-api-key": kunci})
            # 503 "high demand" biasanya sesaat: coba sekali lagi bila waktu masih cukup (batas Back-end 20 detik).
            sisa = batas - (time.monotonic() - mulai)
            if r.status_code == 503 and sisa > 6:
                await asyncio.sleep(1)
                r = await client.post(GEMINI_URL.format(model=model), json=body, headers={"x-goog-api-key": kunci},
                                      timeout=sisa - 1)
    except httpx.TimeoutException as exc:
        raise AEError(504, "EXPLANATION_TIMEOUT", f"Gemini tidak menjawab dalam {batas:g} detik") from exc
    except httpx.HTTPError as exc:
        raise AEError(503, "EXPLANATION_UNAVAILABLE", "Tidak bisa terhubung ke Gemini") from exc

    if r.status_code == 404:
        raise AEError(503, "EXPLANATION_UNAVAILABLE", f"Model Gemini '{model}' tidak tersedia; ganti GEMINI_MODEL")
    if r.status_code == 429:
        raise AEError(429, "EXPLANATION_QUOTA_EXCEEDED", "Kuota Gemini habis")
    if r.status_code in (400, 401, 403) and "API_KEY" in r.text.upper():
        raise AEError(503, "EXPLANATION_UNAVAILABLE", "API key Gemini ditolak (salah atau tidak aktif)")
    if r.status_code >= 400:
        raise AEError(503, "EXPLANATION_UNAVAILABLE", f"Gemini menjawab HTTP {r.status_code}")
    try:
        parts = r.json()["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts)
    except (KeyError, IndexError, TypeError, ValueError):
        return ""  # dianggap teks kosong -> EXPLANATION_BAD_RESPONSE


async def buat_penjelasan(req: ExplanationRequest) -> str:
    teks = await panggil_gemini(susun_prompt(req))
    return periksa_teks(teks, req)
