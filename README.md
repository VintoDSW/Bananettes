# BanaPlan AI Service

Layanan AI untuk aplikasi BanaPlan (Capstone Asah 2026, tim A26-CS048), sesuai Kontrak API v1.2.

| Endpoint | Keterangan |
|---|---|
| `GET /health` | Cek layanan hidup (tanpa API key) |
| `POST /v1/forecast` | Prediksi permintaan dan rekomendasi produksi per produk (LightGBM, cadangan rata-rata 7 hari) |
| `POST /v1/explanations` | Penjelasan rekomendasi dalam bahasa Indonesia (Gemini API) |
| `POST /v1/assistant/chat` | AI Assistant (fitur tambahan, belum tersedia) |

Dokumentasi interaktif: `/docs`. Semua endpoint selain `/health` memerlukan header `X-API-Key`.

Model: LightGBM, dilatih pada data 2026-06-09 s/d 2026-10-31.

## Deploy di Render (Free Web Service)

| Pengaturan | Nilai |
|---|---|
| Runtime / Language | Python 3 (versi dari `.python-version`) |
| Build Command | `pip install -r requirements.txt` |
| Start Command | `uvicorn app.main:app --host 0.0.0.0 --port $PORT` |
| Instance Type | Free |
| Health Check Path | `/health` |
| Environment Variables | `AE_API_KEY`, `GEMINI_API_KEY` (rahasia, isi di dashboard Render) |

Layanan gratis tidur setelah 15 menit tanpa permintaan; panggil `/health` sebelum demo agar menyala.
