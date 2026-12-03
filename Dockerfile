# Layanan AI BanaPlan. Bisa dipakai di Render (Docker) atau layanan lain.
# Port mengikuti variabel PORT dari platform; default 7860 untuk lokal.
FROM python:3.13-slim
# libgomp1 dibutuhkan LightGBM
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
WORKDIR /home/user/app
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY --chown=user app ./app
COPY --chown=user model ./model
USER user
ENV PYTHONUNBUFFERED=1 AE_MODEL=lightgbm
EXPOSE 7860
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
