# Overlap on Render's free plan (512 MB). Lite mode: no embedding model, torch or ChromaDB;
# search is keyword-based (BM25 + hashed word vectors). Build context is the repository root.
FROM python:3.12-slim

RUN useradd -m -u 1000 app
ENV HOME=/home/app \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    OVERLAP_LITE=1 \
    MALLOC_ARENA_MAX=2
WORKDIR /home/app/overlap

COPY deploy/render/requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=app . .
RUN chmod +x deploy/render/start.sh
USER app

EXPOSE 10000
CMD ["deploy/render/start.sh"]
