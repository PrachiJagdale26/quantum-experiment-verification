# Overlap on Hugging Face Spaces (Docker SDK, free CPU tier).
# Built from the folder that deploy/huggingface/prepare_space.py assembles.
FROM python:3.12-slim

# Spaces run the container as user 1000; give it a home and a writable app folder.
RUN useradd -m -u 1000 user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib
WORKDIR /home/user/app

# CPU-only torch first, so sentence-transformers does not pull the multi-GB CUDA build.
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

USER user
# Download the embedding model at build time, so the first visitor does not wait for it.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

COPY --chown=user . .

EXPOSE 7860
# XSRF and CORS are off because Spaces serve the app inside an iframe; with them on, file uploads fail with 403.
CMD ["streamlit", "run", "overlap_app.py", \
     "--server.port", "7860", "--server.address", "0.0.0.0", "--server.headless", "true", \
     "--server.enableXsrfProtection", "false", "--server.enableCORS", "false", \
     "--browser.gatherUsageStats", "false"]
