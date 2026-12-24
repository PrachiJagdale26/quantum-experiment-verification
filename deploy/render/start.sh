#!/bin/sh
# Render's disk is temporary: it is wiped on every deploy and when a free instance sleeps.
# If a demo corpus snapshot is in the image, start from it so the app is not empty.
set -e
mkdir -p data
if [ ! -f data/research.db ] && [ -f deploy/render/seed/research.db ]; then
  cp deploy/render/seed/research.db data/research.db
fi
exec streamlit run overlap_app.py \
  --server.port "${PORT:-10000}" --server.address 0.0.0.0 --server.headless true \
  --browser.gatherUsageStats false
