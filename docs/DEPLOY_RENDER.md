# Deploying Overlap on Render (free plan)

Render's free web service has 512 MB of memory. The full app (with the
`all-MiniLM-L6-v2` embedding model) needs about 620 MB, so the Render build runs
in **lite mode** (`OVERLAP_LITE=1`):

- torch, sentence-transformers and ChromaDB are not installed or imported;
- literature search is keyword-based (BM25 plus hashed word vectors), and the app
  says so in its status line ("Word matching only (not semantic)");
- everything else (Gemini extraction, gap finding, planning, Qiskit simulation,
  verification, reports) works as it does locally.

For full semantic search, run the app locally, or pick a 2 GB Render instance
(Standard) and use `deploy/huggingface/Dockerfile` with `OVERLAP_LITE` unset.

## Files

| File | Purpose |
| --- | --- |
| `render.yaml` | Blueprint: one free Docker web service |
| `deploy/render/Dockerfile` | Lite image, built from the repository root |
| `deploy/render/requirements.txt` | Runtime packages without torch / embeddings |
| `deploy/render/start.sh` | Copies the demo corpus in, starts Streamlit on `$PORT` |
| `deploy/render/seed/research.db` | Demo corpus snapshot (73 papers, public metadata) |
| `.dockerignore` | Keeps `.env`, local databases, caches and the venv out of the image |

## Steps

1. Push the branch to GitHub.
2. In the Render dashboard: **New + → Blueprint**, pick the
   `quantum-experiment-verification` repository and the branch.
3. Render reads `render.yaml` and asks for `GEMINI_API_KEY`: paste your key there
   (it is stored as a Render secret, never in the repository).
4. Click **Apply**. The first build takes about 5-10 minutes; the app is then at
   `https://overlap-xxxx.onrender.com`.

Without a Blueprint: **New + → Web Service**, choose the repository, Language
**Docker**, Dockerfile path `./deploy/render/Dockerfile`, Docker build context `.`,
instance type **Free**, and add the environment variables `GEMINI_API_KEY`,
`LLM_PROVIDER=gemini`, `OVERLAP_LITE=1`.

## Limits of the free plan

- It sleeps after 15 minutes without visitors; the next visit waits about a minute
  while it wakes up and loads.
- The disk is temporary: papers collected or uploaded on the live site are lost on
  each redeploy or sleep, and the app starts again from the demo corpus.
- Long LLM runs (analysing many papers) are slow on the shared CPU; demo with a few
  papers.
