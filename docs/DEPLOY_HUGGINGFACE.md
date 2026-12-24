# Deploying Overlap on Hugging Face Spaces

Overlap runs as a **Docker Space** on the free **CPU basic** tier (2 vCPU, 16 GB RAM). The Space
starts with a snapshot of the local corpus, gaps, plans and vector store. Anything added in the Space is
lost when it restarts or rebuilds.

## Files

| File | Purpose |
|---|---|
| `deploy/huggingface/Dockerfile` | Python 3.12 image, CPU-only torch, embedding model downloaded at build time, Streamlit on port 7860 |
| `deploy/huggingface/requirements.txt` | Runtime packages pinned to the tested versions |
| `deploy/huggingface/SPACE_README.md` | The Space's README; its header tells Hugging Face to use Docker on port 7860 |
| `deploy/huggingface/prepare_space.py` | Assembles `build/hf-space/`, the folder you upload |

## Steps

1. **Assemble the Space folder** (run again whenever the code or data changes):
   ```
   .venv\Scripts\python.exe deploy\huggingface\prepare_space.py
   ```
   It copies the code, a snapshot of `data/research.db`, the `chroma_db` vector store and the sample
   files. It never copies `.env`, `.streamlit/credentials.toml` or `.streamlit/secrets.toml`, and it
   leaves out the HTTP cache, downloaded full texts and published journal PDFs.

2. **Create the Space** at https://huggingface.co/new-space:
   - Space name: `overlap`
   - SDK: **Docker**, template **Blank**
   - Hardware: **CPU basic (free)**
   - Visibility: Public (for a resume link) or Private

3. **Add the Gemini key as a secret.** In the Space, open **Settings → Variables and secrets → New secret**:
   - Name `GEMINI_API_KEY`, value: your key from Google AI Studio.
   - Optional variable: `GEMINI_MODEL` = `gemini-3.8-flash`.

   Never put the key in a file you upload. Without the key the app still runs, in clearly labelled
   rule-based demo mode.

4. **Log in to Hugging Face from the terminal** (you paste your own access token, with *write* access,
   from https://huggingface.co/settings/tokens):
   ```
   .venv\Scripts\hf.exe auth login
   ```

5. **Upload the folder** (replace `<username>` with your Hugging Face username):
   ```
   .venv\Scripts\hf.exe upload <username>/overlap build\hf-space . --repo-type space
   ```

6. **Wait for the build.** The Space's *Logs* tab shows progress; the first build takes about 10 minutes.
   When it says *Running*, open `https://huggingface.co/spaces/<username>/overlap`. The first page load
   after a start takes about a minute while the models load.

## Updating

Change the code locally, run step 1 again, then step 5 again. Hugging Face rebuilds automatically.

## Limits

- Data added in the Space (uploads, new gaps, approvals) is not kept after a restart. For lasting data,
  use Hugging Face's paid persistent storage or a hosted database.
- A free Space sleeps after about 48 hours without visitors and wakes on the next visit.
- Gemini calls count against your own Google API quota, including calls made by other visitors.
