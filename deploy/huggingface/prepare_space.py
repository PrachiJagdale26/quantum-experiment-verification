"""Assemble the folder that becomes the Hugging Face Space (Docker SDK).

    python deploy/huggingface/prepare_space.py            # writes build/hf-space/

The folder holds the app code, the Space's Dockerfile and README, and a snapshot of the local research
database and vector store, so the Space starts with the prepared corpus. It never copies secrets:
.env, .streamlit/credentials.toml and .streamlit/secrets.toml stay out, and the Gemini key is set as a
Space secret instead. The HTTP cache and downloaded full texts are left out too.
"""
import os
import shutil
import sqlite3
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "build", "hf-space")

CODE = ["overlap_app.py", "app.py", "src"]
DATA_DIRS = ["data/sample_papers", "data/sample_proposals", "data/benchmark_cases", "data/benchmark"]
DATABASES = ["data/research.db", "data/checkpoints.db"]
# Published journal PDFs (s42256-...) are not redistributed on a public Space; upload them in the app instead.
SKIP = shutil.ignore_patterns("__pycache__", "*.pyc", "*.db", "*.db-*", "labels", "~$*", ".DS_Store", "s4*.pdf")
FORBIDDEN = (".env", "credentials.toml", "secrets.toml")


def copy(rel: str) -> None:
    src, dst = os.path.join(ROOT, rel), os.path.join(OUT, rel)
    if not os.path.exists(src):
        print(f"  skip (missing): {rel}")
        return
    if os.path.isdir(src):
        shutil.copytree(src, dst, ignore=SKIP)
    else:
        os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
        shutil.copy2(src, dst)
    print(f"  copied: {rel}")


def snapshot(rel: str) -> None:
    """Copy a SQLite database through the backup API, so pending WAL pages are included."""
    src, dst = os.path.join(ROOT, rel), os.path.join(OUT, rel)
    if not os.path.exists(src) or os.path.getsize(src) == 0:
        print(f"  skip (empty or missing): {rel}")
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    a, b = sqlite3.connect(src), sqlite3.connect(dst)
    try:
        a.backup(b)
    finally:
        a.close()
        b.close()
    print(f"  snapshot: {rel} ({os.path.getsize(dst) // 1024} KB)")


def main() -> int:
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT)
    print(f"Building {OUT}")

    for rel in CODE + DATA_DIRS:
        copy(rel)
    for rel in DATABASES:
        snapshot(rel)
    copy("chroma_db")

    # Streamlit theme only; never the credentials or secrets files.
    os.makedirs(os.path.join(OUT, ".streamlit"))
    shutil.copy2(os.path.join(ROOT, ".streamlit", "config.toml"), os.path.join(OUT, ".streamlit", "config.toml"))

    shutil.copy2(os.path.join(HERE, "Dockerfile"), os.path.join(OUT, "Dockerfile"))
    shutil.copy2(os.path.join(HERE, "requirements.txt"), os.path.join(OUT, "requirements.txt"))
    shutil.copy2(os.path.join(HERE, "SPACE_README.md"), os.path.join(OUT, "README.md"))
    with open(os.path.join(OUT, ".dockerignore"), "w", encoding="utf-8") as f:
        f.write("**/__pycache__\n**/*.pyc\n.env\n.streamlit/credentials.toml\n.streamlit/secrets.toml\n")

    leaked = [os.path.join(d, n) for d, _, files in os.walk(OUT) for n in files if n in FORBIDDEN]
    if leaked:
        print("Refusing: secret files ended up in the Space folder:", *leaked, sep="\n  ")
        return 1
    size = sum(os.path.getsize(os.path.join(d, n)) for d, _, files in os.walk(OUT) for n in files)
    print(f"Done: {size / 1e6:.1f} MB, no secret files.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
