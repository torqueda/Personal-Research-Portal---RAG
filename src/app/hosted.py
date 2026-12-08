"""Entry point for the public, read-only demo (PORTAL_MODE=hosted): Ask, Search and Status only.

    PORTAL_MODE=hosted PORTAL_CONFIG=configs/demo_open.yaml GEMINI_API_KEY=... streamlit run src/app/hosted.py

Pages that write to the repository (Gold Review, Answer Grading, Threads, Artifacts) or call Ollama (the course
evaluation) are left out. Usage records can be synced to a private Hugging Face dataset (src/app/usage_sync.py).
"""
from __future__ import annotations

import os

import streamlit as st

os.environ.setdefault("PORTAL_MODE", "hosted")

from src.app.usage_sync import start_usage_sync  # noqa: E402

REPO_URL = "https://github.com/torqueda/Personal-Research-Portal---RAG"


def home() -> None:
    st.title("📚 Personal Research Portal: public demo")
    st.markdown(
        f"""
Ask a question about LLMs in business analytics. The portal retrieves evidence from research papers, answers with
**Gemini 3.1 Flash-Lite**, and cites the chunks it used. If the model cites anything it was not shown, or nothing at
all, the answer is blocked and the portal says "Not found in the corpus." rather than risk an unsupported answer.

**What this demo is, and isn't**
- It runs the retrieval and trust gate of the tuned **v2** pipeline: MiniLM cross-encoder reranking of the top 20
  candidates and a fixed refusal check. On 94 held-out questions v2 raised MRR from 0.34 to 0.54 and recognized
  10 of 11 unanswerable questions (the course baseline: 1 of 11).
- It searches only the **27 openly licensed papers** (CC BY 4.0 and CC0) of the 64-paper corpus, because the
  index holds their text. The full corpus runs locally with one command.
- The benchmark's generator was qwen2.5-7b-instruct running on a laptop, which free hosting can't run. Here a
  Gemini model generates instead, so answer quality is not the benchmarked number; the retrieval numbers carry over.
- Questions leave this server for the model API. Their text is not logged; only timing and outcomes are (see **Status**).

Code, benchmark report and failure analysis: [{REPO_URL.split('/')[-1]}]({REPO_URL}).
        """
    )


start_usage_sync()
st.set_page_config(page_title="Personal Research Portal (demo)", page_icon="📚", layout="wide")
nav = st.navigation([
    st.Page(home, title="Home", icon="📚", default=True),
    st.Page("pages/1_Ask.py", title="Ask", icon="💬"),
    st.Page("pages/0_Search.py", title="Search", icon="🔎"),
    st.Page("pages/7_Status.py", title="Status", icon="📈"),
])
nav.run()
