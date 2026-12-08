import streamlit as st

st.set_page_config(page_title="Personal Research Portal", page_icon="📚", layout="wide")
st.title("📚 Personal Research Portal")

st.markdown(
    """
A question-answering portal over 64 research papers on LLMs in business analytics (2023–2026). It retrieves
evidence, answers with a local model, and cites the chunks it used. An answer that cites anything the model wasn't
shown, or nothing at all, is blocked, and the portal says "Not found in the corpus." instead.

The research question behind the corpus: *how reliable are LLMs as assistants in business analytics workflows
(querying, summarizing, synthesizing), and what prompt constraints measurably improve groundedness and usability?*

**Pages**
- **Search**: the chunks retrieval finds for a query, exactly as Ask sees them
- **Ask**: a cited answer from the tuned v2 pipeline (or the course baseline, for comparison), saved to a thread
- **Threads**: past questions grouped by thread, exportable to Markdown
- **Evaluation**: benchmark runs (leaderboard, paired tests, question types, failure causes, per-question traces)
- **Artifacts**: an evidence table from a logged run, exported as Markdown, CSV or PDF
- **Gold Review**: verify drafted benchmark questions against their source PDF pages
- **Answer Grading**: grade sampled benchmark answers blind to the judge's labels
- **Status**: latency, abstentions and citation-check failures for every question asked here

**Before the first run** (`make demo` does all of this): the corpus is fetched and parsed (`make fetch ingest`),
Ollama is running with `qwen2.5:7b-instruct` pulled, and the index is built on first load (a few minutes on a laptop).
    """
)
st.info("Start with **Ask**. Results and how they were measured: `docs/BENCHMARK_REPORT.md`.", icon="💡")
