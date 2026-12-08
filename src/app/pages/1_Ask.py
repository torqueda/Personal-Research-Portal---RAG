from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.app.pipeline import DEFAULT_CONFIG, DailyLimitReached, portal_mode
from src.app.utils import extract_citations, get_pipeline, group_query_logs_by_thread, now_slug, read_jsonl, safe_thread_id

st.set_page_config(page_title="Ask", page_icon="💬", layout="wide")
st.title("💬 Ask")

MODE = portal_mode()
CONFIGS = {"Tuned v2 (benchmarked default)": DEFAULT_CONFIG, "Course baseline (for comparison)": "configs/baseline.yaml"}

with st.sidebar:
    st.header("Pipeline")
    if MODE == "local":
        config_label = st.radio("Configuration", list(CONFIGS), index=0)
        config_path = CONFIGS[config_label]
    else:
        config_path = None  # hosted mode serves one fixed config (PORTAL_CONFIG)

with st.spinner("Loading the index and models (first load only)…"):
    pipeline = get_pipeline(config_path)
info = pipeline.describe()

with st.sidebar:
    st.caption(info["description"])
    st.markdown(
        f"- **Generator:** `{info['model']}` via {info['provider']}\n"
        f"- **Retrieval:** top {info['k']}" + (f", reranked by `{info['reranker'].split('/')[-1]}`" if info["reranker"] else "") + "\n"
        f"- **Corpus:** {info['documents']} papers, {info['chunks']:,} chunks"
    )
    if MODE == "hosted":
        st.info("Public demo: the generator runs through an API, so questions leave this server. "
                "Question text is not logged; only timing and outcome counts are.", icon="ℹ️")

    thread_id = None
    if MODE == "local":
        st.divider()
        log_path = Path("logs") / "query.jsonl"
        by_thread = group_query_logs_by_thread(read_jsonl(log_path))
        thread_choice = st.selectbox("Thread", options=["(new thread)"] + sorted(by_thread), index=0,
                                     help="Threads are grouped by thread_id in logs/query.jsonl")
        if thread_choice == "(new thread)":
            thread_label = st.text_input("New thread label", value="my-research")
            thread_id = f"{safe_thread_id(thread_label)}_{now_slug()}"
            st.caption(f"Will use thread_id: `{thread_id}`")
        else:
            thread_id = thread_choice

question = st.text_area("Question", height=100, placeholder="Ask something grounded in the corpus…", max_chars=1000)
col_run, col_clear = st.columns([1, 1])
with col_run:
    run_clicked = st.button("Run", type="primary", disabled=not bool(question.strip()))
with col_clear:
    if st.button("Clear"):
        st.session_state.pop("last_result", None)
        st.rerun()

if run_clicked:
    with st.spinner("Retrieving evidence and generating an answer…"):
        try:
            st.session_state["last_result"] = pipeline.ask(question.strip(), thread_id=thread_id)
        except DailyLimitReached as e:
            st.session_state.pop("last_result", None)
            st.warning(str(e))

out = st.session_state.get("last_result")
if not out:
    st.info("Enter a question and hit **Run**.")
    st.stop()

usage = out["usage"]
st.subheader("Answer")
if usage.get("error"):
    st.error(f"The generator failed ({usage['error']}); the portal abstains rather than answer without it.")
st.markdown(out["answer"])

if usage["abstained"]:
    reason = {"model": "the model said the evidence does not answer it",
              "invalid_citations": "the model cited chunks it was not shown, so the trust gate blocked the answer",
              "no_valid_citations": "the model answered without citing its evidence, so the trust gate blocked the answer"}
    st.warning(f"Abstained: {reason.get(usage['abstain_reason'], usage['abstain_reason'])}.")
    st.markdown(
        "**Next steps**\n"
        "- Rephrase with the paper's own terms (the **Search** page shows what retrieval finds).\n"
        "- The corpus covers LLMs in business analytics (2023–2026); questions outside it should be refused."
    )

st.divider()
c1, c2, c3, c4 = st.columns(4)
draft = " in the draft" if usage["abstained"] else ""  # an abstained answer shows no citations; these count the model's draft
c1.metric("Valid citations" + draft, len(out["valid_citations"]))
c2.metric("Invalid citations" + draft, len(out["invalid_citations"]))
c3.metric("Retrieval", f"{usage['retrieval_ms'] / 1000:.2f} s")
c4.metric("Total", f"{usage['total_ms'] / 1000:.1f} s", help="cached answer" if usage["cache_hit"] else None)
if usage["retry_used"]:
    st.caption("The first draft failed the citation check; this answer comes from the strict retry.")

st.subheader("Evidence shown to the model")
cited_ids = set(extract_citations(out["answer"]))
for ev in out["evidence"]:
    score = ev.get("score")
    header = f"{ev.get('chunk_id')} | score={score:.3f} | {ev.get('title', '')} — {ev.get('section', '')}" if isinstance(score, (int, float)) \
        else f"{ev.get('chunk_id')} | {ev.get('title', '')} — {ev.get('section', '')}"
    with st.expander(("✅ " if ev.get("chunk_id") in cited_ids else "") + header, expanded=False):
        st.code(ev.get("text", ""), language="text")

if MODE == "local":
    st.caption(f"Saved to logs/query.jsonl with thread_id = `{out['log_entry'].get('thread_id')}`")
