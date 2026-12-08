# src/app/pages/0_Search.py: retrieval only, exactly as the Ask page retrieves (no generation)
from __future__ import annotations

import streamlit as st

from src.app.utils import get_pipeline

st.set_page_config(page_title="Search", page_icon="🔎", layout="wide")
st.title("🔎 Search")

with st.spinner("Loading the index and models (first load only)…"):
    pipeline = get_pipeline()
info = pipeline.describe()
st.caption(f"Retrieval of the `{info['config']}` configuration: top {info['k']} of {info['chunks']:,} chunks"
           + (f", reranked by `{info['reranker'].split('/')[-1]}`" if info["reranker"] else "") + ". These are the chunks Ask would show the model.")

q = st.text_input("Search query", placeholder="keywords or a question…", max_chars=500)
if st.button("Search", type="primary", disabled=not bool(q.strip())):
    st.session_state["search_out"] = pipeline.search(q.strip())

results = st.session_state.get("search_out")
if not results:
    st.info("Enter a query and click **Search**.")
    st.stop()

st.dataframe(
    [{"rank": r["rank"], "score": round(r["score"], 4), "chunk_id": r["chunk_id"], "source_id": r["source_id"],
      "title": r.get("title", ""), "section": r.get("section", "")} for r in results],
    use_container_width=True, hide_index=True,
)
st.subheader("Results")
for r in results:
    with st.expander(f"{r['chunk_id']} | score={r['score']:.3f} | {r.get('title', '')} — {r.get('section', '')}", expanded=False):
        st.code(r.get("text", ""), language="text")
