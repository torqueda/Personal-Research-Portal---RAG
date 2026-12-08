from __future__ import annotations

import json
import os
from collections import Counter
from datetime import date
from pathlib import Path

import streamlit as st

from src.gold import TYPE_TARGETS, Corpus, best_match, check_item, normalize

st.set_page_config(page_title="Gold Review", page_icon="✅", layout="wide")

from src.app.utils import local_only  # noqa: E402

local_only()

st.title("✅ Gold Review")

DRAFTS = Path(os.environ.get("GOLD_DRAFTS_PATH", "data/eval/gold_v2_drafts.jsonl"))
GOLD = Path(os.environ.get("GOLD_PATH", "data/eval/gold_v2.jsonl"))
MIN_RATIO = 0.9
LEVELS = ["easy", "medium", "hard"]


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def save(path: Path, items: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), encoding="utf-8")
    tmp.replace(path)


@st.cache_resource
def get_corpus() -> Corpus:
    return Corpus(Path("data/manifest/Corpus.csv"), Path("data/processed"), Path("data/manifest/corpus.lock.csv"))


def status_of(draft: dict) -> str:
    return (draft.get("review") or {}).get("status", "pending")


st.markdown(
    """
Verify drafted gold questions one at a time. Check each quote against the PDF page text, fix anything that's wrong,
then **Accept** (the item is written to `data/eval/gold_v2.jsonl` with you as its author) or **Reject** it with a reason.
The rules are in `docs/GOLD_SET.md`.
    """
)

drafts = load(DRAFTS)
gold = load(GOLD)
gold_by_id = {g["id"]: g for g in gold}
corpus = get_corpus()

if not drafts:
    st.info(f"No drafts found at `{DRAFTS}`.")
    st.stop()

with st.sidebar:
    st.header("Review")
    reviewer = st.text_input("Reviewer", value="tomas")
    status_filter = st.selectbox("Show", ["pending", "accepted", "rejected", "all"])
    type_filter = st.selectbox("Type", ["all", *TYPE_TARGETS])
    counts = Counter(status_of(d) for d in drafts)
    st.caption(f"{counts['pending']} pending · {counts['accepted']} accepted · {counts['rejected']} rejected")
    accepted_types = Counter(g["type"] for g in gold)
    st.dataframe(
        [{"type": t, "accepted": accepted_types.get(t, 0), "target": n} for t, n in TYPE_TARGETS.items()],
        hide_index=True,
        use_container_width=True,
    )

visible = [d for d in drafts if status_filter in ("all", status_of(d)) and type_filter in ("all", d["type"])]
if not visible:
    st.success("Nothing to review with these filters.")
    st.stop()

labels = {d["id"]: f"{d['id']} · {d['type']} · {d['question'][:90]}" for d in visible}
draft_id = st.selectbox("Draft", list(labels), format_func=labels.get, key="gold_review_draft")
draft = next(d for d in drafts if d["id"] == draft_id)
review = draft.get("review") or {}
current = gold_by_id.get(review.get("gold_id"), draft)  # accepted items are edited from their gold version
k = draft_id  # widget key suffix, so fields reset when switching drafts

meta = [f"Drafted by {draft.get('drafted_by') or '?'}", f"status: {status_of(draft)}"]
if review.get("gold_id"):
    meta.append(f"gold id {review['gold_id']}")
if review.get("reason"):
    meta.append(f"reason: {review['reason']}")
st.caption(" · ".join(meta))

types = list(TYPE_TARGETS)
c1, c2 = st.columns(2)
qtype = c1.selectbox("Type", types, index=types.index(current["type"]), key=f"type_{k}")
difficulty = c2.selectbox("Difficulty", LEVELS, index=LEVELS.index(current["difficulty"]), key=f"difficulty_{k}")
question = st.text_area("Question", current["question"], key=f"question_{k}")
gold_answer = st.text_area("Gold answer", current["gold_answer"], key=f"answer_{k}")
key_points = st.text_area("Key points (one per line)", "\n".join(current.get("key_points", [])), key=f"points_{k}")

evidence = []
if qtype != "unanswerable":
    st.subheader("Evidence")
    for n, ev in enumerate(current.get("evidence", []), 1):
        source = corpus.sources.get(ev["source_id"], {})
        with st.container(border=True):
            st.markdown(f"**{ev['source_id']}** · {source.get('title', 'unknown source')}")
            quote = st.text_area(f"Quote {n}", ev["quote"], key=f"quote_{k}_{n}")
            page = st.number_input(f"PDF page for quote {n}", min_value=1, value=int(ev.get("page") or 1), step=1, key=f"page_{k}_{n}")
            pages = corpus.pages(ev["source_id"]) or []
            if 1 <= page <= len(pages):
                window = pages[page - 1] + (" " + pages[page] if page < len(pages) else "")
                ratio = best_match(normalize(quote), window)
                st.caption(f"Quote match on page {page}: {ratio:.2f} (needs {MIN_RATIO})")
                with st.expander(f"Text of PDF page {page}"):
                    st.text_area("Page text", pages[page - 1], height=260, disabled=True, key=f"pagetext_{k}_{n}_{page}")
            else:
                st.warning("PDF not found or page out of range; run `make fetch`.")
            evidence.append({"source_id": ev["source_id"], "page": int(page), "quote": quote})

absence_check = None
if qtype == "unanswerable":
    st.subheader("Absence check")
    queries_text = st.text_area(
        "Search queries that confirm the corpus can't answer this (one per line)",
        "\n".join((current.get("absence_check") or {}).get("queries", [])),
        key=f"queries_{k}",
    )
    queries = [q.strip() for q in queries_text.splitlines() if q.strip()]
    absence_check = {"queries": queries, "checked_on": date.today().isoformat()}
    if st.button("Run these searches", key=f"search_{k}"):
        from src.retrieve import retrieve_topk

        for q in queries:
            result = retrieve_topk(question=q, k=5, index_dir=Path("data/index"), chunks_path=Path("data/chunks/chunks.jsonl"))
            with st.expander(f"Top 5 for: {q}", expanded=True):
                for x in result["results"]:
                    st.markdown(f"**{x['chunk_id']}** · score {x['score']:.3f} · {x['title']} — {x['section']}")
                    st.text(x["text"][:500])

edited = {
    "id": review.get("gold_id") or "G999",
    "type": qtype,
    "difficulty": difficulty,
    "question": question.strip(),
    "answerable": qtype != "unanswerable",
    "gold_answer": gold_answer.strip(),
    "key_points": [p.strip() for p in key_points.splitlines() if p.strip()],
    "evidence": evidence,
    "author": reviewer.strip(),
    "drafted_by": draft.get("drafted_by", ""),
    "created": current.get("created") if review.get("gold_id") else date.today().isoformat(),
}
if absence_check is not None:
    edited["absence_check"] = absence_check
if current.get("split"):
    edited["split"] = current["split"]

errors, warnings = check_item(edited, corpus, MIN_RATIO, check_pages=True)
for e in errors:
    st.error(e)
for w in warnings:
    st.warning(w)
if review.get("gold_id") and current.get("split"):
    st.warning("This item already has a split. Rejecting it or moving it back to pending removes it from the frozen gold set.")

reason = st.text_input("Reason (required to reject)", value=review.get("reason", ""), key=f"reason_{k}")
b1, b2, b3 = st.columns(3)
today = date.today().isoformat()

accept_label = "Save changes to gold item" if review.get("gold_id") else "Accept"
if b1.button(accept_label, type="primary", disabled=bool(errors) or not reviewer.strip(), key=f"accept_{k}"):
    gold = load(GOLD)
    used = [int(g["id"][1:]) for g in gold] + [int(d["review"]["gold_id"][1:]) for d in drafts if (d.get("review") or {}).get("gold_id")]
    gold_id = review.get("gold_id") or f"G{max(used + [0]) + 1:03d}"
    gold = [g for g in gold if g["id"] != gold_id] + [{**edited, "id": gold_id}]
    save(GOLD, sorted(gold, key=lambda g: g["id"]))
    draft["review"] = {"status": "accepted", "gold_id": gold_id, "reviewed_by": reviewer.strip(), "reviewed_on": today}
    save(DRAFTS, drafts)
    st.rerun()

if b2.button("Reject", disabled=not reason.strip(), key=f"reject_{k}"):
    if review.get("gold_id"):
        save(GOLD, [g for g in load(GOLD) if g["id"] != review["gold_id"]])
    draft["review"] = {"status": "rejected", "reason": reason.strip(), "reviewed_by": reviewer.strip(), "reviewed_on": today}
    save(DRAFTS, drafts)
    st.rerun()

if b3.button("Back to pending", disabled=status_of(draft) == "pending", key=f"pending_{k}"):
    if review.get("gold_id"):
        save(GOLD, [g for g in load(GOLD) if g["id"] != review["gold_id"]])
    draft["review"] = {"status": "pending"}
    save(DRAFTS, drafts)
    st.rerun()
