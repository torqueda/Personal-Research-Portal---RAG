from __future__ import annotations

import os
from datetime import date
from pathlib import Path

import streamlit as st

from src.bench import grading
from src.bench.judge import CLAIM_LABELS, VERDICTS, strip_cited_list

st.set_page_config(page_title="Answer Grading", page_icon="🧑‍⚖️", layout="wide")

from src.app.utils import local_only  # noqa: E402

local_only()

st.title("🧑‍⚖️ Answer Grading")

SAMPLE = Path(os.environ.get("GRADING_SAMPLE_PATH", str(grading.SAMPLE_PATH)))
GRADES = Path(os.environ.get("HAND_GRADES_PATH", str(grading.GRADES_PATH)))

RULES = """
- **Verdict.** Grade meaning, not wording.
  - **correct:** every key point is covered and nothing contradicts the gold answer.
  - **partial:** some key points are covered, some are missing, and nothing central is wrong.
  - **incorrect:** no key point is covered, or a central point contradicts the gold answer.
- **False-premise questions** are correct only if the answer rejects or corrects the premise.
- **Unanswerable questions** are correct only if the answer says the corpus lacks the information.
- **Key points.** Numbers must match, allowing for rounding.
- **Claims.** Label each claim using only the evidence cited for it:
  - **supported:** the evidence states or clearly implies it.
  - **partially_supported:** a detail such as a number, scope, or direction is missing.
  - **not_supported:** the evidence doesn't say it, or contradicts it.
  - **uncited:** the claim has no citation.
"""

st.markdown(
    """
Grade sampled benchmark answers yourself. The judge's verdicts and labels stay hidden; the only judge output shown is
its split of each answer into claims, so claim labels can be compared. Then `make judge-agreement` reports Cohen's κ,
Scott's π, and raw agreement; judge-based metrics are used only if κ ≥ 0.6. Add answers to grade with
`make grading-sample RUNS="results/<run_a> results/<run_b>"`.
    """
)


@st.cache_data(show_spinner="Loading run…")
def load_run(run_dir: str, stamp: float) -> dict:
    return grading.load_run_for_grading(Path(run_dir))


@st.cache_data(show_spinner="Rebuilding the evidence text…")
def evidence_text(run_dir: str, stamp: float) -> dict:
    return grading.shown_text(grading.load_run_for_grading(Path(run_dir)))


sample = grading.read_jsonl(SAMPLE)
if not sample:
    st.info(f"No sampled answers at `{SAMPLE}`. Judge a run with `make bench-judge`, then run `make grading-sample`.")
    st.stop()

graded = {(g["run_id"], g["id"]): g for g in grading.read_jsonl(GRADES)}

with st.sidebar:
    st.header("Grading")
    grader = st.text_input("Grader", value="tomas")
    show = st.selectbox("Show", ["ungraded", "graded", "all"])
    st.caption(f"{sum((e['run_id'], e['id']) in graded for e in sample)} of {len(sample)} sampled answers graded")
    with st.expander("Grading rules"):
        st.markdown(RULES)

visible = [e for e in sample if show == "all" or (show == "graded") == ((e["run_id"], e["id"]) in graded)]
if not visible:
    st.success("Nothing to grade with this filter.")
    st.stop()

# A blind sample (make grading-sample-blind) hides which system wrote each answer, as well as the judge's labels
blind = any(e.get("blind") for e in sample)
labels = {f"{e['run_id']}::{e['id']}": (f"Answer {e['blind_n']:02d} · {e['id']} · {e['type']}" if blind else f"{e['id']} · {e['type']} · {e['run_id']}")
          for e in visible}
if blind:
    st.info("Blind sample: the system that wrote each answer is hidden until grading is done.", icon="🙈")
keys = list(labels)
if st.session_state.get("grading_item") not in keys:
    st.session_state["grading_item"] = keys[0]
position = keys.index(st.session_state["grading_item"])

back, where, forward = st.columns([1, 6, 1])
if back.button("← Previous", disabled=position == 0, key="grading_prev", use_container_width=True):
    st.session_state["grading_item"] = keys[position - 1]
    st.rerun()
if forward.button("Next →", disabled=position >= len(keys) - 1, key="grading_next", use_container_width=True):
    st.session_state["grading_item"] = keys[position + 1]
    st.rerun()
where.caption(f"Answer {position + 1} of {len(keys)} in this filter · {sum((e['run_id'], e['id']) in graded for e in sample)} of {len(sample)} graded overall")

choice = st.selectbox("Answer", keys, format_func=labels.get, key="grading_item")
entry = next(e for e in visible if f"{e['run_id']}::{e['id']}" == choice)
k = choice  # widget key suffix, so fields reset when switching answers

try:
    stamp = grading.run_stamp(Path(entry["run_dir"]))
    run = load_run(entry["run_dir"], stamp)
    shown = evidence_text(entry["run_dir"], stamp)
except (OSError, KeyError, ValueError, SystemExit) as e:
    st.error(f"Can't load `{entry['run_dir']}`: {e}")
    st.stop()

rec = run["records"].get(entry["id"])
item = run["gold"].get(entry["id"])
judgment = run["judgments"].get(entry["id"])
if rec is None or item is None or not rec.get("generation"):
    st.error(f"{entry['id']} is missing from the run or its gold file.")
    st.stop()
if run["gold_changed"]:
    st.warning("The gold file changed since this run. Grade only if this item's gold answer is unchanged.")

existing = graded.get((entry["run_id"], entry["id"])) or {}
if existing:
    line = f"Existing grade by {existing.get('grader', '?')} ({existing.get('reviewer_type', 'human')})"
    if existing.get("confirmed_by"):
        line += f", confirmed by {existing['confirmed_by']} on {existing.get('confirmed_on', '?')}"
    if existing.get("revised_from"):
        line += f", revised from {existing['revised_from']}'s grade"
    st.caption(line)
answer = strip_cited_list(rec["generation"]["answer_text"])
if existing and existing.get("answer_sha8") != grading.sha8(answer):
    st.warning("This answer changed since it was graded.")

st.caption(f"{item['type']} · {item.get('difficulty', '?')}" + ("" if blind else f" · run {entry['run_id']}"))
st.subheader("Question")
st.write(item["question"])

left, right = st.columns(2)
with left:
    st.markdown("**Gold answer**")
    st.write(item["gold_answer"])
    points = item.get("key_points") or []
    if points:
        st.markdown("**Key points**")
        st.markdown("\n".join(f"{n}. {p}" for n, p in enumerate(points, 1)))
with right:
    st.markdown("**System answer**")
    st.text_area("System answer", answer, height=280, disabled=True, label_visibility="collapsed", key=f"answer_{k}")

st.subheader("Cited evidence, as the generator saw it")
for cid in rec["generation"]["valid"]:
    with st.expander(cid):
        st.text_area(cid, shown.get(cid, "(chunk not found)"), height=220, disabled=True, label_visibility="collapsed", key=f"evidence_{k}_{cid}")

st.subheader("Your grade")
prior_verdict = existing.get("verdict")
verdict = st.radio("Verdict", VERDICTS, index=VERDICTS.index(prior_verdict) if prior_verdict in VERDICTS else None,
                   horizontal=True, key=f"verdict_{k}")

covered = []
if item["type"] != "unanswerable":
    prior_points = existing.get("key_points") or []
    for n, point in enumerate(points, 1):
        default = bool(prior_points[n - 1]) if len(prior_points) == len(points) else False
        covered.append(st.checkbox(f"Covers key point {n}: {point}", value=default, key=f"kp_{k}_{n}"))

premise = None
if item["type"] == "false_premise":
    premise = st.checkbox("Rejects or corrects the premise", value=bool(existing.get("premise_addressed")), key=f"premise_{k}")

claims = (judgment or {}).get("claims") or []
claim_labels = []
if judgment is None or judgment.get("error"):
    st.warning("This answer has no usable judgment, so there are no claims to label.")
elif claims:
    st.markdown("**Claims** (split by the judge; label each using only the evidence cited for it)")
    same_split = existing.get("claims_sha8") == grading.claims_sha8(judgment)
    prior_labels = (existing.get("claim_labels") or []) if same_split else []
    for i, claim in enumerate(claims):
        index = CLAIM_LABELS.index(prior_labels[i]) if i < len(prior_labels) else None
        cites = ", ".join(claim["citations"]) or "no citation"
        claim_labels.append(st.selectbox(f"{i + 1}. {claim['claim']} ({cites})", CLAIM_LABELS, index=index, key=f"claim_{k}_{i}"))

notes = st.text_input("Notes (optional)", value=existing.get("notes", ""), key=f"notes_{k}")
ready = verdict is not None and all(label is not None for label in claim_labels) and bool(grader.strip())
if st.button("Save grade", type="primary", disabled=not ready, key=f"save_{k}"):
    grading.save_grade(GRADES, grading.merge_grade(existing, {
        "run_id": entry["run_id"], "run_dir": entry["run_dir"], "id": entry["id"], "type": item["type"],
        "grader": grader.strip(), "graded_on": date.today().isoformat(), "answer_sha8": grading.sha8(answer),
        "verdict": verdict, "key_points": covered or None, "premise_addressed": premise,
        "claim_labels": claim_labels or None, "claims_sha8": grading.claims_sha8(judgment) if claims else None,
        "notes": notes.strip(),
    }))
    st.rerun()
