from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

import streamlit as st
import yaml

from src.app.utils import read_jsonl
from src.bench.failures import CAUSES, classify_run
from src.bench.metrics import ALL_METRICS
from src.bench.report import load_run, paired_table

st.set_page_config(page_title="Evaluation", page_icon="🧪", layout="wide")

from src.app.utils import local_only  # noqa: E402

local_only()

st.title("🧪 Evaluation")

RESULTS = Path(os.environ.get("BENCH_RESULTS_DIR", "results"))
HEADLINE = ("accuracy", "selective_accuracy", "supported_claims", "uncited_claims", "evidence_recall", "evidence_visible",
            "correct_abstention", "false_abstention")


def run_stamp(path: Path) -> float:
    return max((p.stat().st_mtime for p in (path / "summary.json", path / "judgments.jsonl") if p.exists()), default=0.0)


@st.cache_data(show_spinner=False)
def cached_run(path: str, stamp: float) -> dict:
    run = load_run(Path(path))
    config_path = Path(path) / "config.yaml"
    run["config"] = yaml.safe_load(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    run["path"] = path
    return run


@st.cache_data(show_spinner=False)
def cached_gold(path: str, stamp: float) -> dict:
    return {i["id"]: i for i in read_jsonl(Path(path))} if Path(path).exists() else {}


def number_columns(names) -> dict:
    return {name: st.column_config.NumberColumn(format="%.3f") for name in names}


def judge_caption() -> None:
    agreement = RESULTS / "judge_agreement.json"
    data = json.loads(agreement.read_text(encoding="utf-8")) if agreement.exists() else {}
    kappa = (data.get("verdict") or {}).get("cohen_kappa")
    if kappa is None:
        st.caption("Judge-based metrics (accuracy, claim support) stay provisional until grading shows Cohen's κ ≥ 0.6 (`make judge-agreement`).")
        return
    human = set(data.get("reviewer_types") or {"human": 1}) <= {"human"}
    against = "hand grades" if human else f"an AI cross-review ({', '.join(sorted(data.get('graders') or ['unknown']))}), which is not human validation"
    st.caption(f"Judge verdicts vs. {against}: Cohen's κ = {kappa:.2f}, {'meeting' if kappa >= 0.6 else 'below'} the 0.6 bar for reporting judge metrics.")


def trace(run: dict) -> None:
    summary = run["summary"]
    gold_path = summary["gold"]["path"]
    gold = cached_gold(gold_path, Path(gold_path).stat().st_mtime if Path(gold_path).exists() else 0.0)
    failures = {f["id"]: f for f in classify_run(run["records"], run["judgments"])}
    records = {r["id"]: r for r in run["records"]}
    labels = {qid: f"{qid} · {r['type']} · {failures[qid]['cause'] or 'ok'}" for qid, r in records.items()}
    qid = st.selectbox("Question", list(records), format_func=labels.get, key="eval_trace_question")
    rec, item, judgment, cause = records[qid], gold.get(qid, {}), run["judgments"].get(qid), failures[qid]["cause"]

    st.markdown(f"**{rec['question']}**")
    st.caption(f"{rec['type']} · {rec.get('difficulty') or '?'} · failure cause: {cause or 'none'}" + (f" ({CAUSES[cause]})" if cause else ""))
    if rec.get("error"):
        st.error(f"{rec['error']['type']}: {rec['error']['message']}")

    left, right = st.columns(2)
    with left:
        st.markdown("**Gold answer**")
        st.write(item.get("gold_answer", "(not in the gold file)"))
        if item.get("key_points"):
            st.markdown("\n".join(f"{n}. {p}" for n, p in enumerate(item["key_points"], 1)))
        if rec.get("evidence"):
            quotes = item.get("evidence") or []
            st.dataframe([{"source": e["source_id"], "page": e.get("page"), "chunk rank": e["rank"], "document rank": e["source_rank"],
                           "in prompt": e["in_prompt"], "indexed": bool(e["chunk_sets"]), "quote": quotes[i]["quote"] if i < len(quotes) else ""}
                          for i, e in enumerate(rec["evidence"])], hide_index=True, use_container_width=True)
    with right:
        st.markdown("**System answer**")
        gen = rec.get("generation")
        if not gen:
            st.info("Retrieval-only run: no answer.")
        else:
            st.text_area("System answer", gen["answer_text"], height=240, disabled=True, label_visibility="collapsed",
                         key=f"eval_answer_{summary['run_id']}_{qid}")
            if gen["abstained"]:
                st.caption(f"Abstained ({gen['abstain_reason']})")
            else:
                st.caption(f"Answered with {len(gen['valid'])} valid citation(s)" + (" after the strict retry" if gen["retry_used"] else ""))

    gold_chunks = {c for e in rec.get("evidence") or [] for s in e["chunk_sets"] for c in s}
    shown = set((rec.get("prompt") or {}).get("chunk_ids") or [])
    st.markdown("**Retrieved chunks**")
    st.dataframe([{"rank": r["rank"], "chunk": r["chunk_id"], "section": r["section"], "score": r["score"],
                   "contains gold quote": r["chunk_id"] in gold_chunks, "in prompt": r["chunk_id"] in shown}
                  for r in (rec.get("retrieval") or {}).get("results", [])], hide_index=True, use_container_width=True)

    if judgment:
        st.markdown(f"**Judge verdict:** {judgment['verdict']}")
        if judgment.get("error"):
            st.warning(f"Judge error: {judgment['error']['message']}")
        if judgment.get("rationale"):
            st.caption(judgment["rationale"])
        if judgment.get("claims"):
            st.dataframe([{"claim": c["claim"], "citations": ", ".join(c["citations"]), "label": c["label"]} for c in judgment["claims"]],
                         hide_index=True, use_container_width=True)


def benchmark_tab() -> None:
    dirs = sorted(p.parent for p in RESULTS.glob("*/summary.json"))
    if not dirs:
        st.info(f"No benchmark runs in `{RESULTS}` yet. Run `make bench` or `make ablations`.")
        return
    runs = [cached_run(str(d), run_stamp(d)) for d in dirs]

    splits = sorted({r["summary"]["gold"]["split"] for r in runs})
    c1, c2, c3 = st.columns(3)
    split = c1.selectbox("Split", splits, index=splits.index("dev") if "dev" in splits else 0, key="eval_split")
    verified_only = c2.checkbox("Verified gold only", value=True, key="eval_verified")
    sort_by = c3.selectbox("Sort by", HEADLINE, key="eval_sort")
    shown = [r for r in runs if r["summary"]["gold"]["split"] == split and (r["summary"]["gold"]["verified"] or not verified_only)]
    if not shown:
        st.info("No runs match these filters.")
        return
    by_id = {r["summary"]["run_id"]: r for r in shown}

    st.subheader("Leaderboard")
    judge_caption()
    rows = []
    for r in shown:
        s = r["summary"]
        row = {"config": s["config"], "description": r["config"].get("description", ""), "questions": s["counts"]["questions"],
               "errors": s["counts"]["errors"]}
        row.update({name: (s["metrics"].get(name) or {}).get("mean") for name in HEADLINE})
        p50 = s["efficiency"]["generation_ms"]["p50"]
        row["generation p50 (s)"] = None if p50 is None else p50 / 1000
        row["run"] = s["run_id"]
        rows.append(row)
    rows.sort(key=lambda row: (row[sort_by] is None, -(row[sort_by] or 0)))
    st.dataframe(rows, hide_index=True, use_container_width=True, column_config=number_columns([*HEADLINE, "generation p50 (s)"]))

    st.subheader("Compare two runs")
    ids = list(by_id)
    baseline = next((i for i, r in by_id.items() if r["summary"]["config"] == "baseline"), ids[0])
    c1, c2 = st.columns(2)
    a = c1.selectbox("Baseline run", ids, index=ids.index(baseline), key="eval_compare_base")
    b = c2.selectbox("Compared run", ids, index=next((n for n, i in enumerate(ids) if i != a), 0), key="eval_compare_other")
    table, notes, n_shared = paired_table(by_id[a], by_id[b])
    for note in notes:
        st.warning(note)
    st.caption(f"Compared minus baseline on {n_shared} shared questions, with a 95% paired bootstrap CI and a sign-flip permutation p-value.")
    st.dataframe(table, hide_index=True, use_container_width=True, column_config=number_columns(["difference", "ci_low", "ci_high", "p_value"]))

    st.subheader("By question type")
    available = [m for m in ALL_METRICS if any(m in r["summary"]["metrics"] for r in shown)]
    metric = st.selectbox("Metric", available, index=available.index("accuracy") if "accuracy" in available else 0, key="eval_type_metric")
    types = sorted({t for r in shown for t in r["summary"]["by_type"]})
    st.dataframe([{"config": r["summary"]["config"], **{t: (r["summary"]["by_type"].get(t, {}).get(metric) or {}).get("mean") for t in types}}
                  for r in shown], hide_index=True, use_container_width=True, column_config=number_columns(types))

    st.subheader("Failure causes")
    counts = {r["summary"]["run_id"]: Counter(f["cause"] for f in classify_run(r["records"], r["judgments"]) if f["cause"]) for r in shown}
    present = [c for c in CAUSES if any(cnt.get(c) for cnt in counts.values())]
    st.dataframe([{"config": by_id[i]["summary"]["config"], **{c: cnt.get(c, 0) for c in present}} for i, cnt in counts.items()],
                 hide_index=True, use_container_width=True)
    with st.expander("What the causes mean"):
        st.markdown("\n".join(f"- **{c}**: {CAUSES[c]}" for c in CAUSES))

    st.subheader("Question trace")
    run_id = st.selectbox("Run", ids, index=ids.index(a), key="eval_trace_run")
    trace(by_id[run_id])


def course_tab() -> None:
    st.markdown(
        """
This runs the course evaluation script (`python -m src.eval`) on the 20-query set and renders `logs/eval_summary.csv`.
It is kept for comparison with `results/baseline_course/`; use **Benchmark runs** for the gold-set benchmark.
        """
    )
    with st.expander("Settings"):
        queries_path = st.text_input("Queries JSONL", value="data/eval/queries.jsonl")
        index_dir = st.text_input("Index dir", value="data/index")
        chunks_path = st.text_input("Chunks path", value="data/chunks/chunks.jsonl")
        log_dir = st.text_input("Log dir", value="logs")
        local_model = st.text_input("Ollama model", value="llama3.2")
        manifest_path = st.text_input("Manifest (enriched)", value="data/manifest/manifest.enriched.csv")

    if st.button("Run evaluation", type="primary"):
        cmd = [sys.executable, "-m", "src.eval", "--queries", queries_path, "--index_dir", index_dir, "--chunks_path", chunks_path,
               "--log_dir", log_dir, "--local_model", local_model, "--manifest_path", manifest_path]
        with st.spinner("Running eval… this can take a while (multiple queries)."):
            proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            st.error("Eval failed.")
            st.code(proc.stderr or proc.stdout, language="text")
        else:
            st.success("Eval finished.")
            if proc.stdout:
                st.code(proc.stdout, language="text")

    summary_csv = Path(log_dir) / "eval_summary.csv"
    if not summary_csv.exists():
        st.info("No eval summary found yet. Click **Run evaluation**.")
        return
    with summary_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        st.warning("eval_summary.csv exists but is empty.")
        return

    def ffloat(x, default=0.0):
        try:
            return float(x)
        except Exception:
            return default

    def fint(x, default=0):
        try:
            return int(float(x))
        except Exception:
            return default

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Queries", value=str(len(rows)))
    c2.metric("Mean citation precision", value=f"{mean(ffloat(r.get('citation_precision')) for r in rows):.2f}")
    c3.metric("Mean citation coverage", value=f"{mean(ffloat(r.get('citation_coverage_proxy')) for r in rows):.2f}")
    c4.metric("Total invalid citations", value=str(sum(fint(r.get('num_invalid_citations')) for r in rows)))

    st.subheader("eval_summary.csv")
    st.dataframe(rows, use_container_width=True, hide_index=True)
    st.caption(f"Loaded from `{summary_csv}`")

    st.divider()
    st.subheader("Representative examples")
    query_log = Path(log_dir) / "query.jsonl"
    query_rows = read_jsonl(query_log) if query_log.exists() else []
    qmap = {}
    for r in sorted(query_rows, key=lambda x: x.get("timestamp", ""), reverse=True):
        if r.get("question") and r["question"] not in qmap:
            qmap[r["question"]] = r

    def show_examples(title: str, picked: list[dict]) -> None:
        st.markdown(f"### {title}")
        if not picked:
            st.info("No matching examples found.")
            return
        for r in picked:
            q = r.get("question", "")
            label = (f"{r.get('id', '')} — precision={ffloat(r.get('citation_precision')):.2f}, "
                     f"coverage={ffloat(r.get('citation_coverage_proxy')):.2f}, invalid={fint(r.get('num_invalid_citations'))} — {q}")
            with st.expander(label, expanded=False):
                qr = qmap.get(q)
                if not qr:
                    st.warning("No matching entry found in logs/query.jsonl for this question.")
                    continue
                ans = qr.get("generation", {}).get("answer", "")
                invalid_list = qr.get("generation", {}).get("citation_validation", {}).get("invalid_citations", [])
                st.markdown("**Answer**")
                st.markdown(ans if ans else "_(empty answer)_")
                if invalid_list:
                    st.markdown("**Invalid citations (from query log):**")
                    st.code(", ".join(invalid_list), language="text")
                st.markdown("**Evidence (top 3 shown):**")
                for ev in (qr.get("retrieval", {}).get("evidence", []) or [])[:3]:
                    score = ev.get("score")
                    hdr = (f"{ev.get('chunk_id', '')} | " + (f"score={score:.3f} | " if isinstance(score, (int, float)) else "")
                           + f"{ev.get('title', '')} — {ev.get('section', '')}")
                    with st.expander(hdr, expanded=False):
                        st.code(ev.get("text", ""), language="text")

    show_examples("Worst 5 by citation precision", sorted(rows, key=lambda r: ffloat(r.get("citation_precision"), 1.0))[:5])
    show_examples("Top 5 with invalid citations", sorted([r for r in rows if fint(r.get("num_invalid_citations")) > 0],
                                                         key=lambda r: fint(r.get("num_invalid_citations")), reverse=True)[:5])
    show_examples("Worst 5 by citation coverage (proxy)", sorted(rows, key=lambda r: ffloat(r.get("citation_coverage_proxy"), 1.0))[:5])


bench_tab, legacy_tab = st.tabs(["Benchmark runs", "Course evaluation (20 queries)"])
with bench_tab:
    benchmark_tab()
with legacy_tab:
    course_tab()
