"""Usage numbers for the running portal: latency, abstention and citation-check failures per question."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src.app.pipeline import read_usage, summarize_usage, usage_dir

st.set_page_config(page_title="Status", page_icon="📈", layout="wide")
st.title("📈 Status")
st.caption(f"Every question asked on Ask is logged here: timing and outcome, from `{usage_dir()}`. "
           "The hosted demo logs no question text.")

rows = read_usage()
if not rows:
    st.info("No questions logged yet. Ask one on the **Ask** page.")
    st.stop()

modes = sorted({r.get("mode", "local") for r in rows})
configs = sorted({r.get("config", "?") for r in rows})
c1, c2 = st.columns(2)
mode = c1.selectbox("Mode", ["all"] + modes)
config = c2.selectbox("Configuration", ["all"] + configs, index=(1 + configs.index("v2")) if "v2" in configs else 0)
rows = [r for r in rows if (mode == "all" or r.get("mode") == mode) and (config == "all" or r.get("config") == config)]
s = summarize_usage(rows)

def fmt_rate(x):
    return "—" if x is None else f"{x:.0%}"

m = st.columns(5)
m[0].metric("Questions", s["queries"], help=f"{s['days']} day(s): {s['first']} to {s['last']}")
m[1].metric("Median latency", "—" if s["latency_p50_s"] is None else f"{s['latency_p50_s']:.1f} s",
            help=f"Over {s['timed']} generated answers; cached answers and errors are excluded")
m[2].metric("90th pct latency", "—" if s["latency_p90_s"] is None else f"{s['latency_p90_s']:.1f} s")
m[3].metric("Abstained", fmt_rate(s["abstention_rate"]), help="Answered 'Not found in the corpus.'")
m[4].metric("Blocked by citation check", fmt_rate(s["citation_check_blocked_rate"]),
            help=f"Final answer blocked for missing or out-of-evidence citations. "
                 f"First drafts failing the check (repaired or not by the strict retry): {fmt_rate(s['citation_check_failed_first_rate'])}")
if s["error_rate"]:
    st.warning(f"Generator errors on {fmt_rate(s['error_rate'])} of questions.")

df = pd.DataFrame(rows)
df["day"] = df["ts"].str[:10]
daily = df.groupby("day").agg(
    questions=("ts", "size"),
    median_latency_s=("total_ms", lambda x: round(x.median() / 1000, 1)),
    abstained=("abstained", "mean"),
    citation_blocked=("citation_check_blocked", "mean"),
    errors=("error", lambda x: int(x.notna().sum())),
).reset_index().sort_values("day", ascending=False)
st.subheader("By day")
st.dataframe(daily, hide_index=True, use_container_width=True,
             column_config={"abstained": st.column_config.NumberColumn(format="percent"),
                            "citation_blocked": st.column_config.NumberColumn(format="percent")})

st.subheader("Latest questions")
cols = [c for c in ("ts", "mode", "config", "model", "question", "total_ms", "retrieval_ms", "generation_ms", "cache_hit",
                    "abstained", "abstain_reason", "retry_used", "cited", "invalid_citations", "error") if c in df.columns]
st.dataframe(df[cols].sort_values("ts", ascending=False).head(50), hide_index=True, use_container_width=True)
