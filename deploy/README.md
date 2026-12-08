# Running and deploying the portal

Two ways to run it. Both use v2's retrieval, reranker, prompt and trust gate. Locally the generator is the benchmarked
qwen2.5:7b-instruct (`configs/v2.yaml`); the hosted demo uses Gemini 3.1 Flash-Lite (`configs/v2_gemini.yaml`).

| | Local (`make demo`) | Hosted demo (Hugging Face Space) |
|---|---|---|
| Papers | all 64 | the 27 openly licensed ones (CC BY 4.0, CC0) |
| Generator | qwen2.5:7b-instruct through Ollama, on your machine | gemini-3.1-flash-lite through the Gemini API (a different model from the Gemini judge) |
| What leaves the machine | nothing (models and PDFs are downloaded once) | the question and its evidence go to the model API |
| Pages | all | Home, Ask, Search, Status (read-only) |
| Question text logged | yes, in `logs/usage/` and `logs/query.jsonl` | no; only timing and outcomes |

## Local: one command

Needs Python 3.12 and [Ollama](https://ollama.com/download). From a fresh clone:

```bash
make demo
```

It creates `.venv` and installs the pinned requirements, downloads the 64 PDFs and checks their sha256, parses
them, starts Ollama if it isn't running, pulls `qwen2.5:7b-instruct` (4.7 GB), builds the index (about two minutes
on an M1), and opens the portal at http://localhost:8501. Running it again reuses everything already downloaded or
built.

## Hosted demo

The Space holds two files, `deploy/hf_space/Dockerfile` and `deploy/hf_space/README.md`. At build time the image
clones this repository, installs CPU-only PyTorch and the requirements, and runs `make demo-open-corpus`, which
writes the open-license manifest, fetches and parses those 27 papers, builds their index (746 chunks) and caches
the models. The running Space only loads them.

Guard rails on cost and abuse:
- **Spending cap on the key.** Make the demo's key in its own AI Studio project and give that project a monthly
  spend cap (AI Studio → Spend → Monthly spend cap), for example $2, so the demo can't use the credit the benchmark
  judge needs. Billing data lags by about 10 minutes, so the cap can be overshot slightly. A test question used
  about 1,550 prompt and 260 answer tokens; at $0.25 and $1.50 per million that is under $0.001 per question.
- **Daily cap in the app.** After `PORTAL_DAILY_LIMIT` questions in a UTC day (default 100) the Ask page refuses
  until the next day: at most about $0.10 a day.
- **Question length.** Questions are capped at 1,000 characters.

Steps:
1. Tag the commit to deploy and push the tag to GitHub (the Dockerfile clones `REF`, default `main`).
2. In Google AI Studio, create a project for the demo, set its monthly spend cap, and create an API key in it.
3. On Hugging Face, create a new Space: SDK **Docker**, blank template, hardware **CPU basic** (free).
4. Upload `deploy/hf_space/Dockerfile` and `deploy/hf_space/README.md` to the Space (web upload or git). To pin
   the deployed version, change `ARG REF=main` to the tag.
5. In the Space's **Settings → Variables and secrets**, add the secret `GEMINI_API_KEY` (the demo project's key).
6. Optional, to keep usage numbers across restarts (a Space's disk is wiped when it restarts): create a private
   dataset such as `<user>/prp-usage`, add the variable `PORTAL_USAGE_REPO` with its name and the secret
   `HF_TOKEN` (a token with write access). The Space then reloads earlier records at start-up and pushes new ones
   every 10 minutes.
7. The Space builds and starts on its own. Its Status page shows latency, abstentions and citation-check failures.

To try the hosted entry point locally first: `make demo-open-corpus`, then
`GEMINI_API_KEY=... make portal-hosted`.

## What gets logged

Every question asked on Ask appends one record to `logs/usage/usage-<server start>.jsonl` (or `PORTAL_USAGE_DIR`):
the time, configuration and model; total, retrieval and generation latency; whether the answer came from the
generation cache; whether the portal abstained and why; whether the first draft failed the citation check and
whether the final answer was blocked by it; citation counts; token counts; any generator error. Locally the
question text is included; in the hosted demo it is not. The Status page summarizes these records. Latency
percentiles leave out cached answers and errors.
