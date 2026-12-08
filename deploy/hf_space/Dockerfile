# The public demo as a Hugging Face Space (Docker SDK, free CPU hardware).
#
# The Space holds only this file and README.md; the image clones the GitHub repository at REF, then fetches, parses
# and indexes the 27 openly licensed papers at build time, so the running Space starts in seconds.
# Set these as Space secrets: GEMINI_API_KEY (from an AI Studio project with a monthly spend cap) and, to keep usage numbers across
# restarts, HF_TOKEN (write access) plus the variable PORTAL_USAGE_REPO (a private dataset, e.g. <user>/prp-usage).
# Full steps: deploy/README.md in the repository.
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends git make curl && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PIP_NO_CACHE_DIR=1
WORKDIR /home/user/app

ARG REPO=https://github.com/torqueda/Personal-Research-Portal---RAG
# A tag or branch; pin a tag so the demo matches a known commit
ARG REF=main
RUN git clone --depth 1 --branch "$REF" "$REPO" . && git rev-parse HEAD > DEPLOYED_COMMIT

# CPU-only torch (the default Linux wheel bundles CUDA and is several GB larger), same version as the benchmark machine
RUN pip install --user torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --user -r requirements.txt -c constraints.txt

RUN make demo-open-corpus PY=python

ENV PORTAL_MODE=hosted \
    PORTAL_CONFIG=configs/demo_open.yaml \
    PORTAL_DAILY_LIMIT=100
EXPOSE 8501
CMD ["python", "-m", "streamlit", "run", "src/app/hosted.py", "--server.port=8501", "--server.address=0.0.0.0", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]
