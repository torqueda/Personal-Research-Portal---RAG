"""Keep the hosted demo's usage records across restarts by syncing them with a private Hugging Face dataset.

A Space's disk is wiped when it restarts, so with PORTAL_USAGE_REPO set (for example "torqueda/prp-usage", a private
dataset) and an HF_TOKEN with write access, the server:
  1. downloads earlier usage-*.jsonl files from the dataset at start-up, so the Status page shows the whole history;
  2. pushes the usage folder back every PORTAL_USAGE_SYNC_MINUTES (default 10). Each server start writes its own
     file, so no two starts ever write the same file.
Without PORTAL_USAGE_REPO nothing is synced and records stay on local disk.
"""
from __future__ import annotations

import os
import threading

from src.app.pipeline import usage_dir

_started = False
_lock = threading.Lock()


def start_usage_sync() -> bool:
    global _started
    repo = os.environ.get("PORTAL_USAGE_REPO", "").strip()
    if not repo:
        return False
    with _lock:
        if _started:
            return True
        from huggingface_hub import CommitScheduler, snapshot_download

        folder = usage_dir()
        folder.mkdir(parents=True, exist_ok=True)
        try:
            snapshot_download(repo_id=repo, repo_type="dataset", local_dir=str(folder), allow_patterns=["usage-*.jsonl"])
        except Exception as e:  # a new, empty dataset has nothing to download
            print(f"usage sync: nothing downloaded from {repo} ({e.__class__.__name__})", flush=True)
        CommitScheduler(repo_id=repo, repo_type="dataset", folder_path=str(folder), allow_patterns=["usage-*.jsonl"],
                        every=float(os.environ.get("PORTAL_USAGE_SYNC_MINUTES", "10")), private=True)
        _started = True
        return True
