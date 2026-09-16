"""Offline tests for scripts/fetch_corpus.py, using file:// URLs instead of the network."""
import csv
import hashlib
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "fetch_corpus.py"
FIELDS = ["source_id", "file", "bytes", "sha256", "url", "landing_page", "note"]


def run(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True)


def write_lock(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows([{**dict.fromkeys(FIELDS, ""), **r} for r in rows])


def fake_pdf(path, body=b"test"):
    path.write_bytes(b"%PDF-1.4\n%" + body + b"\n")
    return path


def test_record_new_downloads_and_records_hash_then_verifies(tmp_path):
    source = fake_pdf(tmp_path / "source.pdf")
    lock = tmp_path / "lock.csv"
    write_lock(lock, [{"source_id": "S900", "file": "data/raw/a.pdf", "url": source.as_uri()}])

    unhashed = run("--lock", str(lock), "--root", str(tmp_path))
    assert unhashed.returncode == 1 and "no sha256" in unhashed.stderr

    recorded = run("--lock", str(lock), "--root", str(tmp_path), "--record-new", "--delay", "0")
    assert recorded.returncode == 0, recorded.stderr
    (row,) = csv.DictReader(lock.open(encoding="utf-8"))
    assert row["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert row["bytes"] == str(source.stat().st_size)

    assert run("--lock", str(lock), "--root", str(tmp_path), "--verify-only").returncode == 0


def test_hash_mismatch_and_non_pdf_never_land_in_place(tmp_path):
    good = fake_pdf(tmp_path / "good.pdf")
    html = tmp_path / "blocked.html"
    html.write_text("<html>Please log in</html>", encoding="utf-8")
    lock = tmp_path / "lock.csv"
    write_lock(lock, [
        {"source_id": "S901", "file": "data/raw/b.pdf", "sha256": "0" * 64, "url": good.as_uri()},
        {"source_id": "S902", "file": "data/raw/c.pdf", "url": html.as_uri()},
    ])

    result = run("--lock", str(lock), "--root", str(tmp_path), "--record-new", "--delay", "0")

    assert result.returncode == 1
    assert "S901: downloaded file does not match the lock" in result.stderr
    assert "S902:" in result.stderr and "did not return a PDF" in result.stderr
    raw = tmp_path / "data" / "raw"
    assert sorted(p.name for p in raw.iterdir()) == []


def test_tampered_local_file_is_reported(tmp_path):
    source = fake_pdf(tmp_path / "source.pdf")
    local = fake_pdf(tmp_path / "data" / "raw" / "a.pdf", body=b"tampered") if (tmp_path / "data" / "raw").mkdir(parents=True) is None else None
    lock = tmp_path / "lock.csv"
    write_lock(lock, [{"source_id": "S900", "file": "data/raw/a.pdf", "sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "url": source.as_uri()}])

    result = run("--lock", str(lock), "--root", str(tmp_path), "--verify-only")

    assert local.exists()
    assert result.returncode == 1 and "does not match the lock" in result.stderr
