"""Statistics for benchmark results: bootstrap CIs, paired comparisons, and agreement between graders."""
from __future__ import annotations

import math
from collections import Counter
from typing import Dict, Hashable, List, Optional, Sequence, Tuple

import numpy as np

N_RESAMPLES = 2000


def mean(values: Sequence[float]) -> Optional[float]:
    return float(np.mean(values)) if len(values) else None


def percentile(values: Sequence[float], q: float) -> Optional[float]:
    return float(np.percentile(values, q)) if len(values) else None


def bootstrap_ci(values: Sequence[float], n_resamples: int = N_RESAMPLES, alpha: float = 0.05, seed: int = 0) -> Tuple[Optional[float], Optional[float]]:
    """Percentile bootstrap CI for the mean, resampling questions."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return None, None
    rng = np.random.default_rng(seed)
    means = arr[rng.integers(0, arr.size, size=(n_resamples, arr.size))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def estimate(values: Sequence[float], seed: int = 0) -> Dict[str, Optional[float]]:
    lo, hi = bootstrap_ci(values, seed=seed)
    return {"mean": mean(values), "ci_low": lo, "ci_high": hi, "n": len(values)}


def paired_comparison(a: Sequence[float], b: Sequence[float], n_resamples: int = N_RESAMPLES, seed: int = 0) -> Dict[str, Optional[float]]:
    """Difference b - a on the same questions: mean, paired bootstrap CI, and a sign-flip permutation p-value."""
    if len(a) != len(b):
        raise ValueError("paired samples must have the same length")
    d = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    if d.size == 0:
        return {"diff": None, "ci_low": None, "ci_high": None, "p_value": None, "n": 0}
    lo, hi = bootstrap_ci(d, n_resamples=n_resamples, seed=seed)
    rng = np.random.default_rng(seed)
    flips = rng.choice([-1.0, 1.0], size=(n_resamples, d.size))
    null = np.abs((flips * d).mean(axis=1))
    p = (np.sum(null >= abs(d.mean()) - 1e-12) + 1) / (n_resamples + 1)
    return {"diff": float(d.mean()), "ci_low": lo, "ci_high": hi, "p_value": float(p), "n": int(d.size)}


def _agreement(a: Sequence[Hashable], b: Sequence[Hashable]) -> Tuple[int, float, Counter, Counter]:
    if len(a) != len(b):
        raise ValueError("both graders must label the same items")
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n if n else math.nan
    return n, observed, Counter(a), Counter(b)


def cohen_kappa(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    """Chance-corrected agreement with a separate label distribution per grader. NaN when undefined."""
    n, po, ca, cb = _agreement(a, b)
    if not n:
        return math.nan
    pe = sum(ca[c] * cb[c] for c in set(ca) | set(cb)) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else math.nan


def scott_pi(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    """Chance-corrected agreement with one pooled label distribution (recommended in "Judging the Judges"). NaN when undefined."""
    n, po, ca, cb = _agreement(a, b)
    if not n:
        return math.nan
    pooled = ca + cb
    pe = sum((pooled[c] / (2 * n)) ** 2 for c in pooled)
    return (po - pe) / (1 - pe) if pe < 1 else math.nan


def percent_agreement(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    return _agreement(a, b)[1]


def labels_summary(values: List[Hashable]) -> Dict[str, int]:
    return dict(sorted(Counter(values).items(), key=lambda kv: str(kv[0])))
