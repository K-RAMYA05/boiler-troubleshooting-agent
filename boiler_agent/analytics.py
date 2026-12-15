"""Generic, case-agnostic time-series diagnostics used by the agent's tools.

Nothing in here knows about specific cases or expected answers: every function
works on any tag of any case and only describes what the numbers do.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

SAMPLE_S = 5  # native sampling interval of signals.csv


def _r(x, nd=4):
    if x is None:
        return None
    try:
        xf = float(x)
    except (TypeError, ValueError):
        return x
    if math.isnan(xf) or math.isinf(xf):
        return None
    if xf == 0:
        return 0.0
    # keep ~5 significant digits without exploding small numbers
    mag = int(math.floor(math.log10(abs(xf))))
    return round(xf, max(nd - mag, 0))


def noise_sigma(x: np.ndarray) -> float:
    """Sample-to-sample noise estimate, robust to steps and trends."""
    d = np.diff(x)
    if len(d) == 0:
        return 0.0
    mad = np.median(np.abs(d - np.median(d)))
    s = 1.4826 * mad / math.sqrt(2)
    if s == 0:
        s = float(np.std(d)) / math.sqrt(2)
    if s == 0:
        nz = np.abs(d[d != 0])
        s = float(nz.min()) if len(nz) else 0.0
    return float(s)


def runs_of_constant(t: np.ndarray, x: np.ndarray) -> list[tuple[int, int, float]]:
    """Return runs (start_idx, end_idx_inclusive, value) of exactly repeated values."""
    runs, start = [], 0
    for i in range(1, len(x) + 1):
        if i == len(x) or x[i] != x[start]:
            runs.append((start, i - 1, float(x[start])))
            start = i
    return runs


def best_change_point(x: np.ndarray, min_seg: int = 12) -> tuple[int, float, float] | None:
    """Single mean-shift change point minimising within-segment SSE."""
    n = len(x)
    if n < 2 * min_seg:
        return None
    cs, cs2 = np.cumsum(x), np.cumsum(x * x)
    best = (None, np.inf)
    for k in range(min_seg, n - min_seg):
        n1, n2 = k, n - k
        s1, s2 = cs[k - 1], cs[-1] - cs[k - 1]
        q1, q2 = cs2[k - 1], cs2[-1] - cs2[k - 1]
        sse = (q1 - s1 * s1 / n1) + (q2 - s2 * s2 / n2)
        if sse < best[1]:
            best = (k, sse)
    k = best[0]
    return k, float(x[:k].mean()), float(x[k:].mean())


def window(df: pd.DataFrame, start_s: int | None, end_s: int | None) -> pd.DataFrame:
    lo = df.index.min() if start_s is None else start_s
    hi = df.index.max() if end_s is None else end_s
    return df[(df.index >= lo) & (df.index <= hi)]


def tag_features(
    s: pd.Series,
    baseline: tuple[int, int],
    recent: tuple[int, int],
    onset_k: float = 4.0,
    onset_hold: int = 6,
) -> dict:
    """Describe one tag over a case window: level shift, onset, trend, flatline, spikes, noise."""
    s = s.dropna()
    t = s.index.to_numpy()
    x = s.to_numpy(dtype=float)
    b = s[(s.index >= baseline[0]) & (s.index <= baseline[1])].to_numpy(dtype=float)
    rc = s[(s.index >= recent[0]) & (s.index <= recent[1])].to_numpy(dtype=float)
    if len(b) < 5 or len(rc) < 2:
        return {"error": "window too short"}

    sig_noise = noise_sigma(x)
    b_med = float(np.median(b))
    b_std = float(np.std(b))
    spread = max(b_std, sig_noise, 1e-9)

    out: dict = {
        "baseline_window_s": list(baseline),
        "baseline_median": _r(b_med),
        "baseline_std": _r(b_std),
        "noise_sigma": _r(sig_noise),
        "recent_window_s": list(recent),
        "recent_mean": _r(rc.mean()),
        "last_value": _r(x[-1]),
        "shift_in_baseline_sd": _r((rc.mean() - b_med) / spread, 2),
        "pct_change_vs_baseline": _r(100 * (rc.mean() - b_med) / abs(b_med), 3) if b_med != 0 else None,
        "window_min": {"value": _r(x.min()), "t_s": int(t[x.argmin()])},
        "window_max": {"value": _r(x.max()), "t_s": int(t[x.argmax()])},
    }

    # Linear trend over the full window and recent window (units per minute)
    if len(x) > 2:
        out["slope_full_per_min"] = _r(np.polyfit(t, x, 1)[0] * 60)
    if len(rc) > 2:
        tr = s[(s.index >= recent[0]) & (s.index <= recent[1])].index.to_numpy()
        out["slope_recent_per_min"] = _r(np.polyfit(tr, rc, 1)[0] * 60)

    # Onset: first time a short rolling mean leaves baseline band and stays out
    after = s[s.index > baseline[1]]
    roll = after.rolling(onset_hold, min_periods=onset_hold).mean()
    dev = (roll - b_med) / spread
    out_band = (dev.abs() > onset_k).to_numpy()
    onset = None
    for i in range(len(out_band)):
        if out_band[i:i + onset_hold].all() and len(out_band[i:i + onset_hold]) == onset_hold:
            # roll at index i covers samples i-hold+1..i ; report start of that span
            onset_idx = max(i - onset_hold + 1, 0)
            onset = {
                "t_s": int(after.index[onset_idx]),
                "direction": "up" if dev.iloc[i] > 0 else "down",
                "threshold_baseline_sd": onset_k,
            }
            break
    out["sustained_departure_from_baseline"] = onset

    # Single mean-shift change point over the whole window
    cp = best_change_point(x)
    if cp:
        k, m1, m2 = cp
        out["change_point"] = {
            "t_s": int(t[k]),
            "mean_before": _r(m1),
            "mean_after": _r(m2),
            "delta": _r(m2 - m1),
            "delta_in_baseline_sd": _r((m2 - m1) / spread, 2),
        }

    # Flatline / frozen-value analysis (compare against tag's own baseline behaviour)
    runs = runs_of_constant(t, x)
    longest = max(runs, key=lambda r: r[1] - r[0])
    b_runs = [r for r in runs if t[r[1]] <= baseline[1]]
    b_longest = max((r[1] - r[0] + 1 for r in b_runs), default=1)
    end_run = runs[-1]
    out["flatline"] = {
        "longest_constant_run_s": int((longest[1] - longest[0] + 1) * SAMPLE_S),
        "longest_run_from_s": int(t[longest[0]]),
        "longest_run_to_s": int(t[longest[1]]),
        "longest_run_value": _r(longest[2]),
        "baseline_longest_run_s": int(b_longest * SAMPLE_S),
        "constant_run_at_end_s": int((end_run[1] - end_run[0] + 1) * SAMPLE_S),
        "distinct_values_recent": int(len(np.unique(rc))),
        "distinct_values_baseline": int(len(np.unique(b))),
    }

    # Noise / variability change (sample-to-sample)
    db, dr = np.diff(b), np.diff(rc)
    sb, sr = float(np.std(db)), float(np.std(dr)) if len(dr) > 1 else 0.0
    out["diff_std_ratio_recent_vs_baseline"] = _r(sr / sb, 3) if sb > 0 else (None if sr == 0 else "inf")

    # Spikes: isolated points far from a local median
    med = pd.Series(x).rolling(5, center=True, min_periods=1).median().to_numpy()
    resid = np.abs(x - med)
    thr = 8 * max(sig_noise, 1e-9)
    idx = np.where(resid > thr)[0]
    out["spikes"] = {
        "count": int(len(idx)),
        "largest": [
            {"t_s": int(t[i]), "value": _r(x[i]), "local_median": _r(med[i])}
            for i in idx[np.argsort(-resid[idx])][:3]
        ],
    }
    return out


def anomaly_score(f: dict) -> float:
    if "error" in f:
        return 0.0
    score = abs(f.get("shift_in_baseline_sd") or 0)
    cp = f.get("change_point") or {}
    score = max(score, abs(cp.get("delta_in_baseline_sd") or 0))
    fl = f["flatline"]
    if fl["longest_constant_run_s"] >= max(4 * fl["baseline_longest_run_s"], 120):
        score = max(score, 10.0)
    ratio = f.get("diff_std_ratio_recent_vs_baseline")
    if isinstance(ratio, (int, float)) and ratio and (ratio > 4 or ratio < 0.2):
        score = max(score, 6.0)
    if ratio == "inf":
        score = max(score, 6.0)
    if f["spikes"]["count"] > 0:
        score = max(score, 5.0)
    return round(score, 2)


def bucket(s: pd.Series, step_s: int) -> pd.DataFrame:
    step = max(SAMPLE_S, int(step_s))
    key = (s.index // step) * step
    g = s.groupby(key)
    return pd.DataFrame({"mean": g.mean(), "min": g.min(), "max": g.max()})


def lagged_corr(a: pd.Series, b: pd.Series, max_lag_s: int, smooth_s: int = 15, use_diff: bool = True) -> dict:
    """Cross-correlation; positive lag means `a` changes BEFORE `b` (a leads)."""
    w = max(1, smooth_s // SAMPLE_S)
    xa = a.rolling(w, min_periods=1).mean()
    xb = b.rolling(w, min_periods=1).mean()
    if use_diff:
        xa, xb = xa.diff(), xb.diff()
    xa, xb = xa.to_numpy(), xb.to_numpy()
    res = []
    L = max_lag_s // SAMPLE_S
    for lag in range(-L, L + 1):
        if lag >= 0:
            u, v = xa[: len(xa) - lag], xb[lag:]
        else:
            u, v = xa[-lag:], xb[: len(xb) + lag]
        m = ~(np.isnan(u) | np.isnan(v))
        if m.sum() < 20 or np.std(u[m]) == 0 or np.std(v[m]) == 0:
            continue
        res.append((lag * SAMPLE_S, float(np.corrcoef(u[m], v[m])[0, 1])))
    if not res:
        return {"error": "insufficient variation to correlate"}
    top = sorted(res, key=lambda r: -abs(r[1]))[:3]
    zero = next((r for lag, r in res if lag == 0), None)
    return {
        "method": f"Pearson r on {'first differences of ' if use_diff else ''}{smooth_s}s-smoothed series",
        "r_at_lag_0": _r(zero, 3),
        "best_lags": [{"lag_s": l, "r": _r(r, 3)} for l, r in top],
        "lag_convention": "positive lag_s = first tag leads (changes before) second tag",
    }
