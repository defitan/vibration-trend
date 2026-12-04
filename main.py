"""Vibration trend classification and onset estimation (make.fun entry).

Reads one JSON case per .in file from MAKEFUN_INPUT_DIR (default /input):
{"timestamps": [...], "values": [...]} and writes {"label": ..., "onset_time": ...}
to the matching .out file in MAKEFUN_OUTPUT_DIR (default /output).

Method (all in log space, since levels and changes are multiplicative):
  1. Split off a low "floor" cluster of inactive readings when the sorted
     log-values show a large multiplicative gap (>= 2.5x) and the low
     cluster sits far below the rest (median <= 1/4 of the upper median),
     unless it is a clean time-prefix with long spans on both sides
     (a big step's pre-change baseline).
  2. Rules A/B on the remaining active readings -> insufficient_data.
  3. Rolling-median smoothing (window 9) suppresses glitches, restart
     transients and cycles while preserving step/ramp edges.
  4. Pre/end levels use a bimodal-aware estimator: recurring low operating
     levels are ignored (upper cluster), a change inside the window is
     resolved by time order, and the pre window uses a lower quantile so a
     start-of-series restart transient cannot inflate the baseline.
  5. Shape from pre/end/peak levels (spike vs persistent change), then
     step vs rise by an end-slope test. Onset: two-slope hinge knot for a
     rise, linear|const split refined back along a ramp for a step,
     walk back from the peak for a spike.
  6. Rule C: a clear departure confined to the last 2-5 active readings
     within 7 days of the end -> insufficient_data.
Deterministic: no randomness, no clock.
"""

import json
import math
import os
import statistics


def med(seq):
    return statistics.median(seq)


def quantile(sorted_vals, q):
    if not sorted_vals:
        return 0.0
    i = min(len(sorted_vals) - 1, max(0, int(q * len(sorted_vals))))
    return sorted_vals[i]


def rolling_median(y, w):
    n = len(y)
    if n <= w:
        return [med(y)] * n
    h = w // 2
    out = []
    for i in range(n):
        lo = min(max(0, i - h), n - w)
        out.append(med(y[lo : lo + w]))
    return out




def level(s_vals, raw_vals, which):
    """Robust level of a window (smoothed and raw log-values, in time order).

    Bimodal smoothed windows (two clusters >= 1.6x apart): if the clusters
    are separated in time, a change happened inside the window - take the
    first cluster for the pre window, the last for the end window. If
    interleaved (recurring operating levels), take the upper cluster.
    Unimodal: estimate from raw values - lower quantile for pre (resists
    start-of-series restart transients), median for end."""
    if len(s_vals) < 6:
        return med(s_vals)
    srt = sorted(s_vals)
    best_i, best_gap = -1, 0.0
    for i in range(len(srt) - 1):
        g = srt[i + 1] - srt[i]
        if g > best_gap:
            best_gap, best_i = g, i
    if best_gap >= math.log(1.6):
        cut = (srt[best_i] + srt[best_i + 1]) / 2.0
        lower = [v for v in s_vals if v <= cut]
        upper = [v for v in s_vals if v > cut]
        if len(lower) >= 0.2 * len(s_vals) and len(upper) >= 0.2 * len(s_vals):
            first_upper = next(i for i, v in enumerate(s_vals) if v > cut)
            last_lower = max(i for i, v in enumerate(s_vals) if v <= cut)
            last_upper = max(i for i, v in enumerate(s_vals) if v > cut)
            first_lower = next(i for i, v in enumerate(s_vals) if v <= cut)
            if first_upper > last_lower:  # separated, upper later
                return med(lower) if which == "pre" else med(upper)
            if last_upper < first_lower:  # separated, upper earlier
                return med(lower)
            return med(upper)  # interleaved operating levels
    if which == "pre":
        return quantile(sorted(raw_vals), 0.30)
    return med(raw_vals)


def split_floor(t, y):
    """Return (active_t, active_y) after removing a low inactive cluster."""
    n = len(y)
    if n < 8:
        return t, y
    srt = sorted(y)
    best_i, best_gap = -1, 0.0
    for i in range(1, n - 4):
        g = srt[i + 1] - srt[i]
        if g > best_gap:
            best_gap, best_i = g, i
    if best_i < 1 or best_gap < math.log(2.5):
        return t, y
    low = srt[: best_i + 1]
    high = srt[best_i + 1 :]
    if len(high) < 4:
        return t, y
    if med(low) > med(high) - math.log(4.0):
        return t, y
    thr = (srt[best_i] + srt[best_i + 1]) / 2.0
    # Guard: a clean time-prefix low cluster with long spans on both sides
    # is a big step's pre-change baseline, not a floor.
    low_t = [ti for ti, yi in zip(t, y) if yi <= thr]
    high_t = [ti for ti, yi in zip(t, y) if yi > thr]
    if low_t and high_t and max(low_t) < min(high_t):
        if (len(high_t) >= 15 and high_t[-1] - high_t[0] >= 14.0
                and len(low_t) >= 6 and low_t[-1] - low_t[0] >= 10.0):
            return t, y
    at, ay = [], []
    for ti, yi in zip(t, y):
        if yi > thr:
            at.append(ti)
            ay.append(yi)
    if len(at) < 4:
        return t, y
    return at, ay


def walk_back(s, start, cross, dip_floor):
    """Walk back from index `start` while s stays >= cross (tolerating up
    to 3 consecutive dips that stay >= dip_floor). Returns first index."""
    i = start
    dips = 0
    while i > 0:
        if s[i - 1] >= cross:
            i -= 1
            dips = 0
        elif s[i - 1] >= dip_floor and dips < 3:
            i -= 1
            dips += 1
        else:
            break
    return i



def _prefix(x, y):
    n = len(y)
    px = [0.0] * (n + 1)
    py = [0.0] * (n + 1)
    pxx = [0.0] * (n + 1)
    pxy = [0.0] * (n + 1)
    pyy = [0.0] * (n + 1)
    for i in range(n):
        px[i + 1] = px[i] + x[i]
        py[i + 1] = py[i] + y[i]
        pxx[i + 1] = pxx[i] + x[i] * x[i]
        pxy[i + 1] = pxy[i] + x[i] * y[i]
        pyy[i + 1] = pyy[i] + y[i] * y[i]
    return px, py, pxx, pxy, pyy


def fit_step(x, y):
    """Best linear|const split (pre-trend line, then plateau).
    Returns (k, sse, a1, b1, a2)."""
    n = len(y)
    px, py, pxx, pxy, pyy = _prefix(x, y)

    def seg_lin(a, b):
        m = b - a
        sx = px[b] - px[a]
        sy = py[b] - py[a]
        sxx = pxx[b] - pxx[a] - sx * sx / m
        sxy = pxy[b] - pxy[a] - sx * sy / m
        syy = pyy[b] - pyy[a] - sy * sy / m
        if sxx <= 0:
            return syy, sy / m, 0.0
        slope = sxy / sxx
        return syy - slope * sxy, sy / m - slope * sx / m, slope

    def seg_const(a, b):
        m = b - a
        sy = py[b] - py[a]
        return (pyy[b] - pyy[a]) - sy * sy / m, sy / m

    best_k, best = None, None
    for k in range(5, n - 3):
        v = seg_lin(0, k)[0] + seg_const(k, n)[0]
        if best is None or v < best:
            best, best_k = v, k
    if best_k is None:
        return None, float("inf"), 0.0, 0.0, 0.0
    _, a1, b1 = seg_lin(0, best_k)
    _, a2 = seg_const(best_k, n)
    return best_k, best, a1, b1, a2


def fit_hinge(x, y):
    """Best continuous two-slope hinge y = a + b1*t + b2*max(0, t-tk).
    Returns (k, sse, a, b1, b2) with tk = x[k]."""
    n = len(y)
    px, py, pxx, pxy, pyy = _prefix(x, y)
    Sx, Sy, Sxx, Sxy, Syy = px[n], py[n], pxx[n], pxy[n], pyy[n]

    def eval_k(k):
        tk = x[k]
        m = n - k
        St = px[n] - px[k]
        Stt = pxx[n] - pxx[k]
        Sty = pxy[n] - pxy[k]
        Sy2 = py[n] - py[k]
        Su = St - m * tk
        Suu = Stt - 2 * tk * St + m * tk * tk
        Suy = Sty - tk * Sy2
        Sut = Stt - tk * St
        # normal equations for [1, t, u]
        A = [[n, Sx, Su], [Sx, Sxx, Sut], [Su, Sut, Suu]]
        b = [Sy, Sxy, Suy]
        # Gaussian elimination 3x3
        M = [row[:] + [b[i]] for i, row in enumerate(A)]
        for c in range(3):
            p = max(range(c, 3), key=lambda r: abs(M[r][c]))
            if abs(M[p][c]) < 1e-12:
                return None
            M[c], M[p] = M[p], M[c]
            for r in range(c + 1, 3):
                f = M[r][c] / M[c][c]
                for cc in range(c, 4):
                    M[r][cc] -= f * M[c][cc]
        beta = [0.0] * 3
        for c in (2, 1, 0):
            beta[c] = (M[c][3] - sum(M[c][j] * beta[j] for j in range(c + 1, 3))) / M[c][c]
        sse = Syy - sum(beta[i] * b[i] for i in range(3))
        return max(sse, 0.0), beta

    step_c = max(1, n // 1500)
    best_k, best = None, None
    for k in range(5, n - 4, step_c):
        r = eval_k(k)
        if r and (best is None or r[0] < best[0]):
            best, best_k = r, k
    if best_k is None:
        return None, float("inf"), 0.0, 0.0, 0.0
    if step_c > 1:
        for k in range(max(5, best_k - step_c), min(n - 4, best_k + step_c)):
            r = eval_k(k)
            if r and r[0] < best[0]:
                best, best_k = r, k
    # The knot is weakly identified and biased early; take the latest knot
    # in the contiguous region within 10% of the minimum SSE (capped).
    min_sse = best[0]
    k = best_k
    cap = min(n - 5, best_k + max(4, n // 4))
    while k + 1 <= cap:
        r = eval_k(k + 1)
        if r and r[0] <= 1.10 * min_sse:
            k += 1
            best = r
        else:
            break
    best_k = k
    sse, beta = best
    return best_k, sse, beta[0], beta[1], beta[2]


def rule_c(at, ay, s, thr):
    """True if a clear departure is confined to the last 2-5 active readings
    and the rule-C time condition holds (and no exclusion applies)."""
    n = len(at)
    if n < 8:
        return False
    base = level(s[: max(4, n - 5)], ay[: max(4, n - 5)], "pre")
    k = 0
    for i in range(n - 1, -1, -1):
        if ay[i] > base + thr:
            k += 1
        else:
            break
    if k < 2 or k > 5:
        return False
    first_elev = n - k
    if first_elev < 4:
        return False
    pre_base = level(s[max(0, first_elev - 10) : first_elev], ay[max(0, first_elev - 10) : first_elev], "pre")
    if med(ay[first_elev:]) <= pre_base + thr:
        return False
    tail_med = med(ay[first_elev:])
    run = 0
    for x in s[:first_elev]:
        if x >= tail_med - thr:
            run += 1
            if run >= 3:
                return False
        else:
            run = 0
    gap_before = at[first_elev] - at[first_elev - 1]
    if gap_before >= 5.0 and ay[-1] < ay[first_elev] - 0.5 * thr:
        return False
    mid = (at[first_elev - 1] + at[first_elev]) / 2.0
    return (at[-1] - mid) < 7.0


def _confirmed(at, oi):
    """Confirmed-change sanity (small slack for onset estimation error)."""
    n = len(at)
    return (oi >= 5 and at[oi - 1] - at[0] >= 8.0
            and n - oi >= 7 and at[-1] - at[oi] >= 12.0)


def classify(t, v):
    y = [math.log(x) for x in v]
    at, ay = split_floor(t, y)
    n = len(at)
    if n < 15:  # rule A
        return "insufficient_data", None
    span = at[-1] - at[0]
    if span < 14.0:  # rule B
        return "insufficient_data", None

    w = 9 if n >= 25 else 5
    s = rolling_median(ay, w)
    resid = sorted(abs(a - b) for a, b in zip(ay, s))
    sigma = max(0.005, quantile(resid, 0.25) / 0.318)
    thr = min(0.30, max(0.14, 2.5 * sigma))

    q = 0.35 * span
    pre_idx = [i for i in range(n) if at[i] <= at[0] + q]
    end_idx = [i for i in range(n) if at[i] >= at[-1] - q]
    if len(pre_idx) < 3:
        pre_idx = list(range(min(5, n)))
    if len(end_idx) < 3:
        end_idx = list(range(max(0, n - 5), n))
    pre_level = level([s[i] for i in pre_idx], [ay[i] for i in pre_idx], "pre")
    end_level = level([s[i] for i in end_idx], [ay[i] for i in end_idx], "end")
    peak_level = max(s)
    d_end = end_level - pre_level
    d_peak = peak_level - pre_level

    if d_peak < thr:
        if rule_c(at, ay, s, thr):
            return "insufficient_data", None
        return "no_change", None

    # rule C takes precedence over a weak detected change (a genuine
    # earlier confirmed change produces a much larger departure)
    if d_peak < 2.5 * thr and rule_c(at, ay, s, thr):
        return "insufficient_data", None

    is_spike = d_end < 0.55 * d_peak
    if is_spike:
        cross = pre_level + max(0.5 * thr, 0.3 * d_peak)
        pi = max(range(n), key=lambda i: s[i])
        oi = walk_back(s, pi, cross, pre_level + 0.2 * thr)
        if oi <= 0:
            return "no_change", None
        onset_t = (at[oi - 1] + at[oi]) / 2.0
        if not _confirmed(at, oi):
            if rule_c(at, ay, s, thr):
                return "insufficient_data", None
            return "no_change", None
        return "spike_recovery", onset_t

    # persistent change: step (linear|const) vs rise (two-slope hinge).
    # Label by the end-slope test: a rise is still rising at the end, a
    # step has plateaued. Onset from the hinge knot (rise) or the step
    # split refined back along a ramp (step).
    ks, sse_s, a1, b1, a2 = fit_step(at, s)
    kh, sse_h, ha, hb1, hb2 = fit_hinge(at, s)
    if ks is None and kh is None:
        return "no_change", None
    anchor = kh if (kh is not None and sse_h < sse_s) else ks
    if anchor is None:
        anchor = kh
    # slope of s over the last half (by time) of the post-anchor stretch
    t_anchor = at[anchor]
    win = [i for i in range(anchor, n) if at[i] >= t_anchor + 0.5 * (at[-1] - t_anchor)]
    is_rise = False
    if len(win) >= 4:
        m = len(win)
        mx = sum(at[i] for i in win) / m
        my = sum(s[i] for i in win) / m
        sxx = sum((at[i] - mx) ** 2 for i in win)
        if sxx > 0:
            slope = sum((at[i] - mx) * (s[i] - my) for i in win) / sxx
            is_rise = slope * (at[win[-1]] - at[win[0]]) > max(0.08, 1.5 * sigma)
    if not is_rise and len(win) >= 4 and anchor == ks:
        # level test: late level vs level just after the anchor (only when
        # anchored at the step split, which sits inside a rise)
        post_span_t = at[-1] - t_anchor
        mid_idx = [i for i in range(anchor, n) if at[i] <= t_anchor + 0.35 * post_span_t]
        late_idx = [i for i in range(anchor, n) if at[i] >= at[-1] - 0.25 * post_span_t]
        if len(mid_idx) >= 2 and len(late_idx) >= 2:
            if level([s[i] for i in late_idx], [ay[i] for i in late_idx], "end") - level([s[i] for i in mid_idx], [ay[i] for i in mid_idx], "end") > max(0.12, 2.0 * sigma):
                is_rise = True
    if is_rise and kh is not None:
        oi = kh
        onset_t = (at[kh - 1] + at[kh]) / 2.0 if kh > 0 else at[kh]
        label = "sustained_rise"
    elif ks is not None:
        oi = ks
        # walk back along a ramp: s still decreasing backward and above baseline
        while oi > 0 and s[oi - 1] < s[oi] - 0.01 and s[oi - 1] > pre_level + 0.1 * d_end:
            oi -= 1
        onset_t = (at[oi - 1] + at[oi]) / 2.0 if oi > 0 else at[0]
        label = "step_stable"
    else:
        oi = kh
        onset_t = (at[kh - 1] + at[kh]) / 2.0 if kh > 0 else at[kh]
        label = "sustained_rise"
    if oi <= 0:
        return "no_change", None
    if not _confirmed(at, oi):
        if rule_c(at, ay, s, thr):
            return "insufficient_data", None
        return "no_change", None
    return label, onset_t


def solve_case(data):
    t = [float(x) for x in data["timestamps"]]
    v = [float(x) for x in data["values"]]
    # Defensive: drop pairs with non-finite or non-positive values so a stray
    # bad reading can never crash the log-space analysis.
    pairs = [(a, b) for a, b in zip(t, v) if math.isfinite(a) and math.isfinite(b) and b > 0]
    pairs.sort(key=lambda p: p[0])  # tolerate out-of-order readings
    if len(pairs) < 4:
        return {"label": "insufficient_data", "onset_time": None}
    t = [a for a, _ in pairs]
    v = [b for _, b in pairs]
    label, onset = classify(t, v)
    if onset is not None:
        onset = min(max(onset, t[0]), t[-1])
        onset = round(onset, 4)
    return {"label": label, "onset_time": onset}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    for name in names:
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
            data = json.loads(f.read().strip())
        ans = solve_case(data)
        out_name = name[: -len(".in")] + ".out"
        with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as f:
            f.write(json.dumps(ans, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
