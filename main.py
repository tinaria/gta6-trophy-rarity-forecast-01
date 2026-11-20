#!/usr/bin/env python3
"""GTA VI trophy rarity forecaster (make.fun gta6-trophy-rarity-forecast-01).

Forecasts, for every trophy of Grand Theft Auto VI on PlayStation 5, its earn
rate on Exophase at the case's target, as five quantiles (5/25/50/75/95%),
scored by pinball loss on the logit scale.

Model (all fitted from the case file alone; no network, no clock, no randomness):
  rate_i(t) = E_i(t) / N(t), earners over players tracked. The two are fitted
  separately and divided, because Exophase's page is a snapshot of its last
  refresh, and between refreshes the page is frozen while the player base
  keeps growing: a refresh mostly DILUTES the rates (newly tracked players
  hold far fewer trophies than the early syncers), while the earners of a
  trophy grow as players progress and as new syncers arrive already holding it.

  1. Reads are collapsed into refresh snapshots: consecutive reads with
     identical players-tracked and identical rates are one snapshot.
  2. Players tracked N(t): N = N0 + A * tau^beta, tau = hours since release,
     fitted in log-log over the snapshots (N0 = the first snapshot's count,
     the pre-release cohort). The slope is damped 15% for the extrapolation.
     With no refresh seen yet and a target inside launch day, a launch-ramp
     prior applies: the house's own recording shows 638 -> 3,868 players
     tracked between release and 04:30Z on launch night, a 6.06x jump, so the
     forecast expects that jump instead of assuming the flat page persists.
  3. Earners E_i(t): over each refresh jump, dE = a_i * dN + b_i * N * dt:
     a_i is the share of newly tracked players who already hold the trophy
     (arrival), b_i the per-player-per-hour earn rate among players already
     tracked (progression). Both are fitted per trophy by least squares over
     the jumps, shrunk toward priors (a_i -> 0.07 * current rate, b_i -> 0)
     when jumps are few; the 0.07 comes from the documented 04:30Z refresh,
     whose totals (943 -> 4,276 trophies earned over 638 -> 3,868 players)
     imply new syncers held a non-first trophy at about 7% of the current
     rate, while the trophy at 100% stayed at 100% (a_i = 1 there).
  4. Spreads on the logit scale widen with the horizon like a random walk
     (0.45 * sqrt(days)) on top of a 0.30 refresh-noise floor, plus the
     per-trophy fit residual. Tier caps bound runaway extrapolation
     (platinum and the 100%-completion gold stay near zero; story bronze
     caps at 80%, other bronze at 50%, gold/silver at 25%).

Every output is deterministic: same input bytes give the same output bytes.
On any unexpected input the program still writes a valid fallback forecast
(persistence with the house baseline's spread) instead of crashing, because
an invalid case forfeits the prize outright.
"""

import json
import math
import os
import sys
from datetime import datetime, timezone

Z_TAU = (-1.6448536269514722, -0.6744897501960817, 0.0,
         0.6744897501960817, 1.6448536269514722)

# --- small numeric helpers -------------------------------------------------

def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def logit_pct(rate):
    """logit of a percent rate, clamped to [0.01, 99.99] like the scorer."""
    p = clamp(rate, 0.01, 99.99) / 100.0
    return math.log(p / (1.0 - p))


def inv_logit_pct(x):
    """Inverse logit, returned as a percent in [0.01, 99.99]."""
    if x >= 0:
        p = 1.0 / (1.0 + math.exp(-x)) if x < 700 else 1.0
    else:
        e = math.exp(x) if x > -700 else 0.0
        p = e / (1.0 + e)
    return clamp(p * 100.0, 0.01, 99.99)


def parse_time(value, default=None):
    """Parse an ISO-8601 UTC timestamp; return default on failure."""
    if not isinstance(value, str):
        return default
    try:
        text = value.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except (ValueError, TypeError):
        return default


def round4(x):
    """Round to 4 decimals, half up, as a plain float."""
    return math.floor(x * 10000.0 + 0.5) / 10000.0


# --- case structure ---------------------------------------------------------

def build_snapshots(case):
    """Collapse the history into refresh snapshots.

    Consecutive reads with identical players-tracked and identical rates are
    one Exophase refresh; a snapshot is the first read of such a plateau.
    Returns a list of dicts: {time, players, rates} oldest first.
    """
    snapshots = []
    prev_key = None
    for read in case.get("history") or []:
        try:
            players = read.get("players_tracked")
            rates = read.get("rates")
            if players is None or rates is None:
                continue
            key = (players, tuple(rates))
            if key == prev_key:
                snapshots[-1]["t_last"] = read.get("slot") or read.get("at")
                continue
            when = parse_time(read.get("slot")) or parse_time(read.get("at"))
            if when is None:
                continue
            snapshots.append({"time": when, "t_last": when,
                              "players": float(players),
                              "rates": list(rates)})
            prev_key = key
        except (TypeError, AttributeError, ValueError):
            continue
    return snapshots


def fit_line(xs, ys):
    """Least-squares y = a + b*x. Returns (a, b) or None when degenerate."""
    n = len(xs)
    if n < 2:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 1e-12:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx
    return (my - b * mx, b)


# --- players-tracked model --------------------------------------------------

def forecast_players(snapshots, release, target_time):
    """Forecast players tracked at the target from the snapshots."""
    if not snapshots:
        return 1000.0
    n_last = snapshots[-1]["players"]
    tau_last = max((snapshots[-1]["time"] - release).total_seconds() / 3600.0, 0.25)
    tau_target = max((target_time - release).total_seconds() / 3600.0, tau_last)
    n_first = snapshots[0]["players"]

    # Data-driven power law: N = N0 + A * tau^beta, fitted in log-log over
    # snapshots where the tracked count has actually grown.
    pts_x, pts_y = [], []
    for snap in snapshots:
        tau = max((snap["time"] - release).total_seconds() / 3600.0, 0.25)
        grown = snap["players"] - n_first
        if grown > 0 and tau > 0.5:
            pts_x.append(math.log(tau))
            pts_y.append(math.log(grown))
    fit = fit_line(pts_x, pts_y) if len(pts_x) >= 3 else None
    if fit is not None:
        _a, beta = fit
        beta = clamp(beta, 0.1, 3.0)
        # Damp the slope 15%: launch syncing decelerates as the week goes on.
        grown_last = max(n_last - n_first, 1.0)
        pred = n_first + grown_last * (tau_target / tau_last) ** (beta * 0.85)
        return clamp(pred, n_last, n_last * 25.0)

    distinct_n = len({s["players"] for s in snapshots})
    if distinct_n <= 1 and tau_target <= 6.0:
        # No refresh seen yet and the target is inside launch day: the
        # launch-ramp prior. The house's recording shows 638 -> 3,868
        # players tracked between release and 04:30Z launch night (6.06x),
        # so expect that jump rather than the flat page persisting.
        factor = 6.06 * math.sqrt(max(tau_target, 0.5) / 4.5)
        return clamp(n_last * factor, n_last, n_last * 7.5)

    # Thin data: gentle power-law growth, capped.
    return clamp(n_last * (tau_target / tau_last) ** 0.7, n_last, n_last * 20.0)


# --- per-trophy earners model ----------------------------------------------

def fit_arrival_progression(jumps):
    """Fit dE = a*dN + b*N_prev*dt over the refresh jumps.

    jumps: list of (dN, N_prev, dt_hours, dE). Returns (a, b, resid_sd).
    Solves the 2x2 normal equations; falls back to (None, None, 0).
    """
    if len(jumps) < 2:
        return (None, None, 0.0)
    s11 = sum(j[0] ** 2 for j in jumps)
    s12 = sum(j[0] * j[1] * j[2] for j in jumps)
    s22 = sum((j[1] * j[2]) ** 2 for j in jumps)
    t1 = sum(j[0] * j[3] for j in jumps)
    t2 = sum(j[1] * j[2] * j[3] for j in jumps)
    # Small ridge: dN and N*dt grow together over the week, so the split
    # between arrival and progression is ill-conditioned; the ridge keeps
    # the split from swinging on noise (the total growth is what matters).
    s11 += 0.05 * s11
    s22 += 0.05 * s22
    det = s11 * s22 - s12 * s12
    if abs(det) <= 1e-12:
        return (None, None, 0.0)
    a = (t1 * s22 - t2 * s12) / det
    b = (s11 * t2 - s12 * t1) / det
    resid = []
    for d_n, n_prev, dt_h, d_e in jumps:
        resid.append(d_e - (a * d_n + b * n_prev * dt_h))
    sd = math.sqrt(sum(r * r for r in resid) / len(resid)) if resid else 0.0
    return (a, b, sd)


def tier_cap(trophy):
    """Generous ceiling (percent) bounding runaway extrapolation."""
    tid = trophy.get("id")
    if tid in (1, 14):  # platinum, and the 100%-completion gold
        return 0.1
    tier = trophy.get("tier")
    if tier in ("gold", "silver"):
        return 25.0
    if trophy.get("secret"):
        return 80.0
    return 50.0


def forecast_trophy(trophy, idx, snapshots, n_target, target_time,
                    horizon_days):
    """Forecast one trophy's five quantiles (percent, non-decreasing)."""
    rates_last = snapshots[-1]["rates"][idx] if snapshots else None
    r_last = rates_last if isinstance(rates_last, (int, float)) else None
    if r_last is None:
        r_last = 1.0
    r_last = clamp(float(r_last), 0.0, 100.0)
    n_last = snapshots[-1]["players"] if snapshots else 1000.0
    e_last = r_last * n_last / 100.0

    # Prior for the arrival share: new syncers hold a non-first trophy at
    # about 7% of its current rate (from the documented 04:30Z refresh
    # totals); a trophy at 100% stays at 100% (a_i = 1).
    a_prior = 1.0 if r_last >= 99.9 else 0.07 * r_last / 100.0

    # Per-trophy jumps: (dN, N_prev, dt_hours, dE).
    jumps = []
    for k in range(1, len(snapshots)):
        prev, cur = snapshots[k - 1], snapshots[k]
        d_n = cur["players"] - prev["players"]
        if d_n <= 0:
            continue
        r_prev = prev["rates"][idx]
        r_cur = cur["rates"][idx]
        if not isinstance(r_prev, (int, float)):
            continue
        if not isinstance(r_cur, (int, float)):
            continue
        dt_h = max((cur["time"] - prev["time"]).total_seconds() / 3600.0, 0.0)
        d_e = r_cur * cur["players"] / 100.0 - r_prev * prev["players"] / 100.0
        jumps.append((d_n, prev["players"], dt_h, d_e))

    a_hat, b_hat, resid_sd = fit_arrival_progression(jumps)
    if a_hat is None:
        a_fit, b_fit = a_prior, 0.0
        sigma_fit = 0.0
    else:
        # Shrink toward the priors: the more jumps, the more we trust the fit.
        w = 0.5 if len(jumps) >= 3 else 0.25
        a_fit = w * a_hat + (1.0 - w) * a_prior
        b_fit = w * b_hat
        sigma_fit = clamp(resid_sd / max(e_last, 1.0), 0.0, 0.8)
    a_fit = clamp(a_fit, 0.0, 1.0)
    b_fit = clamp(b_fit, 0.0, 0.02)  # 2% of tracked players per hour is
    # already extreme; higher values come from noise in the jump split.

    dt_target_h = 0.0
    if snapshots:
        dt_target_h = max(
            (target_time - snapshots[-1]["time"]).total_seconds() / 3600.0, 0.0)
    n_avg = 0.5 * (n_last + n_target)
    e_target = e_last + a_fit * (n_target - n_last) + b_fit * n_avg * dt_target_h
    e_target = clamp(e_target, 0.0, n_target)
    # The cap bounds runaway growth, but must never push the median below
    # the trophy's last rate: a trophy already at (near) 100% stays there.
    cap = max(tier_cap(trophy), min(r_last, 99.99))
    r_med = clamp(100.0 * e_target / n_target, 0.01, cap)

    # Logit spread: refresh-noise floor + random-walk growth with horizon
    # + the per-trophy fit residual.
    sigma = math.sqrt(0.30 ** 2 + (0.45 * math.sqrt(horizon_days)) ** 2
                      + sigma_fit ** 2)

    if r_med <= 0.02:
        # Near the floor: the scorer clamps the truth to 0.01 too, so keep
        # the band tight and low instead of a symmetric logit band.
        q = [0.01, 0.01, round4(r_med),
             round4(min(0.05, r_med * 2.5)),
             round4(min(0.12, r_med * 6.0))]
    else:
        centre = logit_pct(r_med)
        q = [round4(inv_logit_pct(centre + z * sigma)) for z in Z_TAU]
    # Enforce non-decreasing after rounding.
    out = []
    running = 0.0
    for value in q:
        running = max(running, value)
        out.append(running)
    return out


# --- case driver ------------------------------------------------------------

def persistence_fallback(case):
    """House-baseline-style fallback: last rates, random-walk spread."""
    trophies = case.get("trophies") or []
    horizon_days = max(float(case.get("horizon_minutes") or 0) / 1440.0, 0.0)
    sigma = 0.5 * math.sqrt(horizon_days)
    last_rates = None
    for read in reversed(case.get("history") or []):
        if read.get("rates"):
            last_rates = read["rates"]
            break
    rows = []
    for i, trophy in enumerate(trophies):
        r = 1.0
        if last_rates and i < len(last_rates) \
                and isinstance(last_rates[i], (int, float)):
            r = clamp(float(last_rates[i]), 0.01, 99.99)
        centre = logit_pct(r)
        q = [round4(inv_logit_pct(centre + z * sigma)) for z in Z_TAU]
        out, running = [], 0.0
        for value in q:
            running = max(running, value)
            out.append(running)
        rows.append({"id": trophy.get("id", i + 1), "q": out})
    return {"trophies": rows}


def forecast_case(case):
    """Forecast one case dict -> output dict (never raises)."""
    try:
        trophies = case.get("trophies") or []
        history = case.get("history") or []
        if not trophies:
            return {"trophies": []}
        target_time = parse_time(case.get("target")) \
            or parse_time(case.get("at"))
        if target_time is None:
            return persistence_fallback(case)

        release_text = (case.get("game") or {}).get("release_date")
        release = None
        if isinstance(release_text, str):
            release = parse_time(release_text + "T00:00:00Z") \
                if len(release_text) == 10 else parse_time(release_text)
        if release is None:
            if history:
                first = parse_time(history[0].get("slot")) \
                    or parse_time(history[0].get("at"))
                release = first if first is not None else target_time
            else:
                release = target_time
        horizon_days = max(float(case.get("horizon_minutes") or 0) / 1440.0,
                           0.0)

        snapshots = build_snapshots(case)
        if not snapshots:
            return persistence_fallback(case)
        n_target = forecast_players(snapshots, release, target_time)

        rows = []
        for idx, trophy in enumerate(trophies):
            q = forecast_trophy(trophy, idx, snapshots, n_target,
                                target_time, horizon_days)
            rows.append({"id": trophy.get("id", idx + 1), "q": q})
        return {"trophies": rows}
    except Exception:
        try:
            return persistence_fallback(case)
        except Exception:
            return {"trophies": [{"id": t.get("id", i + 1),
                                  "q": [0.01, 0.1, 1.0, 10.0, 50.0]}
                                 for i, t in enumerate(case.get("trophies")
                                                       or [])]}


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    os.makedirs(output_dir, exist_ok=True)
    try:
        names = sorted(n for n in os.listdir(input_dir)
                       if n.endswith(".in"))
    except OSError:
        names = []
    for name in names:
        case_id = name[:-3]
        try:
            with open(os.path.join(input_dir, name), "r",
                      encoding="utf-8") as fh:
                case = json.load(fh)
        except (OSError, ValueError):
            case = {"trophies": [], "history": []}
        result = forecast_case(case)
        text = json.dumps(result, separators=(",", ":"), sort_keys=False)
        with open(os.path.join(output_dir, case_id + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
