"""Undervisited Radar: rank the next Roblox breakout.

Entry for make.fun competition
``u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4``.

Python 3.13, standard library only, offline, deterministic.

Input
-----
Every file ``<id>.in`` in ``MAKEFUN_INPUT_DIR`` (default ``/input``) holds one
snapshot: ``{"snapshot_date": ..., "games": [...]}``.  Each game carries
``id``, ``name``, ``creator``, ``visits`` (total visits), ``favorites``,
``avg_session_min``, ``days_since_release`` and ``daily_visits`` (14
integers, oldest first).  The brief's example is shorter (7 daily counts,
no creator) and is handled the same way.

Output
------
For every case, one file ``<id>.out`` in ``MAKEFUN_OUTPUT_DIR`` (default
``/output``) with a single JSON line::

    {"ranked": ["g123", "g45", ...]}

at most 10 ids, each an eligible game (``visits`` under 25,000), likeliest
breakout first.  An empty list is a valid answer and is the right one when
the week looks like a no-breakout week.

Model
-----
A logistic regression fitted on the kit's 12 public practice snapshots
(2,325 eligible games, 68 breakouts, leave-one-case-out mean DCG 0.60,
8 of 12 cases at or above the 0.4 bar; in-sample mean 0.62).  Per game:

* log-linear fit of ``log(daily + 1)`` over the non-zero days: slope ``s``,
  fitted level ``L`` at the last day, and the fit's R-squared.  A steady
  exponential climb (high slope *and* high R-squared) is the core signal;
  a raw slope alone is mostly spike noise, so the model leans on
  slope-times-smoothness and on the projected total times smoothness.
* spike check: the last day against the fitted level.  A game carried by
  one huge day (flat for two weeks, then 10,000 visits on the last day)
  has a fitted level far below its last day and is discounted.
* new launches (3 or fewer non-zero days): the slope is unidentifiable,
  so the model uses the launch level together with the quality signals
  (favorites share, session length) and whether the launch days are
  monotone increasing.
* quality: favorites share and average session length, the staying-power
  signals the rules name; age and the headroom still needed
  (``(100000 - visits) / 30`` per day against the recent level).

Week type
---------
The median log-slope of the snapshot's established games separates the
kinds of week cleanly in the practice set (viral about +0.03, quiet about
-0.005, no-breakout about -0.016), so the pick policy adapts to it:

* no-breakout-like (median slope <= -0.012): pick at most 3, only when
  the breakout probability is above 0.45 -- usually an empty list;
* quiet / normal (median slope <= 0.02): pick at most 6, probability
  above 0.15 -- short lists, because with only 2-4 breakouts a long list
  dilutes the score badly;
* viral (median slope above 0.02): pick at most 10, probability above
  0.20 -- there are 11-18 breakouts, so a full list pays.

Two runs over the same inputs write the same bytes: no randomness, no
wall-clock or environment dependence, files processed in name order.
"""

from __future__ import annotations

import json
import math
import os
import statistics
from typing import Any, Iterator

#: Directory holding the ``<id>.in`` case files.
INPUT_DIR = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
#: Directory the ``<id>.out`` answer files are written to.
OUTPUT_DIR = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")

#: A game is eligible when its total visits are under this.
ELIGIBLE_UNDER = 25000
#: A game breaks out when its visits reach this within 30 days.
BREAKOUT_AT = 100000
#: Days of future visits a breakout has to accumulate.
HORIZON_DAYS = 30
#: Most ids the answer may hold.
MAX_PICKS = 10

#: Feature means from the fit on the 12 practice snapshots.
MU = [0.09387857857475747, 0.02035851397543612, 0.017902181905306257,
      0.01044212847861534, 0.4164126343897105, -0.025973161589518488,
      0.052467210006016916, 0.6949354838709673, 3.5727746340272803,
      0.8522580645161282, 3.7252487049715226, 0.004137804346483837,
      0.8060290587825609, 0.008099138216495312, 0.09548387096774194,
      0.10654616461721401, 0.02924731182795699, -0.001318404070913884,
      -2.0259056547239553, -0.6838197298221198]
#: Feature standard deviations from the same fit.
SD = [1.4968322833557517, 0.08766224558230143, 0.07559119512080616,
      0.05988964506044765, 0.309760677750021, 0.4141944958973549,
      0.02984697592663667, 0.38740678636009845, 1.5817431165028097,
      0.2876971391497669, 1.8766970312735982, 0.018252643854192608,
      0.13149902198839392, 0.017151760682543357, 0.29388212252623386,
      0.4635875500028391, 0.1684989819428971, 0.05547389777676835,
      1.6136189004449537, 0.8951183255786614]
#: Logistic weights (last entry is the intercept).
W = [0.32339008457974006, -0.21757469977584684, -0.14953448856459392,
     0.5282854919742437, 0.3728479254649915, 0.020842184269548026,
     0.371008666575258, 0.2211957512101398, -0.33304229314491884,
     -0.021256424728203365, 0.01855198773021294, 0.5361485563546576,
     -0.02259356333803288, -0.21099030814077707, 0.015812896113828304,
     0.01930233602185075, -0.027660751723202617, 0.028218736259819483,
     0.07523233235061708, 0.9382510728914335, -4.454249425670677]

#: Median established-game slope at or below which a week reads as
#: no-breakout-like.
NO_BREAKOUT_MED_SLOPE = -0.012
#: Median slope at or below which a week reads as quiet / normal.
VIRAL_MED_SLOPE = 0.02


def load_cases(input_dir: str) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield ``(case_id, case_dict)`` for every ``.in`` file, in name order."""
    for filename in sorted(os.listdir(input_dir)):
        if not filename.endswith(".in"):
            continue
        case_id = filename[: -len(".in")]
        with open(os.path.join(input_dir, filename), encoding="utf-8") as handle:
            yield case_id, json.load(handle)


def log_fit(values: list[float]) -> tuple[float, float, float]:
    """Slope, intercept and R-squared of the log-linear fit of ``values``.

    ``values`` are ``log(daily + 1)`` over the non-zero days, in order.
    With fewer than two points there is no slope to fit.
    """
    n = len(values)
    if n < 2:
        return 0.0, (values[0] if values else 0.0), 0.5
    xs = list(range(n))
    mx = sum(xs) / n
    my = sum(values) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0, my, 0.5
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, values)) / den
    intercept = my - slope * mx
    ss_res = sum((y - (slope * x + intercept)) ** 2 for x, y in zip(xs, values))
    ss_tot = sum((y - my) ** 2 for y in values)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.5
    return slope, intercept, r2


def project_total(visits: int, level: float, slope: float) -> float:
    """Projected visits after 30 days at the fitted level and growth.

    Growth is clipped to a plausible band and decays 2% a day, so a
    two-day launch spike cannot project millions of visits.
    """
    growth = min(0.25, max(0.0, slope))
    total = 0.0
    current = level
    for t in range(HORIZON_DAYS):
        total += current
        if growth > 0:
            current *= 1.0 + growth * (0.98 ** t)
        else:
            current *= 1.0 + growth
        if current < 0:
            current = 0.0
    return visits + total


def game_features(game: dict[str, Any], med_slope: float,
                  med_level: float) -> list[float]:
    """The 20 model features for one eligible game."""
    visits = int(game.get("visits", 0))
    daily = game.get("daily_visits") or []
    nonzero = [float(v) for v in daily if isinstance(v, (int, float)) and v > 0]
    log_nz = [math.log(v + 1.0) for v in nonzero]
    slope, intercept, r2 = log_fit(log_nz)
    n_nz = len(nonzero)
    level = math.exp(slope * (n_nz - 1) + intercept) if n_nz else 1.0
    slope_c = min(0.4, max(-0.1, slope))
    shrink = min(1.0, n_nz / 7.0)
    r2_adj = r2 if n_nz >= 5 else 0.5
    last = nonzero[-1] if nonzero else 0.0
    mean_nz = sum(nonzero) / n_nz if n_nz else 0.0
    spike = math.log(max(1.0, last) / max(1.0, level)) if level > 0 else 0.0
    med5 = statistics.median(daily[-5:]) if daily else 0.0
    need = (BREAKOUT_AT - visits) / HORIZON_DAYS / max(1.0, med5)
    increasing = 1.0 if (n_nz >= 2 and all(
        nonzero[j + 1] >= nonzero[j] for j in range(n_nz - 1))) else 0.0
    log_proj = math.log(max(1.0, project_total(visits, level, slope)))
    fav = float(game.get("favorites", 0)) / max(1, visits)
    sess = float(game.get("avg_session_min", 0.0))
    age = max(1, int(game.get("days_since_release", 1)))
    return [
        math.log(level + 1.0) - med_level,          # 0 relative fitted level
        slope_c,                                     # 1 slope
        slope_c * shrink,                            # 2 slope, shrunk by history
        slope_c * r2_adj,                            # 3 slope x smoothness
        r2_adj,                                      # 4 smoothness
        spike,                                       # 5 last day vs fitted level
        fav,                                         # 6 favorites share
        sess / 20.0,                                 # 7 session length
        math.log(age),                               # 8 age
        n_nz / 14.0,                                 # 9 history length
        math.log(need),                              # 10 headroom still needed
        med_slope,                                   # 11 week median slope
        math.log(visits + 1.0) / 10.0,               # 12 size
        slope_c * slope_c,                           # 13 slope squared
        1.0 if n_nz <= 3 else 0.0,                   # 14 is a new launch
        (math.log(max(1.0, last) + 1.0) - med_level
         if n_nz <= 3 else 0.0),                     # 15 launch level
        increasing,                                  # 16 launch days increasing
        (math.log(max(1.0, last) / max(1.0, mean_nz))
         if n_nz <= 4 else 0.0),                     # 17 last vs mean (new)
        log_proj - 11.5,                             # 18 log projected total
        (log_proj - 11.5) * r2_adj,                  # 19 projection x smoothness
    ]


def breakout_probability(features: list[float]) -> float:
    """Logistic probability from the fitted weights."""
    z = W[-1]
    for feat, mu, sd, w in zip(features, MU, SD, W):
        z += w * (feat - mu) / sd
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def rank_case(case: dict[str, Any]) -> list[str]:
    """Ranked shortlist of eligible game ids for one snapshot."""
    games = case.get("games") or []
    eligible = []
    for game in games:
        if not isinstance(game, dict):
            continue
        gid = game.get("id")
        daily = game.get("daily_visits")
        if not isinstance(gid, str) or not isinstance(daily, list):
            continue
        try:
            visits = int(game.get("visits", 0))
        except (TypeError, ValueError):
            continue
        if visits < ELIGIBLE_UNDER:
            eligible.append(game)
    if not eligible:
        return []

    # Week-level baselines over the established games (7+ non-zero days).
    slopes: list[float] = []
    levels: list[float] = []
    for game in eligible:
        daily = game.get("daily_visits") or []
        nonzero = [float(v) for v in daily
                   if isinstance(v, (int, float)) and v > 0]
        log_nz = [math.log(v + 1.0) for v in nonzero]
        slope, intercept, _r2 = log_fit(log_nz)
        level = (math.exp(slope * (len(nonzero) - 1) + intercept)
                 if nonzero else 1.0)
        if len(nonzero) >= 7:
            slopes.append(slope)
            levels.append(math.log(level + 1.0))
    med_slope = statistics.median(slopes) if slopes else 0.0
    med_level = statistics.median(levels) if levels else 0.0

    scored: list[tuple[float, str]] = []
    for game in eligible:
        feats = game_features(game, med_slope, med_level)
        scored.append((breakout_probability(feats), game["id"]))
    # Highest probability first; id breaks ties so the order is stable.
    scored.sort(key=lambda item: (-item[0], item[1]))

    if med_slope <= NO_BREAKOUT_MED_SLOPE:
        limit, threshold = 3, 0.45
    elif med_slope <= VIRAL_MED_SLOPE:
        limit, threshold = 6, 0.15
    else:
        limit, threshold = MAX_PICKS, 0.20
    return [gid for prob, gid in scored[:limit] if prob > threshold]


def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for case_id, case in load_cases(INPUT_DIR):
        ranked = rank_case(case)
        out_path = os.path.join(OUTPUT_DIR, case_id + ".out")
        with open(out_path, "w", encoding="utf-8") as handle:
            handle.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
