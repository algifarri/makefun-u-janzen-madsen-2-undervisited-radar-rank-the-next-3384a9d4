"""Undervisited Radar: rank the games likeliest to break out next.

Entry for the make.fun bounty
``u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4``.

The program reads one snapshot per file from ``MAKEFUN_INPUT_DIR``
(default ``/input``) and writes one ranked shortlist per file to
``MAKEFUN_OUTPUT_DIR`` (default ``/output``).  A snapshot is
``{"snapshot_date": ..., "games": [...]}``; each game carries ``id``,
``name``, ``creator``, ``visits``, ``favorites``, ``avg_session_min``,
``days_since_release`` and ``daily_visits`` (14 integers, oldest first;
the brief's example is shorter, with 7 counts and no creator).

An answer is ``{"ranked": [...]}``: at most 10 ids of eligible games
(under 25,000 total visits), likeliest breakout first, or an empty list
when the week reads as one where nothing will break out.

Approach
--------
Every eligible game is scored by a logistic regression fitted on the
kit's 12 public practice snapshots (2,325 eligible games, 68
breakouts).  The regression sees 20 features per game: the slope,
fitted level and R-squared of a log-linear fit of ``log(daily + 1)``
over the non-zero days; how the last day compares with the fitted
level (a one-day spike is discounted); launch shape for games with
three or fewer non-zero days; favorites share and session length as
staying-power signals; age, headroom to 100,000 visits, and a 30-day
projection of total visits.  A steady exponential climb -- slope *and*
smoothness together -- is the core signal; a raw slope on its own is
mostly spike noise.

How many games to name depends on the kind of week, read off the
median log-slope of the snapshot's established games (viral weeks sit
near +0.03, quiet weeks near -0.005, no-breakout weeks near -0.016 in
the practice set): a no-breakout-like week names at most 3 games and
only at high probability (usually none), a quiet or normal week at
most 6, a viral week at most 10.

The program is Python 3.13, standard library only, offline and fully
deterministic: no randomness, no clock, no environment dependence
beyond the two directory variables, and files are handled in name
order, so two runs over the same inputs write identical bytes.
"""

from __future__ import annotations

import json
import math
import os
import statistics
from typing import Any, Iterator, NamedTuple


#: Directory holding the ``<id>.in`` case files.
INPUT_DIR = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
#: Directory the ``<id>.out`` answer files are written to.
OUTPUT_DIR = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")

#: A game is eligible when its total visits are under this.
VISIT_CAP = 25_000
#: A game breaks out when its visits reach this within the forecast.
BREAKOUT_VISITS = 100_000
#: Days of future visits a breakout has to accumulate.
FORECAST_DAYS = 30
#: Most ids the answer may hold.
MAX_RANKED = 10

#: Median established-game slope at or below which a week reads as
#: no-breakout-like.
CALM_CUTOFF = -0.012
#: Median slope at or below which a week reads as quiet / normal.
VIRAL_CUTOFF = 0.02

#: Fitted on the kit's 12 practice snapshots: per-feature means of the
#: 20 regression features, in feature order.
FEATURE_MEANS = (
    0.09387857857475747, 0.02035851397543612, 0.017902181905306257,
    0.01044212847861534, 0.4164126343897105, -0.025973161589518488,
    0.052467210006016916, 0.6949354838709673, 3.5727746340272803,
    0.8522580645161282, 3.7252487049715226, 0.004137804346483837,
    0.8060290587825609, 0.008099138216495312, 0.09548387096774194,
    0.10654616461721401, 0.02924731182795699, -0.001318404070913884,
    -2.0259056547239553, -0.6838197298221198,
)
#: Per-feature standard deviations from the same fit.
FEATURE_SDS = (
    1.4968322833557517, 0.08766224558230143, 0.07559119512080616,
    0.05988964506044765, 0.309760677750021, 0.4141944958973549,
    0.02984697592663667, 0.38740678636009845, 1.5817431165028097,
    0.2876971391497669, 1.8766970312735982, 0.018252643854192608,
    0.13149902198839392, 0.017151760682543357, 0.29388212252623386,
    0.4635875500028391, 0.1684989819428971, 0.05547389777676835,
    1.6136189004449537, 0.8951183255786614,
)
#: Logistic weights for the 20 features; the last entry is the intercept.
FEATURE_WEIGHTS = (
    0.32339008457974006, -0.21757469977584684, -0.14953448856459392,
    0.5282854919742437, 0.3728479254649915, 0.020842184269548026,
    0.371008666575258, 0.2211957512101398, -0.33304229314491884,
    -0.021256424728203365, 0.01855198773021294, 0.5361485563546576,
    -0.02259356333803288, -0.21099030814077707, 0.015812896113828304,
    0.01930233602185075, -0.027660751723202617, 0.028218736259819483,
    0.07523233235061708, 0.9382510728914335, -4.454249425670677,
)


class Trend(NamedTuple):
    """Log-linear trend of one game's daily visits.

    Fitted on ``log(daily + 1)`` over the non-zero days (``days``):
    ``slope`` is the daily growth rate, ``level`` the fitted visits on
    the last observed day, ``r2`` how closely the days follow the line.
    ``count`` is the number of non-zero days, ``last`` the most recent
    daily count, ``mean`` the average non-zero daily count and
    ``recent_median`` the median of the last five raw daily counts.
    """

    slope: float
    intercept: float
    r2: float
    level: float
    count: int
    last: float
    mean: float
    recent_median: float
    days: tuple[float, ...]


class Week(NamedTuple):
    """Snapshot-level baselines: median slope and median fitted level
    over the snapshot's established games (7 or more non-zero days)."""

    slope: float
    level: float


def _straight_line(values: list[float]) -> tuple[float, float, float]:
    """Slope, intercept and R-squared of the line through ``values``.

    With fewer than two points there is no slope to fit, so the line is
    flat at the single value (or at zero when there are no values) with
    a middling R-squared.
    """
    n = len(values)
    if n < 2:
        return 0.0, (values[0] if values else 0.0), 0.5
    xs = list(range(n))
    mean_x = sum(xs) / n
    mean_y = sum(values) / n
    spread = sum((x - mean_x) ** 2 for x in xs)
    if spread == 0:
        return 0.0, mean_y, 0.5
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, values)) / spread
    intercept = mean_y - slope * mean_x
    residual = sum((y - (slope * x + intercept)) ** 2 for x, y in zip(xs, values))
    total = sum((y - mean_y) ** 2 for y in values)
    r2 = 1.0 - residual / total if total > 0 else 0.5
    return slope, intercept, r2


def fit_trend(daily: list) -> Trend:
    """Log-linear trend of one game's daily visits."""
    days = tuple(float(v) for v in daily if isinstance(v, (int, float)) and v > 0)
    logs = [math.log(v + 1.0) for v in days]
    slope, intercept, r2 = _straight_line(logs)
    count = len(days)
    level = math.exp(slope * (count - 1) + intercept) if count else 1.0
    return Trend(
        slope=slope,
        intercept=intercept,
        r2=r2,
        level=level,
        count=count,
        last=days[-1] if days else 0.0,
        mean=sum(days) / count if count else 0.0,
        recent_median=statistics.median(daily[-5:]) if daily else 0.0,
        days=days,
    )


def forecast_visits(visits: int, level: float, slope: float) -> float:
    """Visits after 30 days if the fitted level keeps growing at ``slope``.

    Daily growth is clipped to the 0-0.25 band and fades 2% a day, so a
    short launch spike cannot project millions of visits.
    """
    growth = min(0.25, max(0.0, slope))
    total = 0.0
    today = level
    for day in range(FORECAST_DAYS):
        total += today
        if growth > 0:
            today *= 1.0 + growth * (0.98 ** day)
        else:
            today *= 1.0 + growth
        if today < 0:
            today = 0.0
    return visits + total


def describe_game(
    game: dict[str, Any], week: Week, trend: Trend | None = None
) -> list[float]:
    """The 20 regression features for one eligible game.

    ``week`` carries the snapshot's median slope and median fitted level
    over its established games, which anchor the relative features.
    ``trend`` is the game's precomputed log-linear trend when the
    caller already fitted it, so each game is fitted once.
    """
    visits = int(game.get("visits", 0))
    if trend is None:
        trend = fit_trend(game.get("daily_visits") or [])
    slope = min(0.4, max(-0.1, trend.slope))
    history = min(1.0, trend.count / 7.0)
    smooth = trend.r2 if trend.count >= 5 else 0.5
    spike = (
        math.log(max(1.0, trend.last) / max(1.0, trend.level))
        if trend.level > 0
        else 0.0
    )
    need = (BREAKOUT_VISITS - visits) / FORECAST_DAYS / max(1.0, trend.recent_median)
    rising = (
        1.0
        if trend.count >= 2
        and all(trend.days[i + 1] >= trend.days[i] for i in range(trend.count - 1))
        else 0.0
    )
    projected = math.log(max(1.0, forecast_visits(visits, trend.level, trend.slope)))
    favorites = float(game.get("favorites", 0)) / max(1, visits)
    session = float(game.get("avg_session_min", 0.0))
    age = max(1, int(game.get("days_since_release", 1)))
    return [
        math.log(trend.level + 1.0) - week.level,
        slope,
        slope * history,
        slope * smooth,
        smooth,
        spike,
        favorites,
        session / 20.0,
        math.log(age),
        trend.count / 14.0,
        math.log(need),
        week.slope,
        math.log(visits + 1.0) / 10.0,
        slope * slope,
        1.0 if trend.count <= 3 else 0.0,
        math.log(max(1.0, trend.last) + 1.0) - week.level
        if trend.count <= 3
        else 0.0,
        rising,
        math.log(max(1.0, trend.last) / max(1.0, trend.mean))
        if trend.count <= 4
        else 0.0,
        projected - 11.5,
        (projected - 11.5) * smooth,
    ]


def breakout_chance(features: list[float]) -> float:
    """Logistic probability from the fitted weights."""
    z = FEATURE_WEIGHTS[-1]
    for value, mean, scale, weight in zip(
        features, FEATURE_MEANS, FEATURE_SDS, FEATURE_WEIGHTS
    ):
        z += weight * (value - mean) / scale
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def policy_for(median_slope: float) -> tuple[int, float]:
    """(Max picks, minimum probability) for a week of this shape."""
    if median_slope <= CALM_CUTOFF:
        return 3, 0.45
    if median_slope <= VIRAL_CUTOFF:
        return 6, 0.15
    return MAX_RANKED, 0.20


def week_baseline(eligible: list[dict[str, Any]]) -> tuple[Week, list[Trend]]:
    """Snapshot baselines plus each eligible game's fitted trend.

    Fits each game's log-linear trend once and takes the median slope
    and median fitted level over the established games (7 or more
    non-zero days) as the week's baseline.
    """
    trends = []
    slopes = []
    levels = []
    for game in eligible:
        trend = fit_trend(game.get("daily_visits") or [])
        trends.append(trend)
        if trend.count >= 7:
            slopes.append(trend.slope)
            levels.append(math.log(trend.level + 1.0))
    week = Week(
        slope=statistics.median(slopes) if slopes else 0.0,
        level=statistics.median(levels) if levels else 0.0,
    )
    return week, trends


def shortlist(snapshot: dict[str, Any]) -> list[str]:
    """Ranked shortlist of eligible game ids for one snapshot."""
    games = snapshot.get("games") or []
    eligible = []
    for game in games:
        if not isinstance(game, dict):
            continue
        if not isinstance(game.get("id"), str):
            continue
        if not isinstance(game.get("daily_visits"), list):
            continue
        try:
            visits = int(game.get("visits", 0))
        except (TypeError, ValueError):
            continue
        if visits < VISIT_CAP:
            eligible.append(game)
    if not eligible:
        return []

    week, trends = week_baseline(eligible)

    ranked = []
    for game, trend in zip(eligible, trends):
        chance = breakout_chance(describe_game(game, week, trend))
        ranked.append((chance, game["id"]))
    ranked.sort(key=lambda pick: (-pick[0], pick[1]))

    limit, cutoff = policy_for(week.slope)
    return [gid for chance, gid in ranked[:limit] if chance > cutoff]


def iter_snapshots(input_dir: str) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield ``(case_id, snapshot)`` for every ``.in`` file, in name order."""
    for filename in sorted(os.listdir(input_dir)):
        if not filename.endswith(".in"):
            continue
        case_id = filename[: -len(".in")]
        path = os.path.join(input_dir, filename)
        with open(path, encoding="utf-8") as handle:
            yield case_id, json.load(handle)


def run() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for case_id, snapshot in iter_snapshots(INPUT_DIR):
        answer = {"ranked": shortlist(snapshot)}
        out_path = os.path.join(OUTPUT_DIR, case_id + ".out")
        with open(out_path, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(answer) + "\n")


if __name__ == "__main__":
    run()
