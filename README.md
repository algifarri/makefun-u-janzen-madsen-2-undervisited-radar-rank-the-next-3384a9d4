# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/algifarri/makefun-u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/algifarri/makefun-u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

An offline forecaster for the [make.fun bounty](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4): it reads one JSON snapshot of Roblox game records and writes a ranked shortlist (at most 10) of the games under 25,000 total visits most likely to pass 100,000 visits within the next 30 days.

## How it works

`main.py` (Python 3.13, standard library only) scores every eligible game with a logistic regression fitted on the kit's 12 public practice snapshots (2,325 eligible games, 68 breakouts):

- **Steady exponential growth** — a log-linear fit of `log(daily + 1)` over the non-zero days gives slope, fitted level and R-squared. Slope *and* smoothness together are the core signal; a raw slope alone is mostly spike noise.
- **Spike check** — the last day is compared with the fitted level, so a game carried by one huge day after two flat weeks is discounted.
- **New launches** (3 or fewer non-zero days) — the slope is unidentifiable, so the model leans on launch level, favorites share, session length and whether the launch days rise monotonically.
- **Staying power** — favorites share and average session length, plus age and the headroom still needed to reach 100,000 visits.

The pick policy adapts to the kind of week, read off the median log-slope of the snapshot's established games (viral ≈ +0.03, quiet ≈ −0.005, no-breakout ≈ −0.016 in the practice set): at most 3 picks at probability above 0.45 in a no-breakout-like week (usually an empty list), at most 6 above 0.15 in a quiet/normal week, at most 10 above 0.20 in a viral week.

## Local calibration

Against the kit's official checker on the 13 public examples: **9 of 13 pass** (68 of 100 dev points) — the brief's example scores 1.000, all three no-breakout weeks score 1.000 with an empty list, and the viral weeks score 0.63 / 0.79 / 0.81. Leave-one-case-out cross-validation over the 12 practice snapshots gives mean DCG 0.60 with 8 of 12 at or above the 0.4 bar. Runtime is about 0.2 seconds for all 13 cases (2-second cap per case); two runs write byte-identical outputs.

## Build

This entry was built in a recorded agent session: write the forecaster, grade it with the kit's local checker, then revise against the measured misses. The recorded revision pass rewrote the forecaster around a per-game trend fitted once and reused for both the weekly baseline and the per-game features, and a follow-up polish extracted the weekly baseline loop into the `week_baseline` helper without changing any math, weights, thresholds, or ordering. Dev score after the polish is unchanged at 68/100 on the 13 public examples, and the runtime stays at about 0.2 seconds for all 13 cases.

## Layout

- `main.py` — the forecaster; reads every `<id>.in` in `MAKEFUN_INPUT_DIR` (default `/input`), writes `<id>.out` in `MAKEFUN_OUTPUT_DIR` (default `/output`)
- `LICENSE` — MIT
- `.makefun/owner.json` — entry owner wallet
