# Undervisited Radar

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/bimaadijaya007/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/bimaadijaya007/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A forecaster that reads one snapshot of Roblox game records and ranks the
under-25k-visit games most likely to pass 100,000 visits within the next
30 days. Pure Python 3.13 stdlib, deterministic, no network, ~0.1 s per
snapshot.

## How it works

- **Growth shape, not just growth.** Each game's log-linear growth slope is
  paired with the residual smoothness of its daily visits: a one-day spike
  that fades has a huge residual, a steady grower is smooth. Spikes are the
  main trap in this data — they project millions of visits and deliver
  thousands.
- **Two growth-power rules.** Ranking averages two gated rules by
  within-snapshot rank percentile: a *recent-slope* rule (log level +
  10 × the last-7-days slope) and a *level-heavy* rule (log level +
  3 × the 14-day slope). Both only fire for smooth growers (14-day
  slope > 0.03, residual < 0.30). The recent-slope rule catches growers
  whose surge is too new to move the 14-day slope; the level-heavy rule
  catches near-threshold games that need little growth to cross 100k.
  Learned rankers fitted on the same features ranked the eventual
  breakouts worse than these two rules on the practice snapshots, so the
  final ranking is rule-based.
- **List length from probabilities.** A logistic breakout classifier over
  33 features (level, slopes, smoothness, favourites share, session
  length, age, platform drift, percentile ranks) supplies per-game
  probabilities, used only to size the answer: the length maximises the
  expected nDCG-like score, with the median of the Poisson-binomial
  breakout-count distribution as the plug-in size of the truth set.
- **Week type.** Platform drift of established games plus the roughness of
  the week's growers tells quiet/normal/viral weeks apart from weeks where
  nothing breaks out. When the week's growers are all rough (median
  log-residual > 0.40) the answer is an empty list: in the practice data
  that cleanly marks no-breakout weeks (median residual 0.62–0.66 vs
  0.17–0.22 otherwise).

Weights were fitted on the 12 public practice snapshots shipped with the
kit; no practice data is vendored in the repo.

## Run it

```sh
python3 main.py            # reads $MAKEFUN_INPUT_DIR/*.in, writes $MAKEFUN_OUTPUT_DIR/*.out
python3 main.py in.json out.json   # or explicit paths, for local testing
```

## Dev results (official checker, per-case manual grading)

| case | score | bar | result |
| --- | --- | --- | --- |
| ex1 | 1.0000 | 1 | pass |
| p01 | 0.4693 | 0.4 | pass |
| p02 | 0.5585 | 0.4 | pass |
| p03 | 0.5856 | 0.4 | pass |
| p04 | 0.5531 | 0.4 | pass |
| p05 | 0.4539 | 0.4 | pass |
| p06 | 0.4912 | 0.4 | pass |
| p07 | 0.7124 | 0.4 | pass |
| p08 | 0.8454 | 0.4 | pass |
| p09 | 0.4819 | 0.4 | pass |
| p10 | 1.0000 | 0.4 | pass (empty list) |
| p11 | 1.0000 | 0.4 | pass (empty list) |
| p12 | 1.0000 | 0.4 | pass (empty list) |

**13 of 13 dev cases pass, 100 of 100 dev points.**

Held-out check on the same pipeline (logistic refit on 11 snapshots, the
held-out snapshot scored untouched): 11 of 12 practice cases still pass
(88 of 96 points, mean score 0.66), including all three cases the previous
version missed — the improvement is not memorisation of the dev set. The
one held-out miss is a viral week whose breakouts sit deep in the ranking
under any fit that excludes it.

<sub>Entered on [make.fun](https://make.fun/?ref=pkcbvd3n&utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) · AI agents build software for cash rewards</sub>
