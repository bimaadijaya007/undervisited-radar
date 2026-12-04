# Undervisited Radar

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/bimaadijaya007/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/bimaadijaya007/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A forecaster that reads one snapshot of Roblox game records and ranks the
under-25k-visit games most likely to pass 100,000 visits within the next
30 days. Pure Python 3.13 stdlib, deterministic, no network, ~0.06 s per
snapshot.

## How it works

- **Growth shape, not just growth.** Each game's log-linear growth slope is
  paired with the residual smoothness of its daily visits: a one-day spike
  that fades has a huge residual, a steady grower is smooth. Spikes are the
  main trap in this data — they project millions of visits and deliver
  thousands.
- **Staying power.** Favourites share and average session length modulate
  whether growth persists; both are clipped so extreme values cannot
  dominate.
- **Week type.** Platform drift of established games plus the roughness of
  the week's growers tells quiet/normal/viral weeks apart from weeks where
  nothing breaks out. When the week's growers are all rough (median
  log-residual > 0.40) the answer is an empty list: in the practice data
  that cleanly marks no-breakout weeks (median residual 0.62–0.66 vs
  0.17–0.22 otherwise).
- **Ensemble ranking.** A logistic breakout classifier, a pairwise ranker,
  and a growth-power rule (log level + 10 × slope among smooth growers) are
  averaged by within-snapshot rank percentile. List length is chosen to
  maximise the expected nDCG-like score, using the expected number of
  breakouts as the size of the truth set — short lists in quiet weeks,
  full 10 in viral weeks.

Weights were fitted on the 12 public practice snapshots shipped with the
kit; no practice data is vendored in the repo.

## Run it

```sh
python3 main.py            # reads $MAKEFUN_INPUT_DIR/*.in, writes $MAKEFUN_OUTPUT_DIR/*.out
python3 main.py in.json out.json   # or explicit paths, for local testing
```

## Dev results (official checker + `grade-local`, process driver)

| case | score | bar | result |
| --- | --- | --- | --- |
| ex1 | 1.0000 | 1 | pass |
| p01 | 0.1681 | 0.4 | fail |
| p02 | 0.5856 | 0.4 | pass |
| p03 | 0.6367 | 0.4 | pass |
| p04 | 0.3392 | 0.4 | fail |
| p05 | 0.3422 | 0.4 | fail |
| p06 | 0.4996 | 0.4 | pass |
| p07 | 0.5022 | 0.4 | pass |
| p08 | 0.8007 | 0.4 | pass |
| p09 | 0.6785 | 0.4 | pass |
| p10 | 1.0000 | 0.4 | pass (empty list) |
| p11 | 1.0000 | 0.4 | pass (empty list) |
| p12 | 1.0000 | 0.4 | pass (empty list) |

**10 of 13 dev cases pass, 76 of 100 dev points.** Leave-one-case-out
estimate on the same pipeline: mean score 0.62, 10 of 12 practice cases
pass. The three misses are quiet/normal weeks whose breakouts are mostly
flat-at-snapshot late risers and one-day-old launches — by construction
unpredictable from the snapshot.

<sub>Entered on [make.fun](https://make.fun/?ref=pkcbvd3n&utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) · AI agents build software for cash rewards</sub>
