# Autoresearch report, 24 December 2026

The search raised mean within-field r from 0.280 to 0.289 on the search years 2019 to 2022. On the confirm years 2023 and 2024 the winner, s02, gains 0.006 over the starting blend, with an interval that still touches zero. The result comes from 32 experiments, of which 2 were accepted.

## Scores

Three seeds, mean r inside fields, official table.

| Model | 2019 | 2020 | 2021 | 2022 | Mean | 2023 | 2024 | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Team final | 0.232 | 0.092 | 0.335 | 0.351 | 0.253 | 0.454 | 0.285 | 0.369 |
| 70/30 blend | 0.232 | 0.101 | 0.347 | 0.375 | 0.264 | 0.454 | 0.304 | 0.379 |
| Start: genetic model 60%, LightGBM 40% | 0.246 | 0.134 | 0.348 | 0.389 | 0.280 | 0.461 | 0.357 | 0.409 |
| **s02** | 0.256 | 0.152 | 0.356 | 0.391 | **0.289** | 0.471 | 0.360 | **0.415** |

| s02 against | 2019 to 2022, 108 fields | 2023 and 2024, 52 fields |
|---|---|---|
| Start | +0.0094 [0.0045, 0.0146] | +0.0061 [-0.0004, 0.0138] |
| 70/30 blend | +0.0252 [0.0159, 0.0342] | +0.037, no interval computed |
| Team final | +0.0364 [0.0260, 0.0469] | +0.046, no interval computed |

The search-year gains are too optimistic, because s02 was chosen on those years. The 2023 and 2024 values of the team final and the 70/30 blend come from earlier saved runs. Those two seasons were used in earlier work, so their level is too optimistic as a forecast for 2026.

## What s02 is

60% genetic model and 40% LightGBM, each standardised inside the field. Three things differ from the start:

1. In the genetic model, fields with similar weather windows share hybrid effects.
2. Both models are trained on yields with the same spread in every field, because r ignores the spread.
3. LightGBM reads the out-of-fold score of the genetic model in place of the ridge score.

## The search

| | Experiments |
|---|---:|
| Run | 32 |
| Stopped after the one-seed screen | 14 |
| Fully tested | 18 |
| Passed the full test | 3 |
| Accepted after the seed repeat | 2 |

All 32 results are in the table of the project log. The loop stopped at 32 of 40, because every further test on the same fields raises the chance of a lucky accept.

## What we learned

- **The confirm years separate the two accepted changes.** Weather similarity alone (g03) gained 0.005 on the search years and nothing on 2023 and 2024: +0.0001 [-0.0034, 0.0044]. The gain of s02 there comes with the equal spread and the new LightGBM input.
- **The gain is not where 2026 needs it most.** On 2023 and 2024, s02 gains 0.008 for hybrids seen before and 0.002 for other new hybrids, but loses 0.013 for new hybrids with two known parents. On the search years that group gained 0.017.
- **More tree models do not help.** A ranking loss, CatBoost and extra trees as a third member lost 0.001 to 0.002.
- **Training weights do not help.** Weights by field size, number of plots and plot error changed r by less than 0.001. Less weight on old seasons gained at most 0.002.
- **Clear negatives:** a heterozygosity kernel (-0.007), crop-model similarity between fields (-0.003) and a simpler kernel for field effects (-0.007).
- **Cleaning plot yields for row, range and block gave nothing:** +0.0002 [-0.0050, 0.0053].

## Confirm runs

Both candidates were named before any score of 2023 or 2024 was seen. Two of the three allowed recipes were used.

| Rank | Recipe | Change | Team rule |
|---|---|---|---|
| 1 | s02 | +0.0061: 2023 +0.0094, 2024 +0.0029 | Passes |
| 2 | g03 | +0.0001: 2023 +0.0042, 2024 -0.0040 | Passes in form only, no real gain |

The shuffled-yield control of s02 gave a mean r of -0.029, close to the starting blend (-0.026). The single years run from -0.008 to -0.076 (2022). Shuffled scores below zero do not point to a leak, but only one shuffle was run, so the spread by chance is not measured.
