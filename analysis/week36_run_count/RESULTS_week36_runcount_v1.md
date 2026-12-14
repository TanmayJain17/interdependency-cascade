# Week 36: how many simulator runs does a new flood map need?

Three held-out storms, static and arrival labels, 100,000 runs per storm and mode in independent chunks (test pool chunks 0-49, reference pool chunks 50-99). Headline: failed by 96 h, tolerance 1 point, 95 % level. Definitions of every quantity: header of `scripts/week36_runcount_analysis_v1.py`. Predictions: `PREDICTIONS_week36_runcount_v1.md`.

## Runs needed in theory (one site, independent runs, 95 % interval half-width)

| Site failure probability | +-2 points | +-1 point | +-0.5 point | +-0.1 point | within 20 % of p | within 10 % of p |
|---|---|---|---|---|---|---|
| 50.0% | 2,401 | 9,604 | 38,415 | 960,365 | 97 | 385 |
| 25.0% | 1,801 | 7,203 | 28,811 | 720,274 | 289 | 1,153 |
| 10.0% | 865 | 3,458 | 13,830 | 345,732 | 865 | 3,458 |
| 1.0% | 96 | 381 | 1,522 | 38,031 | 9,508 | 38,031 |
| 0.1% | 10 | 39 | 154 | 3,838 | 95,941 | 383,762 |

All 6,231 sites within 1 point at once: 49,831 runs by Bonferroni at p = 50 % (z 4.46 in place of 1.96, 5.2 times the one-site count), 62,131 by Hoeffding's bound. The number of sites does not change the one-site count. Function self-check: pass.

## Runs and time for 1 point at 96 h, static labels

| Storm | Seconds per run (one core) | At-risk sites | Of them between 25 and 75 % | One site (N_site) | 95 % of at-risk sites (N_share) | All sites at once (N_all) | Bonferroni | Hoeffding |
|---|---|---|---|---|---|---|---|---|
| syn2_t580w24_wl2p439 (tipping zone) | 0.632 | 1,930 | 68% | 9,604 runs, 101 min | 7,997 runs, 84 min | 30,000 runs, 5.3 h | 49,831 runs, 8.7 h | 62,131 runs, 10.9 h |
| syn2_t857w1_wl3p800 (large, ordinary) | 0.712 | 2,653 | 8% | 9,604 runs, 114 min | 2,308 runs, 27 min | 30,000 runs, 5.9 h | 49,829 runs, 9.8 h | 62,131 runs, 12.3 h |
| geoclaw_2050 (other surge model) | 0.601 | 2,489 | 7% | 9,599 runs, 96 min | 2,527 runs, 25 min | 30,000 runs, 5.0 h | 49,805 runs, 8.3 h | 62,131 runs, 10.4 h |

Time is core time on one CPU core. Runs are independent, so k cores cut the wait by k; the core time stays.

## The surrogate on the same yardstick, static labels, 96 h

| Storm | Mean error, at-risk sites (points) | Same against its 1,000-run labels (tracked) | Share of at-risk sites within 2 / 1 / 0.5 points | Worst site (points) | Simulator runs with the same mean error | Simulator runs with the same share within 1 point | One pass |
|---|---|---|---|---|---|---|---|
| syn2_t580w24_wl2p439 | 3.84 | 3.87 (3.87) | 43% / 27% / 16% | 47 | 75 (47 s) | 104 (66 s) | forward gpu 12.2 ms, end to end gpu 14.0 ms, forward cpu 112.0 ms, forward cpu 1thread 347.7 ms |
| syn2_t857w1_wl3p800 | 1.52 | 1.56 (1.56) | 79% / 68% / 58% | 37 | 48 (34 s) | 75 (53 s) | forward gpu 12.2 ms, end to end gpu 14.0 ms, forward cpu 112.0 ms, forward cpu 1thread 347.7 ms |
| geoclaw_2050 | 4.19 | 4.23 (4.23) | 62% / 51% / 36% | 80 | 8 (5 s) | 16 (10 s) | forward gpu 12.2 ms, end to end gpu 14.0 ms, forward cpu 112.0 ms, forward cpu 1thread 347.7 ms |

## Runs and time for 1 point at 96 h, arrival labels

| Storm | Seconds per run (one core) | At-risk sites | Of them between 25 and 75 % | One site (N_site) | 95 % of at-risk sites (N_share) | All sites at once (N_all) | Bonferroni | Hoeffding |
|---|---|---|---|---|---|---|---|---|
| syn2_t580w24_wl2p439 (tipping zone) | 0.651 | 2,083 | 63% | 9,604 runs, 104 min | 7,705 runs, 84 min | 40,000 runs, 7.2 h | 49,830 runs, 9.0 h | 62,131 runs, 11.2 h |
| syn2_t857w1_wl3p800 (large, ordinary) | 0.883 | 3,782 | 13% | 9,604 runs, 2.4 h | 3,270 runs, 48 min | 30,000 runs, 7.4 h | 49,831 runs, 12.2 h | 62,131 runs, 15.2 h |
| geoclaw_2050 (other surge model) | 0.752 | 3,701 | 6% | 9,602 runs, 2.0 h | 2,110 runs, 26 min | 30,000 runs, 6.3 h | 49,819 runs, 10.4 h | 62,131 runs, 13.0 h |

Time is core time on one CPU core. Runs are independent, so k cores cut the wait by k; the core time stays.

## The surrogate on the same yardstick, arrival labels, 96 h

| Storm | Mean error, at-risk sites (points) | Same against its 1,000-run labels (tracked) | Share of at-risk sites within 2 / 1 / 0.5 points | Worst site (points) | Simulator runs with the same mean error | Simulator runs with the same share within 1 point | One pass |
|---|---|---|---|---|---|---|---|
| syn2_t580w24_wl2p439 | 6.62 | 6.49 (6.49) | 27% / 17% / 11% | 77 | 23 (15 s) | 28 (18 s) | forward gpu 11.9 ms, end to end gpu 13.7 ms, forward cpu 116.2 ms, forward cpu 1thread 361.7 ms |
| syn2_t857w1_wl3p800 | 3.31 | 3.32 (3.32) | 64% / 59% / 54% | 78 | 15 (13 s) | 33 (29 s) | forward gpu 11.9 ms, end to end gpu 13.7 ms, forward cpu 116.2 ms, forward cpu 1thread 361.7 ms |
| geoclaw_2050 | 12.53 | 12.78 (12.78) | 50% / 45% / 41% | 99 | 1 (549 ms) | 7 (5 s) | forward gpu 11.9 ms, end to end gpu 13.7 ms, forward cpu 116.2 ms, forward cpu 1thread 361.7 ms |

## Detail per storm and mode (failed by 96 h)

### syn2_t580w24_wl2p439, static

100,000 runs; 0.632 s per run (median over 100 chunks, 0.524 to 0.789; 18 hosts; INTEL(R) XEON(R) PLATINUM 8592+). Chunk 0 against the tracked production counts: {'runs_compared': 1000, 'runs_identical': 1000}. Expected failures 1155. Hardest site: subway_34_st_herald_sq_nqrw at p = 0.500.

Site probabilities (all sites / at-risk sites): never (0 %) 4,064 / 0; 0 to 1 % 93 / 0; 1 to 5 % 144 / 0; 5 to 25 % 172 / 172; 25 to 75 % 1,322 / 1,322; 75 to 95 % 144 / 144; 95 to under 100 % 287 / 287; always (100 %) 5 / 5.

| Runs N | Blocks | Mean error, at-risk (points) | min to max | Binomial line | Share within 1 point | Normal theory | Exact binomial, against the truth | Worst site (points) | Core time |
|---|---|---|---|---|---|---|---|---|---|
| 50 | 1000 | 4.665 | 1.746 to 19.215 | 4.584 | 20.1% | 20.4% | 20.4% | 18.07 | 32 s |
| 100 | 500 | 3.330 | 1.045 to 10.463 | 3.243 | 26.1% | 26.3% | 26.5% | 12.78 | 63 s |
| 200 | 250 | 2.293 | 0.827 to 8.100 | 2.296 | 35.6% | 33.7% | 33.9% | 9.10 | 2 min |
| 500 | 100 | 1.512 | 0.494 to 3.965 | 1.456 | 44.0% | 46.4% | 46.5% | 5.87 | 5 min |
| 1,000 | 50 | 1.026 | 0.406 to 2.227 | 1.035 | 56.9% | 58.1% | 58.5% | 3.96 | 11 min |
| 2,000 | 25 | 0.749 | 0.278 to 1.525 | 0.739 | 67.2% | 71.2% | 72.0% | 2.95 | 21 min |
| 5,000 | 10 | 0.391 | 0.187 to 0.849 | 0.481 | 88.2% | 87.4% | 88.9% | 1.86 | 53 min |
| 10,000 | 5 | 0.309 | 0.171 to 0.520 | 0.355 | 99.3% | 95.4% | 97.0% | 1.31 | 105 min |
| 25,000 | 2 | 0.166 | 0.125 to 0.208 | 0.251 | 100.0% | 99.4% | 99.9% | 1.11 | 4.4 h |
| 50,000 | 1 | 0.102 | 0.102 to 0.102 | 0.205 | 100.0% | 99.9% | 100.0% | 0.83 | 8.8 h |

N runs redrawn from all 100,000 (200 repetitions; 2,162 sites fail in some runs and not in others):

| Runs N | Every site within 2 points | within 1 point | within 0.5 point | Worst site, 95th percentile (points) | Share of at-risk sites within 1 point |
|---|---|---|---|---|---|
| 1,000 | 0% | 0% | 0% | 5.29 | 59.2% |
| 2,000 | 1% | 0% | 0% | 3.71 | 69.6% |
| 5,000 | 78% | 0% | 0% | 2.42 | 89.0% |
| 10,000 | 100% | 8% | 0% | 1.62 | 98.0% |
| 15,000 | 100% | 51% | 0% | 1.33 | 99.7% |
| 20,000 | 100% | 78% | 0% | 1.14 | 99.8% |
| 30,000 | 100% | 96% | 1% | 0.97 | 100.0% |
| 40,000 | 100% | 100% | 8% | 0.82 | 100.0% |
| 50,000 | 100% | 99% | 26% | 0.76 | 100.0% |
| 62,131 | 100% | 100% | 47% | 0.66 | 100.0% |
| 75,000 | 100% | 100% | 74% | 0.61 | 100.0% |
| 100,000 | 100% | 100% | 94% | 0.51 | 100.0% |

Other horizons, 1 point: 6 h: N_site 9,603, N_share 4,905; 24 h: N_site 9,604, N_share 6,783; 48 h: N_site 9,604, N_share 6,353.

### syn2_t857w1_wl3p800, static

100,000 runs; 0.712 s per run (median over 100 chunks, 0.564 to 0.847; 15 hosts; INTEL(R) XEON(R) PLATINUM 8592+). Chunk 0 against the tracked production counts: {'runs_compared': 1000, 'runs_identical': 1000}. Expected failures 2408. Hardest site: telecom_cluster_01904 at p = 0.497.

Site probabilities (all sites / at-risk sites): never (0 %) 3,490 / 0; 0 to 1 % 59 / 0; 1 to 5 % 29 / 0; 5 to 25 % 107 / 107; 25 to 75 % 220 / 220; 75 to 95 % 360 / 360; 95 to under 100 % 1,453 / 1,453; always (100 %) 513 / 513.

| Runs N | Blocks | Mean error, at-risk (points) | min to max | Binomial line | Share within 1 point | Normal theory | Exact binomial, against the truth | Worst site (points) | Core time |
|---|---|---|---|---|---|---|---|---|---|
| 50 | 1000 | 1.450 | 1.013 to 2.095 | 1.495 | 64.5% | 64.9% | 64.6% | 17.77 | 36 s |
| 100 | 500 | 1.045 | 0.726 to 1.603 | 1.058 | 70.2% | 70.7% | 70.5% | 12.50 | 71 s |
| 200 | 250 | 0.744 | 0.527 to 1.030 | 0.749 | 76.2% | 76.4% | 76.3% | 8.95 | 2 min |
| 500 | 100 | 0.478 | 0.343 to 0.658 | 0.475 | 83.9% | 84.1% | 84.2% | 5.54 | 6 min |
| 1,000 | 50 | 0.335 | 0.251 to 0.417 | 0.338 | 89.7% | 89.4% | 89.6% | 4.02 | 12 min |
| 2,000 | 25 | 0.240 | 0.192 to 0.280 | 0.241 | 94.1% | 94.0% | 94.2% | 2.89 | 24 min |
| 5,000 | 10 | 0.151 | 0.131 to 0.172 | 0.157 | 98.0% | 98.0% | 98.3% | 1.91 | 59 min |
| 10,000 | 5 | 0.111 | 0.088 to 0.121 | 0.116 | 99.5% | 99.4% | 99.7% | 1.42 | 119 min |
| 25,000 | 2 | 0.077 | 0.068 to 0.086 | 0.082 | 100.0% | 99.9% | 100.0% | 0.99 | 4.9 h |
| 50,000 | 1 | 0.051 | 0.051 to 0.051 | 0.067 | 100.0% | 100.0% | 100.0% | 0.77 | 9.9 h |

N runs redrawn from all 100,000 (200 repetitions; 2,228 sites fail in some runs and not in others):

| Runs N | Every site within 2 points | within 1 point | within 0.5 point | Worst site, 95th percentile (points) | Share of at-risk sites within 1 point |
|---|---|---|---|---|---|
| 1,000 | 0% | 0% | 0% | 5.05 | 89.4% |
| 2,000 | 2% | 0% | 0% | 3.64 | 94.3% |
| 5,000 | 80% | 0% | 0% | 2.24 | 98.3% |
| 10,000 | 100% | 8% | 0% | 1.69 | 99.6% |
| 15,000 | 100% | 46% | 0% | 1.30 | 99.9% |
| 20,000 | 100% | 82% | 0% | 1.14 | 100.0% |
| 30,000 | 100% | 98% | 1% | 0.91 | 100.0% |
| 40,000 | 100% | 100% | 4% | 0.80 | 100.0% |
| 50,000 | 100% | 100% | 24% | 0.69 | 100.0% |
| 62,131 | 100% | 100% | 50% | 0.65 | 100.0% |
| 75,000 | 100% | 100% | 73% | 0.62 | 100.0% |
| 100,000 | 100% | 100% | 96% | 0.50 | 100.0% |

Other horizons, 1 point: 6 h: N_site 9,604, N_share 4,704; 24 h: N_site 9,604, N_share 2,896; 48 h: N_site 9,604, N_share 3,638.

### geoclaw_2050, static

100,000 runs; 0.601 s per run (median over 100 chunks, 0.474 to 0.730; 17 hosts; INTEL(R) XEON(R) PLATINUM 8592+). Chunk 0 against the tracked production counts: {'runs_compared': 1000, 'runs_identical': 1000}. Expected failures 2183. Hardest site: telecom_cluster_00281 at p = 0.511.

Site probabilities (all sites / at-risk sites): never (0 %) 3,589 / 0; 0 to 1 % 125 / 0; 1 to 5 % 28 / 0; 5 to 25 % 184 / 184; 25 to 75 % 171 / 171; 75 to 95 % 473 / 473; 95 to under 100 % 1,280 / 1,280; always (100 %) 381 / 381.

| Runs N | Blocks | Mean error, at-risk (points) | min to max | Binomial line | Share within 1 point | Normal theory | Exact binomial, against the truth | Worst site (points) | Core time |
|---|---|---|---|---|---|---|---|---|---|
| 50 | 1000 | 1.613 | 1.081 to 2.361 | 1.656 | 61.0% | 61.6% | 61.0% | 17.66 | 30 s |
| 100 | 500 | 1.150 | 0.823 to 1.626 | 1.171 | 67.7% | 67.4% | 67.6% | 12.40 | 60 s |
| 200 | 250 | 0.816 | 0.573 to 1.061 | 0.829 | 73.7% | 73.4% | 73.4% | 8.84 | 2 min |
| 500 | 100 | 0.523 | 0.396 to 0.658 | 0.526 | 81.9% | 81.7% | 81.8% | 5.56 | 5 min |
| 1,000 | 50 | 0.368 | 0.279 to 0.439 | 0.374 | 87.9% | 87.8% | 88.0% | 3.98 | 10 min |
| 2,000 | 25 | 0.267 | 0.209 to 0.328 | 0.267 | 93.3% | 93.2% | 93.5% | 2.87 | 20 min |
| 5,000 | 10 | 0.166 | 0.139 to 0.213 | 0.174 | 98.1% | 97.9% | 98.3% | 1.79 | 50 min |
| 10,000 | 5 | 0.124 | 0.105 to 0.143 | 0.128 | 98.7% | 99.4% | 99.7% | 1.36 | 100 min |
| 25,000 | 2 | 0.080 | 0.077 to 0.084 | 0.091 | 100.0% | 99.9% | 100.0% | 0.81 | 4.2 h |
| 50,000 | 1 | 0.063 | 0.063 to 0.063 | 0.074 | 100.0% | 100.0% | 100.0% | 0.62 | 8.3 h |

N runs redrawn from all 100,000 (200 repetitions; 2,261 sites fail in some runs and not in others):

| Runs N | Every site within 2 points | within 1 point | within 0.5 point | Worst site, 95th percentile (points) | Share of at-risk sites within 1 point |
|---|---|---|---|---|---|
| 1,000 | 0% | 0% | 0% | 5.18 | 88.1% |
| 2,000 | 2% | 0% | 0% | 3.53 | 93.3% |
| 5,000 | 80% | 0% | 0% | 2.35 | 98.3% |
| 10,000 | 100% | 9% | 0% | 1.61 | 99.6% |
| 15,000 | 100% | 48% | 0% | 1.34 | 99.9% |
| 20,000 | 100% | 84% | 0% | 1.10 | 100.0% |
| 30,000 | 100% | 98% | 0% | 0.94 | 100.0% |
| 40,000 | 100% | 100% | 8% | 0.80 | 100.0% |
| 50,000 | 100% | 100% | 30% | 0.73 | 100.0% |
| 62,131 | 100% | 100% | 60% | 0.63 | 100.0% |
| 75,000 | 100% | 100% | 78% | 0.56 | 100.0% |
| 100,000 | 100% | 100% | 93% | 0.52 | 100.0% |

Other horizons, 1 point: 6 h: N_site 9,604, N_share 5,227; 24 h: N_site 9,604, N_share 3,647; 48 h: N_site 9,604, N_share 3,975.

### syn2_t580w24_wl2p439, arrival

100,000 runs; 0.651 s per run (median over 100 chunks, 0.548 to 0.790; 13 hosts; INTEL(R) XEON(R) PLATINUM 8592+). Chunk 0 against the tracked production counts: {'runs_compared': 1000, 'runs_identical': 1000}. Expected failures 1214. Hardest site: telecom_cluster_00608 at p = 0.501.

Site probabilities (all sites / at-risk sites): never (0 %) 3,965 / 0; 0 to 1 % 105 / 0; 1 to 5 % 78 / 0; 5 to 25 % 283 / 283; 25 to 75 % 1,315 / 1,315; 75 to 95 % 180 / 180; 95 to under 100 % 299 / 299; always (100 %) 6 / 6.

| Runs N | Blocks | Mean error, at-risk (points) | min to max | Binomial line | Share within 1 point | Normal theory | Exact binomial, against the truth | Worst site (points) | Core time |
|---|---|---|---|---|---|---|---|---|---|
| 50 | 1000 | 4.523 | 1.832 to 17.852 | 4.457 | 21.0% | 21.5% | 21.3% | 18.18 | 33 s |
| 100 | 500 | 3.223 | 1.174 to 9.636 | 3.153 | 27.2% | 27.3% | 27.4% | 12.92 | 65 s |
| 200 | 250 | 2.224 | 0.940 to 7.239 | 2.232 | 36.2% | 34.7% | 34.7% | 9.13 | 2 min |
| 500 | 100 | 1.455 | 0.614 to 3.535 | 1.416 | 45.9% | 47.4% | 47.6% | 5.77 | 5 min |
| 1,000 | 50 | 0.995 | 0.443 to 2.154 | 1.006 | 58.7% | 59.3% | 59.7% | 3.99 | 11 min |
| 2,000 | 25 | 0.723 | 0.315 to 1.384 | 0.718 | 69.4% | 72.4% | 73.2% | 3.02 | 22 min |
| 5,000 | 10 | 0.397 | 0.192 to 0.762 | 0.467 | 88.3% | 88.1% | 89.6% | 1.82 | 54 min |
| 10,000 | 5 | 0.305 | 0.177 to 0.477 | 0.345 | 99.2% | 95.8% | 97.2% | 1.43 | 108 min |
| 25,000 | 2 | 0.175 | 0.142 to 0.209 | 0.244 | 100.0% | 99.4% | 99.9% | 0.96 | 4.5 h |
| 50,000 | 1 | 0.123 | 0.123 to 0.123 | 0.199 | 100.0% | 99.9% | 100.0% | 0.83 | 9.0 h |

N runs redrawn from all 100,000 (200 repetitions; 2,260 sites fail in some runs and not in others):

| Runs N | Every site within 2 points | within 1 point | within 0.5 point | Worst site, 95th percentile (points) | Share of at-risk sites within 1 point |
|---|---|---|---|---|---|
| 1,000 | 0% | 0% | 0% | 5.61 | 57.3% |
| 2,000 | 2% | 0% | 0% | 4.00 | 71.1% |
| 5,000 | 76% | 0% | 0% | 2.41 | 90.2% |
| 10,000 | 100% | 6% | 0% | 1.60 | 97.8% |
| 15,000 | 100% | 48% | 0% | 1.41 | 98.7% |
| 20,000 | 100% | 74% | 0% | 1.25 | 99.6% |
| 30,000 | 100% | 94% | 0% | 1.00 | 100.0% |
| 40,000 | 100% | 100% | 5% | 0.86 | 100.0% |
| 50,000 | 100% | 100% | 22% | 0.76 | 100.0% |
| 62,131 | 100% | 100% | 44% | 0.67 | 100.0% |
| 75,000 | 100% | 100% | 73% | 0.62 | 100.0% |
| 100,000 | 100% | 100% | 90% | 0.53 | 100.0% |

Other horizons, 1 point: 6 h: N_site 9,604, N_share 4,930; 24 h: N_site 9,604, N_share 6,764; 48 h: N_site 9,604, N_share 5,469.

### syn2_t857w1_wl3p800, arrival

100,000 runs; 0.883 s per run (median over 100 chunks, 0.748 to 1.245; 24 hosts; INTEL(R) XEON(R) PLATINUM 8592+). Chunk 0 against the tracked production counts: {'runs_compared': 1000, 'runs_identical': 1000}. Expected failures 3445. Hardest site: telecom_cluster_02175 at p = 0.500.

Site probabilities (all sites / at-risk sites): never (0 %) 2,221 / 0; 0 to 1 % 164 / 0; 1 to 5 % 64 / 0; 5 to 25 % 49 / 49; 25 to 75 % 509 / 509; 75 to 95 % 817 / 817; 95 to under 100 % 1,402 / 1,402; always (100 %) 1,005 / 1,005.

| Runs N | Blocks | Mean error, at-risk (points) | min to max | Binomial line | Share within 1 point | Normal theory | Exact binomial, against the truth | Worst site (points) | Core time |
|---|---|---|---|---|---|---|---|---|---|
| 50 | 1000 | 1.785 | 0.899 to 4.467 | 1.795 | 62.2% | 62.5% | 62.4% | 18.86 | 44 s |
| 100 | 500 | 1.265 | 0.710 to 3.527 | 1.270 | 67.5% | 67.4% | 67.6% | 13.35 | 88 s |
| 200 | 250 | 0.903 | 0.531 to 1.673 | 0.899 | 71.8% | 72.2% | 72.2% | 9.49 | 3 min |
| 500 | 100 | 0.567 | 0.341 to 1.212 | 0.570 | 79.4% | 79.3% | 79.4% | 5.92 | 7 min |
| 1,000 | 50 | 0.408 | 0.230 to 0.802 | 0.405 | 84.9% | 85.1% | 85.3% | 4.22 | 15 min |
| 2,000 | 25 | 0.298 | 0.190 to 0.573 | 0.289 | 89.7% | 91.0% | 91.3% | 3.11 | 29 min |
| 5,000 | 10 | 0.193 | 0.109 to 0.270 | 0.188 | 97.2% | 96.9% | 97.4% | 1.91 | 74 min |
| 10,000 | 5 | 0.144 | 0.112 to 0.184 | 0.139 | 99.3% | 99.1% | 99.5% | 1.44 | 2.5 h |
| 25,000 | 2 | 0.123 | 0.107 to 0.139 | 0.098 | 99.9% | 99.9% | 100.0% | 1.24 | 6.1 h |
| 50,000 | 1 | 0.064 | 0.064 to 0.064 | 0.080 | 99.9% | 100.0% | 100.0% | 1.13 | 12.3 h |

N runs redrawn from all 100,000 (200 repetitions; 3,005 sites fail in some runs and not in others):

| Runs N | Every site within 2 points | within 1 point | within 0.5 point | Worst site, 95th percentile (points) | Share of at-risk sites within 1 point |
|---|---|---|---|---|---|
| 1,000 | 0% | 0% | 0% | 5.49 | 85.4% |
| 2,000 | 0% | 0% | 0% | 3.88 | 91.1% |
| 5,000 | 67% | 0% | 0% | 2.47 | 97.5% |
| 10,000 | 100% | 4% | 0% | 1.68 | 99.6% |
| 15,000 | 100% | 30% | 0% | 1.47 | 99.8% |
| 20,000 | 100% | 75% | 0% | 1.21 | 100.0% |
| 30,000 | 100% | 97% | 0% | 0.97 | 100.0% |
| 40,000 | 100% | 100% | 2% | 0.89 | 100.0% |
| 50,000 | 100% | 100% | 16% | 0.72 | 100.0% |
| 62,131 | 100% | 100% | 33% | 0.69 | 100.0% |
| 75,000 | 100% | 100% | 63% | 0.65 | 100.0% |
| 100,000 | 100% | 100% | 88% | 0.54 | 100.0% |

Other horizons, 1 point: 6 h: N_site 9,604, N_share 2,669; 24 h: N_site 9,604, N_share 3,803; 48 h: N_site 9,604, N_share 2,992.

### geoclaw_2050, arrival

100,000 runs; 0.752 s per run (median over 100 chunks, 0.660 to 0.875; 18 hosts; INTEL(R) XEON(R) PLATINUM 8592+). Chunk 0 against the tracked production counts: {'runs_compared': 1000, 'runs_identical': 1000}. Expected failures 3441. Hardest site: telecom_cluster_04034 at p = 0.508.

Site probabilities (all sites / at-risk sites): never (0 %) 2,315 / 0; 0 to 1 % 154 / 0; 1 to 5 % 61 / 0; 5 to 25 % 79 / 79; 25 to 75 % 207 / 207; 75 to 95 % 589 / 589; 95 to under 100 % 2,021 / 2,021; always (100 %) 805 / 805.

| Runs N | Blocks | Mean error, at-risk (points) | min to max | Binomial line | Share within 1 point | Normal theory | Exact binomial, against the truth | Worst site (points) | Core time |
|---|---|---|---|---|---|---|---|---|---|
| 50 | 1000 | 1.493 | 0.880 to 3.444 | 1.515 | 62.4% | 63.0% | 62.8% | 18.25 | 38 s |
| 100 | 500 | 1.062 | 0.686 to 2.151 | 1.072 | 69.5% | 68.9% | 69.3% | 12.93 | 75 s |
| 200 | 250 | 0.755 | 0.463 to 1.492 | 0.759 | 74.9% | 74.9% | 74.8% | 9.13 | 3 min |
| 500 | 100 | 0.483 | 0.328 to 0.887 | 0.481 | 83.5% | 83.4% | 83.5% | 5.81 | 6 min |
| 1,000 | 50 | 0.344 | 0.240 to 0.610 | 0.342 | 89.6% | 89.5% | 89.7% | 4.07 | 13 min |
| 2,000 | 25 | 0.217 | 0.162 to 0.348 | 0.244 | 95.3% | 94.5% | 94.7% | 2.97 | 25 min |
| 5,000 | 10 | 0.142 | 0.108 to 0.236 | 0.159 | 98.3% | 98.3% | 98.6% | 1.90 | 63 min |
| 10,000 | 5 | 0.104 | 0.088 to 0.125 | 0.117 | 99.6% | 99.5% | 99.7% | 1.40 | 2.1 h |
| 25,000 | 2 | 0.083 | 0.060 to 0.105 | 0.083 | 99.9% | 100.0% | 100.0% | 1.25 | 5.2 h |
| 50,000 | 1 | 0.062 | 0.062 to 0.062 | 0.068 | 99.9% | 100.0% | 100.0% | 1.10 | 10.4 h |

N runs redrawn from all 100,000 (200 repetitions; 3,111 sites fail in some runs and not in others):

| Runs N | Every site within 2 points | within 1 point | within 0.5 point | Worst site, 95th percentile (points) | Share of at-risk sites within 1 point |
|---|---|---|---|---|---|
| 1,000 | 0% | 0% | 0% | 5.35 | 89.4% |
| 2,000 | 0% | 0% | 0% | 3.77 | 94.5% |
| 5,000 | 80% | 0% | 0% | 2.27 | 98.6% |
| 10,000 | 100% | 2% | 0% | 1.64 | 99.7% |
| 15,000 | 100% | 39% | 0% | 1.34 | 99.9% |
| 20,000 | 100% | 77% | 0% | 1.20 | 100.0% |
| 30,000 | 100% | 99% | 0% | 0.91 | 100.0% |
| 40,000 | 100% | 100% | 2% | 0.86 | 100.0% |
| 50,000 | 100% | 100% | 22% | 0.75 | 100.0% |
| 62,131 | 100% | 100% | 48% | 0.65 | 100.0% |
| 75,000 | 100% | 100% | 72% | 0.56 | 100.0% |
| 100,000 | 100% | 100% | 94% | 0.51 | 100.0% |

Other horizons, 1 point: 6 h: N_site 9,604, N_share 3,090; 24 h: N_site 9,604, N_share 2,543; 48 h: N_site 9,604, N_share 3,142.

## Predictions

| | Verdict | What was found |
|---|---|---|
| R1 | held | syn2_t857w1_wl3p800 measured / binomial line 0.96 to 1.00 (allowed 0.8 to 1.2); geoclaw_2050 measured / binomial line 0.96 to 1.00 (allowed 0.8 to 1.2); syn2_t580w24_wl2p439 measured / binomial line 0.81 to 1.01 (allowed 0.5 to 1.6) |
| R2 | held | share of at-risk sites between 25 and 75 %, static: syn2_t580w24_wl2p439 68%, syn2_t857w1_wl3p800 8%, geoclaw_2050 7% |
| R3 | held | N_site at 1 point: static/syn2_t580w24_wl2p439 9,604, static/syn2_t857w1_wl3p800 9,604, static/geoclaw_2050 9,599, arrival/syn2_t580w24_wl2p439 9,604, arrival/syn2_t857w1_wl3p800 9,604, arrival/geoclaw_2050 9,602 |
| R4 | held | N_share at 1 point: static/syn2_t580w24_wl2p439 7,997, static/syn2_t857w1_wl3p800 2,308, static/geoclaw_2050 2,527, arrival/syn2_t580w24_wl2p439 7,705, arrival/syn2_t857w1_wl3p800 3,270, arrival/geoclaw_2050 2,110 |
| R5 | held | N_all at 1 point (first grid size): static/syn2_t580w24_wl2p439 30,000, static/syn2_t857w1_wl3p800 30,000, static/geoclaw_2050 30,000, arrival/syn2_t580w24_wl2p439 40,000, arrival/syn2_t857w1_wl3p800 30,000, arrival/geoclaw_2050 30,000 |
| R6 | held | seconds per run: static/syn2_t580w24_wl2p439 0.632, static/syn2_t857w1_wl3p800 0.712, static/geoclaw_2050 0.601, arrival/syn2_t580w24_wl2p439 0.651, arrival/syn2_t857w1_wl3p800 0.883, arrival/geoclaw_2050 0.752 |
| R7 | held | mean error at at-risk sites, all runs against labels: static/syn2_t580w24_wl2p439 3.84 against 3.87 (-0.03); static/syn2_t857w1_wl3p800 1.52 against 1.56 (-0.03); static/geoclaw_2050 4.19 against 4.23 (-0.04); arrival/syn2_t580w24_wl2p439 6.62 against 6.49 (+0.14); arrival/syn2_t857w1_wl3p800 3.31 against 3.32 (-0.01); arrival/geoclaw_2050 12.53 against 12.78 (-0.24) |
| R8 | held | share of at-risk sites within 1 point: static/syn2_t580w24_wl2p439 27%, static/syn2_t857w1_wl3p800 68%, static/geoclaw_2050 51%, arrival/syn2_t580w24_wl2p439 17%, arrival/syn2_t857w1_wl3p800 59%, arrival/geoclaw_2050 45% |
| R9 | held | simulator runs for the surrogate's mean error: static/syn2_t580w24_wl2p439 75, static/syn2_t857w1_wl3p800 48, static/geoclaw_2050 8, arrival/syn2_t580w24_wl2p439 23, arrival/syn2_t857w1_wl3p800 15, arrival/geoclaw_2050 1; for its share within 1 point: static/syn2_t580w24_wl2p439 104, static/syn2_t857w1_wl3p800 75, static/geoclaw_2050 16, arrival/syn2_t580w24_wl2p439 28, arrival/syn2_t857w1_wl3p800 33, arrival/geoclaw_2050 7 |
