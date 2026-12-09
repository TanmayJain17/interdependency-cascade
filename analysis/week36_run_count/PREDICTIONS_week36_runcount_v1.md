# Week 36: how many simulator runs does a new flood map need? Design and predictions, written before the runs

Wed 9 Dec 2026. Branch `feat/week36-run-count`, from `main` (`5ab44b7`). Written and committed before any chunk of the
run-count campaign exists and before the surrogate has been scored against anything but its 1,000-run labels.

## The question (Dr. Lin, restated)

The surrogate is already trained. A new storm arrives as a new flood map. The surrogate returns every site's failure
probability in one pass of about 12 ms. If the simulator is used on the same map instead:

1. how many runs does it need before each site's failure probability is stable to a stated tolerance, and
2. how much computing time is that?

The tolerance is chosen first (1 percentage point, written "1 point" below), independently of the surrogate. The Week 35
study answered a different question (how many runs until the simulator is as accurate as the surrogate: about 50). Both
numbers are reported here on one yardstick, because the comparison only says something about the surrogate if the
surrogate is measured against the same tolerance.

## Design (fixed)

- **Storms** (all three held out from training): `syn2_t580w24_wl2p439` (tipping zone, two outcome groups),
  `syn2_t857w1_wl3p800` (large, ordinary), `geoclaw_2050` (the other surge model; the surrogate's worst test storm).
- **Label modes:** static and arrival. Power layer: the project's own rule, as on the poster.
- **Runs:** 100 independent chunks of 1,000 runs per storm and mode (600 chunks, 600,000 runs). Chunk k draws with
  generators 42 + 1000k / 43 + 1000k; chunk 0 is the production draw. Test pool = chunks 0 to 49, reference pool =
  chunks 50 to 99; the pools share no draw.
- **Horizons:** failed by 6, 24, 48, 96 h after the peak, by the surrogate's label rule. Headline horizon: 96 h.
- **Surrogate:** the poster checkpoints, arm `a1a_lognormal_l1`, cells `static_plain` and `arrival_timing`, seeds 1 and 2,
  frozen. Scored against the mean of all 100,000 runs of the storm (it has seen none of them).

### Yardsticks (i runs over the 6,231 sites; p_i = share of all 100,000 runs in which site i has failed by the horizon)

- **At-risk sites:** sites whose reference-pool frequency is above 5 %.
- **Mean error:** mean over at-risk sites of |estimate_i - reference_i|, in points.
- **Share within 1 point:** share of at-risk sites with |estimate_i - reference_i| <= 0.01. The same for 2 and 0.5 points.
- **Worst site:** max over all sites of |estimate_i - reference_i|.

### Run counts reported for a tolerance e (headline e = 1 point), 95 % level

- **N_site:** runs for which the 95 % interval of the hardest single site has half-width e:
  1.96^2 x max_i p_i (1 - p_i) / e^2. This is the number in Dr. Lin's table (9,604 at p = 50 %).
- **N_share:** smallest N at which the expected share of at-risk sites within e of the truth is 95 %
  (exact binomial, site by site, from the p_i).
- **N_all:** smallest N at which all 6,231 sites are within e at once in 95 % of repetitions. Estimated by drawing N
  runs with replacement from the 100,000 (200 repetitions per N, N on a fixed grid), which keeps the dependence between
  sites. Bounds that assume nothing about that dependence are printed beside it: Bonferroni (49,831 at p = 50 %) and
  Hoeffding with a union bound (62,131).
- **Measured check:** for N up to 10,000 the test pool is cut into disjoint blocks of N runs and scored against the
  reference pool; the measured error must sit on the binomial line.
- **Time:** measured seconds per run on one Torch CPU core, from the chunk logs. Reported as core-hours. Runs are
  independent, so on k cores the wait is that divided by k; both are stated.

## What has been seen

- Week 35 (static, three storms, 10,000 runs each on the Mac): the simulator's error follows the binomial line within
  16 % from 200 runs up on the two ordinary storms; the surrogate's error at at-risk sites equals that of 61 runs
  (`syn2_t580w24_wl2p439`) and 5 to 7 runs (`geoclaw_2050`).
- The surrogate's tracked scores against its 1,000-run labels at 96 h, mean of two seeds
  (`data/hpc_results_aug2026/gnn_fragility_numbers_v1`), mean error at at-risk sites in points:
  static 3.87 / 1.56 / 4.23 and arrival 6.49 / 3.32 / 12.78 for t580w24 / t857w1 / geoclaw_2050.
- Today, in the cloud workspace: 20 runs of chunk 0 of `syn2_t580w24_wl2p439` reproduce the tracked production counts
  run for run in both modes, and the static records equal the Week 35 chunk script's on every site and horizon.
- Theory numbers recomputed by hand and by script: 9,604 (50 % site, 1 point), 39 (0.1 % site, 1 point; the shared chat
  prints 4), 49,831 and 62,131 (all sites at once).

Nothing below has been seen.

## R. Predictions

Simulator:

- **R1 (the binomial line holds to 10,000 runs).** Static, `syn2_t857w1_wl3p800` and `geoclaw_2050`: at every N from
  1,000 to 10,000 the measured mean error at at-risk sites (mean over blocks) is within 20 % of the binomial line.
  `syn2_t580w24_wl2p439`: between 0.5 and 1.6 times the line (few blocks, and about 1,200 sites move together).
- **R2 (site probabilities, static, 96 h).** In the two ordinary storms fewer than 15 % of at-risk sites have p between
  25 % and 75 %. In `syn2_t580w24_wl2p439` more than 60 % of at-risk sites do. So no single "typical" probability
  describes a storm, and the hardest case (near 50 %) is where the tipping-zone storm keeps most of its sites.
- **R3 (N_site).** Between 9,000 and 9,604 runs at 1 point in all six storm-mode cases: every storm has a site near 50 %.
- **R4 (N_share at 1 point).** `syn2_t580w24_wl2p439`: between 7,000 and 9,600 in both modes. Static
  `syn2_t857w1_wl3p800` and `geoclaw_2050`: below 5,000. No prediction for those two storms in arrival mode (arrival
  labels have a second outcome group in large storms, whose share is not on record for these two).
- **R5 (N_all at 1 point).** The first grid size at which all sites are within 1 point in 95 % of repetitions is 20,000,
  30,000 or 40,000 in every case: above N_site, below the Bonferroni bound.
- **R6 (time).** Seconds per run on one Torch core: static between 0.25 and 1.0, arrival (looks to 96 h) between 0.3 and
  1.3. So N_site costs between 0.7 and 3.5 core-hours per storm, and N_all between 1.4 and 14.

Surrogate:

- **R7 (a better reference does not rescue it).** Each cell's mean error at at-risk sites against the 100,000-run
  reference is within 0.3 points of its tracked value against the 1,000-run labels for `syn2_t857w1_wl3p800` and
  `geoclaw_2050`, and within 0.6 points for `syn2_t580w24_wl2p439`. The error is the model's, not the labels' noise.
- **R8 (share within 1 point, at-risk sites, 96 h, static).** `syn2_t857w1_wl3p800` 40 to 75 %, `geoclaw_2050` 20 to
  60 %, `syn2_t580w24_wl2p439` 5 to 40 %. Arrival is lower than static in each storm.
- **R9 (equal accuracy).** Simulator runs with the surrogate's mean error at at-risk sites, static: 40 to 90
  (`syn2_t580w24_wl2p439`), 40 to 120 (`syn2_t857w1_wl3p800`), 4 to 10 (`geoclaw_2050`). On the share-within-1-point
  yardstick: fewer than 500 runs in every static case and fewer than 200 in every arrival case. In time: under
  3 minutes on one core in every case.

## How the outcome will be read

- If R3 to R6 hold, Dr. Lin's statement is supported as stated: a stable site-level map of one new storm costs the
  simulator about 10,000 runs (hours on one core) per site and several times that for all sites at once.
- If R7 to R9 also hold, the surrogate cannot be described as a replacement for that map: it sits at the accuracy of
  tens to hundreds of runs. The paper's claim then has to rest on what is measured: a fixed error delivered in
  milliseconds, against an error that falls as 1 / sqrt(N) at a cost that grows with N and with the number of storms.
- If R7 fails in the surrogate's favour (its error against the 100,000-run reference is clearly lower than against its
  labels), the surrogate is averaging out label noise, and the equal-accuracy run count rises accordingly.
- A miss is reported as a miss.

## Note added the same day, before the commit

After the text above was written and before it was committed, the analysis script was tried in the cloud workspace on
a smoke-sized input: 4 chunks of 30 runs per storm and mode (120 runs per case). No prediction was changed afterwards.
What those 120 runs showed, for the record: chunk 0 identical to the tracked production counts in 30 of 30 runs in all
six cases; share of at-risk sites between 25 and 75 % (static) 68 % / 8 % / 7 % for t580w24 / t857w1 / geoclaw_2050;
N_site 9,601 to 9,604; N_share from the 120-run probabilities 7,071 / 2,436 / 2,504 static and 6,962 / 3,417 / 2,678
arrival. With 120 runs per case these are not results; the verdicts are read from the 100,000-run campaign only.
