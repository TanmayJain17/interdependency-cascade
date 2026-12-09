#!/usr/bin/env python3
"""
week36_runcount_theory_v1.py - the run counts that follow from theory alone, for the run-count study, and the
self-check that the functions give the textbook values. Imported by the gate and analysis scripts; run on its own it
prints the table and exits 1 if a check fails. Standard library and numpy only (scipy only for the exact binomial).

One simulator run gives one 0/1 outcome per site and horizon. Runs are independent of each other (sites inside a run
are not), so for one site with failure probability p the N-run estimate q = failures / N is a binomial share:

    Var(q) = p (1 - p) / N                              standard error  sqrt(p (1 - p) / N)

  n_abs(p, e)      runs for a 95 % interval of half-width e (absolute, e.g. 0.01 = 1 percentage point):
                   N = z^2 p (1 - p) / e^2,  z = 1.959964          (normal approximation; largest at p = 0.5)
  n_rel(p, d)      runs for a 95 % interval of half-width d x p (relative):  N = z^2 (1 - p) / (d^2 p)
  z_all(m)         the z that makes m intervals hold at once with 95 % (Bonferroni): Phi^-1(1 - 0.05 / (2 m))
  n_hoeffding(m,e) runs that guarantee all m estimates within e at once with 95 %, whatever the p's and whatever the
                   dependence between sites (Hoeffding's inequality and a union bound): N >= ln(2 m / 0.05) / (2 e^2)
  n_zero(u)        runs with no failure needed to bound p below u with 95 %: N = ln(0.05) / ln(1 - u)   (about 3 / u)
  coverage(p,N,e)  exact binomial probability that |q - p| <= e
  mean_abs_dev     mean of |q - p| under the normal approximation: sqrt(2 / pi) x standard error

  python scripts/week36_runcount_theory_v1.py
"""
import math
import sys
from statistics import NormalDist

import numpy as np

Z95 = NormalDist().inv_cdf(0.975)
TIE = 1e-9          # an estimate exactly on the tolerance counts as inside (240 / 1000 against 0.25 at 1 point); floats would drop it
N_SITES = 6231
N_HORIZONS = 4


def n_abs(p, e, z=Z95):
    return math.ceil(z * z * p * (1 - p) / (e * e) - 1e-9)


def n_rel(p, d, z=Z95):
    return math.ceil(z * z * (1 - p) / (d * d * p) - 1e-9)


def z_all(m, level=0.95):
    return NormalDist().inv_cdf(1 - (1 - level) / (2 * m))


def n_hoeffding(m, e, level=0.95):
    return math.ceil(math.log(2 * m / (1 - level)) / (2 * e * e) - 1e-9)


def n_zero(u, level=0.95):
    return math.ceil(math.log(1 - level) / math.log(1 - u) - 1e-9)


def coverage(p, n, e):
    """Exact P(|X / n - p| <= e), X ~ Binomial(n, p). p may be an array; n and e scalars."""
    from scipy.stats import binom
    p = np.asarray(p, dtype=np.float64)
    hi = np.floor(n * (p + e) + n * TIE)
    lo = np.ceil(n * (p - e) - n * TIE)
    out = binom.cdf(hi, n, p) - binom.cdf(lo - 1, n, p)
    return np.where((p <= 0) | (p >= 1), 1.0, out)


def coverage_normal(p, n, e, m=None):
    """Normal approximation of P(|q - reference| <= e); with m, the reference is itself an m-run estimate.
    Rises with n for every p, so a run count can be found from it by bisection."""
    from scipy.special import erf
    p = np.asarray(p, dtype=np.float64)
    sd = np.sqrt(p * (1 - p) * (1.0 / n + (1.0 / m if m else 0.0)))
    with np.errstate(divide="ignore", invalid="ignore"):
        out = erf(e / (sd * math.sqrt(2.0)))
    return np.where(sd > 0, out, 1.0)


def mean_abs_dev(p, n, m=None):
    p = np.asarray(p, dtype=np.float64)
    return math.sqrt(2 / math.pi) * np.sqrt(p * (1 - p) * (1.0 / n + (1.0 / m if m else 0.0)))


def table():
    rows = []
    for p in (0.5, 0.25, 0.10, 0.01, 0.001):
        rows.append({"p": p, "abs_2pt": n_abs(p, 0.02), "abs_1pt": n_abs(p, 0.01), "abs_0p5pt": n_abs(p, 0.005), "abs_0p1pt": n_abs(p, 0.001),
                     "rel_20pct": n_rel(p, 0.2), "rel_10pct": n_rel(p, 0.1)})
    zb = z_all(N_SITES)
    return {"z_one_site": Z95, "z_all_sites_bonferroni": zb, "bonferroni_multiplier": (zb / Z95) ** 2,
            "all_sites_bonferroni_1pt_p50": n_abs(0.5, 0.01, zb), "all_sites_hoeffding_1pt": n_hoeffding(N_SITES, 0.01),
            "all_sites_and_horizons_hoeffding_1pt": n_hoeffding(N_SITES * N_HORIZONS, 0.01), "zero_failures_bound_0p1pct": n_zero(0.001), "rows": rows}


def self_check(verbose=True):
    """Textbook values the functions must give, a simulation check of the variance formula, and the one cell of the
    shared chat that does not follow from its own formula (0.1 % site at 1 point: 39 runs, not 4)."""
    zb = z_all(N_SITES)
    checks = [
        ("50 % site, 1 point", n_abs(0.5, 0.01), 9604), ("50 % site, 0.1 point", n_abs(0.5, 0.001), 960365),
        ("25 % site, 1 point", n_abs(0.25, 0.01), 7203), ("10 % site, 1 point", n_abs(0.10, 0.01), 3458),
        ("1 % site, 1 point", n_abs(0.01, 0.01), 381), ("0.1 % site, 1 point (the chat prints 4)", n_abs(0.001, 0.01), 39),
        ("0.1 % site, 0.1 point", n_abs(0.001, 0.001), 3838), ("1 % site within 10 % of p", n_rel(0.01, 0.1), 38031),
        ("0.1 % site within 20 % of p", n_rel(0.001, 0.2), 95941), ("all 6,231 sites, 1 point, Bonferroni at 50 %", n_abs(0.5, 0.01, zb), 49831),
        ("all 6,231 sites, 1 point, Hoeffding", n_hoeffding(N_SITES, 0.01), 62131),
        ("all 24,924 site-horizons, 1 point, Hoeffding", n_hoeffding(N_SITES * N_HORIZONS, 0.01), 69063),
        ("no failure in N runs bounds p below 0.03 %", n_zero(0.0003), 9985),
    ]
    ok = True
    for name, got, want in checks:
        good = got == want; ok &= good
        if verbose:
            print(f"  {'ok  ' if good else 'FAIL'} {name}: {got:,} (expected {want:,})")
    # the variance formula against simulated coin flips: 20,000 estimates of N = 1,000 runs at p = 0.25
    rng = np.random.default_rng(7)
    q = rng.binomial(1000, 0.25, size=20000) / 1000
    sd_sim, sd_th = float(q.std()), math.sqrt(0.25 * 0.75 / 1000)
    cov_sim = float((np.abs(q - 0.25) <= 0.01 + TIE).mean()); cov_th = float(coverage(0.25, 1000, 0.01)); cov_n = float(coverage_normal(0.25, 1000, 0.01))
    good = abs(sd_sim / sd_th - 1) < 0.02 and abs(cov_sim - cov_th) < 0.01 and abs(float(coverage(0.5, 9604, 0.01)) - 0.95) < 0.005
    ok &= good
    if verbose:
        print(f"  {'ok  ' if good else 'FAIL'} simulated coin flips, p = 25 %, N = 1,000: sd {100 * sd_sim:.3f} points (formula {100 * sd_th:.3f}); "
              f"within 1 point in {cov_sim:.1%} of estimates (exact binomial {cov_th:.1%}, normal approximation {cov_n:.1%}); "
              f"exact share within 1 point at p = 50 %, N = 9,604: {float(coverage(0.5, 9604, 0.01)):.2%}")
    return ok


if __name__ == "__main__":
    t = table()
    print(f"z for one site at 95 %: {t['z_one_site']:.6f}; z for all {N_SITES:,} sites at once (Bonferroni): {t['z_all_sites_bonferroni']:.3f} "
          f"(run-count multiplier {t['bonferroni_multiplier']:.2f})")
    print(f"{'p':>7} | {'+-2 pt':>8} {'+-1 pt':>8} {'+-0.5 pt':>9} {'+-0.1 pt':>10} | {'within 20 % of p':>17} {'within 10 % of p':>17}")
    for r in t["rows"]:
        print(f"{r['p']:>7.1%} | {r['abs_2pt']:>8,} {r['abs_1pt']:>8,} {r['abs_0p5pt']:>9,} {r['abs_0p1pt']:>10,} | {r['rel_20pct']:>17,} {r['rel_10pct']:>17,}")
    print(f"all sites at once, 1 point: Bonferroni at p = 50 % {t['all_sites_bonferroni_1pt_p50']:,}; Hoeffding {t['all_sites_hoeffding_1pt']:,} "
          f"(all four horizons too: {t['all_sites_and_horizons_hoeffding_1pt']:,})")
    good = self_check()
    print("THEORY CHECK: PASS" if good else "THEORY CHECK: FAIL")
    sys.exit(0 if good else 1)
