"""Post hoc precision analysis for the Camelyon17-WILDS replication.

How many seeds would a future replication need for criterion R1
(mean drift-attributable change in Brier score under FT >= 0.005 AND
95% t lower bound > 0) to be met with a given probability?

Inputs : seeds.csv from the replication analysis (one row per pair and seed,
         column ft_d_brier = drift-attributable change in Brier score on S).
Method : per pair, take the between-seed SD of ft_d_brier and an assumed true
         effect, then find the smallest n at which a two-sided 95% one-sample
         t-test (equivalently, the t lower bound > 0) reaches the target power,
         using the noncentral t distribution.
         Two assumed effects are reported:
           (a) the pair's own observed mean (only meaningful if it is >= 0.005);
           (b) the PCam primary-setting effect, 0.026.
Caveat : SDs from five seeds are imprecise, so these numbers are optimistic
         lower bounds. R2 (DSC lost and the Fieller limit) needs more seeds.

Usage  : python scripts/precision_analysis.py path/to/seeds.csv [out.csv]
"""
import sys

import numpy as np
import pandas as pd
from scipy import stats

PCAM_EFFECT = 0.026
SESOI = 0.005
POWERS = (0.8, 0.9)
N_MAX = 1000


def seeds_needed(effect, sd, power):
    if effect <= 0 or sd <= 0:
        return None
    for n in range(3, N_MAX + 1):
        t_crit = stats.t.ppf(0.975, n - 1)
        nc = effect / (sd / np.sqrt(n))
        if 1 - stats.nct.cdf(t_crit, n - 1, nc) >= power:
            return n
    return None


def main():
    seeds = pd.read_csv(sys.argv[1])
    rows = []
    for cell, g in seeds.groupby("cell"):
        m, sd = g.ft_d_brier.mean(), g.ft_d_brier.std(ddof=1)
        row = {"pair": cell, "n_seeds": len(g), "mean_dBS": round(m, 4), "sd_dBS": round(sd, 4)}
        for p in POWERS:
            row[f"n_own_effect_power{int(p*100)}"] = seeds_needed(m, sd, p) if m >= SESOI else None
            row[f"n_pcam_effect_power{int(p*100)}"] = seeds_needed(PCAM_EFFECT, sd, p)
        rows.append(row)
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    if len(sys.argv) > 2:
        out.to_csv(sys.argv[2], index=False)


if __name__ == "__main__":
    main()
