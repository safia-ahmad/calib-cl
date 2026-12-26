"""Addendum 6: repeat the planned analysis for seeds 6-15, and pooled 1-15 (post hoc).

Usage:
  python scripts/extra_seeds.py --data /content/data --models $D/models --out $D/stream_runs
"""
import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from calcl import analysis as A  # noqa: E402

SETS = {"seeds1-5": range(1, 6), "seeds6-15": range(6, 16), "seeds1-15_posthoc": range(1, 16)}


def main(a):
    man = pd.read_csv(os.path.join(a.data, "pcam_compact_manifest.csv"), usecols=["wsi", "label"])
    for name, seeds in SETS.items():
        A.SEEDS = list(seeds)
        res_dir = os.path.join(a.out, "analysis_addendum6", name)
        os.makedirs(res_dir, exist_ok=True)
        print(f"\n===== {name} =====")
        print(f"largest S Brier change in any frozen run = {A.frozen_check(a.out):.6f} (must be ~0)")
        dt = A.drift_table(a.out)
        dt.to_csv(os.path.join(res_dir, "drift_per_seed.csv"), index=False)
        res, h3 = A.hypotheses(dt)
        h3.to_csv(os.path.join(res_dir, "H3_cells.csv"), index=False)
        t4 = A.h4_table(a.out, a.models, man.label.to_numpy(), man.wsi.to_numpy())
        t4.to_csv(os.path.join(res_dir, "H4_per_seed.csv"), index=False)
        s4 = A.h4_summary(t4)
        s4.to_csv(os.path.join(res_dir, "H4_summary.csv"), index=False)
        json.dump({k: (list(v) if isinstance(v, tuple) else v) for k, v in res.items()},
                  open(os.path.join(res_dir, "verdicts.json"), "w"), indent=2, default=float)
        for k, v in res.items():
            print(f"{k}: {v}")
        print(h3.to_string(index=False))
        print(s4.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="/content/data")
    p.add_argument("--models", required=True)
    p.add_argument("--out", required=True)
    main(p.parse_args())
