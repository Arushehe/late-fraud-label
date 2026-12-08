"""Run the comparison and write results/<split>.csv.

python run_experiment.py --split dev    # weeks used while building
python run_experiment.py --split test   # later weeks, used for the README
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from latelabels.data import load
from latelabels.delays import draw_report_day
from latelabels.features import Features
from latelabels.simulate import METHODS, run

SPLITS = {"dev": [105, 112, 119], "test": [133, 140, 147, 154, 161, 168, 175]}


def one(features, method, mean, never, seed, cutoffs, alerts):
    fraud = features.df["fraud"].to_numpy()
    scenario = features.df["scenario"].to_numpy()
    report = draw_report_day(features.day, fraud, mean,
                             np.random.default_rng(1000 + seed), never)
    start, rows = time.time(), []
    for d, chosen in run(features, report, method, cutoffs, alerts, seed):
        today = features.day == d
        row = {"method": method.name, "mean_delay": mean, "never": never,
               "seed": seed, "alerts": alerts, "day": d,
               "fraud": int(fraud[today].sum()), "caught": int(fraud[chosen].sum())}
        for s in (1, 2, 3):
            row[f"fraud_s{s}"] = int((scenario[today] == s).sum())
            row[f"caught_s{s}"] = int((scenario[chosen] == s).sum())
        rows.append(row)
    recall = sum(r["caught"] for r in rows) / sum(r["fraud"] for r in rows)
    print(f"{method.name} | delay {mean}, seed {seed}: {recall:.3f} "
          f"({time.time() - start:.0f}s)", flush=True)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=SPLITS, default="test")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--delays", type=int, nargs="+", default=[7, 30, 60])
    ap.add_argument("--never", type=float, default=0.0, help="share of fraud never reported")
    ap.add_argument("--alerts", type=int, default=100, help="alerts per day")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--out", help="name of the results file")
    a = ap.parse_args()
    features = Features(load())
    # The ceiling ignores the delay, so it is run once per seed.
    jobs = [(METHODS[0], 0, 0.0, s) for s in range(a.seeds)]
    jobs += [(m, d, a.never, s) for d in a.delays for s in range(a.seeds) for m in METHODS[1:]]
    parts = Parallel(n_jobs=a.jobs)(
        delayed(one)(features, m, d, n, s, SPLITS[a.split], a.alerts) for m, d, n, s in jobs)
    out = Path("results") / f"{a.out or a.split}.csv"
    out.parent.mkdir(exist_ok=True)
    pd.DataFrame([r for part in parts for r in part]).to_csv(out, index=False)
    print("wrote", out)
