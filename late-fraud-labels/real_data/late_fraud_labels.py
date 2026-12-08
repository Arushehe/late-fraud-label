# Late fraud labels on real online payments (IEEE-CIS).
# Question: when fraud is reported late, does the damage come from the training
# labels or from history features such as "recent fraud on this card"?
# The payments and fraud labels are real. The reporting delays are simulated.
import glob
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier

NEVER = 10**6             # not reported as fraud
CLEARED = NEVER + 1       # reviewed and found genuine
START = 30                # first 30 days only fill the history windows
MIN_TRAIN_DAYS = 28
KEEP_UNREPORTED = 0.2     # train on 20% of unreported rows, each with weight 5
WINDOWS = (7, 30, 180)
TEST_WEEKS = [133, 140, 147, 154, 161, 168, 175]
DEV_WEEKS = [105, 112, 119]

# name: (training labels, features see fraud at once?, feed back reviews?)
METHODS = {
    "Ignore the delay": ("naive", False, False),
    "Wait for labels": ("wait", False, False),
    "Correct for missing labels": ("correct", False, False),
    "Feed back reviewed alerts": ("naive", False, True),
    "Feed back + correct": ("correct", False, True),
    "Diagnostic: perfect training labels": ("truth", False, False),
    "Diagnostic: perfect history features": ("naive", True, False),
}
CEILING = "Instant labels (ceiling)"


def load(path=None):
    path = path or glob.glob("/kaggle/input/**/train_transaction.csv", recursive=True)[0]
    cats = ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain"]
    cats += [f"M{i}" for i in range(1, 10)]
    nums = ["TransactionAmt", "card1", "card2", "card3", "card5", "addr1", "addr2",
            "dist1", "dist2"]
    nums += [f"C{i}" for i in range(1, 15)] + [f"D{i}" for i in range(1, 16)]
    raw = pd.read_csv(path, usecols=["isFraud", "TransactionDT"] + cats + nums)
    raw = raw.sort_values("TransactionDT", kind="stable").reset_index(drop=True)
    day = (raw["TransactionDT"] // 86400).to_numpy(np.int64)
    day = day - day.min()
    x = raw[nums].astype(np.float32)
    for c in cats:
        x[c] = raw[c].astype("category").cat.codes.astype(np.float32)
    x["hour"] = (raw["TransactionDT"] // 3600 % 24).astype(np.float32)
    # There is no customer ID. D1 behaves like days since the card was first
    # seen, so day - D1 is roughly constant for one client.
    blank = raw[["addr1", "D1"]].fillna(-999)
    client = pd.DataFrame({"a": raw["card1"], "b": blank["addr1"],
                           "c": np.where(raw["D1"].isna(), -999, day - blank["D1"])})
    ids = {"client": client.groupby(["a", "b", "c"]).ngroup().to_numpy(),
           "card": raw.groupby("card1").ngroup().to_numpy()}
    return x.to_numpy(np.float32), day, raw["isFraud"].to_numpy(np.int8), ids


class History:
    """Known fraud per client and card, using only what was known before day d."""

    def __init__(self, day, ids):
        self.day, self.ids = day, ids
        self.days = int(day.max()) + 1
        self.first = np.searchsorted(day, np.arange(self.days + 1))
        self.size = {k: int(v.max()) + 1 for k, v in ids.items()}

    def on(self, d, known):
        today = slice(self.first[d], self.first[d + 1])
        out = []
        for who, ids in self.ids.items():
            for w in WINDOWS:
                past = slice(self.first[max(d - w, 0)], self.first[d])
                bad_rows = known[past] < d
                count = np.bincount(ids[past], minlength=self.size[who])[ids[today]]
                bad = np.bincount(ids[past][bad_rows], minlength=self.size[who])[ids[today]]
                out += [bad, bad / np.maximum(count, 1)]
                if w == max(WINDOWS):
                    out.append(count)
            fine = np.bincount(ids[past][known[past] == CLEARED],
                               minlength=self.size[who])[ids[today]]
            out.append(bad / (bad + fine + 1))  # fraud share among settled payments
        return np.column_stack(out).astype(np.float32)

    def all(self, known):
        return np.vstack([self.on(d, known) for d in range(self.days)])


def draw_report_day(day, fraud, mean, rng, never=0.0):
    delay = np.floor(rng.gamma(2.0, mean / 2.0, len(day))).astype(np.int64)
    missing = rng.random(len(day)) < never
    return np.where((fraud == 1) & ~missing, day + delay, NEVER)


def reported_share(delay, age):
    """F(t), the share of fraud reported within t days (right-truncated data)."""
    top = int(age.max())
    ended = np.bincount(delay, minlength=top + 1)
    young = np.concatenate([[0], np.cumsum(np.bincount(age, minlength=top + 1))[:-1]])
    risk = np.cumsum(ended) - young
    hazard = np.divide(ended, risk, out=np.zeros(top + 1), where=risk > 0)
    return np.append(np.cumprod((1 - hazard)[::-1])[::-1][1:], 1.0)


def fit(x, y, weight, seed):
    return HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=50,
        l2_regularization=1.0, early_stopping=False, random_state=seed
    ).fit(x, y, sample_weight=weight)


def train(x, day, fraud, known, report, cutoff, target, rng, seed):
    """Train at the start of day `cutoff`, using only labels known by then."""
    rows = np.flatnonzero((day >= START) & (day < cutoff))
    y = fraud[rows] if target == "truth" else (known[rows] < cutoff).astype(np.int8)
    use = (y == 1) | (rng.random(len(rows)) < KEEP_UNREPORTED)
    rows, y = rows[use], y[use]
    weight = np.where(y == 1, 1.0, 1 / KEEP_UNREPORTED)
    if target in ("naive", "truth"):
        return fit(x[rows], y, weight, seed)
    age = cutoff - 1 - day[rows]
    seen = np.flatnonzero((day < cutoff) & (report < cutoff))
    share = reported_share(report[seen] - day[seen], cutoff - 1 - day[seen])
    share = np.append(share, np.ones(max(0, cutoff - len(share))))
    wait = min(int(np.argmax(share >= 0.8)), cutoff - START - MIN_TRAIN_DAYS)
    old = age >= wait
    model = fit(x[rows[old]], y[old], weight[old], seed)
    if target == "wait":
        return model
    for _ in range(2):  # expectation-maximisation
        p, f = model.predict_proba(x[rows])[:, 1], share[age]
        q = np.where((y == 1) | (known[rows] == CLEARED), 0, p * (1 - f) / (1 - p * f))
        extra = q > 1e-4
        model = fit(np.concatenate([x[rows], x[rows[extra]]]),
                    np.concatenate([y, np.ones(extra.sum(), np.int8)]),
                    np.concatenate([weight * (1 - q), (weight * q)[extra]]), seed)
    return model


def run(base, hist, fraud, report, method, weeks, seed, budget=100, review_from=63):
    """Fraud caught per day. Reviews feed back that day's alerts."""
    target, fresh, review = method
    day, k = hist.day, base.shape[1]
    rng = np.random.default_rng(seed)
    known = report.copy()
    truth = np.where(fraud == 1, day, NEVER)
    x = np.hstack([base, hist.all(truth if fresh else known)])
    rows = []
    for cutoff in (range(review_from, max(weeks) + 1, 7) if review else weeks):
        model = train(x, day, fraud, known, report, cutoff, target, rng, seed)
        for d in range(cutoff, min(cutoff + 7, hist.days)):
            lo, hi = hist.first[d], hist.first[d + 1]
            if review:
                x[lo:hi, k:] = hist.on(d, known)
            order = lo + np.argsort(-model.predict_proba(x[lo:hi])[:, 1], kind="stable")
            if review:  # an analyst settles each alert today; usable tomorrow
                top = order[:budget]
                hit = top[fraud[top] == 1]
                known[hit] = np.minimum(known[hit], d)
                known[top[fraud[top] == 0]] = CLEARED
            if cutoff in weeks:
                rows.append({"day": d, "fraud": int(fraud[lo:hi].sum()),
                             "caught": int(fraud[order[:budget]].sum())})
    return rows


def one(data, hist, name, method, mean, seed, weeks, never, budget):
    base, day, fraud, _ = data
    report = draw_report_day(day, fraud, mean, np.random.default_rng(1000 + seed), never)
    rows = run(base, hist, fraud, report, method, weeks, seed, budget)
    return [{"method": name, "delay": mean, "seed": seed, **r} for r in rows]


def experiment(data, weeks, delays=(7, 30, 60), seeds=3, never=0.0, budget=100):
    hist, out, start = History(data[1], data[3]), [], time.time()
    jobs = [(CEILING, ("truth", True, False), 0, s) for s in range(seeds)]
    jobs += [(n, m, d, s) for d in delays for s in range(seeds) for n, m in METHODS.items()]
    for rows in Parallel(n_jobs=4, return_as="generator")(
            delayed(one)(data, hist, *job, weeks, never, budget) for job in jobs):
        out += rows
        got = sum(r["caught"] for r in rows) / sum(r["fraud"] for r in rows)
        print(f"{time.time() - start:6.0f}s | delay {rows[0]['delay']:>2} seed "
              f"{rows[0]['seed']} | {rows[0]['method']}: {got:.3f}", flush=True)
    return pd.DataFrame(out)


def summary(df):
    g = df.groupby(["method", "delay", "seed"])[["caught", "fraud"]].sum()
    print((g["caught"] / g["fraud"]).groupby(["method", "delay"]).mean()
          .unstack().mul(100).round(1).to_string())
    rng = np.random.default_rng(0)
    for delay in sorted(set(df["delay"]) - {0}):
        d = df[df["delay"] == delay].groupby(["method", "day"])[["caught", "fraud"]].mean()
        b = d.loc["Ignore the delay"]
        pick = rng.integers(0, len(b), (4000, len(b)))
        for m in list(METHODS)[1:]:
            diff, n = (d.loc[m]["caught"] - b["caught"]).to_numpy(), b["fraud"].to_numpy()
            lo, hi = np.percentile(diff[pick].sum(1) / n[pick].sum(1) * 100, [2.5, 97.5])
            print(f"delay {delay:>2} | {m:<37} {100 * diff.sum() / n.sum():+5.1f} points "
                  f"({lo:+.1f} to {hi:+.1f})")


if __name__ == "__main__":
    import sys

    data = load(sys.argv[1] if len(sys.argv) > 1 else None)
    print("Development weeks")
    summary(experiment(data, DEV_WEEKS, delays=(30,), seeds=1))
    print("Held-out weeks")
    test = experiment(data, TEST_WEEKS)
    test.to_csv("results_test.csv", index=False)
    summary(test)
    print("Held-out weeks, 20% of fraud never reported")
    summary(experiment(data, TEST_WEEKS, delays=(30,), never=0.2, seeds=2))
