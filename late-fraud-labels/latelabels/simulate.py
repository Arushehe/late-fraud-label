"""Retrain weekly, score the next week, and alert on a fixed number per day."""
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .delays import NEVER, hidden_fraud_probability, reported_share

START = 30              # the first 30 days only fill the history windows
MIN_TRAIN_DAYS = 28
KEEP_UNREPORTED = 0.10  # train on 10% of unreported rows, each with weight 10


@dataclass(frozen=True)
class Method:
    name: str
    target: str = "naive"         # naive | wait | correct | truth
    fresh_features: bool = False  # unrealistic: features see fraud immediately
    review: bool = False          # reviewed alerts give a label the next day
    probe: float = 0.0            # share of alerts spent checking suspect terminals


METHODS = [
    Method("Instant labels (ceiling)", "truth", fresh_features=True),
    Method("Ignore the delay", "naive"),
    Method("Wait for labels", "wait"),
    Method("Correct for missing labels", "correct"),
    Method("Feed back reviewed alerts", "naive", review=True),
    Method("Feed back + probe terminals", "naive", review=True, probe=0.1),
    # Diagnostics: repair one side of the problem at a time.
    Method("Diagnostic: perfect training labels", "truth"),
    Method("Diagnostic: perfect history features", "naive", fresh_features=True),
]


def fit(x, y, weight, seed):
    model = HistGradientBoostingClassifier(
        max_iter=120, learning_rate=0.08, max_leaf_nodes=15,
        min_samples_leaf=100, l2_regularization=1.0, early_stopping=False,
        random_state=seed)
    return model.fit(x, y, sample_weight=weight)


def wait_days(share, cutoff):
    """Wait until 80% of fraud is reported, but keep 28 days to train on."""
    return min(int(np.argmax(share >= 0.8)), cutoff - START - MIN_TRAIN_DAYS)


def train(x, day, fraud, known, report, cleared, cutoff, method, rng, seed):
    """Train at the start of day `cutoff`, using only labels known by then.

    `x` holds each row's features as they were on the day it happened.
    """
    rows = np.flatnonzero((day >= START) & (day < cutoff))
    if method.target == "truth":
        y = fraud[rows]
    else:
        y = (known[rows] < cutoff).astype(np.int8)
    use = (y == 1) | (rng.random(len(rows)) < KEEP_UNREPORTED)
    rows, y = rows[use], y[use]
    weight = np.where(y == 1, 1.0, 1 / KEEP_UNREPORTED)
    if method.target in ("naive", "truth"):
        return fit(x[rows], y, weight, seed)

    # Estimate the delay only from customer reports, never from fast reviews.
    age = cutoff - 1 - day[rows]
    seen = np.flatnonzero((day < cutoff) & (report < cutoff))
    share = reported_share(report[seen] - day[seen], cutoff - 1 - day[seen])
    share = np.append(share, np.ones(max(0, cutoff - len(share))))
    old = age >= wait_days(share, cutoff)
    model = fit(x[rows[old]], y[old], weight[old], seed)
    if method.target == "wait":
        return model

    # Two rounds of expectation-maximisation. Each unreported row becomes two
    # rows: "fraud" with weight q and "genuine" with weight 1 - q.
    for _ in range(2):
        q = hidden_fraud_probability(model.predict_proba(x[rows])[:, 1], share[age])
        q[(y == 1) | cleared[rows]] = 0  # already settled, nothing hidden
        extra = q > 1e-4
        model = fit(np.concatenate([x[rows], x[rows[extra]]]),
                    np.concatenate([y, np.ones(extra.sum(), np.int8)]),
                    np.concatenate([weight * (1 - q), (weight * q)[extra]]), seed)
    return model


def choose(score, terminal, suspicion, alerts, probes):
    """Pick today's alerts: top scores, plus one payment per suspect terminal.

    `suspicion` is terminal_settled_share for each of today's payments.
    """
    order = np.argsort(-score, kind="stable")
    picked = list(order[:alerts - probes])
    if probes:
        rest = order[alerts - probes:]
        rest = rest[(suspicion[rest] > 0)
                    & ~np.isin(terminal[rest], terminal[picked])]
        _, one_each = np.unique(terminal[rest], return_index=True)
        rest = rest[np.sort(one_each)]
        picked += list(rest[np.argsort(-suspicion[rest], kind="stable")[:probes]])
        taken = set(picked)  # hand unused probes back to the model
        picked += [i for i in order if i not in taken][:alerts - len(picked)]
    return np.array(picked)


def run(features, report, method, cutoffs, alerts=100, seed=0, review_from=63):
    """Return (day, rows alerted) for every scored day in the test weeks."""
    day, fraud = features.day, features.df["fraud"].to_numpy()
    rng = np.random.default_rng(seed)
    known = report.copy()
    cleared = np.zeros(len(day), bool)
    first = np.searchsorted(day, np.arange(features.days + 1))
    static = features.static.to_numpy(np.float32)
    k = static.shape[1]
    feature_labels = np.where(fraud == 1, day, NEVER) if method.fresh_features else known
    x = np.hstack([static, features.known_fraud(feature_labels).to_numpy()])

    # Reviews change later features, so that process must start before the test.
    weeks = range(review_from, max(cutoffs) + 1, 7) if method.review else cutoffs
    out = []
    for cutoff in weeks:
        model = train(x, day, fraud, known, report, cleared, cutoff, method, rng, seed)
        for d in range(cutoff, min(cutoff + 7, features.days)):
            today = np.arange(first[d], first[d + 1])
            if method.review:
                x[today, k:] = features.known_fraud(known, today, cleared).to_numpy()
            score = model.predict_proba(x[today])[:, 1]
            probes = int(round(alerts * method.probe))
            chosen = today[choose(score, features.ids["terminal"][today],
                                  x[today, k], alerts, probes)]
            if method.review:
                # An analyst settles each alert today; usable from tomorrow.
                hit = chosen[fraud[chosen] == 1]
                known[hit] = np.minimum(known[hit], d)
                cleared[chosen] = True
            if cutoff in cutoffs:
                out.append((d, chosen))
    return out
