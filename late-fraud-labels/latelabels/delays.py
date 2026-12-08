"""Simulate reporting delays, and estimate them from what has been reported."""
import numpy as np

NEVER = 10**6  # report day for anything that is never reported


def draw_report_day(day, fraud, mean_delay, rng, never=0.0):
    """Day on which each transaction is reported as fraud.

    Delays follow a gamma distribution with shape 2: few reports at once, a
    bulk around the mean, and a long tail. Genuine payments are never reported.
    A delay of 0 means reported the same day and usable from the next day.
    """
    n = len(day)
    delay = np.zeros(n) if mean_delay == 0 else rng.gamma(2.0, mean_delay / 2.0, n)
    report = day + np.floor(delay).astype(np.int64)
    missing = rng.random(n) < never
    return np.where((fraud == 1) & ~missing, report, NEVER)


def reported_share(delay, age):
    """Estimate F(t): the share of fraud reported within t days.

    We only see delays that have already finished (delay <= age), so recent
    fraud over-represents fast reports and a plain histogram looks too quick.
    This is the standard product-limit estimator for right-truncated data.
    It cannot see fraud that is never reported, or delays longer than the
    age of the oldest transaction.
    """
    delay, age = np.asarray(delay), np.asarray(age)
    top = int(age.max())
    ended = np.bincount(delay, minlength=top + 1)
    too_young = np.concatenate([[0], np.cumsum(np.bincount(age, minlength=top + 1))[:-1]])
    at_risk = np.cumsum(ended) - too_young  # rows with delay <= t <= age
    hazard = np.divide(ended, at_risk, out=np.zeros(top + 1), where=at_risk > 0)
    # F(t) is the product of (1 - hazard) over all later days.
    later = np.cumprod((1 - hazard)[::-1])[::-1]
    return np.append(later[1:], 1.0)


def hidden_fraud_probability(p, share_reported):
    """P(fraud | not reported yet), by Bayes' rule.

    p is the model's fraud probability and share_reported is F(age).
    """
    return p * (1 - share_reported) / (1 - p * share_reported)
