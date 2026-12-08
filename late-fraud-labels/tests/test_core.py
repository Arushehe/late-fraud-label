import numpy as np
import pandas as pd

from latelabels.delays import (NEVER, draw_report_day, hidden_fraud_probability,
                               reported_share)
from latelabels.features import Features
from latelabels.simulate import choose


def toy():
    """One terminal and one customer, one payment a day for 12 days."""
    return pd.DataFrame({"day": range(12), "hour": 1, "weekend": 0, "customer": 0,
                         "terminal": 0, "amount": 10.0, "fraud": [0, 0, 1] + [0] * 9})


def test_genuine_payments_are_never_reported():
    fraud = np.array([0, 1, 0, 1])
    r = draw_report_day(np.arange(4), fraud, 7, np.random.default_rng(0))
    assert (r[fraud == 0] == NEVER).all()
    assert (r[fraud == 1] >= [1, 3]).all()


def test_history_feature_waits_for_the_report():
    known = np.full(12, NEVER)
    known[2] = 5  # fraud on day 2, reported on day 5
    seen = Features(toy()).known_fraud(known)["terminal_fraud_7d"].to_numpy()
    assert (seen[:6] == 0).all()   # nothing up to and including day 5
    assert (seen[6:10] > 0).all()  # visible on days 6 to 9
    assert (seen[10:] == 0).all()  # more than 7 days old


def test_report_after_the_window_never_helps():
    known = np.full(12, NEVER)
    known[2] = 10
    assert (Features(toy()).known_fraud(known)["terminal_fraud_7d"] == 0).all()


def test_label_free_features_exclude_today():
    count = Features(toy()).static["terminal_count_7d"].tolist()
    assert count[:3] == [0, 1, 2] and count[-1] == 7


def test_delay_estimate_corrects_for_unfinished_reports():
    rng = np.random.default_rng(1)
    age = rng.integers(0, 120, 60000)
    delay = np.floor(rng.gamma(2, 10, 60000)).astype(int)  # mean about 20 days
    seen = delay <= age
    share = reported_share(delay[seen], age[seen])
    for t in (5, 20, 40):
        assert abs(share[t] - (delay <= t).mean()) < 0.02
    assert (delay[seen] <= 20).mean() - (delay <= 20).mean() > 0.04  # plain histogram is biased


def test_hidden_fraud_probability():
    assert hidden_fraud_probability(0.5, 0.0) == 0.5  # no reports yet: no news
    assert hidden_fraud_probability(0.5, 1.0) == 0.0  # all reports in: genuine
    assert abs(hidden_fraud_probability(0.5, 0.5) - 1 / 3) < 1e-12


def test_alert_budget_is_fixed_and_probes_go_to_suspect_terminals():
    score = np.linspace(1, 0, 10)
    terminal = np.arange(10)
    suspicion = np.zeros(10)
    suspicion[9] = 0.5  # lowest score, but a suspect terminal
    assert choose(score, terminal, suspicion, 4, 0).tolist() == [0, 1, 2, 3]
    assert choose(score, terminal, suspicion, 4, 1).tolist() == [0, 1, 2, 9]
    picked = choose(score, terminal, suspicion, 4, 2)
    assert len(picked) == len(set(picked.tolist())) == 4 and 9 in picked
