import numpy as np

from real_data.late_fraud_labels import CLEARED, NEVER, History


def example():
    """One client and one card, one payment a day for 40 days."""
    day = np.arange(40)
    ids = {"client": np.zeros(40, int), "card": np.zeros(40, int)}
    return History(day, ids), np.full(40, NEVER)


def test_reports_are_visible_only_from_the_next_day():
    hist, none = example()
    known = none.copy()
    known[2] = 10  # fraud on day 2, reported on day 10
    assert np.array_equal(hist.on(10, known), hist.on(10, none))
    assert not np.array_equal(hist.on(11, known), hist.on(11, none))


def test_cleared_payments_lower_suspicion():
    hist, known = example()
    known[2] = 3
    before = hist.on(20, known)[0, 7]  # client's fraud share among settled payments
    known[5] = CLEARED
    assert hist.on(20, known)[0, 7] < before
