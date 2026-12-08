"""Features that use only what was known before the day of the transaction."""
import numpy as np
import pandas as pd

WINDOWS = (1, 7, 30)
SETTLED = 30  # days of reports and reviews behind terminal_settled_share


def _daily(ids, day, weight, shape):
    return np.bincount(ids * shape[1] + day, weights=weight,
                       minlength=shape[0] * shape[1]).reshape(shape)


def _previous(table, window):
    """Sum over the `window` days before each day, excluding the day itself."""
    total = np.pad(np.cumsum(table, axis=1), ((0, 0), (1, 0)))
    days = np.arange(table.shape[1])
    return total[:, days] - total[:, np.maximum(days - window, 0)]


class Features:
    def __init__(self, df):
        self.df, self.days = df, int(df["day"].max()) + 1
        self.day = df["day"].to_numpy(np.int64)
        self.ids = {k: df[k].to_numpy(np.int64) for k in ("terminal", "customer")}
        self.size = {k: int(v.max()) + 1 for k, v in self.ids.items()}
        self.volume = {}
        self.static = self._label_free()

    def _label_free(self):
        out = {c: self.df[c].to_numpy(np.float32) for c in ("amount", "hour", "weekend")}
        for who, ids in self.ids.items():
            shape = (self.size[who], self.days)
            count = _daily(ids, self.day, None, shape)
            spend = _daily(ids, self.day, self.df["amount"].to_numpy(float), shape)
            for w in WINDOWS:
                n = _previous(count, w)
                self.volume[who, w] = n
                mean = np.divide(_previous(spend, w), n,
                                 out=np.full(shape, np.nan), where=n > 0)
                out[f"{who}_count_{w}d"] = n[ids, self.day].astype(np.float32)
                out[f"{who}_mean_{w}d"] = mean[ids, self.day].astype(np.float32)
        out["amount_vs_usual"] = out["amount"] / (out["customer_mean_30d"] + 1)
        return pd.DataFrame(out)

    def _visible(self, who, hits, known_day, window):
        """For each id and day, how many of `hits` are known and recent."""
        start = np.maximum(self.day[hits], known_day[hits]) + 1
        stop = np.minimum(self.day[hits] + window + 1, self.days)
        ok = start < stop
        ids, shape = self.ids[who][hits][ok], (self.size[who], self.days + 1)
        change = _daily(ids, start[ok], None, shape).astype(np.int32)
        change -= _daily(ids, stop[ok], None, shape).astype(np.int32)
        return np.cumsum(change, axis=1)

    def known_fraud(self, known_day, rows=slice(None), cleared=None):
        """Known fraud rate for each terminal and customer, for `rows`.

        A fraud on day d, known on day k, counts towards day D's window of w
        days when d < D <= d + w and k < D. So a late report can arrive after
        its window has closed and never help at all.
        """
        hits = np.flatnonzero(known_day < self.days)
        out = {}
        i, d = self.ids["terminal"][rows], self.day[rows]
        bad = self._visible("terminal", hits, known_day, SETTLED)[i, d]
        fine = 0
        if cleared is not None:  # reviewed the same day and found genuine
            ok = np.flatnonzero(cleared & (known_day >= self.days))
            fine = self._visible("terminal", ok, self.day, SETTLED)[i, d]
        # Fraud share among settled payments. The +1 keeps a terminal with one
        # report below a terminal with several.
        out["terminal_settled_share"] = (bad / (bad + fine + 1)).astype(np.float32)
        for who, ids in self.ids.items():
            for w in WINDOWS:
                seen = self._visible(who, hits, known_day, w)
                i, d = ids[rows], self.day[rows]
                rate = seen[i, d] / np.maximum(self.volume[who, w][i, d], 1)
                out[f"{who}_fraud_{w}d"] = rate.astype(np.float32)
        return pd.DataFrame(out)
