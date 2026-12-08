"""Turn results/test*.csv into the tables and chart used in the README."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CEILING, NAIVE = "Instant labels (ceiling)", "Ignore the delay"
LINES = [
    ("Diagnostic: perfect history features", "Perfect history features*", "#1f6f54", "--"),
    ("Feed back reviewed alerts", "Feed back reviewed alerts", "#c2186f", "-"),
    ("Diagnostic: perfect training labels", "Perfect training labels*", "#6b6b6b", "--"),
    (NAIVE, "Ignore the delay", "#222222", "-"),
]


def recall(df):
    """Share of fraud caught in each run, over all scored days."""
    g = df.groupby(["mean_delay", "method", "seed"])[["caught", "fraud"]].sum()
    return (g["caught"] / g["fraud"]).rename("recall").reset_index()


def table(df):
    return recall(df).pivot_table(index="method", columns="mean_delay", values="recall",
                                  aggfunc=["mean", "min", "max"]).round(3)


def paired_gain(df, method, delay, draws=4000):
    """Gain over ignoring the delay, with a 95% interval from resampling days.

    Days are resampled together for both methods, after averaging over seeds.
    """
    d = df[df["mean_delay"] == delay].groupby(["method", "day"])[["caught", "fraud"]].mean()
    a, b = d.loc[method], d.loc[NAIVE]
    pick = np.random.default_rng(0).integers(0, len(a), (draws, len(a)))
    diff, total = (a["caught"] - b["caught"]).to_numpy(), a["fraud"].to_numpy()
    gains = diff[pick].sum(1) / total[pick].sum(1)
    return diff.sum() / total.sum(), *np.percentile(gains, [2.5, 97.5])


def chart(df, path):
    r = recall(df).groupby(["method", "mean_delay"])["recall"].mean() * 100
    top = r[CEILING].iloc[0]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot([7, 60], [top, top], color="#999999", lw=1)
    ax.text(7, top + 1.8, f"Instant labels: {top:.0f}%", color="#555555")
    for key, label, colour, style in LINES:
        s = r[key]
        ax.plot(s.index, s.values, style, color=colour, lw=2.5, marker="o")
        nudge = {"Diagnostic: perfect training labels": 0.8, NAIVE: -0.8}.get(key, 0)
        ax.text(61.5, s.iloc[-1] + nudge, f"{label}  {s.iloc[-1]:.0f}%",
                color=colour, va="center")
    ax.set(xlim=(4, 92), ylim=(30, 100), xticks=[7, 30, 60],
           xlabel="Average days until fraud is reported",
           ylabel="Fraud caught with 100 alerts a day (%)")
    ax.set_title("Late labels hurt mostly through the history features,\n"
                 "not the training labels", loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, 0.01, "*Diagnostics that use information a live system would not have. "
             "Simulated payments and delays.", fontsize=8.5, color="#555555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=160)


if __name__ == "__main__":
    pd.set_option("display.width", 250, "display.max_columns", 30)
    out = Path("results")
    test = pd.read_csv(out / "test.csv")
    for name in ("test", "test_never20"):
        df = pd.read_csv(out / f"{name}.csv")
        print(f"\n== {name}: share of fraud caught ==\n{table(df)}")
        for delay in sorted(set(df["mean_delay"]) - {0}):
            for m in df.loc[df["mean_delay"] == delay, "method"].unique():
                if m != NAIVE:
                    g, lo, hi = paired_gain(df, m, delay)
                    print(f"delay {delay:>2} | {m:<38} {100*g:+5.1f} points "
                          f"({100*lo:+.1f} to {100*hi:+.1f})")
    g = test.groupby(["mean_delay", "method"]).sum(numeric_only=True)
    print("\n== Caught by fraud type ==")
    print(pd.DataFrame({s: g[f"caught_s{s}"] / g[f"fraud_s{s}"] for s in (1, 2, 3)})
          .rename(columns={1: "large amount", 2: "bad terminal", 3: "stolen card"}).round(3))
    chart(test, out / "late_labels_simulated.png")
