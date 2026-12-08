"""Draw results/late_labels_real.png from results/real_summary.csv."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "results"
LINES = [("Instant labels (ceiling)", "Instant labels*", "#8a8a8a", "--"),
         ("Feed back reviewed alerts", "Feed back reviewed alerts", "#c2186f", "-"),
         ("Correct for missing labels", "Correct missing labels", "#2b6cb0", "-"),
         ("Wait for labels", "Wait for labels", "#b7791f", "-"),
         ("Ignore the delay", "Ignore the delay", "#222222", "-")]

df = pd.read_csv(OUT / "real_summary.csv", index_col="method")
days = [7, 30, 60]
fig, ax = plt.subplots(figsize=(9, 5.2))
for key, label, colour, style in LINES:
    y = df.loc[key].to_numpy()
    main = key == "Feed back reviewed alerts"
    ax.plot(days, y, style, color=colour, lw=3.5 if main else 2, marker="o")
    ax.text(61.5, y[-1], f"{label}  {y[-1]:.1f}%", color=colour, va="center",
            fontweight="bold" if main else "normal")
ax.set(xlim=(4, 93), ylim=(50, 74), xticks=days,
       xlabel="Average days until fraud is reported (simulated)",
       ylabel="Fraud caught with 100 alerts a day (%)")
ax.set_title("The later fraud is reported, the more it helps\nto feed reviewed alerts back",
             loc="left", fontweight="bold")
ax.spines[["top", "right"]].set_visible(False)
fig.text(0.01, 0.01, "590,540 real payments (IEEE-CIS), seven held-out weeks. Axis starts at 50%. "
         "*Not possible in a live system.", fontsize=8.5, color="#555555")
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(OUT / "late_labels_real.png", dpi=160)
