"""Download and load the Fraud Detection Handbook simulated transactions."""
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

REPO = "https://github.com/Fraud-Detection-Handbook/simulated-data-raw"
COMMIT = "6e67dbd0a3bfe0d7ec33abc4bce5f37cd4ff0d6a"  # pinned for reproducibility
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def download(dest=RAW):
    """Clone the dataset at a pinned commit (about 130 MB)."""
    if not dest.exists():
        subprocess.run(["git", "clone", REPO, str(dest)], check=True)
        subprocess.run(["git", "-C", str(dest), "checkout", "-q", COMMIT], check=True)
    return dest


def load():
    """Return one row per transaction, ordered by time.

    The files are pickles, and unpickling can run code, so only load them
    from the pinned commit above.
    """
    files = sorted((download() / "data").glob("*.pkl"))
    df = pd.concat([pd.read_pickle(f) for f in files], ignore_index=True)
    df = df.sort_values("TX_DATETIME", kind="stable").reset_index(drop=True)
    when = pd.to_datetime(df["TX_DATETIME"])
    return pd.DataFrame({
        "day": (when.dt.normalize() - when.min().normalize()).dt.days.astype(np.int32),
        "hour": when.dt.hour.astype(np.int8),
        "weekend": (when.dt.dayofweek >= 5).astype(np.int8),
        "customer": df["CUSTOMER_ID"].astype(np.int32),
        "terminal": df["TERMINAL_ID"].astype(np.int32),
        "amount": df["TX_AMOUNT"].astype(np.float32),
        "fraud": df["TX_FRAUD"].astype(np.int8),
        # Why the simulator made it fraud. Used only to break down results.
        "scenario": df["TX_FRAUD_SCENARIO"].astype(np.int8),
    })
