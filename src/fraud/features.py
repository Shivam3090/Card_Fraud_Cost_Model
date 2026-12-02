"""Feature engineering and time-based split for the fraud model."""

import numpy as np
import pandas as pd

Features = [
    "log_amount",
    "card_not_present",
    "new_device",
    "overnight",
    "log_distance",
    "velocity_1h",
    "merchant_risk",
]


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create features for the fraud model."""
    out = df.copy()
    out["log_amount"] = np.log1p(out["amount"])
    out["log_distance"] = np.log1p(out["distance_km"])
    return out


def split_by_time(df: pd.DataFrame, train_frac: float = 0.7):
    """Split the data into train and test sets based on a date."""
    df = df.sort_values("timestamp")
    cut = int(len(df) * train_frac)
    train, test = df.iloc[:cut], df.iloc[cut:]
    return train, test


def plot_cost_curve(thresholds, values, rules_value, best_t, path):
    """Net value at each threshold, with the rules engine as a reference line."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(thresholds, values, label="Model (expected-loss ranking)")
    ax.axhline(rules_value, linestyle="--", color="gray", label="Rules engine")
    ax.axvline(best_t, linestyle=":", color="red", label=f"Best threshold ${best_t}")
    ax.set_xlabel("Alert when expected loss exceeds ($)")
    ax.set_ylabel("Net value on test set ($)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
