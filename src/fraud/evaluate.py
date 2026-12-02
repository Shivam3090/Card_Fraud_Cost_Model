import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

REVIEW_COST = 9  # analyst cost per alert ($)
FRICTION_COST = 15  # customer friction per false alert ($)


def net_value(flagged, y, amount):
    """Fraud dollars stopped minus review and friction costs."""

    flagged = np.asarray(flagged, dtype=bool)
    y = np.asarray(y)
    amount = np.asarray(amount)
    caught = flagged & (y == 1)
    false_alerts = flagged & (y == 0)
    fraud_stopped = amount[caught].sum()
    review_costs = flagged.sum() * REVIEW_COST + false_alerts.sum() * FRICTION_COST
    return fraud_stopped - review_costs


def best_threshold(score, y, amount, thresholds):
    """Try every threshold; return (best_threshold, best_value, all_values )."""
    values = [net_value(score >= t, y, amount) for t in thresholds]
    i = int(np.argmax(values))
    return thresholds[i], values[i], values


def plot_cost_curve(thresholds, values, rules_value, best_t, path):
    """Net value at each threshold, with the rules engine as a reference line."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(thresholds, values, label="Model (expected-loss ranking)")
    ax.axhline(rules_value, linestyle="--", color="gray", label="Rules engine")
    ax.axvline(best_t, linestyle=":", color="red", label=f"Best threshold ${best_t}")
    ax.set_xlabel("Alert when expected loss exceeds ($)")
    ax.set_ylabel("Net value on test set ($)")
    top = max(max(values), rules_value)
    ax.set_ylim(0, top * 1.15)  # zoom in on the useful range
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v:,.0f}"))
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)


REASON_TEXT = {
    "log_amount": "Transaction amount is unusually high",
    "card_not_present": "Card not present (online or phone)",
    "new_device": "New device for this card",
    "overnight": "Transaction occurred overnight",
    "log_distance": "Transaction is unusually far from home",
    "velocity_1h": "Many transactions in the last hour",
    "merchant_risk": "Merchant has a high risk score",
}


def reason_codes(model, X: pd.DataFrame, top_n: int = 3) -> pd.Series:
    """Top features pushing each row toward fraud. as readable text."""
    scaler = model.named_steps["standardscaler"]
    lr = model.named_steps["logisticregression"]
    contributions = scaler.transform(X) * lr.coef_
    contributions = pd.DataFrame(contributions, columns=X.columns, index=X.index)

    def top_reasons(row):
        best = row.sort_values(ascending=False).head(top_n)
        return ", ".join(REASON_TEXT[f] for f, v in best.items() if v > 0)

    return contributions.apply(top_reasons, axis=1)
