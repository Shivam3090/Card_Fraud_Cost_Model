import numpy as np
import matplotlib.pyplot as plt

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
