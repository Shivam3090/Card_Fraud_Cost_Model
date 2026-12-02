import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score

from src.fraud.generate import generate
from src.fraud.features import make_features, plot_cost_curve, split_by_time, Features
from src.fraud.evaluate import net_value, best_threshold


def rules_engine(df: pd.DataFrame) -> pd.Series:
    """A simple rules engine for fraud detection."""
    return (
        (df["amount"] > 600)
        | ((df["card_not_present"] == 1) & (df["distance_km"] > 250))
        | (df["velocity_1h"] >= 6)
        | ((df["new_device"] == 1) & (df["amount"] > 300))
    ).astype(int)


def main():
    df = make_features(generate())
    train, test = split_by_time(df)

    X_train, y_train = train[Features], train["is_fraud"]
    X_test, y_test = test[Features], test["is_fraud"]

    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(X_train, y_train)

    scores = model.predict_proba(X_test)[:, 1]
    rules = rules_engine(test)

    print(f"Test rows: {len(test)}, fraud cases: {y_test.sum()}")
    print(f"Model ROC AUC: {roc_auc_score(y_test, scores):.3f}")
    print(f" Rules ROC AUC: {roc_auc_score(y_test, rules):.3f}")
    print(f" Model PR AUC: {average_precision_score(y_test, scores):.3f}")
    print(f" Rules PR AUC: {average_precision_score(y_test, rules):.3f}")

    # --- Cost evaluation ---
    y, amount = y_test.values, test["amount"].values

    rules_value = net_value(rules, y, amount)

    # A) rank by probability
    t_p, v_p, curve_p = best_threshold(scores, y, amount, np.arange(0.01, 0.99, 0.01))

    # B) rank by expected loss = probability * amount
    expected_loss = scores * amount
    t_e, v_e, curve_e = best_threshold(expected_loss, y, amount, np.arange(0, 300, 2))

    print(f"Rules:          ${rules_value:,.0f}")
    print(f"Probability:    ${v_p:,.0f}  (threshold {t_p:.2f})")
    print(f"Expected loss:  ${v_e:,.0f}  (threshold ${t_e})")

    fraud = y == 1
    total_fraud_dollars = amount[fraud].sum()
    for name, flagged in (
        ("Rules", rules.to_numpy(dtype=bool)),
        ("Probability", scores >= t_p),
        ("Expected loss", expected_loss >= t_e),
    ):
        caught = flagged & fraud
        share_stopped = (
            f"{amount[caught].sum() / total_fraud_dollars:.1%}"
            if total_fraud_dollars
            else "N/A"
        )
        print(
            f"{name}: {flagged.sum():,} alerts, {share_stopped} of fraud dollars stopped"
        )

    from pathlib import Path

    Path("reports").mkdir(exist_ok=True)
    plot_cost_curve(
        np.arange(0, 300, 2), curve_e, rules_value, t_e, "reports/cost_curve.png"
    )

    def summary(name, flagged):
        flagged = np.asarray(flagged, dtype=bool)
        caught = flagged & (y == 1)
        share = ...  # TODO: amount of caught fraud / total fraud amount
        print(f"{name:<15} alerts {flagged.sum():>4}   fraud $ stopped {share:.0%}")

        summary("Rules", rules)
        summary("Probability", scores >= t_p)
        summary("Expected loss", expected_loss >= t_e)


if __name__ == "__main__":
    main()


"""
Why StandardScaler before logistic regression? What would go wrong without it?
- Features can have very different scales, like transaction amount in dollars and a yes/no flag coded as 0 or 1. With the default L2 regularization,
 a feature measured in larger units can have the same effect on a prediction with a smaller coefficient, so it gets penalized less.
   StandardScaler puts features on a comparable scale and can help the solver converge. Without scaling, the model can still work, but the units can affect what it learns.
Why report PR AUC as well as ROC AUC when fraud is under 1% of transactions?
- When fraud is under 1%, even a small false-positive rate can flag a lot of legitimate transactions. 
ROC AUC measures how well the model ranks fraud above normal transactions. PR AUC adds the view that matters for a fraud review queue: 
as we catch more of the actual fraud, how many of our alerts are truly fraud?
Why fit the model only on X_train, and never on the test set?
- The test set is meant to simulate new data that the model has never seen. 
If we fit the model on the test set, we are leaking information about the test set into the model, 
which can lead to overfitting and an overly optimistic estimate of performance. 
The model should only be evaluated on data it has not been trained on.
"""


# Why can probability × amount save the same dollars with fewer alerts?
# Probability alone puts the most suspicious transactions first.
# Multiplying by amount puts the transactions with the most expected fraud dollars at stake first.
# For example, a 20% fraud chance on $500 represents $100 in expected fraud loss, while an 80% chance on $50 represents $40.
# If each alert takes one review and catching fraud prevents the full loss,
# that ordering can reach the same dollar target with fewer reviews.

# What happens if review cost rises from $9 to $30?
# The break-even threshold goes up. With a score of probability × amount,
# an alert now needs to prevent at least $30 in expected loss to cover its review cost.
# For example, a transaction with $20 in expected fraud loss clears the $9 cutoff but falls below the $30 cutoff.
