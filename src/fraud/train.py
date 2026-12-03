import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score

from src.fraud.generate import generate
from src.fraud.features import make_features, split_by_time, Features
from src.fraud.evaluate import net_value, best_threshold, plot_cost_curve, reason_codes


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

    # Three time-ordered sets: train (fit the model), valid (choose the threshold),
    # test (score once, untouched until the end)
    train_all, test = split_by_time(df)
    train, valid = split_by_time(train_all, train_frac=0.8)

    X_train, y_train = train[Features], train["is_fraud"]
    X_test, y_test = test[Features], test["is_fraud"]

    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(X_train, y_train)

    scores = model.predict_proba(X_test)[:, 1]
    rules = rules_engine(test)

    print(
        f"Train rows: {len(train):,}, valid rows: {len(valid):,}, test rows: {len(test):,}"
    )
    print(f"Fraud cases in test: {y_test.sum()}")
    print(f"Model ROC AUC: {roc_auc_score(y_test, scores):.3f}")
    print(f"Rules ROC AUC: {roc_auc_score(y_test, rules):.3f}")
    print(f"Model PR AUC:  {average_precision_score(y_test, scores):.3f}")
    print(f"Rules PR AUC:  {average_precision_score(y_test, rules):.3f}")

    # --- Choose thresholds on the VALIDATION set ---
    v_scores = model.predict_proba(valid[Features])[:, 1]
    v_y, v_amount = valid["is_fraud"].values, valid["amount"].values
    t_p, _, _ = best_threshold(v_scores, v_y, v_amount, np.arange(0.01, 0.99, 0.01))
    t_e, _, _ = best_threshold(v_scores * v_amount, v_y, v_amount, np.arange(0, 300, 2))

    # --- Score once on the TEST set ---
    y, amount = y_test.values, test["amount"].values
    expected_loss = scores * amount
    rules_value = net_value(rules, y, amount)
    v_p = net_value(scores >= t_p, y, amount)
    v_e = net_value(expected_loss >= t_e, y, amount)

    print(f"Rules:          ${rules_value:,.0f}")
    print(f"Probability:    ${v_p:,.0f}  (threshold {t_p:.2f}, chosen on validation)")
    print(f"Expected loss:  ${v_e:,.0f}  (threshold ${t_e}, chosen on validation)")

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
            f"{name}: {flagged.sum():,} alerts, {caught.sum()} fraud caught, "
            f"{share_stopped} of fraud dollars stopped"
        )

    # Cost curve on the test set, for the chart (the threshold was fixed on validation)
    curve_thresholds = np.arange(0, 300, 2)
    curve_e = [net_value(expected_loss >= t, y, amount) for t in curve_thresholds]
    Path("reports").mkdir(exist_ok=True)
    plot_cost_curve(
        curve_thresholds, curve_e, rules_value, t_e, "reports/cost_curve.png"
    )

    alerts = test.assign(probability=scores, expected_loss=expected_loss)
    alerts = (
        alerts[alerts["expected_loss"] >= t_e]
        .sort_values("expected_loss", ascending=False)
        .head(5)
    )
    alerts["reasons"] = reason_codes(model, alerts[Features])
    print(
        alerts[["amount", "probability", "expected_loss", "is_fraud", "reasons"]]
        .round(2)
        .to_string(index=False)
    )

    lr = model.named_steps["logisticregression"]
    weights = pd.Series(lr.coef_[0], index=Features).sort_values(ascending=False)
    print(weights.round(2))

    Path("models").mkdir(exist_ok=True)
    joblib.dump({"model": model, "threshold": t_e}, "models/fraud_model.joblib")
    print("Saved models/fraud_model.joblib")


if __name__ == "__main__":
    main()
