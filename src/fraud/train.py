import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score

from src.fraud.generate import generate
from src.fraud.features import make_features, split_by_time, Features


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
