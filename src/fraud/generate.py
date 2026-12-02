from pathlib import Path
import pandas as pd
import numpy as np


def generate(n=60_000, fraud_rate=0.008, seed=11):
    rng = np.random.default_rng(seed)
    is_fraud = rng.random(n) < fraud_rate

    # 1. Amount ($): normal centres near $60 (sigma 0.9), fraud near $150 (sigma 1.1)
    amount = np.where(
        is_fraud,
        rng.lognormal(np.log(150), 1.1, n),  # value used for fraud rows
        rng.lognormal(np.log(60), 0.9, n),  # value used for normal rows
    )
    # 2. Card not present: 35% of normal, 65% of fraud
    card_not_present = np.where(is_fraud, rng.random(n) < 0.65, rng.random(n) < 0.35)

    # 3. New device: 4% of normal, 22% of fraud
    new_device = rng.binomial(1, np.where(is_fraud == 1, 0.22, 0.04))

    # 4. Distance from home (km): normal near 6 km (sigma 1.2), fraud near 30 km (sigma 1.5)
    distance_km = np.where(
        is_fraud,
        rng.lognormal(np.log(30), 1.5, n),
        rng.lognormal(np.log(6), 1.2, n),
    )

    # 5. Transactions in the last hour: Poisson, mean 0.9 normal, 2.0 fraud
    velocity_1h = rng.poisson(lam=np.where(is_fraud == 1, 2.0, 0.9))

    # 6. Overnight (midnight to 5 am): 10% of normal, 25% of fraud
    overnight = rng.binomial(1, np.where(is_fraud == 1, 0.25, 0.10))

    # 7. Merchant risk score (0 to 1): normal = u**2, fraud = u**0.8, where u is uniform 0-1
    u = rng.random(n)
    merchant_risk = np.where(is_fraud == 1, u**0.8, u**2)

    timestamp = pd.Timestamp("2026-01-01") + pd.to_timedelta(
        np.sort(rng.uniform(0, 90 * 24 * 3600, n)), unit="s"
    )

    return pd.DataFrame(
        {
            "timestamp": timestamp,
            "amount": amount.round(2),
            "card_not_present": card_not_present.astype(int),
            "new_device": new_device.astype(int),
            "distance_km": distance_km.round(1),
            "velocity_1h": velocity_1h,
            "overnight": overnight.astype(int),
            "merchant_risk": merchant_risk.round(3),
            "is_fraud": is_fraud.astype(int),
        }
    )


if __name__ == "__main__":
    df = generate()
    Path("data").mkdir(exist_ok=True)
    df.to_csv(Path("data/transactions.csv"), index=False)
    print(f"{len(df)} rows, fraud rate {df.is_fraud.mean():.2%}")
    print(df.groupby("is_fraud").mean(numeric_only=True).round(2))
