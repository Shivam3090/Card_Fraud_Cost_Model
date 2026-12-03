import pandas as pd
from src.fraud.generate import generate
from src.fraud.features import make_features, split_by_time, Features


def test_features_exist_and_have_no_missing_values():
    df = make_features(generate(n=2_000))
    assert all(col in df.columns for col in Features)
    assert df[Features].isna().sum().sum() == 0


def test_split_is_by_time():

    df = make_features(generate(n=2_000))
    train, test = split_by_time(df)
    assert train["timestamp"].max() <= test["timestamp"].min()
    assert len(train) + len(test) == len(df)
