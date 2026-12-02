import pandas as pd
from src.fraud.generate import generate
from src.fraud.features import make_features, split_by_time, Features

def test_features_exit_and_have_no_missing_values():
    df = make_features(generate(n=2_000))
    assert all(col in df.columns for col in Features)
    assert df[Features].().isna().sum().sum()  == 0 

def test_split_is_by_time():
    
    train, test = split_by_time(make_features(generate(n=2_000)))
    assert len(train) == int(0.7 * len(df))
    assert len(test) == len(df) - int(0.7 * len(df))
