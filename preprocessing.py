import pandas as pd

def preprocess_data(df, text_col="LastStatement"):
    print("Preprocessing data")
    if text_col not in df.columns:
        if 'LastStatement' in df.columns:
            text_col = 'LastStatement'
        else:
            text_col = df.columns[0]
    df = df[[text_col]].copy()
    df = df.dropna(subset=[text_col])
    return df, text_col

def add_features(df, text_col="LastStatement"):
    print("Adding features")
    df["word_count"] = df[text_col].apply(lambda x: len(str(x).split()) if isinstance(x, str) else 0)
    return df
