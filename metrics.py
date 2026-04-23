from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

def run_tfidf_analysis(df, text_col="LastStatement"):
    print("Running TF-IDF analysis")
    high = df[df["dissonance_score"] > 1.7][text_col].dropna()
    low  = df[df["dissonance_score"] < 1.3][text_col].dropna()
    if len(high) > 0 and len(low) > 0:
        vec = TfidfVectorizer(stop_words="english")
        Xh = vec.fit_transform(high)
        words_h = vec.get_feature_names_out()
        scores_h = Xh.mean(axis=0).A1
        top_h = scores_h.argsort()[::-1][:10]
        Xl = vec.fit_transform(low)
        words_l = vec.get_feature_names_out()
        scores_l = Xl.mean(axis=0).A1
        top_l = scores_l.argsort()[::-1][:10]
        return words_h[top_h], scores_h[top_h], words_l[top_l], scores_l[top_l]
    return None

def run_statistical_metrics(df):
    stats = {}
    stats['breakdown'] = df['mental_state'].value_counts(normalize=True) * 100
    if 'semantic_dist' in df.columns:
        stats['correlation'] = df[['dissonance_score', 'semantic_dist']].corr()
    le = LabelEncoder()
    labels = le.fit_transform(df['mental_state'])
    df['length'] = df['LastStatement'].str.len()
    X = df[['dissonance_score', 'length']]
    stats['silhouette'] = silhouette_score(X, labels)
    stats['skew'] = df['dissonance_score'].skew()
    stats['kurtosis'] = df['dissonance_score'].kurt()
    stats['describe'] = df.groupby('mental_state')['dissonance_score'].describe()
    return stats

def get_distribution_data(df):
    return df['dissonance_score']
