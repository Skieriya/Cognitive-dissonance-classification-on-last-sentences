import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from data_loading import load_data
from preprocessing import preprocess_data, add_features
from model import DissonanceModel
from scoring import apply_scoring
from metrics import run_tfidf_analysis, run_statistical_metrics

st.set_page_config(page_title="Cognitive Dissonance Analyzer", layout="wide")

@st.cache_resource
def get_model():
    return DissonanceModel()

@st.cache_data
def get_processed_data(_model):
    df = load_data()
    df, text_col = preprocess_data(df)
    df = add_features(df, text_col)
    df = apply_scoring(df, _model, text_col)
    return df, text_col

def main():
    st.title("Cognitive Dissonance Analysis")
    st.write("Analyzing psychological tension in last statements")

    st.subheader("Analysis Equation")
    st.latex(r"Score = \frac{Distance \times \log(1 + WordCount)}{Distance + Similarity}")
    st.write("Where Distance is the Euclidean distance and Similarity is the Cosine similarity to a reference peaceful state.")

    model = get_model()
    df, text_col = get_processed_data(model)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Dissonance Distribution")
        fig, ax = plt.subplots()
        sns.histplot(df['dissonance_score'], bins=30, kde=True, color='teal', ax=ax)
        ax.axvline(1.3, color='green', linestyle='--', label='Resolved')
        ax.axvline(1.7, color='red', linestyle='--', label='High Conflict')
        ax.set_title("Distribution of Dissonance Scores")
        st.pyplot(fig)

    with col2:
        st.subheader("Population Breakdown")
        stats = run_statistical_metrics(df)
        st.write(stats['breakdown'])

    st.subheader("TF-IDF Word Analysis")
    tfidf_data = run_tfidf_analysis(df, text_col)
    if tfidf_data:
        w_h, s_h, w_l, s_l = tfidf_data
        c1, c2 = st.columns(2)
        with c1:
            st.write("Top Words: High Conflict")
            fig, ax = plt.subplots()
            ax.barh(w_h[::-1], s_h[::-1], color='salmon')
            st.pyplot(fig)
        with c2:
            st.write("Top Words: Resolved")
            fig, ax = plt.subplots()
            ax.barh(w_l[::-1], s_l[::-1], color='skyblue')
            st.pyplot(fig)

    st.subheader("Detailed Statistics")
    st.write("Silhouette Score:", stats['silhouette'])
    st.write("Skewness:", stats['skew'])
    st.write("Kurtosis:", stats['kurtosis'])
    st.write("Stats by Mental State:")
    st.write(stats['describe'])

    st.subheader("Sample Results")
    st.dataframe(df[[text_col, 'dissonance_score', 'mental_state']].head(20))

if __name__ == "__main__":
    main()
