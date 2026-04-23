from data_loading import load_data
from preprocessing import preprocess_data, add_features
from model import DissonanceModel
from scoring import apply_scoring, save_results
from metrics import run_tfidf_analysis, run_statistical_metrics

def main():
    df_raw = load_data()
    df, text_col = preprocess_data(df_raw)
    df = add_features(df, text_col)
    model = DissonanceModel()
    df = apply_scoring(df, model, text_col)
    save_results(df, "final_results_modular.csv")
    run_tfidf_analysis(df, text_col)
    stats = run_statistical_metrics(df)
    print(stats)
    print("Modularized pipeline completed successfully")

if __name__ == "__main__":
    main()
