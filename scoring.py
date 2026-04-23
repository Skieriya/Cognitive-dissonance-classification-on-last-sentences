import pandas as pd

def apply_scoring(df, model, text_col="LastStatement"):
    print(f"Applying scoring to {len(df)} records")
    df["dissonance_score"] = df[text_col].apply(model.get_dissonance_score)
    df["mental_state"] = df["dissonance_score"].apply(model.get_mental_state)
    df["semantic_dist"] = df[text_col].apply(model.compute_semantic_distance)
    return df

def save_results(df, filename="final_results.csv"):
    print(f"Saving results to {filename}")
    df.to_csv(filename, index=False)
    print("Results saved")
