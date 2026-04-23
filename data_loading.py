import kagglehub
import os
import pandas as pd
import shutil

def load_data():
    local_csv = "dataset.csv"
    if not os.path.exists(local_csv):
        print("Downloading dataset")
        path = kagglehub.dataset_download("mykhe1097/last-words-of-death-row-inmates")
        files = os.listdir(path)
        csv_file = None
        for name in files:
            if name.endswith(".csv"):
                csv_file = name
                break
        if csv_file:
            shutil.copy(os.path.join(path, csv_file), local_csv)
    if not os.path.exists(local_csv):
        raise FileNotFoundError("Dataset CSV not found")
    print(f"Loading data from {local_csv}")
    df = pd.read_csv(local_csv, encoding='latin1')
    return df
