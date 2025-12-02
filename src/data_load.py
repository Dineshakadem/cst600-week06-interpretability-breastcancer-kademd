import pandas as pd

def load_data(path="data/raw/data.csv"):
    """
    Load and clean the breast cancer dataset.
    Drops empty columns and unnecessary columns like 'id'.
    Maps diagnosis to binary (M=1, B=0).
    Returns features X and target y.
    """
    data = pd.read_csv(path)

    # Drop completely empty columns
    data = data.dropna(axis=1, how='all')

    # Drop 'id' column if exists
    if 'id' in data.columns:
        data = data.drop(columns=['id'])

    # Map diagnosis to binary
    y = data['diagnosis'].map({'M': 1, 'B': 0})
    X = data.drop(columns=['diagnosis'])

    return X, y
