
"""Utility helpers for the project (small functions)."""
import pandas as pd, os
def sample_input(csv_path, n=5):
    df = pd.read_csv(csv_path, parse_dates=['timestamp'])
    return df.sample(n)
