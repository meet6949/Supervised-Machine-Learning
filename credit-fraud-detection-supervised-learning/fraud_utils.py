"""Helper functions shared by the notebook and the saved pipeline."""
import numpy as np
import pandas as pd

V_COLS = [f"V{i}" for i in range(1, 29)]
SCALE_COLS = ["Amount_log", "Hour"]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Raw transaction columns (Time, V1..V28, Amount) -> model-ready columns
    (Amount_log, Hour, V1..V28). Time and Amount are dropped."""
    df = df.copy()
    df["Amount_log"] = np.log1p(df["Amount"])
    df["Hour"] = (df["Time"] % 86400) // 3600
    return df[SCALE_COLS + V_COLS]
