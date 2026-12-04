"""Helper functions shared by the Streamlit app.

All project files are resolved relative to this file, not the process working
directory. This makes the app more reliable on Streamlit Community Cloud.
"""
import json
from pathlib import Path

import joblib
import pandas as pd

CATEGORIES = {
    "gender": ["Female", "Male", "Other"],
    "region": ["Central", "East", "North", "South", "West", "Unknown"],
    "employment_type": [
        "Salaried", "Self-Employed", "Unemployed", "Retired", "Student", "Unknown"
    ],
}
RS = 42
BASE_DIR = Path(__file__).resolve().parent


def _find_file(filename: str, extra_candidates=None, required: bool = True):
    """Find a project file using paths anchored to this module."""
    candidates = [BASE_DIR / filename]
    if extra_candidates:
        candidates.extend(Path(p) for p in extra_candidates)

    # Also allow the repository root when this module is in a subdirectory.
    candidates.extend(parent / filename for parent in BASE_DIR.parents)

    checked = []
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate not in checked:
            checked.append(candidate)
            if candidate.is_file():
                return candidate

    if required:
        checked_text = "\n".join(f"  - {p}" for p in checked)
        raise FileNotFoundError(
            f"Required file '{filename}' was not found. Checked:\n{checked_text}\n"
            "Make sure the file is committed to your GitHub repository."
        )
    return None


def build_feature_row(inputs: dict, columns: list) -> pd.DataFrame:
    """Build one input row in the exact one-hot encoded training-column order."""
    row = {}
    for col in columns:
        matched = False
        for category in CATEGORIES:
            prefix = category + "_"
            if col.startswith(prefix):
                if category not in inputs:
                    raise KeyError(
                        f"Missing input '{category}' required to build feature '{col}'."
                    )
                row[col] = int(inputs[category] == col[len(prefix):])
                matched = True
                break

        if not matched:
            if col not in inputs:
                raise KeyError(
                    f"Missing input '{col}' required by the trained model."
                )
            row[col] = inputs[col]

    return pd.DataFrame([row], columns=columns)


def predict_probability(artifact: dict, inputs: dict) -> float:
    """Return the model's probability for the positive class."""
    X = build_feature_row(inputs, artifact["columns"])
    X = artifact["scaler"].transform(X)
    X = artifact["imputer"].transform(X)
    return float(artifact["model"].predict_proba(X)[0, 1])


def fit_fallback(
    csv_path="Risk_Alert_Classifier_Dataset_4600.csv",
    config_path="results/final_config.json",
) -> dict:
    """Train the fallback Logistic Regression + SMOTE model from the project CSV."""
    try:
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler
        from sklearn.impute import KNNImputer
        from sklearn.linear_model import LogisticRegression
        from imblearn.over_sampling import SMOTE
    except ImportError as exc:
        raise ImportError(
            "Fallback training requires scikit-learn and imbalanced-learn. "
            "Add both packages to requirements.txt."
        ) from exc

    # Resolve both files relative to this utils.py file.
    dataset_path = _find_file(csv_path)
    config_file = _find_file(config_path, required=False)

    try:
        df = pd.read_csv(dataset_path)
    except Exception as exc:
        raise RuntimeError(f"Could not read dataset '{dataset_path}': {exc}") from exc

    required_columns = {
        "risk_status", "customer_id", "last_transaction_date",
        *CATEGORIES.keys(),
    }
    missing_columns = sorted(required_columns.difference(df.columns))
    if missing_columns:
        raise ValueError(
            "Dataset is missing required columns: " + ", ".join(missing_columns)
        )

    df["last_transaction_date"] = pd.to_datetime(
        df["last_transaction_date"], errors="coerce"
    )
    if df["last_transaction_date"].notna().sum() == 0:
        raise ValueError("Dataset has no valid last_transaction_date values.")

    ref_date = df["last_transaction_date"].max()
    df["days_since_last_txn"] = (
        ref_date - df["last_transaction_date"]
    ).dt.days

    y = df["risk_status"]
    X = df.drop(
        columns=["risk_status", "customer_id", "last_transaction_date"]
    )

    X[list(CATEGORIES)] = X[list(CATEGORIES)].fillna("Unknown")
    X = pd.get_dummies(
        X, columns=list(CATEGORIES), drop_first=True, dtype=int
    )

    if y.nunique() < 2:
        raise ValueError("The risk_status column must contain at least two classes.")

    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RS
    )

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)

    imputer = KNNImputer(n_neighbors=5)
    X_imputed = imputer.fit_transform(X_scaled)

    X_resampled, y_resampled = SMOTE(random_state=RS).fit_resample(
        X_imputed, y_train.to_numpy()
    )
    model = LogisticRegression(
        max_iter=1000, random_state=RS
    ).fit(X_resampled, y_resampled)

    # Configuration is optional: use safe defaults if it is not in the repo.
    threshold = 0.5
    if config_file is not None:
        try:
            with config_file.open("r", encoding="utf-8") as file:
                cfg = json.load(file)
            threshold = float(cfg.get("threshold", threshold))
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Could not read a valid configuration file at '{config_file}': {exc}"
            ) from exc

    return {
        "model": model,
        "scaler": scaler,
        "imputer": imputer,
        "columns": X.columns.tolist(),
        "threshold": threshold,
        "ref_date": str(ref_date.date()),
        "model_name": "Logistic + SMOTE (re-trained fallback)",
    }


def load_artifact() -> dict:
    """Load the saved model, or train a fallback if model.pkl is unavailable."""
    model_path = _find_file("model.pkl", required=False)

    if model_path is not None:
        try:
            artifact = joblib.load(model_path)
            required_keys = {"model", "scaler", "imputer", "columns"}
            missing = required_keys.difference(artifact)
            if missing:
                raise ValueError(
                    "model.pkl is missing required artifact keys: "
                    + ", ".join(sorted(missing))
                )
            return artifact
        except Exception as exc:
            print(
                f"Could not load model artifact at '{model_path}': {exc}. "
                "Attempting fallback training."
            )
    else:
        print(
            f"No model.pkl found under '{BASE_DIR}'. "
            "Attempting fallback training."
        )

    try:
        return fit_fallback()
    except Exception as exc:
        raise RuntimeError(
            "The saved model could not be loaded and fallback training failed. "
            "Check that the dataset CSV is committed to the repository and that "
            "requirements.txt includes pandas, joblib, scikit-learn, and "
            "imbalanced-learn. Original error: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
