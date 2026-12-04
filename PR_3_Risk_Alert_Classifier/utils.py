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
