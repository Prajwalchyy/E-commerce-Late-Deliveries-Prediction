from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
OPERATIONAL_THRESHOLD = 0.60


def train_champion_model(data_processed: Path = DATA_PROCESSED) -> tuple[ColumnTransformer, LGBMClassifier]:
    """Perform chronological split, fit preprocessor and LightGBM champion, and persist artifacts."""
    df = pd.read_parquet(data_processed / "orders_feature_engineered.parquet")
    df = df.sort_values("order_purchase_timestamp")

    train_df, test_df = train_test_split(df, test_size=0.2, shuffle=False)
    train_df = train_df.drop(columns=["order_purchase_timestamp"])
    test_df = test_df.drop(columns=["order_purchase_timestamp"])

    train_df.to_parquet(data_processed / "train.parquet")
    test_df.to_parquet(data_processed / "test.parquet")

    X_train = train_df.drop(columns=["is_late"])
    y_train = train_df["is_late"]

    cat_cols = X_train.select_dtypes(include=["object", "category", "str"]).columns.tolist()
    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ],
        remainder="passthrough",
    )
    preprocessor.set_output(transform="pandas")

    X_train_scaled = preprocessor.fit_transform(X_train)
    joblib.dump(preprocessor, data_processed / "preprocessor.joblib")

    model = LGBMClassifier(
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(X_train_scaled, y_train)

    artifact = {
        "model": model,
        "preprocessor": preprocessor,
        "threshold": OPERATIONAL_THRESHOLD,
    }
    joblib.dump(artifact, data_processed / "champion_model.joblib")
    return preprocessor, model


if __name__ == "__main__":
    train_champion_model()
