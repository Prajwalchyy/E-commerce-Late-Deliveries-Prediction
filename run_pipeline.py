from pathlib import Path
import sys

from src.data_cleaning import run_data_cleaning
from src.feature_engineering import run_feature_engineering
from src.train import train_champion_model

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
KAGGLE_DATASET_URL = "https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce"

REQUIRED_RAW_FILES = (
    "olist_orders_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_order_payments_dataset.csv",
    "olist_customers_dataset.csv",
    "olist_products_dataset.csv",
    "olist_sellers_dataset.csv",
    "olist_geolocation_dataset.csv",
    "product_category_name_translation.csv",
)


def verify_raw_dataset(data_raw: Path = DATA_RAW) -> None:
    """Ensure all required Olist CSV files are present before running the pipeline."""
    missing = [name for name in REQUIRED_RAW_FILES if not (data_raw / name).exists()]
    if missing:
        missing_list = "\n  - ".join(missing)
        raise FileNotFoundError(
            "Missing required raw dataset files in data/raw/:\n"
            f"  - {missing_list}\n\n"
            f"Download the Olist dataset from:\n  {KAGGLE_DATASET_URL}\n"
            "Extract the archive and place the CSV files inside data/raw/."
        )


def main() -> None:
    """Run data cleaning, feature engineering, and model training end-to-end."""
    print("[1/4] Checking raw dataset files in data/raw/...")
    verify_raw_dataset()

    print("[2/4] Cleaning raw tables and integrating order-level dataset...")
    run_data_cleaning()

    print("[3/4] Engineering checkout-time features...")
    run_feature_engineering()

    print("[4/4] Training model and generating processed artifacts...")
    train_champion_model()

    print("Pipeline complete. Run the dashboard with: streamlit run app.py")


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
