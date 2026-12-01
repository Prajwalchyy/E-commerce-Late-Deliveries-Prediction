from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_INTERIM = PROJECT_ROOT / "data" / "interim"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"

REGION_GROUPS = {
    "North": "AC AM AP PA RO RR TO".split(),
    "Northeast": "AL BA CE MA PB PE PI RN SE".split(),
    "Central-West": "DF GO MS MT".split(),
    "Southeast": "ES MG RJ SP".split(),
    "South": "PR RS SC".split(),
}
STATE_TO_REGION = {state: region for region, states in REGION_GROUPS.items() for state in states}

IMMEDIATE_DROPS = [
    "order_delivered_customer_date",
    "order_delivered_carrier_date",
    "customer_id",
    "customer_unique_id",
    "order_status",
    "customer_city",
    "primary_seller_city",
    "customer_zip_code_prefix",
    "primary_seller_zip",
]

CATEGORICAL_COLUMNS = [
    "customer_state",
    "customer_region",
    "primary_seller_state",
    "seller_region",
    "primary_category_macro",
    "primary_payment_type",
]

TARGET_AND_SPLIT_COLUMNS = [
    "is_late",
    "order_purchase_timestamp",
]

FEATURE_COLUMNS = [
    "purchase_hour",
    "purchase_dayofweek",
    "purchase_month",
    "is_weekend",
    "is_q4_peak",
    "approval_delay_hours",
    "estimated_lead_time_days",
    "seller_dispatch_window_days",
    "required_delivery_speed_km_day",
    "seller_dispatch_slack_ratio",
    "customer_state",
    "customer_region",
    "primary_seller_state",
    "seller_region",
    "distance_km",
    "is_same_state",
    "is_same_region",
    "total_items",
    "distinct_products",
    "distinct_sellers",
    "primary_category_macro",
    "total_weight_g",
    "max_weight_g",
    "weight_per_item_g",
    "total_volume_cm3",
    "package_density_g_cm3",
    "total_items_price",
    "total_freight_value",
    "total_payment_value",
    "freight_ratio",
    "freight_per_item",
    "freight_per_km",
    "primary_payment_type",
    "max_installments",
    "payment_splits_count",
    "has_boleto",
    "has_voucher",
]

ORDERED_COLUMNS = TARGET_AND_SPLIT_COLUMNS + FEATURE_COLUMNS


def haversine_np(lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series) -> np.ndarray:
    """Compute vectorized great-circle distance in kilometers."""
    earth_radius_km = 6371.0
    lat1_r, lon1_r, lat2_r, lon2_r = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return earth_radius_km * (2 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0))))


def build_features(df: pd.DataFrame, include_target: bool = True) -> pd.DataFrame:
    """Transform merged 1-row-per-order data into checkout-time model features."""
    df = df.copy()
    if "order_id" in df.columns:
        df = df.set_index("order_id")

    df = df.drop(columns=[col for col in IMMEDIATE_DROPS if col in df.columns])

    timestamp_cols = [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_estimated_delivery_date",
        "latest_shipping_limit_date",
    ]
    for col in timestamp_cols:
        if col in df.columns and not pd.api.types.is_datetime64_any_dtype(df[col]):
            df[col] = pd.to_datetime(df[col])

    # Calendar & latency features
    df["purchase_hour"] = df["order_purchase_timestamp"].dt.hour
    df["purchase_dayofweek"] = df["order_purchase_timestamp"].dt.dayofweek
    df["purchase_month"] = df["order_purchase_timestamp"].dt.month
    df["is_weekend"] = df["purchase_dayofweek"].isin([5, 6]).astype(int)
    df["is_q4_peak"] = df["purchase_month"].isin([11, 12]).astype(int)

    df["approval_delay_hours"] = (
        (df["order_approved_at"] - df["order_purchase_timestamp"]).dt.total_seconds() / 3600.0
    ).clip(lower=0)
    df["estimated_lead_time_days"] = (
        (df["order_estimated_delivery_date"] - df["order_purchase_timestamp"]).dt.total_seconds() / 86400.0
    )
    df["seller_dispatch_window_days"] = (
        (df["latest_shipping_limit_date"] - df["order_purchase_timestamp"]).dt.total_seconds() / 86400.0
    )

    redundant_timestamps = [
        "order_approved_at",
        "order_estimated_delivery_date",
        "latest_shipping_limit_date",
    ]
    df = df.drop(columns=[col for col in redundant_timestamps if col in df.columns])

    # Distance & geography features
    df["distance_km"] = haversine_np(
        df["customer_lat"],
        df["customer_lng"],
        df["primary_seller_lat"],
        df["primary_seller_lng"],
    ).round(2)
    df["is_same_state"] = (df["customer_state"] == df["primary_seller_state"]).astype(int)
    df["customer_region"] = df["customer_state"].map(STATE_TO_REGION).fillna("unknown")
    df["seller_region"] = df["primary_seller_state"].map(STATE_TO_REGION).fillna("unknown")
    df["is_same_region"] = (df["customer_region"] == df["seller_region"]).astype(int)

    df = df.drop(
        columns=["customer_lat", "customer_lng", "primary_seller_lat", "primary_seller_lng"]
    )

    # Operational stress & unit-economics ratios with zero-denominator guardrails
    lead_time_safe = df["estimated_lead_time_days"].clip(lower=1e-6)
    payment_safe = df["total_payment_value"].clip(lower=1e-6)
    items_safe = df["total_items"].clip(lower=1)
    volume_safe = df["total_volume_cm3"].clip(lower=1e-6)

    df["required_delivery_speed_km_day"] = (df["distance_km"] / lead_time_safe).round(2)
    df["seller_dispatch_slack_ratio"] = (df["seller_dispatch_window_days"] / lead_time_safe).round(4)
    df["freight_ratio"] = (df["total_freight_value"] / payment_safe).round(4)
    df["freight_per_item"] = (df["total_freight_value"] / items_safe).round(2)
    df["weight_per_item_g"] = (df["total_weight_g"] / items_safe).round(2)
    df["package_density_g_cm3"] = (df["total_weight_g"] / volume_safe).round(4)
    df["freight_per_km"] = (df["total_freight_value"] / (df["distance_km"].clip(lower=0.0) + 1.0)).round(4)

    # Ensure categoricals are clean strings so OneHotEncoder never fails on NaN
    for col in CATEGORICAL_COLUMNS:
        df[col] = df[col].fillna("unknown").astype(str)

    cols = ORDERED_COLUMNS if include_target else FEATURE_COLUMNS
    return df[cols]


def run_feature_engineering(
    data_interim: Path = DATA_INTERIM,
    data_processed: Path = DATA_PROCESSED,
) -> pd.DataFrame:
    """Load merged base dataset, engineer features, and export processed parquet."""
    df_base = pd.read_parquet(data_interim / "orders_merged_base.parquet")
    df_features = build_features(df_base, include_target=True)
    data_processed.mkdir(parents=True, exist_ok=True)
    df_features.to_parquet(data_processed / "orders_feature_engineered.parquet", index=True)
    return df_features


if __name__ == "__main__":
    run_feature_engineering()
