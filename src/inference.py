from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd

from src.feature_engineering import build_features

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_INTERIM = PROJECT_ROOT / "data" / "interim"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"

CUSTOMER_STATES = [
    "AC", "AL", "AM", "AP", "BA", "CE", "DF", "ES", "GO",
    "MA", "MG", "MS", "MT", "PA", "PB", "PE", "PI", "PR",
    "RJ", "RN", "RO", "RR", "RS", "SC", "SE", "SP", "TO",
]

SELLER_STATES = [
    "AM", "BA", "CE", "DF", "ES", "GO", "MA", "MG", "MS",
    "MT", "PA", "PB", "PE", "PI", "PR", "RJ", "RN", "RO",
    "RS", "SC", "SE", "SP",
]

CATEGORY_OPTIONS = [
    "appliances",
    "arts_crafts_party",
    "automotive",
    "books",
    "construction_tools",
    "electronics_tech",
    "fashion",
    "food_drink",
    "furniture",
    "health_beauty",
    "home_living",
    "other",
    "pet_shop",
    "sports_leisure",
    "stationery",
    "toys_baby",
    "unknown",
    "watches_gifts",
]

PAYMENT_TYPES = ["credit_card", "boleto", "voucher", "debit_card"]

# Median (lat, lng) state centroids derived from clean Olist geolocation data
STATE_CENTROIDS: dict[str, tuple[float, float]] = {
    "AC": (-9.9688, -67.8288),
    "AL": (-9.6330, -35.7548),
    "AM": (-3.0904, -60.0131),
    "AP": (0.0335, -51.0700),
    "BA": (-12.9489, -38.8813),
    "CE": (-3.7983, -38.5811),
    "DF": (-15.8139, -47.9303),
    "ES": (-20.2995, -40.3140),
    "GO": (-16.6850, -49.2602),
    "MA": (-2.5615, -44.2704),
    "MG": (-19.9253, -43.9788),
    "MS": (-20.4849, -54.6097),
    "MT": (-15.5568, -56.0558),
    "PA": (-1.4503, -48.4739),
    "PB": (-7.1223, -34.9190),
    "PE": (-8.0823, -34.9497),
    "PI": (-5.0895, -42.7677),
    "PR": (-25.3881, -50.3568),
    "RJ": (-22.8875, -43.2440),
    "RN": (-5.8433, -35.2534),
    "RO": (-9.8984, -63.7002),
    "RR": (2.8214, -60.6803),
    "RS": (-29.8834, -51.2277),
    "SC": (-27.1164, -48.9895),
    "SE": (-10.9306, -37.0710),
    "SP": (-23.5112, -46.6941),
    "TO": (-10.1909, -48.3239),
}

FEATURE_LABELS: dict[str, str] = {
    "purchase_hour": "Purchase hour",
    "purchase_dayofweek": "Day of week",
    "purchase_month": "Purchase month",
    "is_weekend": "Weekend checkout",
    "is_q4_peak": "Q4 peak season",
    "approval_delay_hours": "Approval delay (hrs)",
    "estimated_lead_time_days": "Promised delivery window (days)",
    "seller_dispatch_window_days": "Seller dispatch window (days)",
    "required_delivery_speed_km_day": "Required speed (km/day)",
    "seller_dispatch_slack_ratio": "Seller dispatch slack ratio",
    "customer_state": "Customer state",
    "customer_region": "Customer region",
    "primary_seller_state": "Seller state",
    "seller_region": "Seller region",
    "distance_km": "Route distance (km)",
    "is_same_state": "Same-state route",
    "is_same_region": "Same-region route",
    "total_items": "Total items",
    "distinct_products": "Distinct products",
    "distinct_sellers": "Distinct sellers",
    "primary_category_macro": "Product category",
    "total_weight_g": "Total weight (g)",
    "max_weight_g": "Max item weight (g)",
    "weight_per_item_g": "Weight per item (g)",
    "total_volume_cm3": "Package volume (cm3)",
    "package_density_g_cm3": "Package density (g/cm3)",
    "total_items_price": "Items subtotal (R$)",
    "total_freight_value": "Freight cost (R$)",
    "total_payment_value": "Total order value (R$)",
    "freight_ratio": "Freight share of order",
    "freight_per_item": "Freight per item (R$)",
    "freight_per_km": "Freight per km (R$/km)",
    "primary_payment_type": "Payment method",
    "max_installments": "Max installments",
    "payment_splits_count": "Payment splits",
    "has_boleto": "Boleto payment",
    "has_voucher": "Voucher payment",
}


def default_approval_delay(payment_type: str) -> float:
    """Return operational default approval delay in hours by payment type."""
    return 24.0 if payment_type == "boleto" else 0.34


def default_installments(payment_type: str) -> int:
    """Return operational default installments by payment type."""
    return 1 if payment_type in {"boleto", "debit_card"} else 2


def load_model_bundle(model_path: Path | None = None) -> dict[str, Any]:
    """Load the serialized champion model bundle (model, preprocessor, threshold)."""
    path = model_path or (DATA_PROCESSED / "champion_model.joblib")
    bundle = joblib.load(path)
    if "preprocessor" not in bundle:
        bundle["preprocessor"] = joblib.load(DATA_PROCESSED / "preprocessor.joblib")
    return bundle


def load_test_orders(
    test_path: Path | None = None,
    base_path: Path | None = None,
) -> pd.DataFrame:
    """Load test orders joined with raw checkout timestamps and values when available."""
    t_path = test_path or (DATA_PROCESSED / "test.parquet")
    b_path = base_path or (DATA_INTERIM / "orders_merged_base.parquet")

    test_df = pd.read_parquet(t_path)
    if b_path.exists():
        base_df = pd.read_parquet(b_path).set_index("order_id")
        matched = base_df.reindex(test_df.index).copy()
        matched["actual_is_late"] = test_df["is_late"]
        matched["test_distance_km"] = test_df["distance_km"]
        return matched

    fallback = test_df.copy()
    fallback["actual_is_late"] = fallback["is_late"]
    return fallback


def build_checkout_dataframe(
    purchase_dt: datetime,
    promised_days: float,
    customer_state: str,
    seller_state: str,
    category_macro: str,
    items_price: float,
    freight_value: float,
    weight_g: float,
    payment_type: str,
    seller_dispatch_window_days: float = 6.0,
    approval_delay_hours: float | None = None,
    total_volume_cm3: float = 7245.0,
    total_items: int = 1,
    distinct_products: int = 1,
    distinct_sellers: int = 1,
    max_weight_g: float | None = None,
    max_installments: int | None = None,
    payment_splits_count: int = 1,
    customer_coords: tuple[float, float] | None = None,
    seller_coords: tuple[float, float] | None = None,
) -> pd.DataFrame:
    """Expand 9 core UI checkout inputs and defaults into the raw order row expected by build_features."""
    approval_hrs = (
        default_approval_delay(payment_type)
        if approval_delay_hours is None
        else float(approval_delay_hours)
    )
    installments = (
        default_installments(payment_type)
        if max_installments is None
        else int(max_installments)
    )
    max_wt = float(weight_g) if max_weight_g is None else float(max_weight_g)

    c_lat, c_lng = customer_coords or STATE_CENTROIDS.get(customer_state, (-23.5112, -46.6941))
    s_lat, s_lng = seller_coords or STATE_CENTROIDS.get(seller_state, (-23.5112, -46.6941))

    order_row = {
        "order_id": "checkout_preview",
        "order_purchase_timestamp": pd.Timestamp(purchase_dt),
        "order_approved_at": pd.Timestamp(purchase_dt + timedelta(hours=approval_hrs)),
        "order_estimated_delivery_date": pd.Timestamp(purchase_dt + timedelta(days=float(promised_days))),
        "latest_shipping_limit_date": pd.Timestamp(
            purchase_dt + timedelta(days=float(seller_dispatch_window_days))
        ),
        "customer_state": customer_state,
        "customer_lat": c_lat,
        "customer_lng": c_lng,
        "primary_seller_state": seller_state,
        "primary_seller_lat": s_lat,
        "primary_seller_lng": s_lng,
        "total_items": int(total_items),
        "distinct_products": int(distinct_products),
        "distinct_sellers": int(distinct_sellers),
        "primary_category_macro": category_macro,
        "total_weight_g": float(weight_g),
        "max_weight_g": max_wt,
        "total_volume_cm3": float(total_volume_cm3),
        "total_items_price": float(items_price),
        "total_freight_value": float(freight_value),
        "total_payment_value": float(items_price) + float(freight_value),
        "primary_payment_type": payment_type,
        "max_installments": installments,
        "payment_splits_count": int(payment_splits_count),
        "has_boleto": int(payment_type == "boleto"),
        "has_voucher": int(payment_type == "voucher"),
    }
    return pd.DataFrame([order_row])


def _aggregate_feature_drivers(
    transformed_names: list[str],
    contrib_values: np.ndarray,
    top_n: int = 6,
) -> pd.DataFrame:
    """Roll one-hot encoded contributions up to parent checkout features."""
    grouped: dict[str, float] = {}
    for raw_name, val in zip(transformed_names, contrib_values):
        if raw_name.startswith("num__"):
            base_name = raw_name[5:]
        elif raw_name.startswith("cat__"):
            rest = raw_name[5:]
            base_name = next(
                (k for k in FEATURE_LABELS if rest.startswith(f"{k}_")),
                rest,
            )
        else:
            base_name = raw_name
        grouped[base_name] = grouped.get(base_name, 0.0) + float(val)

    rows = [
        {
            "feature": key,
            "label": FEATURE_LABELS.get(key, key),
            "contribution": value,
            "abs_contribution": abs(value),
            "direction": "Increases risk" if value > 0 else "Reduces risk",
        }
        for key, value in grouped.items()
    ]
    drivers_df = pd.DataFrame(rows).sort_values("abs_contribution", ascending=False)
    return drivers_df.head(top_n).reset_index(drop=True)


def predict_late_risk(
    raw_order_df: pd.DataFrame,
    bundle: dict[str, Any],
) -> dict[str, Any]:
    """Score a raw checkout DataFrame and return probability, binary flag, features, and local drivers."""
    features_df = build_features(raw_order_df, include_target=False)
    preprocessor = bundle["preprocessor"]
    model = bundle["model"]
    threshold = float(bundle["threshold"])

    X_scaled = preprocessor.transform(features_df)
    probability = float(model.predict_proba(X_scaled)[0, 1])
    is_late_risk = int(probability >= threshold)

    if probability >= threshold:
        risk_tier = "Late risk"
    elif probability >= 0.45:
        risk_tier = "Elevated watch"
    else:
        risk_tier = "Likely on time"

    contrib = model.predict(X_scaled, pred_contrib=True)[0, :-1]
    transformed_names = list(preprocessor.get_feature_names_out())
    drivers_df = _aggregate_feature_drivers(transformed_names, contrib, top_n=6)

    return {
        "probability": probability,
        "threshold": threshold,
        "is_late_risk": is_late_risk,
        "risk_tier": risk_tier,
        "features": features_df.iloc[0].to_dict(),
        "drivers": drivers_df,
    }
