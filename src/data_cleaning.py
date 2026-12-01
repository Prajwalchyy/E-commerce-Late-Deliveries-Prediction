from pathlib import Path
import unicodedata
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_INTERIM = PROJECT_ROOT / "data" / "interim"

BRAZIL_BOUNDS = {
    "lat_min": -33.75,
    "lat_max": 5.27,
    "lng_min": -73.98,
    "lng_max": -34.79,
}

CATEGORY_REPLACEMENTS = {
    "pc_gamer": "informatica_acessorios",
    "portateis_cozinha_e_preparadores_de_alimentos": "eletroportateis",
    "casa_conforto_2": "casa_conforto",
    "eletrodomesticos_2": "eletrodomesticos",
}

MACRO_CATEGORY_GROUPS = {
    "electronics_tech": {
        "informatica_acessorios", "eletronicos", "telefonia", "telefonia_fixa",
        "tablets_impressao_imagem", "audio", "pcs", "consoles_games", "cine_foto",
    },
    "appliances": {"eletrodomesticos", "eletroportateis", "portateis_casa_forno_e_cafe"},
    "home_living": {
        "cama_mesa_banho", "casa_conforto", "casa_construcao",
        "utilidades_domesticas", "la_cuisine",
    },
    "health_beauty": {"beleza_saude", "perfumaria", "fraldas_higiene"},
    "toys_baby": {"brinquedos", "bebes"},
}


def normalize_text(series: pd.Series) -> pd.Series:
    """Strip, lowercase, and remove accents from string series."""
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .apply(lambda x: unicodedata.normalize("NFKD", x).encode("ascii", "ignore").decode("utf-8"))
    )


def assign_macro_category(cat: str) -> str:
    """Map product category into macro department."""
    if cat == "unknown":
        return "unknown"
    if cat.startswith("fashion_"):
        return "fashion"
    if cat.startswith("construcao_") or cat.startswith("ferramentas_"):
        return "construction_tools"
    if cat.startswith("livros_"):
        return "books"
    if cat.startswith("moveis_"):
        return "furniture"
    if cat.startswith("alimentos") or cat == "bebidas":
        return "food_drink"
    if cat.startswith("artes") or cat.startswith("artigos_"):
        return "arts_crafts_party"
    for macro, categories in MACRO_CATEGORY_GROUPS.items():
        if cat in categories:
            return macro
    if cat == "esporte_lazer":
        return "sports_leisure"
    if cat == "automotivo":
        return "automotive"
    if cat == "pet_shop":
        return "pet_shop"
    if cat == "papelaria":
        return "stationery"
    if cat == "relogios_presentes":
        return "watches_gifts"
    return "other"


def enrich_with_geo(
    df: pd.DataFrame,
    geo_clean: pd.DataFrame,
    state_geo: pd.DataFrame,
    zip_col: str,
    state_col: str,
    prefix: str,
) -> pd.DataFrame:
    """Attach median zip coordinates with state-level median fallback."""
    enriched = (
        df.merge(
            geo_clean[["geolocation_zip_code_prefix", "geo_lat", "geo_lng"]],
            left_on=zip_col,
            right_on="geolocation_zip_code_prefix",
            how="left",
        )
        .merge(
            state_geo,
            left_on=state_col,
            right_on="geo_state",
            how="left",
        )
    )
    enriched[f"{prefix}_lat"] = enriched["geo_lat"].fillna(enriched["state_lat"])
    enriched[f"{prefix}_lng"] = enriched["geo_lng"].fillna(enriched["state_lng"])
    return enriched.drop(
        columns=["geolocation_zip_code_prefix", "geo_lat", "geo_lng", "geo_state", "state_lat", "state_lng"]
    )


def clean_raw_datasets(data_raw: Path = DATA_RAW, data_interim: Path = DATA_INTERIM) -> dict[str, pd.DataFrame]:
    """Load, clean, and export all 6 cleaned interim tables."""
    orders = pd.read_csv(
        data_raw / "olist_orders_dataset.csv",
        parse_dates=[
            "order_purchase_timestamp",
            "order_approved_at",
            "order_delivered_carrier_date",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ],
    )
    order_items = pd.read_csv(data_raw / "olist_order_items_dataset.csv", parse_dates=["shipping_limit_date"])
    order_payments = pd.read_csv(data_raw / "olist_order_payments_dataset.csv")
    customers = pd.read_csv(data_raw / "olist_customers_dataset.csv")
    products = pd.read_csv(data_raw / "olist_products_dataset.csv")
    sellers = pd.read_csv(data_raw / "olist_sellers_dataset.csv")
    geolocation = pd.read_csv(data_raw / "olist_geolocation_dataset.csv")
    category_translation = pd.read_csv(data_raw / "product_category_name_translation.csv")

    # Orders
    orders_clean = orders[
        (orders["order_status"] == "delivered")
        & orders["order_approved_at"].notna()
        & orders["order_delivered_carrier_date"].notna()
        & orders["order_delivered_customer_date"].notna()
    ].copy()
    carrier_duration_days = (
        orders_clean["order_delivered_customer_date"] - orders_clean["order_delivered_carrier_date"]
    ).dt.total_seconds() / 86400
    orders_clean = orders_clean[carrier_duration_days >= 0].copy()
    orders_clean["is_late"] = (
        orders_clean["order_delivered_customer_date"] > orders_clean["order_estimated_delivery_date"]
    ).astype(int)

    # Order Items & Payments
    future_orders_in_items = order_items[order_items["shipping_limit_date"] > "2019-01-01"]["order_id"].unique()
    orders_clean = orders_clean[~orders_clean["order_id"].isin(future_orders_in_items)].copy()
    order_items_clean = order_items[order_items["order_id"].isin(orders_clean["order_id"])].copy()

    order_payments_clean = order_payments[order_payments["order_id"].isin(orders_clean["order_id"])].copy()
    order_payments_clean["payment_installments"] = order_payments_clean["payment_installments"].replace(0, 1)
    order_payments_clean = order_payments_clean[order_payments_clean["payment_value"] > 0].copy()

    missing_payments = set(orders_clean["order_id"]) - set(order_payments_clean["order_id"])
    orders_clean = orders_clean[~orders_clean["order_id"].isin(missing_payments)].copy()
    order_items_clean = order_items_clean[~order_items_clean["order_id"].isin(missing_payments)].copy()
    order_payments_clean = order_payments_clean[~order_payments_clean["order_id"].isin(missing_payments)].copy()

    # Products
    dim_cols = ["product_weight_g", "product_length_cm", "product_height_cm", "product_width_cm"]
    products_clean = products[["product_id", "product_category_name"] + dim_cols].copy()
    products_clean["product_category_name"] = (
        products_clean["product_category_name"].fillna("unknown").replace(CATEGORY_REPLACEMENTS)
    )
    products_clean["category_macro"] = products_clean["product_category_name"].apply(assign_macro_category)

    for col in dim_cols:
        products_clean.loc[products_clean[col] <= 0, col] = float("nan")
        cat_median = products_clean.groupby("product_category_name")[col].transform("median")
        products_clean[col] = products_clean[col].fillna(cat_median).fillna(products_clean[col].median())

    products_clean["product_volume_cm3"] = (
        products_clean["product_length_cm"]
        * products_clean["product_height_cm"]
        * products_clean["product_width_cm"]
    )
    products_clean = products_clean.merge(category_translation, on="product_category_name", how="left")
    products_clean["product_category_name_english"] = products_clean["product_category_name_english"].fillna(
        products_clean["product_category_name"]
    )

    # Customers, Sellers & Geolocation
    sellers_clean = sellers.copy()
    sellers_clean.loc[sellers_clean["seller_city"] == "04482255", "seller_city"] = "rio de janeiro"
    sellers_clean["seller_city"] = normalize_text(sellers_clean["seller_city"])

    customers_clean = customers.copy()
    customers_clean["customer_city"] = normalize_text(customers_clean["customer_city"])

    customers_clean = customers_clean[customers_clean["customer_id"].isin(orders_clean["customer_id"])].copy()
    sellers_clean = sellers_clean[sellers_clean["seller_id"].isin(order_items_clean["seller_id"])].copy()

    geo = geolocation[
        (geolocation["geolocation_lat"] >= BRAZIL_BOUNDS["lat_min"])
        & (geolocation["geolocation_lat"] <= BRAZIL_BOUNDS["lat_max"])
        & (geolocation["geolocation_lng"] >= BRAZIL_BOUNDS["lng_min"])
        & (geolocation["geolocation_lng"] <= BRAZIL_BOUNDS["lng_max"])
    ].copy()
    geo["geolocation_city"] = normalize_text(geo["geolocation_city"])
    geo["geolocation_zip_code_prefix"] = geo["geolocation_zip_code_prefix"].astype("int64")

    geolocation_clean = (
        geo.groupby("geolocation_zip_code_prefix")
        .agg(
            geo_lat=("geolocation_lat", "median"),
            geo_lng=("geolocation_lng", "median"),
            geo_state=("geolocation_state", "first"),
            geo_city=("geolocation_city", "first"),
        )
        .reset_index()
    )
    state_geo = (
        geolocation_clean.groupby("geo_state", as_index=False)[["geo_lat", "geo_lng"]]
        .median()
        .rename(columns={"geo_lat": "state_lat", "geo_lng": "state_lng"})
    )

    customers_clean = enrich_with_geo(
        customers_clean, geolocation_clean, state_geo, "customer_zip_code_prefix", "customer_state", "customer"
    )
    sellers_clean = enrich_with_geo(
        sellers_clean, geolocation_clean, state_geo, "seller_zip_code_prefix", "seller_state", "seller"
    )

    cleaned = {
        "orders_clean": orders_clean,
        "order_items_clean": order_items_clean,
        "order_payments_clean": order_payments_clean,
        "products_clean": products_clean,
        "customers_clean": customers_clean,
        "sellers_clean": sellers_clean,
    }

    data_interim.mkdir(parents=True, exist_ok=True)
    for name, df in cleaned.items():
        df.to_parquet(data_interim / f"{name}.parquet", index=False)

    return cleaned


def fast_group_mode(df: pd.DataFrame, key_col: str, val_col: str) -> pd.Series:
    """Compute vectorized per-group mode matching pandas Series.mode().iloc[0] tie-breaking."""
    counts = df.groupby([key_col, val_col], sort=False).size().reset_index(name="_count")
    counts = counts.sort_values([key_col, "_count", val_col], ascending=[True, False, True])
    return counts.drop_duplicates(key_col).set_index(key_col)[val_col]


def integrate_tables(cleaned: dict[str, pd.DataFrame] | None = None, data_interim: Path = DATA_INTERIM) -> pd.DataFrame:
    """Aggregate 1-to-many tables by order_id and merge into a single 1-row-per-order base dataset."""
    if cleaned is None:
        orders = pd.read_parquet(data_interim / "orders_clean.parquet")
        order_items = pd.read_parquet(data_interim / "order_items_clean.parquet")
        order_payments = pd.read_parquet(data_interim / "order_payments_clean.parquet")
        products = pd.read_parquet(data_interim / "products_clean.parquet")
        customers = pd.read_parquet(data_interim / "customers_clean.parquet")
        sellers = pd.read_parquet(data_interim / "sellers_clean.parquet")
    else:
        orders = cleaned["orders_clean"]
        order_items = cleaned["order_items_clean"]
        order_payments = cleaned["order_payments_clean"]
        products = cleaned["products_clean"]
        customers = cleaned["customers_clean"]
        sellers = cleaned["sellers_clean"]

    order_items_products = order_items.merge(
        products[["product_id", "product_weight_g", "product_volume_cm3", "category_macro"]],
        on="product_id",
        how="left",
    )
    order_items_products_seller = order_items_products.merge(
        sellers[["seller_id", "seller_zip_code_prefix", "seller_city", "seller_state", "seller_lat", "seller_lng"]],
        on="seller_id",
        how="left",
    ).sort_values(["order_id", "order_item_id"])
    orders_customer = orders.merge(
        customers[
            [
                "customer_id",
                "customer_unique_id",
                "customer_zip_code_prefix",
                "customer_city",
                "customer_state",
                "customer_lat",
                "customer_lng",
            ]
        ],
        on="customer_id",
        how="left",
    )

    payments_summary = (
        order_payments.groupby("order_id")
        .agg(
            total_payment_value=("payment_value", "sum"),
            max_installments=("payment_installments", "max"),
            payment_splits_count=("payment_sequential", "count"),
            has_boleto=("payment_type", lambda x: int((x == "boleto").any())),
            has_voucher=("payment_type", lambda x: int((x == "voucher").any())),
        )
        .reset_index()
    )
    payments_summary["primary_payment_type"] = payments_summary["order_id"].map(
        fast_group_mode(order_payments, "order_id", "payment_type")
    )

    items_summary = (
        order_items_products_seller.groupby("order_id")
        .agg(
            total_items=("order_item_id", "count"),
            distinct_products=("product_id", "nunique"),
            distinct_sellers=("seller_id", "nunique"),
            total_items_price=("price", "sum"),
            total_freight_value=("freight_value", "sum"),
            total_weight_g=("product_weight_g", "sum"),
            max_weight_g=("product_weight_g", "max"),
            total_volume_cm3=("product_volume_cm3", "sum"),
            latest_shipping_limit_date=("shipping_limit_date", "max"),
            primary_seller_state=("seller_state", "first"),
            primary_seller_city=("seller_city", "first"),
            primary_seller_zip=("seller_zip_code_prefix", "first"),
            primary_seller_lat=("seller_lat", "first"),
            primary_seller_lng=("seller_lng", "first"),
        )
        .reset_index()
    )
    items_summary["primary_category_macro"] = (
        items_summary["order_id"]
        .map(fast_group_mode(order_items_products_seller, "order_id", "category_macro"))
        .fillna("other")
    )

    merged = (
        orders_customer.merge(payments_summary, on="order_id", how="left")
        .merge(items_summary, on="order_id", how="left")
    )

    ordered_columns = [
        "order_id",
        "customer_id",
        "customer_unique_id",
        "is_late",
        "order_status",
        "order_purchase_timestamp",
        "order_approved_at",
        "latest_shipping_limit_date",
        "order_estimated_delivery_date",
        "customer_state",
        "customer_city",
        "customer_zip_code_prefix",
        "customer_lat",
        "customer_lng",
        "primary_seller_state",
        "primary_seller_city",
        "primary_seller_zip",
        "primary_seller_lat",
        "primary_seller_lng",
        "total_items",
        "distinct_products",
        "distinct_sellers",
        "primary_category_macro",
        "total_weight_g",
        "max_weight_g",
        "total_volume_cm3",
        "total_items_price",
        "total_freight_value",
        "total_payment_value",
        "primary_payment_type",
        "max_installments",
        "payment_splits_count",
        "has_boleto",
        "has_voucher",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
    ]
    merged = merged[ordered_columns]
    merged.to_parquet(
        data_interim / "orders_merged_base.parquet",
        index=False,
        engine="pyarrow",
        compression="snappy",
    )
    return merged


def run_data_cleaning() -> pd.DataFrame:
    """Run raw data cleaning and relational integration end-to-end."""
    cleaned = clean_raw_datasets()
    return integrate_tables(cleaned)


if __name__ == "__main__":
    run_data_cleaning()
