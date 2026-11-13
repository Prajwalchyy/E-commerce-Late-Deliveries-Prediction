# 1. Environment & Library Imports
from pathlib import Path
import numpy as np
import pandas as pd


# Define base data paths
DATA_RAW = Path('../data/raw')


# 2. Ingest Raw Datasets
# Parse order timestamps upfront to avoid string manipulation later
orders = pd.read_csv(
    DATA_RAW / 'olist_orders_dataset.csv',
    parse_dates=[
        'order_purchase_timestamp',
        'order_approved_at',
        'order_delivered_carrier_date',
        'order_delivered_customer_date',
        'order_estimated_delivery_date'
    ]
)

order_items = pd.read_csv(DATA_RAW / 'olist_order_items_dataset.csv', parse_dates=['shipping_limit_date'])
order_payments = pd.read_csv(DATA_RAW / 'olist_order_payments_dataset.csv')
customers = pd.read_csv(DATA_RAW / 'olist_customers_dataset.csv')
products = pd.read_csv(DATA_RAW / 'olist_products_dataset.csv')
sellers = pd.read_csv(DATA_RAW / 'olist_sellers_dataset.csv')
geolocation = pd.read_csv(DATA_RAW / 'olist_geolocation_dataset.csv')
category_translation = pd.read_csv(DATA_RAW / 'product_category_name_translation.csv')

# Verify ingestion shapes
datasets = {
    'orders': orders,
    'order_items': order_items,
    'order_payments': order_payments,
    'customers': customers,
    'products': products,
    'sellers': sellers,
    'geolocation': geolocation,
    'category_translation': category_translation
}

for name, df in datasets.items():
    print(f"{name:<22}: {df.shape[0]:>7,} rows | {df.shape[1]:>2} columns")
