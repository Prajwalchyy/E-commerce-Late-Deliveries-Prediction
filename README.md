# Olist E-Commerce Late Delivery Predictor

> **Checkout-Time Delivery Risk Forecasting & Local Explainability Dashboard**  
> Predicts at order checkout whether a customer delivery will arrive late or on time before carrier handoff. Combines leakage-free relational feature engineering, chronological validation, a calibrated gradient-boosted classifier, and an interactive dashboard explaining per-order delay drivers.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.57%2B-FF4B4B?style=flat&logo=streamlit&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3%2B-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-4.1%2B-154F3C?style=flat)
![Pandas](https://img.shields.io/badge/Pandas-2.0%2B-150458?style=flat&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1.24%2B-013243?style=flat&logo=numpy&logoColor=white)
![Altair](https://img.shields.io/badge/Altair-5.0%2B-2F67B2?style=flat)
![Joblib](https://img.shields.io/badge/Joblib-1.3%2B-4B8BBE?style=flat)

---

## Overview

E-commerce logistics teams often discover shipping delays only after carrier handoff or customer complaints, when intervention is already too late. Built on historical Olist Brazilian e-commerce records using Python, Pandas, NumPy, Scikit-Learn, and Joblib, this system enforces order-level relational aggregation, strict checkout-time feature boundaries that exclude post-checkout carrier, delivery, and review information, and chronological train-test evaluation. A balanced LightGBM classifier powers an interactive Streamlit, Altair, and custom CSS dashboard that scores late-delivery risk and surfaces local feature drivers in real time.

---

## Screenshots

### Checkout Risk Predictor & Local Drivers View

![Checkout Risk Predictor View](img/image.png)

---

## Key Features

- **Leakage-Free Checkout Prediction:** Aggregates relational order, item, payment, product, seller, customer, and geolocation records to strict order-level granularity while excluding post-checkout leakage fields.
- **Engineered Logistics Features:** Computes Haversine seller-to-customer route distance, required transit pace, seller dispatch slack ratio, payment approval delay, package density, freight economics, and holiday peak seasonality signals.
- **Chronological Model Benchmarking:** Evaluates Dummy, Logistic Regression, Random Forest, XGBoost, and LightGBM models across a time-ordered holdout split and temporal cross-validation to prevent future-data leakage.
- **Interactive Dashboard & Explainability:** Built with Streamlit, Altair, and custom CSS to inspect late-delivery probability, risk tiers, transit pace metrics, holdout order sampling, and local feature contribution drivers.

---

## Project Structure

```text
E-commerce-Late-Deliveries/
├── app.py                     # Main Streamlit dashboard entry point
├── run_pipeline.py            # End-to-end runner for cleaning, features, and training
├── dignose_dataset.py         # Reusable dataset diagnostic helper for notebooks
├── requirements.txt           # Project dependencies
├── .streamlit/
│   └── config.toml            # Streamlit theme and typography settings
├── assets/
│   └── styles.css             # Custom dashboard styling
├── configs/
│   ├── config.yaml            # Data paths, target definition, and guardrails
│   └── model_params.yaml      # Champion and benchmark model settings
├── data/
│   └── raw/                   # Place downloaded Kaggle Olist CSV files here
├── img/
│   └── image.png              # README screenshot
├── notebooks/                 # Exploratory analysis, feature, and modeling notebooks
└── src/                       # Core modular pipeline
    ├── data_cleaning.py       # Raw table cleaning and order-level integration
    ├── feature_engineering.py # Checkout-time feature transformations
    ├── train.py               # Chronological split, preprocessing, and model training
    └── inference.py           # Model loading, scoring, and local risk attribution
```

---

## How to Run

### Prerequisites

- **Python 3.10+** (`pip` or Conda)
- **Kaggle Account** (to download the public Olist dataset)

### 1. Download the Dataset

1. Open the official dataset page on Kaggle: [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
2. Click **Download** to download the dataset ZIP archive.
3. Extract the downloaded archive on your computer.
4. Copy all extracted `.csv` files directly into the `data/raw/` folder inside this project (so `data/raw/olist_orders_dataset.csv`, `data/raw/olist_customers_dataset.csv`, etc. sit directly inside `data/raw/`).

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Generate Interim Data, Processed Data, and Model Artifacts

Run the automated pipeline script to create the `interim` and `processed` folders, clean and merge the raw tables, engineer features, and train the model:

```bash
python run_pipeline.py
```

### 4. Start the Application

```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.
