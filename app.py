from datetime import date, datetime, time, timedelta
from pathlib import Path
import altair as alt
import pandas as pd
import streamlit as st

from src.inference import (
    CATEGORY_OPTIONS,
    CUSTOMER_STATES,
    PAYMENT_TYPES,
    SELLER_STATES,
    build_checkout_dataframe,
    load_model_bundle,
    load_test_orders,
    predict_late_risk,
)

PROJECT_ROOT = Path(__file__).resolve().parent
CSS_PATH = PROJECT_ROOT / "assets" / "styles.css"

PLAIN_DRIVER_LABELS: dict[str, str] = {
    "estimated_lead_time_days": "Promised delivery time",
    "seller_dispatch_window_days": "Seller ship-by limit",
    "seller_dispatch_slack_ratio": "Dispatch buffer vs. promised window",
    "required_delivery_speed_km_day": "Required transit speed",
    "distance_km": "Route distance",
    "approval_delay_hours": "Payment confirmation time",
    "purchase_month": "Order month & seasonality",
    "is_q4_peak": "Holiday peak season (Nov–Dec)",
    "purchase_dayofweek": "Order day of week",
    "is_weekend": "Weekend order timing",
    "purchase_hour": "Time of day",
    "customer_state": "Destination state",
    "customer_region": "Destination region",
    "primary_seller_state": "Origin state",
    "seller_region": "Origin region",
    "is_same_state": "Same-state delivery",
    "is_same_region": "Same-region delivery",
    "primary_category_macro": "Product category",
    "primary_payment_type": "Payment method",
    "has_boleto": "Boleto payment",
    "has_voucher": "Voucher payment",
    "total_weight_g": "Package weight",
    "max_weight_g": "Package weight",
    "weight_per_item_g": "Package weight",
    "total_volume_cm3": "Package size",
    "package_density_g_cm3": "Package weight & size",
    "total_freight_value": "Shipping cost",
    "freight_per_item": "Shipping cost",
    "freight_per_km": "Shipping cost for distance",
    "freight_ratio": "Shipping cost vs. order value",
    "total_items_price": "Order value",
    "total_payment_value": "Order value",
}

PAYMENT_LABELS: dict[str, str] = {
    "credit_card": "Credit card",
    "boleto": "Boleto",
    "voucher": "Voucher",
    "debit_card": "Debit card",
}

STATE_NAMES: dict[str, str] = {
    "AC": "Acre",
    "AL": "Alagoas",
    "AM": "Amazonas",
    "AP": "Amapá",
    "BA": "Bahia",
    "CE": "Ceará",
    "DF": "Distrito Federal",
    "ES": "Espírito Santo",
    "GO": "Goiás",
    "MA": "Maranhão",
    "MG": "Minas Gerais",
    "MS": "Mato Grosso do Sul",
    "MT": "Mato Grosso",
    "PA": "Pará",
    "PB": "Paraíba",
    "PE": "Pernambuco",
    "PI": "Piauí",
    "PR": "Paraná",
    "RJ": "Rio de Janeiro",
    "RN": "Rio Grande do Norte",
    "RO": "Rondônia",
    "RR": "Roraima",
    "RS": "Rio Grande do Sul",
    "SC": "Santa Catarina",
    "SE": "Sergipe",
    "SP": "São Paulo",
    "TO": "Tocantins",
}

DEFAULT_INPUTS = {
    "purchase_date": date.today(),
    "promised_days": 18,
    "seller_dispatch_window_days": 4,
    "customer_state": "RJ",
    "seller_state": "SP",
    "category_macro": "home_living",
    "payment_type": "credit_card",
    "items_price": 95.00,
    "freight_value": 18.50,
    "weight_g": 750,
}

st.set_page_config(
    page_title="Olist E-Commerce Late Delivery Predictor",
    page_icon=":material/local_shipping:",
    layout="wide",
)

if CSS_PATH.exists():
    st.html(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>")


@st.cache_resource
def get_model_bundle():
    return load_model_bundle()


@st.cache_data
def get_sample_pool() -> pd.DataFrame:
    return load_test_orders()


def init_session_state() -> None:
    for key, val in DEFAULT_INPUTS.items():
        if key not in st.session_state:
            st.session_state[key] = val


def reset_defaults() -> None:
    for key, val in DEFAULT_INPUTS.items():
        st.session_state[key] = val


def fill_random_order() -> None:
    pool = get_sample_pool()
    row = pool.sample(1).iloc[0]

    if "order_purchase_timestamp" in row.index:
        purchase_ts = pd.Timestamp(row["order_purchase_timestamp"])
        estimated_ts = pd.Timestamp(row["order_estimated_delivery_date"])
        shipping_ts = pd.Timestamp(row["latest_shipping_limit_date"])
        promised_days = int(
            round(max(5.0, min(45.0, (estimated_ts - purchase_ts).total_seconds() / 86400.0)))
        )
        dispatch_days = int(
            round(max(1.0, min(14.0, (shipping_ts - purchase_ts).total_seconds() / 86400.0)))
        )
        month = int(purchase_ts.month)
        day = min(int(purchase_ts.day), 28 if month == 2 else 30)
    else:
        promised_days = int(round(max(5.0, min(45.0, float(row["estimated_lead_time_days"])))))
        dispatch_days = int(round(max(1.0, min(14.0, float(row["seller_dispatch_window_days"])))))
        month = int(row["purchase_month"])
        day = 15

    c_state = str(row["customer_state"])
    s_state = str(row["primary_seller_state"])
    cat = str(row["primary_category_macro"])
    ptype = str(row["primary_payment_type"])

    st.session_state["purchase_date"] = date(date.today().year, month, day)
    st.session_state["promised_days"] = promised_days
    st.session_state["seller_dispatch_window_days"] = dispatch_days
    st.session_state["customer_state"] = c_state if c_state in CUSTOMER_STATES else "SP"
    st.session_state["seller_state"] = s_state if s_state in SELLER_STATES else "SP"
    st.session_state["category_macro"] = cat if cat in CATEGORY_OPTIONS else "other"
    st.session_state["payment_type"] = ptype if ptype in PAYMENT_TYPES else "credit_card"
    st.session_state["items_price"] = round(min(50000.0, max(0.01, float(row["total_items_price"]))), 2)
    st.session_state["freight_value"] = round(min(5000.0, max(0.0, float(row["total_freight_value"]))), 2)
    st.session_state["weight_g"] = min(100000, max(1, int(round(float(row["total_weight_g"])))))


def build_action_advice(
    is_late_risk: int,
    prob: float,
    payment_type: str,
    required_speed: float,
    dispatch_days: int,
    promised_days: int,
) -> str:
    if is_late_risk:
        if payment_type == "boleto":
            return (
                "Boleto confirmation adds ~24 hours before dispatch starts. "
                "Consider flagging this order for priority handoff or adding buffer days."
            )
        if required_speed > 50:
            return (
                "Required transit speed is high for this route distance. "
                "Extend the promised delivery date or use faster shipping."
            )
        if dispatch_days >= promised_days * 0.35:
            return (
                "Seller dispatch takes up a large share of the delivery window. "
                "Request earlier carrier handoff or extend the promised date."
            )
        return (
            "Late delivery is likely under these terms. "
            "Add buffer days to the delivery promise or monitor carrier pickup closely."
        )
    if prob >= 0.45:
        return (
            "Delivery margin is tight. Confirm seller dispatch stays on schedule "
            "so transit buffer does not slip."
        )
    return "The promised delivery window gives comfortable transit margin for this route."


def format_plain_drivers(raw_drivers: pd.DataFrame) -> pd.DataFrame:
    merged: dict[str, float] = {}
    for _, row in raw_drivers.iterrows():
        label = PLAIN_DRIVER_LABELS.get(str(row["feature"]), str(row["label"]))
        merged[label] = merged.get(label, 0.0) + float(row["contribution"])

    rows = []
    max_abs = max((abs(v) for v in merged.values()), default=1e-6)
    for label, val in merged.items():
        ratio = abs(val) / max(max_abs, 1e-6)
        strength = "Strong" if ratio >= 0.6 else ("Moderate" if ratio >= 0.25 else "Minor")
        rows.append(
            {
                "label": label,
                "contribution": val,
                "abs_contribution": abs(val),
                "direction": "Increases delay risk" if val > 0 else "Helps on-time delivery",
                "strength": strength,
            }
        )

    return (
        pd.DataFrame(rows)
        .sort_values("abs_contribution", ascending=False)
        .head(5)
        .reset_index(drop=True)
    )


init_session_state()
bundle = get_model_bundle()

with st.container(key="page_header"):
    st.html(
        """
        <h1 class="page-title">Olist E-Commerce Late Delivery Predictor</h1>
        <p class="page-subtitle">
          Predict at checkout whether a customer order will arrive late or on time before shipping, inspect transit pace, and see what drives the risk.
        </p>
        """
    )

left_col, right_col = st.columns([0.92, 1.08], gap="large")

with left_col:
    with st.container(border=True):
        with st.container(
            horizontal=True,
            horizontal_alignment="distribute",
            vertical_alignment="center",
        ):
            st.subheader("Order details")
            with st.container(horizontal=True, width="content"):
                st.button(
                    "Random",
                    icon=":material/shuffle:",
                    type="secondary",
                    on_click=fill_random_order,
                )
                st.button(
                    "Reset",
                    icon=":material/restart_alt:",
                    type="tertiary",
                    on_click=reset_defaults,
                )

        st.html('<div class="section-label">Route</div>')
        route_cols = st.columns(2)
        with route_cols[0]:
            st.selectbox(
                "Ships from (seller state)",
                sorted(SELLER_STATES, key=lambda s: STATE_NAMES.get(s, s)),
                format_func=lambda s: f"{STATE_NAMES.get(s, s)} ({s})",
                key="seller_state",
            )
        with route_cols[1]:
            st.selectbox(
                "Delivers to (customer state)",
                sorted(CUSTOMER_STATES, key=lambda s: STATE_NAMES.get(s, s)),
                format_func=lambda s: f"{STATE_NAMES.get(s, s)} ({s})",
                key="customer_state",
            )

        st.html('<div class="section-label">Delivery timeline</div>')
        time_cols = st.columns(2)
        with time_cols[0]:
            st.date_input(
                "Order checkout date",
                key="purchase_date",
                help="Date the customer places the order (captures weekday and seasonal volume).",
            )
        with time_cols[1]:
            st.slider(
                "Days allowed for seller to ship",
                min_value=1,
                max_value=14,
                key="seller_dispatch_window_days",
                help="Max days the seller has after checkout to hand the parcel to the carrier.",
            )

        st.slider(
            "Promised delivery time (days)",
            min_value=5,
            max_value=45,
            key="promised_days",
            help="Total days from checkout to the estimated arrival date shown to the customer.",
        )

        st.html('<div class="section-label">Package &amp; payment</div>')
        st.selectbox(
            "Product category",
            CATEGORY_OPTIONS,
            format_func=lambda x: x.replace("_", " ").capitalize(),
            key="category_macro",
        )

        st.segmented_control(
            "Payment method",
            PAYMENT_TYPES,
            format_func=lambda x: PAYMENT_LABELS.get(x, x.capitalize()),
            required=True,
            width="stretch",
            key="payment_type",
        )
        if st.session_state["payment_type"] == "boleto":
            st.caption("Boleto typically adds ~24 hours for payment confirmation before dispatch.")

        pkg_cols = st.columns(3)
        with pkg_cols[0]:
            st.number_input(
                "Package weight (grams)",
                min_value=1,
                max_value=100000,
                step=50,
                key="weight_g",
                help="Total weight of all items in the order, in grams.",
            )
        with pkg_cols[1]:
            st.number_input(
                "Shipping cost (R$)",
                min_value=0.0,
                max_value=5000.0,
                step=1.0,
                format="%.2f",
                key="freight_value",
                help="Freight fee charged for delivery, in Brazilian Reais (R$).",
            )
        with pkg_cols[2]:
            st.number_input(
                "Order subtotal (R$)",
                min_value=0.01,
                max_value=50000.0,
                step=5.0,
                format="%.2f",
                key="items_price",
                help="Total price of the item(s) excluding shipping, in Brazilian Reais (R$).",
            )

purchase_dt = datetime.combine(st.session_state["purchase_date"], time(hour=14))
raw_df = build_checkout_dataframe(
    purchase_dt=purchase_dt,
    promised_days=st.session_state["promised_days"],
    customer_state=st.session_state["customer_state"],
    seller_state=st.session_state["seller_state"],
    category_macro=st.session_state["category_macro"],
    items_price=st.session_state["items_price"],
    freight_value=st.session_state["freight_value"],
    weight_g=st.session_state["weight_g"],
    payment_type=st.session_state["payment_type"],
    seller_dispatch_window_days=float(st.session_state["seller_dispatch_window_days"]),
)
result = predict_late_risk(raw_df, bundle)

prob = result["probability"]
prob_pct = prob * 100.0
ontime_pct = 100.0 - prob_pct
features = result["features"]

if result["is_late_risk"]:
    verdict_cls = "verdict-late"
    verdict_title = "High risk of late delivery"
elif prob >= 0.45:
    verdict_cls = "verdict-watch"
    verdict_title = "Borderline — watch closely"
else:
    verdict_cls = "verdict-safe"
    verdict_title = "Likely on time"

advice_text = build_action_advice(
    is_late_risk=result["is_late_risk"],
    prob=prob,
    payment_type=st.session_state["payment_type"],
    required_speed=features["required_delivery_speed_km_day"],
    dispatch_days=int(st.session_state["seller_dispatch_window_days"]),
    promised_days=int(st.session_state["promised_days"]),
)

promised_arrival = st.session_state["purchase_date"] + timedelta(
    days=int(st.session_state["promised_days"])
)
corridor_text = (
    "Same state"
    if features["is_same_state"]
    else ("Same region" if features["is_same_region"] else "Cross-region")
)
speed_km_day = features["required_delivery_speed_km_day"]
pace_text = (
    "Fast pace"
    if speed_km_day >= 80
    else ("Moderate pace" if speed_km_day >= 35 else "Comfortable pace")
)

with right_col:
    with st.container(border=True):
        st.subheader("Delivery prediction")
        if features["is_q4_peak"]:
            st.badge(
                "Peak shipping season (Nov–Dec)",
                icon=":material/schedule:",
                color="orange",
            )

        st.html(
            f"""
            <div class="verdict-card {verdict_cls}">
              <div class="verdict-header">
                <span class="verdict-status">{verdict_title}</span>
                <span class="verdict-ontime">{ontime_pct:.0f}% chance on time</span>
              </div>
              <div class="verdict-metric-row">
                <span class="verdict-prob">{prob_pct:.0f}%</span>
                <span class="verdict-prob-caption">late-delivery risk</span>
              </div>
              <div class="gauge-track">
                <div class="gauge-fill" style="width: {min(100.0, max(0.0, prob_pct)):.1f}%;"></div>
              </div>
              <div class="gauge-scale">
                <span>On time</span>
                <span>High risk</span>
              </div>
              <p class="verdict-advice">{advice_text}</p>
            </div>
            """
        )

        kpi_cols = st.columns(3)
        with kpi_cols[0]:
            st.metric(
                "Promised arrival",
                promised_arrival.strftime("%b %d, %Y"),
                delta=f"{st.session_state['promised_days']} days from order",
                delta_color="off",
                delta_arrow="off",
                border=True,
            )
        with kpi_cols[1]:
            st.metric(
                "Route distance",
                f"{features['distance_km']:,.0f} km",
                delta=f"{st.session_state['seller_state']} → {st.session_state['customer_state']} · {corridor_text}",
                delta_color="off",
                delta_arrow="off",
                border=True,
            )
        with kpi_cols[2]:
            st.metric(
                "Required pace",
                f"{speed_km_day:,.1f} km/day",
                delta=pace_text,
                delta_color="off",
                delta_arrow="off",
                border=True,
            )

        st.markdown("**What's driving this prediction**")
        st.caption("Factors pushing delay risk up vs. supporting on-time arrival")

        drivers_df = format_plain_drivers(result["drivers"])
        bars = (
            alt.Chart(drivers_df)
            .mark_bar(cornerRadius=4, size=18)
            .encode(
                x=alt.X(
                    "contribution:Q",
                    axis=alt.Axis(
                        labels=False,
                        ticks=False,
                        domain=False,
                        grid=True,
                        title="← Helps on time   |   Adds delay risk →",
                    ),
                ),
                y=alt.Y(
                    "label:N",
                    sort=alt.EncodingSortField(field="abs_contribution", order="descending"),
                    title=None,
                    axis=alt.Axis(labelLimit=210),
                ),
                color=alt.Color(
                    "direction:N",
                    scale=alt.Scale(
                        domain=["Increases delay risk", "Helps on-time delivery"],
                        range=["#DC2626", "#059669"],
                    ),
                    legend=alt.Legend(orient="bottom", title=None),
                ),
                tooltip=[
                    alt.Tooltip("label:N", title="Factor"),
                    alt.Tooltip("direction:N", title="Effect"),
                    alt.Tooltip("strength:N", title="Impact"),
                ],
            )
        )
        zero_rule = (
            alt.Chart(pd.DataFrame({"x": [0.0]}))
            .mark_rule(color="#94A3B8", strokeDash=[3, 3], strokeWidth=1.2)
            .encode(x="x:Q")
        )
        chart = (
            (bars + zero_rule)
            .properties(height=195)
            .configure_view(strokeWidth=0)
            .configure_axis(
                labelFontSize=12,
                titleFontSize=11,
                titleColor="#475569",
                labelColor="#0F172A",
                gridColor="#F1F5F9",
            )
            .configure_legend(labelColor="#0F172A", labelFontSize=12)
        )
        st.altair_chart(chart, width="stretch")
