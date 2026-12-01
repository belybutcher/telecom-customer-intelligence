from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Nile Connect — Customer Intelligence",
    page_icon="📡",
    layout="wide",
)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"


@st.cache_data
def load_clean_data():
    customers = pd.read_csv(DATA_DIR / "customers.csv").drop_duplicates().copy()
    customers["gender"] = customers["gender"].astype(str).str.strip().str.title()
    contract_map = {"monthly": "Monthly", "1-year": "1-Year", "2-year": "2-Year"}
    customers["contract_type"] = (
        customers["contract_type"].astype(str).str.strip().str.lower().replace(contract_map)
    )
    customers["churn_flag"] = (customers["churn"] == "Yes").astype(int)

    usage = pd.read_csv(DATA_DIR / "usage_behavior.csv")
    rules = pd.read_parquet(MODELS_DIR / "association_rules.parquet")
    return customers, usage, rules

def cap_99(arr):
    upper = np.nanpercentile(arr, 99, axis=0)
    return np.clip(arr, None, upper)

@st.cache_resource
def load_models():
    bill_model = joblib.load(MODELS_DIR / "bill_regressor.joblib")
    churn_model = joblib.load(MODELS_DIR / "churn_classifier.joblib")
    seg_bundle = joblib.load(MODELS_DIR / "segment_bundle.joblib")
    return bill_model, churn_model, seg_bundle
    
def cap_99(arr):
    upper = np.nanpercentile(arr, 99, axis=0)
    return np.clip(arr, None, upper)


def cap_99_c(arr):
    upper = np.nanpercentile(arr, 99, axis=0)
    return np.clip(arr, None, upper)

SEGMENT_NAMES = {
    0: "Night Streamers & Gamers",
    1: "Light & Basic Users",
    2: "Everyday App Moderates",
    3: "Frequent Travelers & Intl Callers",
}

SEGMENT_OFFERS = {
    0: "Night data add-on + streaming/gaming bundle discount.",
    1: "Low-cost starter bundle + gentle usage upgrade perks.",
    2: "Multi-app bundle + recurring top-up bonus.",
    3: "Roaming pass + discounted international calling pack.",
}

st.title("📡 Nile Connect — Telecom Customer Intelligence")
st.caption("Interactive dashboard for churn risk, monthly bill estimation, behavioral segments, and bundle recommendations.")

try:
    customers, usage, rules = load_clean_data()
    bill_model, churn_model, seg_bundle = load_models()
except Exception as exc:
    st.error(f"Could not load data or saved models: {exc}")
    st.stop()

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Executive Overview",
    "2. Churn & Bill Simulator",
    "3. Behavioral Segments",
    "4. Bundle Recommender",
])

with tab1:
    col_f1, col_f2, col_f3 = st.columns(3)
    contracts = ["All"] + sorted(customers["contract_type"].dropna().unique().tolist())
    plans = ["All"] + sorted(customers["plan"].dropna().unique().tolist())
    govs = ["All"] + sorted(customers["governorate"].dropna().unique().tolist())

    sel_contract = col_f1.selectbox("Contract Type", contracts)
    sel_plan = col_f2.selectbox("Plan", plans)
    sel_gov = col_f3.selectbox("Governorate", govs)

    filtered = customers.copy()
    if sel_contract != "All":
        filtered = filtered[filtered["contract_type"] == sel_contract]
    if sel_plan != "All":
        filtered = filtered[filtered["plan"] == sel_plan]
    if sel_gov != "All":
        filtered = filtered[filtered["governorate"] == sel_gov]

    k1, k2, k3 = st.columns(3)
    k1.metric("Customers in View", f"{len(filtered):,}")
    k2.metric("Churn Rate", f"{filtered['churn_flag'].mean() * 100:.2f}%" if len(filtered) else "N/A")
    k3.metric("Avg Monthly Bill", f"{filtered['monthly_bill_egp'].mean():.2f} EGP" if len(filtered) else "N/A")

    if len(filtered) > 0:
        c_chart1, c_chart2 = st.columns(2)
        churn_by_c = (
            filtered.groupby("contract_type", as_index=False)["churn_flag"]
            .mean()
            .assign(churn_pct=lambda d: d["churn_flag"] * 100)
        )
        fig1 = px.bar(
            churn_by_c,
            x="contract_type",
            y="churn_pct",
            title="Churn Rate (%) by Contract Type",
            labels={"contract_type": "Contract Type", "churn_pct": "Churn Rate (%)"},
        )
        c_chart1.plotly_chart(fig1, use_container_width=True)

        fig2 = px.box(
            filtered,
            x="plan",
            y="monthly_bill_egp",
            color="churn",
            title="Monthly Bill (EGP) by Plan & Churn",
            labels={"monthly_bill_egp": "Monthly Bill (EGP)", "plan": "Plan"},
        )
        c_chart2.plotly_chart(fig2, use_container_width=True)

with tab2:
    st.subheader("Simulate Customer Bill & Churn Risk")
    c1, c2, c3 = st.columns(3)
    tenure_months = c1.slider("Tenure (Months)", 1, 72, 12)
    age = c1.slider("Age", 18, 75, 32)
    support_calls = c1.slider("Support Calls", 0, 8, 1)
    late_payments = c1.slider("Late Payments", 0, 6, 0)

    contract_type = c2.selectbox("Contract Type ", ["Monthly", "1-Year", "2-Year"])
    plan = c2.selectbox("Plan ", ["Basic", "Standard", "Premium"])
    payment_method = c2.selectbox(
        "Payment Method",
        ["Mobile wallet", "Cash at store", "Credit card", "Bank transfer"],
    )
    device_type = c2.selectbox("Device Type", ["Android", "iPhone", "Other"])

    gender = c3.selectbox("Gender", ["Male", "Female"])
    governorate = c3.selectbox("Governorate ", sorted(customers["governorate"].dropna().unique().tolist()))
    has_home_internet = c3.selectbox("Has Home Internet", ["No", "Yes"])
    data_usage_gb = c3.number_input("Data Usage (GB)", min_value=0.0, max_value=500.0, value=25.0, step=1.0)
    voice_minutes = c3.number_input("Voice Minutes", min_value=0.0, max_value=2000.0, value=300.0, step=10.0)
    sms_count = c3.number_input("SMS Count", min_value=0, max_value=500, value=40, step=5)
    num_services = c3.slider("Number of Services", 1, 8, 3)

    cost_loss = st.number_input("Cost of Losing a Customer (EGP)", min_value=100, max_value=10000, value=1500, step=100)
    cost_offer = st.number_input("Cost of Retention Offer (EGP)", min_value=10, max_value=2000, value=200, step=25)

    use_est_bill = st.checkbox("Use estimated bill from regression model for churn prediction", value=True)
    manual_bill = st.number_input("Monthly Bill (EGP)", min_value=50.0, max_value=5000.0, value=400.0, step=10.0)
    
    sim_df = pd.DataFrame([{
        "age": age,
        "gender": gender,
        "governorate": governorate,
        "tenure_months": tenure_months,
        "contract_type": contract_type,
        "plan": plan,
        "payment_method": payment_method,
        "device_type": device_type,
        "has_home_internet": has_home_internet,
        "data_usage_gb": data_usage_gb,
        "voice_minutes": voice_minutes,
        "sms_count": sms_count,
        "num_services": num_services,
        "support_calls": support_calls,
        "late_payments": late_payments,
        "monthly_bill_egp": manual_bill,
    }])

    pred_bill = float(bill_model.predict(sim_df)[0])
    if use_est_bill:
        sim_df["monthly_bill_egp"] = pred_bill
        
    if hasattr(churn_model, "predict_proba"):
        churn_prob = float(churn_model.predict_proba(sim_df)[0][1])
    else:
        churn_prob = float(churn_model.predict(sim_df)[0])

    # Expected loss without offer = churn_prob * cost_loss
    # Expected cost with offer = cost_offer + churn_prob * cost_loss * (1 - assumed_save_rate)
    expected_unmitigated_loss = churn_prob * cost_loss
    send_offer = expected_unmitigated_loss > cost_offer

    m1, m2, m3 = st.columns(3)
    m1.metric("Estimated Monthly Bill", f"{pred_bill:.2f} EGP")
    m2.metric("Predicted Churn Probability", f"{churn_prob * 100:.1f}%")
    m3.metric("Retention Action", "Send Offer" if send_offer else "No Offer Needed")
    st.caption(f"Expected unmitigated churn loss: {expected_unmitigated_loss:.2f} EGP vs. offer cost: {cost_offer:.2f} EGP.")

with tab3:
    st.subheader("Behavioral Segments (KMeans + 2D PCA)")
    X_u = usage.drop(columns=["customer_id"], errors="ignore").copy()
    X_u_imp = pd.DataFrame(seg_bundle["imputer"].transform(X_u), columns=X_u.columns)
    X_u_scaled = seg_bundle["scaler"].transform(X_u_imp)
    clusters = seg_bundle["kmeans"].predict(X_u_scaled)
    coords_2d = seg_bundle["pca"].transform(X_u_scaled)

    plot_df = pd.DataFrame({
        "PC1": coords_2d[:, 0],
        "PC2": coords_2d[:, 1],
        "Cluster": clusters,
        "Segment": [SEGMENT_NAMES.get(int(c), f"Segment {c}") for c in clusters],
    })

    fig_seg = px.scatter(
        plot_df,
        x="PC1",
        y="PC2",
        color="Segment",
        opacity=0.75,
        title="2D PCA Projection of Behavioral Customer Segments",
    )
    st.plotly_chart(fig_seg, use_container_width=True)

    seg_summary = []
    for cid, cname in SEGMENT_NAMES.items():
        seg_summary.append({
            "Cluster": cid,
            "Segment Name": cname,
            "Customers": int((clusters == cid).sum()),
            "Recommended Offer": SEGMENT_OFFERS[cid],
        })
    st.dataframe(pd.DataFrame(seg_summary), use_container_width=True, hide_index=True)

with tab4:
    st.subheader("Service Association Rules & Bundle Suggestions")
    min_conf = st.slider("Minimum Confidence", 0.1, 1.0, 0.5, step=0.05)
    filtered_rules = rules[rules["confidence"] >= min_conf].sort_values(by="lift", ascending=False)

    all_ants = sorted(filtered_rules["antecedents"].dropna().unique().tolist())
    chosen_ant = st.selectbox("Select Purchased Service(s) (Antecedents)", ["All"] + all_ants)

    view_rules = filtered_rules if chosen_ant == "All" else filtered_rules[filtered_rules["antecedents"] == chosen_ant]
    st.dataframe(view_rules.head(15), use_container_width=True, hide_index=True)

    if len(view_rules) > 0:
        top_rule = view_rules.iloc[0]
        st.info(
            f"**Top Bundle Idea:** Customers who buy **{top_rule['antecedents']}** frequently add "
            f"**{top_rule['consequents']}** (Lift: **{top_rule['lift']:.2f}**, Confidence: **{top_rule['confidence']*100:.1f}%**)."
        )