"""Streamlit app: Customer Churn Predictor.
Run:  streamlit run app.py   (after running churn_prediction.py once to create churn_model.joblib)
"""
import os
import joblib
import pandas as pd
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
st.set_page_config(page_title="Churn Predictor", page_icon="📉", layout="wide")


@st.cache_resource
def load_bundle():
    return joblib.load(os.path.join(HERE, "churn_model.joblib"))


bundle = load_bundle()
model, thr = bundle["model"], bundle["threshold"]

st.title("📉 Customer Churn Prediction")
st.caption("B.Tech AI & Data Science mini project · scikit-learn pipeline")

tab1, tab2, tab3 = st.tabs(["Single customer", "Batch (CSV)", "Model performance"])

with tab1:
    c1, c2, c3 = st.columns(3)
    with c1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior = st.selectbox("Senior citizen", [0, 1], format_func=lambda x: "Yes" if x else "No")
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        tenure = st.slider("Tenure (months)", 1, 72, 12)
    with c2:
        phone = st.selectbox("Phone service", ["Yes", "No"])
        internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
        security = st.selectbox("Online security", ["Yes", "No"])
        support = st.selectbox("Tech support", ["Yes", "No"])
        tv = st.selectbox("Streaming TV", ["Yes", "No"])
    with c3:
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless billing", ["Yes", "No"])
        pay = st.selectbox("Payment method", ["Electronic check", "Mailed check", "Bank transfer", "Credit card"])
        monthly = st.number_input("Monthly charges", 18.0, 130.0, 70.0)
        total = st.number_input("Total charges", 0.0, 10000.0, float(monthly * tenure))

    if st.button("Predict churn", type="primary"):
        row = pd.DataFrame([{
            "gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
            "tenure": tenure, "PhoneService": phone, "InternetService": internet,
            "OnlineSecurity": security, "TechSupport": support, "StreamingTV": tv,
            "Contract": contract, "PaperlessBilling": paperless, "PaymentMethod": pay,
            "MonthlyCharges": monthly, "TotalCharges": total}])[bundle["columns"]]
        p = float(model.predict_proba(row)[0, 1])
        st.metric("Churn probability", f"{p:.1%}")
        st.progress(min(p, 1.0))
        if p >= thr:
            st.error("⚠️ High churn risk. Suggest a retention offer (discount, longer contract, tech support).")
        else:
            st.success("✅ Low churn risk. Customer is likely to stay.")

with tab2:
    st.write("Upload a CSV with the same feature columns (no `Churn` column needed).")
    f = st.file_uploader("CSV file", type="csv")
    if f:
        d = pd.read_csv(f)
        missing = [c for c in bundle["columns"] if c not in d.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            d["churn_probability"] = model.predict_proba(d[bundle["columns"]])[:, 1]
            d["prediction"] = (d["churn_probability"] >= thr).map({True: "Churn", False: "Stay"})
            st.dataframe(d.sort_values("churn_probability", ascending=False), use_container_width=True)
            st.download_button("Download predictions", d.to_csv(index=False), "predictions.csv")

with tab3:
    cmp_path = os.path.join(HERE, "model_comparison.csv")
    if os.path.exists(cmp_path):
        st.subheader("Model comparison (5-fold CV)")
        st.dataframe(pd.read_csv(cmp_path), use_container_width=True)
    for img, cap in [("01_eda.png", "EDA"), ("02_evaluation.png", "Evaluation"),
                     ("03_feature_importance.png", "Feature importance")]:
        p = os.path.join(HERE, "images", img)
        if os.path.exists(p):
            st.image(p, caption=cap)
