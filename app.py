import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="StayOn - Student Support System", page_icon="🎓", layout="centered")

st.title("🎓 StayOn: Student Support Early-Warning System")
st.info(
    "**Ethical Safeguard:** This tool uses anonymized academic indicators only. "
    "Results are advisory to help teachers initiate supportive conversations—never to label or penalize students."
)

@st.cache_resource
def load_model():
    np.random.seed(42)
    n_samples = 600
    data = pd.DataFrame({
        "attendance": np.random.randint(45, 100, n_samples),
        "avg_marks": np.random.randint(35, 98, n_samples),
        "marks_trend": np.random.randint(-25, 20, n_samples),
        "assignment_rate": np.random.randint(30, 100, n_samples),
        "late_count": np.random.randint(0, 12, n_samples),
    })
    
    risk_score = (
        (data["attendance"] < 75).astype(int) * 2 +
        (data["marks_trend"] < -8).astype(int) * 2 +
        (data["assignment_rate"] < 60).astype(int) +
        (data["avg_marks"] < 50).astype(int) +
        (data["late_count"] > 5).astype(int)
    )
    data["needs_support"] = (risk_score >= 3).astype(int)

    X = data[["attendance", "avg_marks", "marks_trend", "assignment_rate", "late_count"]]
    y = data["needs_support"]

    model = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)
    model.fit(X, y)
    return model

model = load_model()

st.subheader("1. Enter Anonymized Student Indicators")
student_code = st.text_input("Anonymous Student Code", value="STU-2026-042")

col1, col2 = st.columns(2)
with col1:
    attendance = st.slider("Attendance Rate (%)", 40, 100, 68)
    avg_marks = st.slider("Average Marks (%)", 30, 100, 62)
    late_count = st.number_input("Late Arrivals (per month)", 0, 31, 4)

with col2:
    marks_trend = st.slider("Marks Trend (Last 3 Tests %)", -30, 25, -12)
    assignment_rate = st.slider("Assignment Completion (%)", 0, 100, 55)

if st.button("Analyze Support Priority", type="primary"):
    input_df = pd.DataFrame([{
        "attendance": attendance,
        "avg_marks": avg_marks,
        "marks_trend": marks_trend,
        "assignment_rate": assignment_rate,
        "late_count": late_count
    }])

    prob = model.predict_proba(input_df)[0][1]

    st.divider()
    st.subheader(f"2. Assessment for {student_code}")

    if prob >= 0.65:
        st.error("🔴 **Support Priority: HIGH** — Recommend scheduling a supportive check-in soon.")
    elif prob >= 0.35:
        st.warning("🟡 **Support Priority: MEDIUM** — Monitor closely and check in informally.")
    else:
        st.success("🟢 **Support Priority: LOW** — Student indicators appear stable.")

    factors = []
    if attendance < 75:
        factors.append(f"Low attendance rate ({attendance}%)")
    if marks_trend < -5:
        factors.append(f"Declining marks trend ({marks_trend}%)")
    if assignment_rate < 65:
        factors.append(f"Low assignment completion ({assignment_rate}%)")
    if avg_marks < 55:
        factors.append(f"Low overall average marks ({avg_marks}%)")
    if late_count >= 4:
        factors.append(f"Frequent late arrivals ({late_count}/month)")

    st.write("**Key Contributing Factors:**")
    if factors:
        for f in factors:
            st.write(f"- {f}")
    else:
        st.write("- All academic indicators are within healthy ranges.")

    st.text_area(
        "Teacher / Counsellor Observation Notes (Human Context)",
        placeholder="Add context such as documented medical leave, family circumstances, or follow-up actions..."
    )
