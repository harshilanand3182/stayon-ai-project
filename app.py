import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="StayOn - Student Support System", page_icon="🎓", layout="centered")

# Initialize session state variables
if "saved_logs" not in st.session_state:
    st.session_state.saved_logs = []
if "current_result" not in st.session_state:
    st.session_state.current_result = None
if "teacher_notes" not in st.session_state:
    st.session_state.teacher_notes = ""

def save_note_callback():
    res = st.session_state.current_result
    notes = st.session_state.teacher_notes
    st.session_state.saved_logs.append({
        "Time": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "Student Code": res["student_code"],
        "Support Priority": res["priority"],
        "Contributing Factors": res["factors"],
        "Teacher Notes": notes if notes.strip() else "No additional notes added"
    })
    # Clear the text area immediately after saving
    st.session_state.teacher_notes = ""
    st.session_state.last_saved_msg = f"Saved observation record for {res['student_code']}!"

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
        "late_count": np.random.randint(0, 32, n_samples),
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

    if prob >= 0.65:
        priority = "High"
    elif prob >= 0.35:
        priority = "Medium"
    else:
        priority = "Low"

    factors = []
    if attendance < 75:
        factors.append(f"Low attendance ({attendance}%)")
    if marks_trend < -5:
        factors.append(f"Declining marks ({marks_trend}%)")
    if assignment_rate < 65:
        factors.append(f"Low assignments ({assignment_rate}%)")
    if avg_marks < 55:
        factors.append(f"Low avg marks ({avg_marks}%)")
    if late_count >= 4:
        factors.append(f"Late arrivals ({late_count}/mo)")

    st.session_state.current_result = {
        "student_code": student_code,
        "priority": priority,
        "factors": ", ".join(factors) if factors else "Indicators within healthy ranges"
    }
    # Clear any leftover text from a previous student when analyzing a new one
    st.session_state.teacher_notes = ""
    st.session_state.last_saved_msg = None

# Display result and functional human-in-the-loop note logger
if st.session_state.current_result:
    res = st.session_state.current_result
    st.divider()
    st.subheader(f"2. Assessment for {res['student_code']}")

    if res["priority"] == "High":
        st.error("🔴 **Support Priority: HIGH** — Recommend scheduling a supportive check-in soon.")
    elif res["priority"] == "Medium":
        st.warning("🟡 **Support Priority: MEDIUM** — Monitor closely and check in informally.")
    else:
        st.success("🟢 **Support Priority: LOW** — Student indicators appear stable.")

    st.write(f"**Key Contributing Factors:** {res['factors']}")

    st.text_area(
        "Teacher / Counsellor Observation Notes (Human Context)",
        key="teacher_notes",
        placeholder="Add context such as documented medical leave, family circumstances, or follow-up actions..."
    )

    st.button("Save Observation Log", on_click=save_note_callback)

    if st.session_state.get("last_saved_msg"):
        st.success(st.session_state.last_saved_msg)

# Display saved intervention logs and CSV export
if st.session_state.saved_logs:
    st.divider()
    st.subheader("3. Saved Teacher & Counsellor Intervention Log")
    logs_df = pd.DataFrame(st.session_state.saved_logs)
    st.dataframe(logs_df, use_container_width=True, hide_index=True)

    csv_data = logs_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Intervention Log (CSV)",
        data=csv_data,
        file_name="stayon_intervention_log.csv",
        mime="text/csv"
    )
