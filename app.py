import os
import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(
    page_title="StayOn - Student Support System",
    page_icon="logo.png" if os.path.exists("logo.png") else "🎓",
    layout="centered"
)

LOG_FILE = "intervention_logs.csv"

def load_saved_logs():
    if os.path.exists(LOG_FILE):
        return pd.read_csv(LOG_FILE).to_dict(orient="records")
    return []

def write_saved_logs(logs):
    if logs:
        pd.DataFrame(logs).to_csv(LOG_FILE, index=False)
    elif os.path.exists(LOG_FILE):
        os.remove(LOG_FILE)

# Initialize session state variables
if "saved_logs" not in st.session_state:
    st.session_state.saved_logs = load_saved_logs()
if "current_result" not in st.session_state:
    st.session_state.current_result = None
if "teacher_notes" not in st.session_state:
    st.session_state.teacher_notes = ""
if "student_code" not in st.session_state:
    st.session_state.student_code = ""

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
    write_saved_logs(st.session_state.saved_logs)
    st.session_state.teacher_notes = ""
    st.session_state.last_saved_msg = f"Saved observation record for {res['student_code']}!"

def clear_all_callback():
    st.session_state.saved_logs = []
    st.session_state.current_result = None
    st.session_state.teacher_notes = ""
    st.session_state.student_code = ""
    st.session_state.last_saved_msg = None
    write_saved_logs([])

# Display original custom logo next to the title
if os.path.exists("logo.png"):
    logo_col, title_col = st.columns([1, 5], vertical_alignment="center")
    with logo_col:
        st.image("logo.png", width=85)
    with title_col:
        st.title("StayOn: Student Support Early-Warning System")
else:
    st.title("🎓 StayOn: Student Support Early-Warning System")

st.info(
    "**Ethical Safeguard:** This tool uses anonymized academic indicators only. "
    "Results are advisory to help teachers initiate supportive conversations—never to label or penalize students."
)

@st.cache_resource
def load_model():
    np.random.seed(42)
    n_samples = 800
    data = pd.DataFrame({
        "attendance": np.random.randint(45, 100, n_samples),
        "avg_marks": np.random.randint(35, 98, n_samples),
        "marks_trend": np.random.randint(-25, 20, n_samples),
        "assignment_rate": np.random.randint(30, 100, n_samples),
        "late_count": np.random.randint(0, 32, n_samples),
    })
    
    # Calculate cumulative warning score across indicators
    risk_score = (
        (data["attendance"] < 75).astype(int) * 2 +
        (data["attendance"].between(75, 84)).astype(int) * 1 +
        (data["marks_trend"] < -8).astype(int) * 2 +
        (data["marks_trend"].between(-8, -3)).astype(int) * 1 +
        (data["assignment_rate"] < 60).astype(int) * 2 +
        (data["assignment_rate"].between(60, 75)).astype(int) * 1 +
        (data["avg_marks"] < 50).astype(int) * 2 +
        (data["late_count"] > 6).astype(int) * 1
    )
    
    # 3-Class Target: 0 = Low, 1 = Medium, 2 = High
    data["priority_level"] = pd.cut(
        risk_score,
        bins=[-1, 1, 4, 20],
        labels=[0, 1, 2]
    ).astype(int)

    X = data[["attendance", "avg_marks", "marks_trend", "assignment_rate", "late_count"]]
    y = data["priority_level"]

    model = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)
    model.fit(X, y)
    return model

model = load_model()

st.subheader("1. Enter Anonymized Student Indicators")
student_code = st.text_input(
    "Anonymous Student Code",
    key="student_code",
    placeholder="e.g., STU-2026-042",
    autocomplete="off"
)

col1, col2 = st.columns(2)
with col1:
    attendance = st.slider("Attendance Rate (%)", 40, 100, 78)
    avg_marks = st.slider("Average Marks (%)", 30, 100, 72)
    late_count = st.number_input("Late Arrivals (per month)", 0, 31, 3)

with col2:
    marks_trend = st.slider("Marks Trend (Last 3 Tests %)", -30, 25, -5)
    assignment_rate = st.slider("Assignment Completion (%)", 0, 100, 68)

if st.button("Analyze Support Priority", type="primary"):
    code_to_use = student_code.strip() if student_code.strip() else "UNSPECIFIED-ID"
    input_df = pd.DataFrame([{
        "attendance": attendance,
        "avg_marks": avg_marks,
        "marks_trend": marks_trend,
        "assignment_rate": assignment_rate,
        "late_count": late_count
    }])

    pred_class = model.predict(input_df)[0]
    priority_map = {0: "Low", 1: "Medium", 2: "High"}
    priority = priority_map[pred_class]

    factors = []
    if attendance < 75:
        factors.append(f"Low attendance ({attendance}%)")
    elif attendance < 85:
        factors.append(f"Moderate attendance dip ({attendance}%)")
        
    if marks_trend < -8:
        factors.append(f"Sharp marks decline ({marks_trend}%)")
    elif marks_trend < -2:
        factors.append(f"Slight marks dip ({marks_trend}%)")
        
    if assignment_rate < 60:
        factors.append(f"Low assignments ({assignment_rate}%)")
    elif assignment_rate < 76:
        factors.append(f"Moderate assignment backlog ({assignment_rate}%)")
        
    if avg_marks < 55:
        factors.append(f"Low avg marks ({avg_marks}%)")
    if late_count >= 5:
        factors.append(f"Frequent late arrivals ({late_count}/mo)")

    st.session_state.current_result = {
        "student_code": code_to_use,
        "priority": priority,
        "factors": ", ".join(factors) if factors else "Indicators within healthy ranges"
    }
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

# Display saved intervention logs, CSV export, and Clear All Data button
if st.session_state.saved_logs:
    st.divider()
    st.subheader("3. Saved Teacher & Counsellor Intervention Log")
    logs_df = pd.DataFrame(st.session_state.saved_logs)
    st.dataframe(logs_df, use_container_width=True, hide_index=True)

    btn_col1, btn_col2 = st.columns(2)
    with btn_col1:
        csv_data = logs_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Intervention Log (CSV)",
            data=csv_data,
            file_name="stayon_intervention_log.csv",
            mime="text/csv"
        )
    with btn_col2:
        st.button("🗑️ Clear All Data", on_click=clear_all_callback)
