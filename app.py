import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression
import plotly.express as px

# ================================
# PAGE CONFIG
# ================================
st.set_page_config(page_title="AI Digital Twin", page_icon="🎓", layout="wide")

# ================================
# PREMIUM DARK CSS
# ================================
st.markdown("""
<style>

/* Full background */
            
.stApp {
    background: radial-gradient(circle at top left, #1d4ed8, transparent 45%),
                radial-gradient(circle at bottom right, #9333ea, transparent 45%),
                radial-gradient(circle at center, #0f172a, #020617);
    color: white;
}
            


/* Hide streamlit menu/footer */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

/* Title */
.big-title {
    font-size: 55px;
    font-weight: 800;
    text-align: center;
    color: #38bdf8;
    margin-bottom: 0px;
}

.sub-title {
    text-align: center;
    font-size: 18px;
    color: #cbd5e1;
    margin-bottom: 25px;
}

/* Cards */
.card {
    background: rgba(255,255,255,0.06);
    backdrop-filter: blur(12px);
    padding: 18px;
    border-radius: 18px;
    border: 1px solid rgba(255,255,255,0.12);
    box-shadow: 0px 8px 25px rgba(0,0,0,0.35);
    margin-bottom: 18px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: rgba(255,255,255,0.04);
    backdrop-filter: blur(12px);
    border-right: 1px solid rgba(255,255,255,0.08);
}

/* Tabs Styling */
button[data-baseweb="tab"] {
    font-size: 18px !important;
    font-weight: 600 !important;
    color: #cbd5e1 !important;
}

button[data-baseweb="tab"][aria-selected="true"] {
    color: #38bdf8 !important;
    border-bottom: 3px solid #38bdf8 !important;
}

/* Remove white spaces */
.block-container {
    padding-top: 1.5rem !important;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: rgba(255,255,255,0.06);
    padding: 15px;
    border-radius: 14px;
    border: 1px solid rgba(255,255,255,0.12);
}

/* Advice highlight */
.highlight-box {
    background: rgba(56, 189, 248, 0.08);
    padding: 12px;
    border-radius: 12px;
    border-left: 4px solid #38bdf8;
    margin-bottom: 10px;
    font-size: 16px;
    color: #e2e8f0;
}

/* Footer */
.footer {
    text-align: center;
    font-size: 14px;
    color: #94a3b8;
    margin-top: 30px;
}

</style>
""", unsafe_allow_html=True)

# ================================
# AI MODEL
# ================================
class PerformanceModel:
    def __init__(self):
        self.model = LinearRegression()

    def train(self, df):
        X = df[["Study Hours", "Sleep Hours", "Stress Level"]]
        y = df["Score"]
        self.model.fit(X, y)

    def predict(self, study, sleep, stress):
        return self.model.predict([[study, sleep, stress]])[0]

    def accuracy(self, df):
        X = df[["Study Hours", "Sleep Hours", "Stress Level"]]
        y = df["Score"]
        return self.model.score(X, y)

# ================================
# ADVICE SYSTEM
# ================================
def generate_advice(score, study, sleep, stress):
    advice = []

    if study < 4:
        advice.append("Increase study time gradually (minimum 4 hrs/day).")
    else:
        advice.append("Study routine is strong. Keep it consistent.")

    if sleep < 6:
        advice.append("Sleep is low. Try 7–8 hours for better focus & memory.")
    else:
        advice.append("Great sleep schedule. Helps retention and concentration.")

    if stress > 7:
        advice.append("High stress detected. Add breaks, meditation, and planning.")
    else:
        advice.append("Stress levels are stable. Good balance!")

    if score < 60:
        advice.append("Improve basics and revise weak subjects daily.")
    else:
        advice.append("Great performance! Try advanced questions.")

    return advice

# ================================
# SESSION STATE INIT
# ================================
if "df" not in st.session_state:
    st.session_state.df = pd.DataFrame(columns=["Score", "Study Hours", "Sleep Hours", "Stress Level"])

# ================================
# HEADER
# ================================
st.markdown("<div class='big-title'>AI Digital Twin for Student</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-title'>Smart Prediction • Analytics • Personalized Guidance</div>", unsafe_allow_html=True)

# ================================
# SIDEBAR INPUT PANEL
# ================================
st.sidebar.title("Student Input Panel")

student_name = st.sidebar.text_input("Student Name", " ")

photo = st.sidebar.file_uploader("Upload Student Photo", type=["png", "jpg", "jpeg"])

st.sidebar.markdown("---")

with st.sidebar.form("record_form"):
    st.markdown("### Add New Record")

    score = st.slider("Score (0-100)", 0, 100, 70)
    study = st.slider("Study Hours", 0, 12, 5)
    sleep = st.slider("Sleep Hours", 0, 12, 7)
    stress = st.slider("Stress Level (1-10)", 1, 10, 5)

    submitted = st.form_submit_button("Add Record")

if submitted:
    new_row = pd.DataFrame([[score, study, sleep, stress]],
                           columns=["Score", "Study Hours", "Sleep Hours", "Stress Level"])
    st.session_state.df = pd.concat([st.session_state.df, new_row], ignore_index=True)
    st.sidebar.success("Record Added Successfully!")

if st.sidebar.button("Clear All Records"):
    st.session_state.df = pd.DataFrame(columns=["Score", "Study Hours", "Sleep Hours", "Stress Level"])
    st.sidebar.warning("All Records Cleared!")

# ================================
# LOAD DF + FIX TYPES
# ================================
df = st.session_state.df.copy()

df["Score"] = pd.to_numeric(df["Score"], errors="coerce")
df["Study Hours"] = pd.to_numeric(df["Study Hours"], errors="coerce")
df["Sleep Hours"] = pd.to_numeric(df["Sleep Hours"], errors="coerce")
df["Stress Level"] = pd.to_numeric(df["Stress Level"], errors="coerce")

df = df.dropna()

# ================================
# KPI METRICS ROW
# ================================
if len(df) > 0:
    avg_score = round(df["Score"].mean(), 2)
    avg_study = round(df["Study Hours"].mean(), 2)
    avg_sleep = round(df["Sleep Hours"].mean(), 2)
    avg_stress = round(df["Stress Level"].mean(), 2)
else:
    avg_score = avg_study = avg_sleep = avg_stress = 0

m1, m2, m3, m4 = st.columns(4)
m1.metric("Avg Score", avg_score)
m2.metric("Avg Study", f"{avg_study} hrs")
m3.metric("Avg Sleep", f"{avg_sleep} hrs")
m4.metric("Avg Stress", avg_stress)

st.markdown("<br>", unsafe_allow_html=True)

# ================================
# TABS UI
# ================================
tab1, tab2, tab3 = st.tabs(["Dashboard", "Analytics", "Report"])

# ================================
# TAB 1: DASHBOARD
# ================================
with tab1:
    col1, col2 = st.columns([1.4, 2.6])

    with col1:
        #st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown("## Student Profile")

        if photo is not None:
            st.image(photo, width=220)

        st.markdown(f"### {student_name}")
        st.write(f"Total Records: **{len(df)}**")

        st.markdown("</div>", unsafe_allow_html=True)

        #st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown("## Records Table")

        if len(df) > 0:
            st.dataframe(df, use_container_width=True)
        else:
            st.info("No records yet. Add records from sidebar.")

        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        #st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown("## AI Prediction Output")

        if len(df) >= 2:
            model = PerformanceModel()
            model.train(df)

            latest = df.iloc[-1]
            predicted_score = model.predict(
                latest["Study Hours"],
                latest["Sleep Hours"],
                latest["Stress Level"]
            )

            accuracy = round(model.accuracy(df) * 100, 2)

            st.success(f"Predicted Next Score: **{round(predicted_score, 2)} / 100**")
            st.progress(min(int(predicted_score), 100))
            st.write(f"Model Accuracy (R² Score): **{accuracy}%**")

            st.markdown("### Personalized Advice")
            advice_list = generate_advice(
                latest["Score"],
                latest["Study Hours"],
                latest["Sleep Hours"],
                latest["Stress Level"]
            )

            for a in advice_list:
                st.markdown(f"<div class='highlight-box'>{a}</div>", unsafe_allow_html=True)

        else:
            st.warning("Add at least 2 records to activate AI Prediction.")

        st.markdown("</div>", unsafe_allow_html=True)

# ================================
# TAB 2: ANALYTICS
# ================================
with tab2:
    #st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("## Performance Analytics")

    if len(df) > 0:
        fig1 = px.line(df, y="Score", markers=True, title="Academic Performance Trend")
        fig1.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig1, use_container_width=True)

        fig2 = px.scatter(df, x="Stress Level", y="Score", size="Study Hours",
                          title="Stress vs Score (Bubble Size = Study Hours)")
        fig2.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig2, use_container_width=True)

        fig3 = px.bar(df, y="Study Hours", title="Study Hours Distribution")
        fig3.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig3, use_container_width=True)

    else:
        st.info("No data available. Add records to view analytics.")

    st.markdown("</div>", unsafe_allow_html=True)

# ================================
# TAB 3: REPORT
# ================================
with tab3:
    #st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("## Student Report")

    if len(df) > 0:
        st.write(f"### Student Name: **{student_name}**")
        st.write(f"Total Records: **{len(df)}**")
        st.write(f"Average Score: **{avg_score}**")
        st.write(f"Average Study Hours: **{avg_study}**")
        st.write(f"Average Sleep Hours: **{avg_sleep}**")
        st.write(f"Average Stress Level: **{avg_stress}**")

        st.markdown("Download Report")
        st.download_button(
            label="Download CSV Report",
            data=df.to_csv(index=False),
            file_name="student_report.csv",
            mime="text/csv"
        )

    else:
        st.warning("No records available to generate report.")

    st.markdown("</div>", unsafe_allow_html=True)

# ================================
# FOOTER
# ================================
st.markdown("<div class='footer'>AI Digital Twin Project | Built using Streamlit + ML</div>", unsafe_allow_html=True)