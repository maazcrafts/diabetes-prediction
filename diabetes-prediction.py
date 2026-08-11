import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="Diabetes Prediction",
    page_icon="🩺",
    layout="wide"
)

# =========================================================
# LOAD DATASET
# =========================================================
@st.cache_data
def load_data():
    return pd.read_csv("diabetes.csv")

df = load_data()

# =========================================================
# TRAIN MODEL
# =========================================================
@st.cache_resource
def train_model(data):
    X = data.drop("Outcome", axis=1)
    y = data["Outcome"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    prediction = model.predict(X_test)
    accuracy = accuracy_score(y_test, prediction)

    return model, accuracy

model, accuracy = train_model(df)

# =========================================================
# CUSTOM CSS
# =========================================================
st.markdown("""
<style>
.block-container {
    max-width: 1180px;
    padding-top: 2rem;
}

.hero {
    background: linear-gradient(135deg, #7f1d1d, #dc2626);
    padding: 32px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    font-size: 42px;
    margin: 0;
}

.hero p {
    font-size: 17px;
    margin-top: 8px;
}

.result-positive {
    background: #fef2f2;
    border: 2px solid #ef4444;
    border-radius: 18px;
    padding: 30px;
    text-align: center;
    margin-top: 20px;
}

.result-negative {
    background: #ecfdf5;
    border: 2px solid #10b981;
    border-radius: 18px;
    padding: 30px;
    text-align: center;
    margin-top: 20px;
}

.result-value {
    font-size: 40px;
    font-weight: 800;
}

.info-card {
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #e5e7eb;
}
</style>
""", unsafe_allow_html=True)

# =========================================================
# SIDEBAR
# =========================================================
with st.sidebar:
    st.markdown("## 🩺 Diabetes Prediction")
    st.caption("Machine Learning Prediction System")

    st.divider()

    st.markdown("### Model")
    st.write("Logistic Regression")

    st.markdown("### Dataset")
    st.write(f"{len(df):,} records")

    st.markdown("### Input Features")
    st.write("8 health-related features")

    st.divider()
    st.success("Model Status: Ready")

# =========================================================
# HERO
# =========================================================
st.markdown("""
<div class="hero">
    <h1>🩺 Diabetes Prediction</h1>
    <p>Predict the diabetes outcome of a patient using Logistic Regression.</p>
</div>
""", unsafe_allow_html=True)

# =========================================================
# METRICS
# =========================================================
c1, c2, c3, c4 = st.columns(4)

c1.metric("Dataset Records", f"{len(df):,}")
c2.metric("Input Features", "8")
c3.metric("Model", "Logistic Regression")
c4.metric("Accuracy", f"{accuracy:.2%}")

st.write("")

# =========================================================
# PATIENT INPUT
# =========================================================
st.markdown("### 🧑‍⚕️ Enter Patient Details")

col1, col2 = st.columns(2)

with col1:
    pregnancies = st.number_input(
        "Pregnancies",
        min_value=0,
        max_value=20,
        value=2,
        step=1
    )

    glucose = st.number_input(
        "Glucose",
        min_value=0,
        max_value=300,
        value=120,
        step=1
    )

    blood_pressure = st.number_input(
        "Blood Pressure",
        min_value=0,
        max_value=200,
        value=70,
        step=1
    )

    skin_thickness = st.number_input(
        "Skin Thickness",
        min_value=0,
        max_value=100,
        value=20,
        step=1
    )

with col2:
    insulin = st.number_input(
        "Insulin",
        min_value=0,
        max_value=900,
        value=80,
        step=1
    )

    bmi = st.number_input(
        "BMI",
        min_value=0.0,
        max_value=70.0,
        value=25.5,
        step=0.1
    )

    diabetes_pedigree = st.number_input(
        "Diabetes Pedigree Function",
        min_value=0.0,
        max_value=3.0,
        value=0.4,
        step=0.01
    )

    age = st.number_input(
        "Age",
        min_value=1,
        max_value=120,
        value=35,
        step=1
    )

st.caption("Enter the patient's values used by the trained model.")

# =========================================================
# PREDICTION
# =========================================================
if st.button(
    "🔍 Predict Diabetes Outcome",
    use_container_width=True,
    type="primary"
):
    patient = [[
        pregnancies,
        glucose,
        blood_pressure,
        skin_thickness,
        insulin,
        bmi,
        diabetes_pedigree,
        age
    ]]

    prediction = model.predict(patient)[0]
    probabilities = model.predict_proba(patient)[0]

    if prediction == 1:
        st.markdown(f"""
        <div class="result-positive">
            <div class="result-value">⚠️ POSITIVE</div>
            <div>Predicted diabetes probability: {probabilities[1]:.1%}</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="result-negative">
            <div class="result-value">✅ NEGATIVE</div>
            <div>Predicted non-diabetes probability: {probabilities[0]:.1%}</div>
        </div>
        """, unsafe_allow_html=True)

# =========================================================
# DATASET
# =========================================================
st.write("")

with st.expander("📊 View Training Dataset"):
    st.dataframe(
        df,
        use_container_width=True,
        height=350
    )

# =========================================================
# MODEL INFORMATION
# =========================================================
st.write("")
st.markdown("### 🤖 Model Information")

a, b = st.columns(2)

with a:
    st.markdown("""
    <div class="info-card">
    <b>Algorithm</b><br>
    Logistic Regression<br><br>

    <b>Training Split</b><br>
    80% Training / 20% Testing<br><br>

    <b>Target</b><br>
    Outcome
    </div>
    """, unsafe_allow_html=True)

with b:
    st.markdown("""
    <div class="info-card">
    <b>Input Features</b><br>
    Pregnancies • Glucose • Blood Pressure • Skin Thickness<br>
    Insulin • BMI • Diabetes Pedigree Function • Age
    </div>
    """, unsafe_allow_html=True)

st.divider()

st.caption(
    "Diabetes Prediction Using Logistic Regression • "
    "Python • Pandas • Scikit-learn • Streamlit"
)

st.warning(
    "This application is for educational and demonstration purposes only. "
    "It is not a medical diagnostic tool."
)