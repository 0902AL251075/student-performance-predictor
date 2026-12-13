import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓", layout="centered")

@st.cache_data
def load_data():
    # Demo dataset generated for learning; not real student records.
    rng = np.random.default_rng(42)
    n = 600
    study_hours = rng.uniform(0.5, 8, n)
    attendance = rng.uniform(45, 100, n)
    previous_score = rng.uniform(25, 95, n)
    assignments = rng.integers(0, 11, n)
    noise = rng.normal(0, 6, n)
    final_score = (
        5.0 * study_hours + 0.22 * attendance +
        0.38 * previous_score + 1.2 * assignments + noise + 5
    )
    final_score = np.clip(final_score, 0, 100)
    return pd.DataFrame({
        "study_hours": study_hours,
        "attendance": attendance,
        "previous_score": previous_score,
        "assignments_completed": assignments,
        "final_score": final_score
    })

@st.cache_resource
def train_model():
    df = load_data()
    X = df[["study_hours", "attendance", "previous_score", "assignments_completed"]]
    y = df["final_score"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = RandomForestRegressor(n_estimators=150, random_state=42)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    return model, mean_absolute_error(y_test, predictions), r2_score(y_test, predictions), df

st.title("🎓 Student Performance Predictor")
st.write("Enter academic details to estimate a student's final score using a Machine Learning model.")
st.info("Learning demo: the model uses a generated sample dataset, not real student records. Predictions are estimates, not guarantees.")

model, mae, r2, df = train_model()

with st.sidebar:
    st.header("Student Details")
    study_hours = st.slider("Daily study hours", 0.5, 12.0, 3.0, 0.5)
    attendance = st.slider("Attendance (%)", 0, 100, 80)
    previous_score = st.slider("Previous exam score", 0, 100, 65)
    assignments = st.slider("Assignments completed (out of 10)", 0, 10, 7)

if st.button("Predict Performance", type="primary", use_container_width=True):
    input_df = pd.DataFrame([{
        "study_hours": study_hours,
        "attendance": attendance,
        "previous_score": previous_score,
        "assignments_completed": assignments
    }])
    prediction = float(np.clip(model.predict(input_df)[0], 0, 100))
    st.subheader("Prediction Result")
    st.metric("Estimated final score", f"{prediction:.1f} / 100")
    if prediction >= 75:
        st.success("Estimated performance band: High")
    elif prediction >= 50:
        st.warning("Estimated performance band: Moderate")
    else:
        st.error("Estimated performance band: Needs support")
    st.caption("This is a learning estimate. It should not be used to make decisions about a real student's future.")

st.divider()
st.subheader("Model Evaluation")
c1, c2 = st.columns(2)
c1.metric("Mean Absolute Error", f"{mae:.2f}")
c2.metric("R² score", f"{r2:.2f}")
st.caption("Evaluation is performed on a held-out portion of the generated demo dataset.")

st.subheader("Sample Dataset")
st.dataframe(df.head(10), use_container_width=True)
st.subheader("Feature Overview")
st.bar_chart(df[["study_hours", "attendance", "previous_score", "assignments_completed"]].corrwith(df["final_score"]))
