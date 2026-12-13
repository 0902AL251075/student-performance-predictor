# Student Performance Predictor

A beginner-friendly Machine Learning project that estimates a student's final score from:
- Daily study hours
- Attendance percentage
- Previous exam score
- Assignments completed

## Important note
This project generates a synthetic/demo dataset for learning. It does not contain real student data, and its predictions are not validated for real-world academic decisions.

## Setup (Windows)

1. Install Python or use your existing Conda environment.
2. Open Command Prompt in this project folder.
3. Create and activate an environment (optional but recommended):

```bash
conda create -n studentml python=3.11 -y
conda activate studentml
```

4. Install dependencies:

```bash
pip install -r requirements.txt
```

5. Run the app:

```bash
streamlit run app.py
```

The app should open in your browser. If it does not, copy the local URL printed in the terminal.

## How it works

1. Creates a reproducible synthetic dataset using NumPy.
2. Separates input features (X) and target (y).
3. Splits data into training and testing sets.
4. Trains a Random Forest Regressor.
5. Evaluates it using MAE and R².
6. Takes user inputs in Streamlit and displays an estimated score.

## Suggested GitHub repository name
`student-performance-predictor`

## Next improvements
- Replace demo data with a properly sourced, consented dataset.
- Add exploratory data analysis and feature importance.
- Compare Linear Regression, Decision Tree and Random Forest.
- Add unit tests and model persistence.
