import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.dummy import DummyRegressor


# Load the dataset
data = pd.read_csv("student-mat.csv", sep=";")

# Predict G3 without using G1 or G2 as input features
X = data.drop(columns=["G1", "G2", "G3"])
y = data["G3"]

# Separate categorical and numerical columns
categorical_columns = [
    "school", "sex", "address", "famsize", "Pstatus",
    "Mjob", "Fjob", "reason", "guardian", "schoolsup",
    "famsup", "paid", "activities", "nursery", "higher",
    "internet", "romantic"
]
numerical_columns = [column for column in X.columns if column not in categorical_columns]

# Convert categories into numeric columns; keep numeric features as they are
preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_columns),
        ("numerical", "passthrough", numerical_columns),
    ]
)

# Keep 20% of the data aside for evaluation
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Build and train the model
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(n_estimators=200, random_state=42)),
    ]
)

model.fit(X_train, y_train)

# Save the complete model, including its preprocessing steps
joblib.dump(model, "student_grade_model.joblib")
print("\nSaved model to student_grade_model.joblib")

# Show the features the model relied on most
feature_names = model.named_steps["preprocessor"].get_feature_names_out()
feature_importances = model.named_steps["regressor"].feature_importances_

importance_table = pd.DataFrame({
    "feature": feature_names,
    "importance": feature_importances
}).sort_values(by="importance", ascending=False)

print("\nTop 10 most important features:")
print(importance_table.head(10).to_string(index=False))

# Evaluate predictions on the held-out test data
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = mean_squared_error(y_test, predictions) ** 0.5
r2 = r2_score(y_test, predictions)

print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"R-squared (R2): {r2:.2f}")

# Compare the model with a simple mean-prediction baseline
baseline_model = DummyRegressor(strategy="mean")
baseline_model.fit(X_train, y_train)

baseline_predictions = baseline_model.predict(X_test)

baseline_mae = mean_absolute_error(y_test, baseline_predictions)
baseline_rmse = mean_squared_error(y_test, baseline_predictions) ** 0.5

print("\nBaseline results:")
print(f"Baseline MAE: {baseline_mae:.2f}")
print(f"Baseline RMSE: {baseline_rmse:.2f}")

if mae < baseline_mae:
    print("The Random Forest model performed better than the baseline.")
else:
    print("The Random Forest model did not outperform the baseline.")

# Example information for a new student
new_student = pd.DataFrame([{
    "school": "GP",
    "sex": "F",
    "age": 16,
    "address": "U",
    "famsize": "GT3",
    "Pstatus": "T",
    "Medu": 3,
    "Fedu": 2,
    "Mjob": "services",
    "Fjob": "other",
    "reason": "course",
    "guardian": "mother",
    "traveltime": 1,
    "studytime": 3,
    "failures": 0,
    "schoolsup": "no",
    "famsup": "yes",
    "paid": "no",
    "activities": "yes",
    "nursery": "yes",
    "higher": "yes",
    "internet": "yes",
    "romantic": "no",
    "famrel": 4,
    "freetime": 3,
    "goout": 3,
    "Dalc": 1,
    "Walc": 2,
    "health": 5,
    "absences": 2
}])

predicted_grade = model.predict(new_student)[0]
print(f"\nPredicted final grade (G3): {predicted_grade:.1f} / 20")