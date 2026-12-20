# Student Performance Prediction

A machine learning project that predicts a student's final mathematics grade (`G3`) using personal, family, and school-related information.

## Dataset

This project uses the Mathematics dataset from the [UCI Student Performance dataset](https://archive.ics.uci.edu/dataset/320/student%2Bperformance).

- 395 student records
- 33 columns in the original file
- No missing values
- Target: `G3`, the final grade from 0 to 20
- `G1` and `G2` are excluded from the input features to avoid target leakage

## Method

- Categorical features are converted into numeric columns with one-hot encoding.
- Numerical features are passed through unchanged.
- The data is split into 80% training and 20% testing.
- A Random Forest Regressor with 200 trees is compared with a baseline that predicts the training-set mean.

## Results

| Metric | Random Forest | Mean baseline |
|---|---:|---:|
| MAE | 2.97 | 3.65 |
| RMSE | 3.75 | 4.55 |
| R² | 0.31 | — |

The Random Forest performed better than the mean baseline on this split. The MAE means its predictions differed from actual grades by about 3 points on average. R² is not an accuracy percentage.

## Project files

- `main.py` — loads the data, trains and evaluates the model, and saves it
- `predict.py` — loads the saved model and predicts a grade for an example student
- `student-mat.csv` — dataset file
- `student_grade_model.joblib` — saved model and preprocessing pipeline

## Run the project

Activate the project's virtual environment, then install the required packages:

```powershell
python -m pip install pandas scikit-learn matplotlib seaborn