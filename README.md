# Airbnb Superhost Prediction Model

This repository contains a trained logistic regression model that predicts whether an Airbnb host is a "superhost" (`host_is_superhost`), along with the dataset used to train it.

## Contents

- **`model_best.pkl`** — A trained `LogisticRegression` model (scikit-learn), tuned via `GridSearchCV` with 5-fold cross-validation. The best-performing regularization strength was `C=1000`.
- **`airbnbData_train.csv`** — The labeled dataset (28,022 rows, 50 columns) used to train and evaluate the model. The target column is `host_is_superhost`; the remaining columns are host and listing features (response rate, review counts, availability, pricing, etc.).

## Model Details

| Parameter | Value |
|---|---|
| Algorithm | Logistic Regression |
| Regularization (`C`) | 1000 |
| `max_iter` | 1000 |
| Solver | lbfgs |
| Number of features | 49 |
| Classes | `False`, `True` |

The `C` value was selected by running a grid search over `C = [10**i for i in range(-5, 5)]` and choosing the value that produced the best average cross-validation score.

## Usage

Load the model and use it to make predictions on new data:

```python
import pickle
import pandas as pd

# Load the trained model
with open('model_best.pkl', 'rb') as f:
    model = pickle.load(f)

# Load the dataset (or your own data with matching columns)
df = pd.read_csv('airbnbData_train.csv')
X = df.drop(columns=['host_is_superhost'])
y = df['host_is_superhost']

# Predict class labels
predictions = model.predict(X)

# Predict probabilities for the positive class
probabilities = model.predict_proba(X)[:, 1]
```

## Notes

- The model was pickled with scikit-learn `1.4.2`. If you load it with a different scikit-learn version, you may see an `InconsistentVersionWarning` — this is safe to ignore for basic prediction use, but be cautious if you plan to refit or modify the model.
