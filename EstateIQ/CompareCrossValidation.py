
import pandas as pd
import numpy as np

from sklearn.model_selection import KFold, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.compose import TransformedTargetRegressor

df = pd.read_csv("Housing.csv")

binary_columns = [
    "mainroad",
    "guestroom",
    "basement",
    "hotwaterheating",
    "airconditioning",
    "prefarea"
]

for column in binary_columns:
    df[column] = df[column].map({"yes": 1, "no": 0})

df = pd.get_dummies(
    df,
    columns=["furnishingstatus"],
    drop_first=True,
    dtype=int
)

X = df.drop("price", axis=1)
y = df["price"]

kfold = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

original_model = LinearRegression()

log_model = TransformedTargetRegressor(
    regressor=LinearRegression(),
    func=np.log1p,
    inverse_func=np.expm1
)

original_scores = cross_val_score(
    original_model,
    X,
    y,
    cv=kfold,
    scoring="r2"
)

log_scores = cross_val_score(
    log_model,
    X,
    y,
    cv=kfold,
    scoring="r2"
)

print("Original Model Scores:", original_scores)
print("Original Average:", original_scores.mean())

print("\nLog Model Scores:", log_scores)
print("Log Average:", log_scores.mean())
