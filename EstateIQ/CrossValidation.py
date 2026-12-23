
import pandas as pd

from sklearn.model_selection import KFold, cross_val_score
from sklearn.linear_model import LinearRegression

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

model = LinearRegression()

scores = cross_val_score(
    model,
    X,
    y,
    cv=kfold,
    scoring="r2"
)

print("Cross-validation R2 scores:", scores)
print("Average R2 Score:", scores.mean())
