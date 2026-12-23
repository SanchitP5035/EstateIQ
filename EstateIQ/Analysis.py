import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import r2_score

data = {
    "Area": [800, 1000, 1250, 1500, 1800, 2000, 2500],
    "Bedrooms": [1, 2, 2, 3, 3, 4, 4],
    "Bathrooms": [1, 1, 2, 2, 2, 3, 3],
    "Price": [35, 45, 55, 70, 85, 100, 125]
}

df = pd.DataFrame(data)

X = df[["Area", "Bedrooms", "Bathrooms"]]
y = df["Price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

model = LinearRegression()
model.fit(X_train, y_train)
print("Model Coefficients:", model.coef_)
print("Model Intercept:", model.intercept_)

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("Mean Absolute Error:", mae, "Lakhs")
print("R^2 Score:", r2)

print("Actual Prices:", list(y_test))
print("Predicted Prices:", predictions)

new_house = pd.DataFrame({
    "Area": [2200],
    "Bedrooms": [4],
    "Bathrooms": [3]
})

predicted_price = model.predict(new_house)

print("Predicted House Price:", predicted_price[0], "Lakhs")