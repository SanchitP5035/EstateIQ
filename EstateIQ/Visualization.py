import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("Housing.csv")

plt.scatter(df["area"], df["price"])

plt.xlabel("House Area")
plt.ylabel("House Price")
plt.title("House Area vs House Price")

plt.show()
plt.figure()

df["furnishingstatus"].value_counts().plot(kind="bar")

plt.xlabel("Furnishing Status")
plt.ylabel("Number of Houses")
plt.title("Houses by Furnishing Status")

plt.show()