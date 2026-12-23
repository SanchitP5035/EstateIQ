print("HOUSE PRICE PREDICTION")

area = int(input("Enter house area in sq.ft: "))
bedrooms = int(input("Enter number of bedrooms: "))
bathrooms = int(input("Enter number of bathrooms: "))

price_per_sqft = int(input("Enter Price of Land /sqft in that Area: "))

total_price = area * price_per_sqft

print("House Area:", area)
print("Bedrooms:", bedrooms)
print("Bathrooms:", bathrooms)
print("Estimated House Price:", total_price)
