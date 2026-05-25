import pandas as pd

# Load dataset
df = pd.read_csv("data/market_data.csv")

# Remove missing values
df = df.dropna()

# Remove zero prices
df = df[df["Price"] > 0]

print("\nCLEAN DATASET SHAPE")
print(df.shape)

# Top expensive products
print("\nTOP EXPENSIVE PRODUCTS")
print(df.groupby("Item_Name")["Price"].mean().sort_values(ascending=False).head(10))

# Cheapest products
print("\nCHEAPEST PRODUCTS")
print(df.groupby("Item_Name")["Price"].mean().sort_values().head(10))

# Most frequent products
print("\nMOST FREQUENT PRODUCTS")
print(df["Item_Name"].value_counts().head(10))

import matplotlib.pyplot as plt

# Top 10 most frequent products
top_products = df["Item_Name"].value_counts().head(10)

# Create chart
top_products.plot(kind="bar")

plt.title("Top 10 Most Frequent Products")
plt.xlabel("Products")
plt.ylabel("Frequency")

plt.xticks(rotation=45)

plt.show()
# Top expensive products
top_expensive = df.groupby("Item_Name")["Price"].mean().sort_values(ascending=False).head(10)

# Create chart
plt.figure(figsize=(10,5))

top_expensive.plot(kind="bar")

plt.title("Top 10 Most Expensive Products")
plt.xlabel("Products")
plt.ylabel("Average Price")

plt.xticks(rotation=45)

plt.show()

# Convert Date column to datetime
df["Date"] = pd.to_datetime(df["Date"], format="mixed", dayfirst=True)

# Monthly average price
monthly_prices = df.groupby(df["Date"].dt.month)["Price"].mean()

# Create line chart
plt.figure(figsize=(10,5))

monthly_prices.plot(kind="line", marker="o")

plt.title("Monthly Average Price Trend")
plt.xlabel("Month")
plt.ylabel("Average Price")

plt.grid(True)

plt.show()