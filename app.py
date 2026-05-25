from sklearn.linear_model import LinearRegression
import numpy as np
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt


st.set_page_config(
    page_title="Village Market Dashboard",
    page_icon="📊",
    layout="wide"
)

# Load dataset
df = pd.read_csv("data/market_data.csv")

# Clean dataset
df = df.dropna()
df = df[df["Price"] > 0]

# Convert date
df["Date"] = pd.to_datetime(df["Date"], format="mixed", dayfirst=True)


# Dashboard title
st.title("Village Market Price Intelligence Dashboard")

# KPI Cards
avg_price = round(df["Price"].mean(), 2)
max_price = round(df["Price"].max(), 2)
min_price = round(df["Price"].min(), 2)
total_products = df["Item_Name"].nunique()

col1, col2, col3, col4 = st.columns(4)

col1.metric("Average Price", f"₹ {avg_price}")
col2.metric("Highest Price", max_price)
col3.metric("Lowest Price", min_price)
col4.metric("Total Products", total_products)

# Dataset preview
st.subheader("📂 Dataset Preview")
st.write(df.head())

# Top expensive products
st.subheader("📈 Top 10 Most Expensive Products")

expensive_products = (
    df.groupby("Item_Name")["Price"]
    .mean()
    .sort_values(ascending=False)
    .head(10)
)

fig, ax = plt.subplots(figsize=(10,5))

expensive_products.plot(kind="bar", ax=ax)

plt.xticks(rotation=45)

st.pyplot(fig)

top_expensive = df.groupby("Item_Name")["Price"].mean().sort_values(ascending=False).head(10)

fig, ax = plt.subplots(figsize=(10,5))
top_expensive.plot(kind="bar", ax=ax)

plt.xticks(rotation=45)

st.pyplot(fig)

# Monthly trend
st.subheader("📊 Monthly Average Price Trend")

monthly_prices = df.groupby(df["Date"].dt.month)["Price"].mean()

fig2, ax2 = plt.subplots(figsize=(10,5))
monthly_prices.plot(kind="line", marker="o", ax=ax2)

plt.xlabel("Month")
plt.ylabel("Average Price")

st.pyplot(fig2)

# Sidebar
st.sidebar.header("Filter Data")

st.sidebar.markdown("---")
st.sidebar.info("Village Market Intelligence System")
search = st.sidebar.text_input("Search Product")

product_list = df["Item_Name"].unique()

filtered_products = [
    product for product in product_list
    if search.lower() in product.lower()
]

selected_product = st.sidebar.selectbox(
    "Select Product",
    filtered_products
)


# Filter dataset
filtered_df = df[df["Item_Name"] == selected_product]

# Show filtered data
st.subheader(f"Data for {selected_product}")

avg_product_price = filtered_df["Price"].mean()
max_product_price = filtered_df["Price"].max()
min_product_price = filtered_df["Price"].min()

c1, c2, c3 = st.columns(3)

c1.metric("Average Price", round(avg_product_price,2))
c2.metric("Highest Price", round(max_product_price,2))
c3.metric("Lowest Price", round(min_product_price,2))

st.write(filtered_df.head())

# Product price trend
st.subheader(f"{selected_product} Price Trend")

product_trend = filtered_df.groupby("Date")["Price"].mean()

fig3, ax3 = plt.subplots(figsize=(10,5))

product_trend.plot(kind="line", marker="o", ax=ax3)

plt.xlabel("Date")
plt.ylabel("Price")

st.pyplot(fig3)

st.markdown("---")
st.caption("Developed by Diganta Pramanik using Python, Pandas, Streamlit & Matplotlib")

st.download_button(
    label="Download Filtered Data",
    data=filtered_df.to_csv(index=False),
    file_name="filtered_data.csv",
    mime="text/csv"
)

st.subheader("Top 5 Products Distribution")

top_products = df["Item_Name"].value_counts().head(5)

fig4, ax4 = plt.subplots()

ax4.pie(
    top_products,
    labels=top_products.index,
    autopct="%1.1f%%"
)

st.pyplot(fig4)

# ML Prediction Section

st.subheader(f"🔮 Future Price Prediction for {selected_product}")

# Convert dates into numbers
filtered_df = filtered_df.sort_values("Date")

filtered_df["Days"] = (
    filtered_df["Date"] - filtered_df["Date"].min()
).dt.days

# Features and target
X = filtered_df[["Days"]]
y = filtered_df["Price"]

# Train model
model = LinearRegression()
model.fit(X, y)

# Future day input
future_days = st.slider(
    "Select Future Days to Predict",
    1,
    365,
    30
)

# Predict future price
future_price = model.predict([[future_days]])

# Show prediction
st.success(
    f"Predicted Price after {future_days} days: ₹ {future_price[0]:.2f}"
)