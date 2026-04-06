import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

print("🚀 Running E-commerce Analytics Pipeline...\n")

# Load data
df = pd.read_csv("data.csv")

# Cleaning
df.dropna(inplace=True)
df['order_date'] = pd.to_datetime(df['order_date'])
df['month'] = df['order_date'].dt.to_period('M')
df['revenue'] = df['price'] * df['quantity']

# ---------------------------
# Revenue Analysis
# ---------------------------
revenue = df.groupby('month')['revenue'].sum()

print("📊 Monthly Revenue:\n", revenue, "\n")

plt.figure()
revenue.plot()
plt.title("Monthly Revenue Trend")
plt.xlabel("Month")
plt.ylabel("Revenue")
plt.savefig("outputs/revenue_plot.png")  # Save image
plt.close()

# ---------------------------
# Customer Analysis
# ---------------------------
customers = df.groupby("customer_id").agg({
    "revenue": "sum",
    "order_id": "count"
}).rename(columns={
    "revenue": "total_spent",
    "order_id": "order_count"
})

# Top customers
top_customers = customers.sort_values(by="total_spent", ascending=False).head(5)

print("💰 Top Customers:\n", top_customers, "\n")

# ---------------------------
# Machine Learning
# ---------------------------
kmeans = KMeans(n_clusters=3, random_state=42)
customers['cluster'] = kmeans.fit_predict(customers)

print("🤖 Cluster Distribution:\n", customers['cluster'].value_counts(), "\n")

# ---------------------------
# Save output
# ---------------------------
with open("outputs/sample_output.txt", "w") as f:
    f.write("Top Customers:\n")
    f.write(top_customers.to_string())

print("✅ Outputs saved in /outputs folder")
print("🎯 Project completed successfully!")