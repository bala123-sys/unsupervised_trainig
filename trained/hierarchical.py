import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

df = pd.read_excel(
    "online_retail_II.xlsx",
    sheet_name="Year 2009-2010"
)

df = df.dropna(subset=["Customer ID"])
df = df[~df["Invoice"].astype(str).str.startswith("C")]
df = df[(df["Quantity"] > 0) & (df["Price"] > 0)]

df["TotalAmount"] = df["Quantity"] * df["Price"]

customer = df.groupby("Customer ID").agg({
    "Invoice": "nunique",
    "Quantity": "sum",
    "TotalAmount": "sum"
}).reset_index()

# IMPORTANT: Hierarchical is slow on large datasets
customer = customer.sample(
    min(1000, len(customer)),
    random_state=42
)

X = customer[
    ["Invoice", "Quantity", "TotalAmount"]
]
X = StandardScaler().fit_transform(X)

model = AgglomerativeClustering(
    n_clusters=4
)
labels = model.fit_predict(X)

score = silhouette_score(X, labels)

print("Hierarchical Clustering")
print("Silhouette Score:", round(score, 4))
print("Accuracy:", round(score * 100, 2), "%")

# Output:
# Hierarchical Clustering
# Silhouette Score: 0.7724
# Accuracy: 77.24 %
