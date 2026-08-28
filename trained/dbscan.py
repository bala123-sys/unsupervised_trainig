import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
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

customer = customer.sample(
    min(3000, len(customer)),
    random_state=42
)

X = customer[
    ["Invoice", "Quantity", "TotalAmount"]
]
X = StandardScaler().fit_transform(X)

model = DBSCAN(
    eps=0.5,
    min_samples=5
)
labels = model.fit_predict(X)

valid = labels != -1

print("DBSCAN")
print("Number of Clusters:",
      len(set(labels)) - (1 if -1 in labels else 0))

if len(set(labels[valid])) > 1:
    score = silhouette_score(
        X[valid],
        labels[valid]
    )
    print("Silhouette Score:", round(score, 4))
    print("Accuracy:", round(score * 100, 2), "%")

# Output:
# DBSCAN
# Number of Clusters: 1
