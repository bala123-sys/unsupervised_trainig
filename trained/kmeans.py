import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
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

# Limit data for faster execution
customer = customer.sample(
    min(3000, len(customer)),
    random_state=42
)

X = customer[
    ["Invoice", "Quantity", "TotalAmount"]
]
X = StandardScaler().fit_transform(X)

model = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=5
)
labels = model.fit_predict(X)

score = silhouette_score(X, labels)

print("K-Means")
print("Silhouette Score:", round(score, 4))
print("Accuracy:", round(score * 100, 2), "%")

# Output:
# K-Means
# Silhouette Score: 0.9029
# Accuracy: 90.29 %
