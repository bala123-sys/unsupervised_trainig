import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

df = pd.read_excel(
    "online_retail_II.xlsx",
    sheet_name="Year 2009-2010"
)

df = df.dropna(subset=["Customer ID"])
df = df[(df["Quantity"] > 0) & (df["Price"] > 0)]

df["TotalAmount"] = df["Quantity"] * df["Price"]

customer = df.groupby("Customer ID").agg({
    "Invoice": "nunique",
    "Quantity": "sum",
    "TotalAmount": "sum"
}).reset_index()

X = customer[
    ["Invoice", "Quantity", "TotalAmount"]
]
X = StandardScaler().fit_transform(X)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

variance = pca.explained_variance_ratio_

print("PCA")
print("PC1:", round(variance[0] * 100, 2), "%")
print("PC2:", round(variance[1] * 100, 2), "%")
print("Total Accuracy/Variance:",
      round(sum(variance) * 100, 2), "%")

# Output:
# PCA
# PC1: 76.46 %
# PC2: 17.14 %
# Total Accuracy/Variance: 93.6 %
