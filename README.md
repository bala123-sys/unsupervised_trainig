# Unsupervised Learning — Project Overview

This project demonstrates a range of **unsupervised machine learning** algorithms applied to two real-world retail datasets. The work is split into two folders based on dataset type.

---

## What is Unsupervised Learning?

Unsupervised learning finds hidden patterns in data **without labelled outputs**. The algorithm is given only input features and must discover structure on its own. It is widely used for:

- Customer segmentation
- Market basket analysis
- Dimensionality reduction
- Anomaly detection

---

## Project Structure

```
unsupervise/
├── README.md
├── trained/                  ← Clustering & Dimensionality Reduction (Excel)
│   ├── kmeans.py
│   ├── hierarchical.py
│   ├── dbscan.py
│   ├── pca.py
│   ├── outputs.txt
│   └── online_retail_II.xlsx
│
└── trained_csv/              ← Association Rule Mining (CSV)
    ├── apriori.py
    ├── fpgrowth.py
    ├── eclat.py
    ├── outputs.txt
    └── Market_Basket_Optimisation.csv
```

---

## Folder 1 — `trained/` (Clustering & PCA)

**Dataset:** `online_retail_II.xlsx` — Sheet: `Year 2009-2010`  
**Source:** UCI Online Retail II dataset  
**Task:** Group customers based on purchasing behaviour

### Data Preprocessing

- Removed rows with missing `Customer ID`
- Excluded cancelled invoices (Invoice starting with `"C"`)
- Kept only positive `Quantity` and `Price` values
- Engineered feature: `TotalAmount = Quantity × Price`
- Aggregated per customer: unique invoices, total quantity, total amount
- Applied `StandardScaler` to normalise features before clustering

### Features Used

| Feature | Description |
|---|---|
| `Invoice` | Number of unique orders placed |
| `Quantity` | Total items purchased |
| `TotalAmount` | Total money spent |

---

### Algorithms

#### 1. K-Means Clustering — `kmeans.py`

Partitions customers into **k groups** by minimising the distance between each point and its cluster centroid. Runs multiple initialisations (`n_init=5`) to avoid local optima.

| Parameter | Value |
|---|---|
| n_clusters | 4 |
| n_init | 5 |
| random_state | 42 |
| Sample size | 3000 |

**Result:**
```
Silhouette Score : 0.9029
Accuracy         : 90.29 %
```

> Best performer. A silhouette score close to 1.0 means clusters are dense and well-separated.

---

#### 2. Hierarchical (Agglomerative) Clustering — `hierarchical.py`

Builds a tree of clusters by **merging the closest pair** at each step (bottom-up). Does not require specifying the number of clusters in advance, but `n_clusters=4` is used here for comparison.

| Parameter | Value |
|---|---|
| n_clusters | 4 |
| Sample size | 1000 (slow on large data) |

**Result:**
```
Silhouette Score : 0.7724
Accuracy         : 77.24 %
```

> Slower than K-Means; sample capped at 1000 customers due to O(n²) memory complexity.

---

#### 3. DBSCAN — `dbscan.py`

**Density-Based Spatial Clustering of Applications with Noise.** Groups points that are closely packed together, marking outliers as noise (`label = -1`). Does not need a pre-defined number of clusters.

| Parameter | Value |
|---|---|
| eps | 0.5 |
| min_samples | 5 |
| Sample size | 3000 |

**Result:**
```
Number of Clusters : 1
(Silhouette score not computed — only 1 cluster found)
```

> With the default `eps=0.5` on this dataset, DBSCAN collapses everything into one cluster. Tuning `eps` and `min_samples` using a k-distance plot would yield better separation.

---

#### 4. PCA — Principal Component Analysis — `pca.py`

Reduces the 3 features down to **2 principal components** while retaining maximum variance. Useful for visualising high-dimensional customer data in 2D.

| Parameter | Value |
|---|---|
| n_components | 2 |
| Sample size | Full dataset |

**Result:**
```
PC1                     : 76.46 %
PC2                     : 17.14 %
Total Variance Retained : 93.60 %
```

> PC1 and PC2 together capture 93.6% of the original variance, meaning very little information is lost in the 2D projection.

---

## Folder 2 — `trained_csv/` (Association Rule Mining)

**Dataset:** `Market_Basket_Optimisation.csv`  
**Task:** Discover which products are frequently bought together

### Key Metrics

| Metric | Meaning |
|---|---|
| **Support** | How often an itemset appears across all transactions |
| **Confidence** | How often the rule is correct (antecedent → consequent) |
| **Lift** | How much more likely items are bought together vs. independently (>1 = positive association) |

### Min Thresholds Applied

| Threshold | Value |
|---|---|
| min_support | 0.02 (2%) |
| min_confidence | 0.3 (30%) |

---

### Algorithms

#### 1. Apriori — `apriori.py`

Generates frequent itemsets by iteratively scanning the dataset and pruning candidates below `min_support`. Simple but slower on large datasets.

**Top Rule:**
```
ground beef  →  spaghetti
Support: 0.039  |  Confidence: 0.399  |  Lift: 2.291
```

---

#### 2. FP-Growth — `fpgrowth.py`

Uses a compressed **FP-Tree** structure to mine frequent itemsets without repeated dataset scans. Significantly faster than Apriori on large transaction data.

**Top Rule (identical to Apriori):**
```
ground beef  →  spaghetti
Support: 0.039  |  Confidence: 0.399  |  Lift: 2.291
```

> FP-Growth and Apriori produce the same rules; FP-Growth is preferred in practice for speed.

---

#### 3. ECLAT — `eclat.py`

**Equivalence Class Transformation.** Uses a **vertical data format** (item → set of transaction IDs) and finds frequent pairs via set intersection. Faster intersection checks compared to horizontal scanning.

- Reports item-pair **support only** (no confidence/lift)
- No external library needed — implemented with `itertools.combinations`

**Output:** Top 10 frequent item pairs sorted by support.

---

## Results Summary

### Clustering (trained/)

| Model | Silhouette Score | Accuracy |
|---|---|---|
| K-Means | 0.9029 | **90.29 %** |
| Hierarchical | 0.7724 | 77.24 % |
| DBSCAN | N/A (1 cluster) | — |
| PCA (variance) | — | **93.60 %** |

### Association Rules (trained_csv/)

| Model | Top Lift | Best Rule |
|---|---|---|
| Apriori | 2.291 | ground beef → spaghetti |
| FP-Growth | 2.291 | ground beef → spaghetti |
| ECLAT | support-only | mineral water pairs |

---

## Requirements

### trained/ (clustering)
```
pip install pandas scikit-learn openpyxl
```

### trained_csv/ (association rules)
```
pip install pandas mlxtend
```

---

## How to Run

```bash
# Clustering models
cd trained
python kmeans.py
python hierarchical.py
python dbscan.py
python pca.py

# Association rule models
cd trained_csv
python apriori.py
python fpgrowth.py
python eclat.py
```

> Make sure the dataset files (`online_retail_II.xlsx` / `Market_Basket_Optimisation.csv`) are in the same folder as the scripts when running them.
