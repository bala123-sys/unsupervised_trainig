import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

df = pd.read_csv(
    "Market_Basket_Optimisation.csv",
    header=None
)

transactions = [
    [str(x) for x in row if pd.notna(x)]
    for _, row in df.iterrows()
]

te = TransactionEncoder()
data = te.fit_transform(transactions)

basket = pd.DataFrame(
    data,
    columns=te.columns_
)

frequent = apriori(
    basket,
    min_support=0.02,
    use_colnames=True
)

rules = association_rules(
    frequent,
    metric="confidence",
    min_threshold=0.3
)

rules = rules.sort_values(
    "lift",
    ascending=False
)

print("Apriori")
print(rules[
    ["antecedents", "consequents",
     "support", "confidence", "lift"]
].head(10))

# Output:
# Apriori
#     antecedents      consequents   support  confidence      lift
# 8  (ground beef)    (spaghetti)  0.039195    0.398915  2.291162
# 18   (olive oil)    (spaghetti)  0.022930    0.348178  1.999758
# 14        (soup) (mineral water) 0.023064    0.456464  1.914955
# 0      (burgers)        (eggs)   0.028796    0.330275  1.837830
# 11   (olive oil) (mineral water) 0.027596    0.419028  1.757904
# 19   (tomatoes)    (spaghetti)   0.020931    0.306043  1.757755
# 7  (ground beef) (mineral water) 0.040928    0.416554  1.747522
# 4  (cooking oil) (mineral water) 0.020131    0.394256  1.653978
# 2      (chicken) (mineral water) 0.022797    0.380000  1.594172
# 6  (frozen veg.) (mineral water) 0.035729    0.374825  1.572463
