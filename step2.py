import pandas as pd
import numpy as np

from sklearn.model_selection import GroupShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score

CSV_URL = "https://docs.google.com/spreadsheets/d/1Qf31SPcNKxhJ8e9TlmBsPlm-5XmoJc_mGL6AVN2FU2g/export?format=csv&gid=0"

df = pd.read_csv(CSV_URL)
df.columns = df.columns.str.strip()
df = df.rename(columns={"Seq_clean": "seq"})
df = df[["seq", "y"]].dropna().copy()

df["seq"] = df["seq"].astype(str).str.upper().str.replace("U", "T", regex=False)
df["y"] = df["y"].astype(str).str.replace(",", ".", regex=False)
df["y"] = pd.to_numeric(df["y"], errors="coerce")
df = df.dropna(subset=["y"]).copy()

# 1) vectorize để cluster
vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 6))
X = vec.fit_transform(df["seq"])

# 2) cluster ( có ~700 mẫu nên K=30-60 là ổn)
k = 40
clusters = KMeans(n_clusters=k, random_state=42, n_init="auto").fit_predict(X)

# 3) group split theo cluster
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(df["seq"], df["y"], groups=clusters))

X_train, X_test = df["seq"].iloc[train_idx], df["seq"].iloc[test_idx]
y_train, y_test = df["y"].iloc[train_idx], df["y"].iloc[test_idx]

# 4) train baseline lại trên cluster split
model = Pipeline([
    ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(3, 6))),
    ("ridge", Ridge(alpha=1.0))
])

model.fit(X_train, y_train)
pred = model.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, pred))
r2 = r2_score(y_test, pred)

print(f"[Cluster split] n_train={len(X_train)} n_test={len(X_test)} clusters={k}")
print(f"RMSE={rmse:.4f}  R2={r2:.4f}")