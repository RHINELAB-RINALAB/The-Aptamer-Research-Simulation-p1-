import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV

import pandas as pd

CSV_URL = "https://docs.google.com/spreadsheets/d/1Qf31SPcNKxhJ8e9TlmBsPlm-5XmoJc_mGL6AVN2FU2g/export?format=csv&gid=0"
df = pd.read_csv(CSV_URL)
print(df.head())
print(df.columns)
df = pd.read_csv(CSV_URL)
df.columns = df.columns.str.strip()
df = df.rename(columns={"Seq_clean": "seq"})
df = df[["seq", "y"]].copy()
df = df.dropna(subset=["seq", "y"]).copy()

df["seq"] = df["seq"].astype(str).str.upper().str.replace("U", "T", regex=False)

df["y"] = df["y"].astype(str).str.replace(",", ".", regex=False)
df["y"] = pd.to_numeric(df["y"], errors="coerce")
df = df.dropna(subset=["y"]).copy()
df = df.dropna(subset=["seq", "y"]).copy()
df["seq"] = df["seq"].astype(str).str.upper().str.replace("U", "T", regex=False)
df["y"] = df["y"].astype(float)

X_train, X_test, y_train, y_test = train_test_split(
    df["seq"], df["y"], test_size=0.2, random_state=42
)

pipe = Pipeline([
    ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(3, 6))),
    ("ridge", Ridge())
])

param_grid = {"ridge__alpha": [0.01, 0.1, 1, 10, 100]}
model = GridSearchCV(pipe, param_grid=param_grid, cv=5, n_jobs=-1)
model.fit(X_train, y_train)
print(model.best_params_)
pred = model.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, pred))
r2 = r2_score(y_test, pred)

print(f"n_train={len(X_train)} n_test={len(X_test)}")
print(f"RMSE={rmse:.4f}  R2={r2:.4f}")

df["pred_y"] = model.predict(df["seq"])
df.sort_values("pred_y", ascending=False).to_csv("ranked_aptamers.csv", index=False)
print("Saved ranked_aptamers.csv")