import re
import subprocess

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ===== CONFIG =====
CSV_URL = "https://docs.google.com/spreadsheets/d/1Qf31SPcNKxhJ8e9TlmBsPlm-5XmoJc_mGL6AVN2FU2g/export?format=csv&gid=0"
DISTRO = "Ubuntu"
KMAX = 40
TIMEOUT = 20               # timeout cho RNAfold 
# ==================

def run_rnafold_mfe(seq: str, distro: str = "Ubuntu") -> float:
    cmd = f'printf "{seq}\\n" | RNAfold --noPS'
    try:
        out = subprocess.check_output(
            ["wsl", "-d", distro, "-u", "root", "bash", "-lc", cmd],
            text=True
        )
    except Exception:
        return float("nan")

    lines = out.strip().splitlines()
    if not lines:
        return float("nan")
    last = lines[-1]

    m = re.search(r"\(\s*(-?\d+(?:\.\d+)?)\s*\)\s*$", last)
    return float(m.group(1)) if m else float("nan")

def gc_content(seq: str) -> float:
    seq = seq.upper()
    return (seq.count("G") + seq.count("C")) / len(seq) if len(seq) else float("nan")

# 1) Load
df = pd.read_csv(CSV_URL)
df.columns = df.columns.str.strip()
df = df.rename(columns={"Seq_clean": "seq"})
df = df[["seq", "y"]].dropna().copy()

# 2) Clean
df["seq"] = df["seq"].astype(str).str.upper().str.replace("T", "U", regex=False)  # RNAfold dùng U
df["y"] = df["y"].astype(str).str.replace(",", ".", regex=False)
df["y"] = pd.to_numeric(df["y"], errors="coerce")
df = df.dropna(subset=["y"]).copy()
print("After y-clean:", df.shape)

# 3) Basic features
df["len"] = df["seq"].str.len()
df["gc"] = df["seq"].apply(gc_content)

# 4) RNAfold MFE (cache theo unique)
DISTRO = "Ubuntu"
uniq = df["seq"].unique()
mfe_map = {}
print(f"RNAfold on {len(uniq)} unique sequences...")
for i, s in enumerate(uniq, 1):
    mfe_map[s] = run_rnafold_mfe(s, distro=DISTRO)
    if i % 50 == 0:
        print(f"  done {i}/{len(uniq)}")

df["mfe"] = df["seq"].map(mfe_map)
print("MFE NaN:", pd.isna(df["mfe"]).sum(), "/", len(df))


df = df.dropna(subset=["mfe"]).copy()
print("After dropna mfe:", df.shape)
# Nếu dữ liệu còn quá ít thì dừng luôn
if len(df) < 10:
    raise SystemExit("Data con qua it sau RNAfold/dropna. Kiem tra RNAfold/WSL hoac du lieu y.")

# 5) Cluster split
vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 6))
Xseq = vec.fit_transform(df["seq"].str.replace("U", "T", regex=False))

n = Xseq.shape[0]
k = min(KMAX, max(2, n // 10))
k = min(k, n)  # đảm bảo k <= n
print("n_samples =", n, "-> k =", k)

clusters = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(Xseq)

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(df, df["y"], groups=clusters))
train = df.iloc[train_idx].copy()
test = df.iloc[test_idx].copy()

# 6) Model: TFIDF(seq) + numeric(len,gc,mfe)
pre = ColumnTransformer(
    transformers=[
        ("seq", TfidfVectorizer(analyzer="char", ngram_range=(3, 6)), "seq"),
        ("num", Pipeline([("sc", StandardScaler())]), ["len", "gc", "mfe"]),
    ],
    remainder="drop",
)

model = Pipeline([
    ("pre", pre),
    ("ridge", Ridge(alpha=1.0))
])

model.fit(train, train["y"])
pred = model.predict(test)

rmse = np.sqrt(mean_squared_error(test["y"], pred))
r2 = r2_score(test["y"], pred)

print(f"[Cluster+RNAfold] n_train={len(train)} n_test={len(test)} clusters={k}")
print(f"RMSE={rmse:.4f}  R2={r2:.4f}")

# 7) Save ranking
df["pred_y"] = model.predict(df)
df.sort_values("pred_y", ascending=False).to_csv("ranked_aptamers_rnafold.csv", index=False)
print("Saved ranked_aptamers_rnafold.csv")