import re
import subprocess
import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score

import matplotlib.pyplot as plt


# ================== CONFIG ==================
# Sheet ML data -> có cột seq và y
CSV_URL = "https://docs.google.com/spreadsheets/d/1Qf31SPcNKxhJ8e9TlmBsPlm-5XmoJc_mGL6AVN2FU2g/export?format=csv&gid=0"

DISTRO = "Ubuntu"
TIMEOUT = 20        # timeout RNAfold mỗi seq (giây)
KMAX = 40           # max clusters cho split
NGRAM = (3, 6)      # char n-gram cho TFIDF
ALPHA = 1.0         # Ridge alpha
# ===========================================


def clean_seq(s: str) -> str:
    """Giữ A/C/G/T/U, bỏ ký tự lạ. RNAfold dùng U."""
    s = str(s).upper()
    s = re.sub(r"[^ACGTU]", "", s)
    s = s.replace("T", "U")
    return s


def gc_content(seq: str) -> float:
    if not seq:
        return float("nan")
    seq = seq.upper()
    return (seq.count("G") + seq.count("C")) / len(seq)


def run_rnafold_mfe(seq: str, distro: str = DISTRO) -> float:
    """Chạy RNAfold trong WSL, lấy MFE (kcal/mol)."""
    cmd = f'printf "{seq}\\n" | RNAfold --noPS'
    try:
        out = subprocess.check_output(
            ["wsl", "-d", distro, "-u", "root", "bash", "-lc", cmd],
            text=True,
            timeout=TIMEOUT
        )
    except Exception:
        return float("nan")

    lines = out.strip().splitlines()
    if not lines:
        return float("nan")

    last = lines[-1]
    # bắt số cuối dòng: ".... ( -3.40)"
    m = re.search(r"\(\s*(-?\d+(?:\.\d+)?)\s*\)\s*$", last)
    return float(m.group(1)) if m else float("nan")


# ========== 1) Load ==========
df = pd.read_csv(CSV_URL)
df.columns = df.columns.str.strip()

# IMPORTANT: sheet gid=0 đang có cột Seq_clean và y
# Một số lần cột có thể là "Seq_clean" hoặc "seq" 
if "seq" not in df.columns:
    if "Seq_clean" in df.columns:
        df = df.rename(columns={"Seq_clean": "seq"})
    else:
        raise SystemExit(f"Không thấy cột seq/Seq_clean. Columns hiện có: {list(df.columns)}")

if "y" not in df.columns:
    raise SystemExit(f"Không thấy cột y. Columns hiện có: {list(df.columns)}")

df = df[["seq", "y"]].copy()

# y có thể là kiểu "3,2218" -> đổi dấu phẩy
df["y"] = df["y"].astype(str).str.replace(",", ".", regex=False)
df["y"] = pd.to_numeric(df["y"], errors="coerce")

df["seq"] = df["seq"].apply(clean_seq)
df = df.dropna(subset=["seq", "y"]).copy()

print("After clean:", df.shape)

# ========== 2) Feature len/gc/mfe ==========
df["len"] = df["seq"].str.len()
df["gc"] = df["seq"].apply(gc_content)

uniq = df["seq"].unique()
mfe_map = {}
print(f"RNAfold on {len(uniq)} unique sequences...")
for i, s in enumerate(uniq, 1):
    mfe_map[s] = run_rnafold_mfe(s)
    if i % 50 == 0:
        print(f"  done {i}/{len(uniq)}")

df["mfe"] = df["seq"].map(mfe_map)
print("MFE NaN:", pd.isna(df["mfe"]).sum(), "/", len(df))

df = df.dropna(subset=["mfe", "gc", "len", "y"]).copy()
print("After dropna mfe/gc/len/y:", df.shape)

# ========== 3) Cluster split ==========
vec = TfidfVectorizer(analyzer="char", ngram_range=NGRAM)
Xseq = vec.fit_transform(df["seq"].str.replace("U", "T", regex=False))  # cluster trên alphabet DNA

n = Xseq.shape[0]
k = min(KMAX, max(2, n // 10))
k = min(k, n)
print("n_samples =", n, "-> k =", k)

clusters = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(Xseq)

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(df, df["y"], groups=clusters))

train = df.iloc[train_idx].copy()
test = df.iloc[test_idx].copy()

# ========== 4) Model ==========
pre = ColumnTransformer(
    transformers=[
        ("seq", TfidfVectorizer(analyzer="char", ngram_range=NGRAM), "seq"),
        ("num", Pipeline([("sc", StandardScaler())]), ["len", "gc", "mfe"]),
    ],
    remainder="drop",
)

model = Pipeline([("pre", pre), ("ridge", Ridge(alpha=ALPHA))])
model.fit(train, train["y"])
pred_test = model.predict(test)

rmse = np.sqrt(mean_squared_error(test["y"], pred_test))
r2 = r2_score(test["y"], pred_test)

print(f"[GLOBAL+RNAfold] n_train={len(train)} n_test={len(test)} clusters={k}")
print(f"RMSE={rmse:.4f}  R2={r2:.4f}")

# ========== 5) Save prediction ==========
df["pred_y"] = model.predict(df)
df.sort_values("pred_y", ascending=False).to_csv("ranked_global_rnafold.csv", index=False)
print("Saved ranked_global_rnafold.csv")

# ========== 6) Scatter plot (test only) ==========
plt.figure()
plt.scatter(test["y"], pred_test)
mn = min(test["y"].min(), pred_test.min())
mx = max(test["y"].max(), pred_test.max())
plt.plot([mn, mx], [mn, mx], linestyle="--")
plt.xlabel("True y")
plt.ylabel("Predicted y")
plt.title("Scatter plot - GLOBAL model (test set)")
plt.savefig("scatter_global_test.png", dpi=200, bbox_inches="tight")
plt.show()