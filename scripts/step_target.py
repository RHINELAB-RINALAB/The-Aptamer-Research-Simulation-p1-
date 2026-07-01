import re
import subprocess
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score

# ================== CONFIG ==================

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name.lower() == "scripts" else SCRIPT_DIR

CSV_URL = "https://docs.google.com/spreadsheets/d/1Qf31SPcNKxhJ8e9TlmBsPlm-5XmoJc_mGL6AVN2FU2g/gviz/tq?tqx=out:csv&gid=1400943519"

TARGET_QUERY = "thrombin"
DISTRO = "Ubuntu"
KMAX = 40
TIMEOUT = 20

TARGET_OUT_DIR = ROOT / "outputs" / "target"
FIGURE_OUT_DIR = ROOT / "outputs" / "figures"

TARGET_OUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_OUT_DIR.mkdir(parents=True, exist_ok=True)
# ===========================================


def find_col(cols, keywords):
    """Tự tìm cột theo keyword để khỏi sai tên cột."""
    cols_norm = [str(c).strip().lower() for c in cols]
    for kw in keywords:
        kw = kw.lower()
        for i, c in enumerate(cols_norm):
            if kw in c:
                return cols[i]
    return None



def create_figure_2_1():
    """
    Đọc database.csv, tính Kd trung bình theo Target và lưu Hình 2.1.
    """
    database_candidates = [
        ROOT / "database.csv",
        ROOT / "data" / "database.csv",
    ]
    database_path = next(
        (path for path in database_candidates if path.exists()),
        None,
    )

    if database_path is None:
        raise FileNotFoundError(
            "Không tìm thấy database.csv. Hãy đặt file tại một trong hai vị trí:\n"
            f"  - {ROOT / 'database.csv'}\n"
            f"  - {ROOT / 'data' / 'database.csv'}"
        )

    database = pd.read_csv(database_path)
    database.columns = database.columns.map(lambda value: str(value).strip())

    target_column = find_col(database.columns, ["target"])
    kd_column = find_col(
        database.columns,
        ["kd (nm)", "kd_nm", "kd nm", "kd"],
    )

    if target_column is None or kd_column is None:
        raise ValueError(
            "database.csv phải có cột Target và Kd (nM). "
            f"Các cột hiện có: {list(database.columns)}"
        )

    database[target_column] = (
        database[target_column].astype(str).str.strip()
    )
    database[kd_column] = database[kd_column].apply(parse_number)

    database = database.replace([np.inf, -np.inf], np.nan)
    database = database.dropna(
        subset=[target_column, kd_column]
    ).copy()
    database = database[database[kd_column] > 0].copy()

    if database.empty:
        raise ValueError(
            "Không còn dữ liệu Target/Kd hợp lệ để tạo Hình 2.1."
        )

    summary = (
        database.groupby(target_column, as_index=False)[kd_column]
        .mean()
        .rename(
            columns={
                target_column: "Target",
                kd_column: "Kd trung bình (nM)",
            }
        )
    )

   
    preferred_order = [
        "Dengue NS1",
        "Influenza HA",
        "SARS-CoV-2 N protein",
        "Salmonella OmpD",
        "Zika NS1",
    ]
    order_map = {
        target: index
        for index, target in enumerate(preferred_order)
    }
    summary["_order"] = (
        summary["Target"].map(order_map).fillna(len(order_map))
    )
    summary = (
        summary.sort_values(["_order", "Target"])
        .drop(columns="_order")
        .reset_index(drop=True)
    )

    summary_path = (
        FIGURE_OUT_DIR
        / "kd_trung_binh_theo_target.csv"
    )
    figure_path = (
        FIGURE_OUT_DIR
        / "kd_trung_binh_theo_target.png"
    )

    summary.to_csv(
        summary_path,
        index=False,
        encoding="utf-8-sig",
    )

    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars = ax.bar(
        summary["Target"],
        summary["Kd trung bình (nM)"],
    )

    ax.set_title("Kd trung bình theo target trong database.csv")
    ax.set_xlabel("Target")
    ax.set_ylabel("Kd trung bình (nM)")
    ax.tick_params(axis="x", rotation=20)

    for bar, value in zip(
        bars,
        summary["Kd trung bình (nM)"],
    ):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.1f}",
            ha="center",
            va="bottom",
        )

    fig.tight_layout()
    fig.savefig(
        figure_path,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    print("[Hình 2.1] Đã tạo thành công")
    print("  Ảnh:", figure_path)
    print("  Bảng:", summary_path)
    print(summary.to_string(index=False))



def clean_seq(s: str) -> str:
    """Giữ lại A/C/G/T/U, bỏ 5', dấu cách..., convert T->U cho RNAfold."""
    s = str(s).upper()
    s = re.sub(r"[^ACGTU]", "", s)
    s = s.replace("T", "U")
    return s


def parse_number(x) -> float:
    """Lấy số đầu tiên trong chuỗi, xử lý dấu phẩy."""
    s = str(x).strip().replace(",", ".")
    m = re.search(r"(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)", s)
    return float(m.group(1)) if m else np.nan


def kd_to_y(kd_nM: float) -> float:
    """
    y = -log10(Kd in M).
    Kd(M) = Kd(nM) * 1e-9 => -log10(Kd(M)) = 9 - log10(Kd(nM))
    """
    return 9.0 - np.log10(kd_nM)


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
    # bắt số ở cuối dòng: ".... ( -3.40)"
    m = re.search(r"\(\s*(-?\d+(?:\.\d+)?)\s*\)\s*$", last)
    return float(m.group(1)) if m else float("nan")


# ========== 0) Tạo Hình 2.1 từ database.csv ==========
create_figure_2_1()

# ========== 1) Load ==========
# engine giúp chịu lỗi delimiter tốt hơn
df0 = pd.read_csv(CSV_URL, engine="python")
df0.columns = df0.columns.map(lambda x: str(x).strip())

print("Loaded shape:", df0.shape)
print("Columns:", list(df0.columns)[:30])

# Tự bắt cột 
col_target = find_col(df0.columns, ["target"])
col_seq = find_col(df0.columns, ["aptamer sequence", "sequence"])
col_kd = find_col(df0.columns, ["kd (nm)", "kd_nM", "kd"])

print("Detected:")
print("  target =", col_target)
print("  seq    =", col_seq)
print("  kd     =", col_kd)

if col_target is None or col_seq is None or col_kd is None:
    raise SystemExit("Không tìm thấy cột Target/Sequence/Kd. Hãy chụp hàng header (row 1) gửi mình để map lại.")

df = df0[[col_target, col_seq, col_kd]].copy()
df = df.rename(columns={col_target: "target", col_seq: "seq_raw", col_kd: "kd_raw"})

# ========== 2) Filter target ==========
df["target"] = df["target"].astype(str)
df = df[df["target"].str.contains(TARGET_QUERY, case=False, na=False)].copy()
print("After target filter:", df.shape)
print("Top target values:\n", df["target"].value_counts().head(10))

# ========== 3) Clean seq + Kd -> y ==========
df["seq"] = df["seq_raw"].apply(clean_seq)
df["kd_nM"] = df["kd_raw"].apply(parse_number)

df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=["seq", "kd_nM"]).copy()
df = df[df["kd_nM"] > 0].copy()

df["y"] = kd_to_y(df["kd_nM"].astype(float))
df = df.dropna(subset=["y"]).copy()
print("After kd/y clean:", df.shape)

# ========== 4) Features len/gc/mfe ==========
df["len"] = df["seq"].str.len()
df["gc"] = df["seq"].apply(gc_content)

uniq = df["seq"].unique()
mfe_map = {}
print(f"RNAfold on {len(uniq)} unique sequences...")
for i, s in enumerate(uniq, 1):
    mfe_map[s] = run_rnafold_mfe(s, distro=DISTRO)
    if i % 50 == 0:
        print(f"  done {i}/{len(uniq)}")

df["mfe"] = df["seq"].map(mfe_map)
print("MFE NaN:", pd.isna(df["mfe"]).sum(), "/", len(df))

df = df.dropna(subset=["mfe", "gc", "len", "y"]).copy()
print("After dropna mfe/gc/len/y:", df.shape)

if len(df) < 12:
    raise SystemExit("Data target còn quá ít (<12).")

# ========== 5) Cluster split ==========
vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 6))
Xseq = vec.fit_transform(df["seq"].str.replace("U", "T", regex=False))

n = Xseq.shape[0]
k = min(KMAX, max(2, n // 10))
k = min(k, n)
print("n_samples =", n, "-> k =", k)

clusters = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(Xseq)

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(df, df["y"], groups=clusters))
train = df.iloc[train_idx].copy()
test = df.iloc[test_idx].copy()

# ========== 6) Model ==========
pre = ColumnTransformer(
    transformers=[
        ("seq", TfidfVectorizer(analyzer="char", ngram_range=(3, 6)), "seq"),
        ("num", Pipeline([("sc", StandardScaler())]), ["len", "gc", "mfe"]),
    ],
    remainder="drop",
)

model = Pipeline([("pre", pre), ("ridge", Ridge(alpha=1.0))])
model.fit(train, train["y"])
pred = model.predict(test)

rmse = np.sqrt(mean_squared_error(test["y"], pred))
r2 = r2_score(test["y"], pred)

print(f"[TARGET={TARGET_QUERY}] n_train={len(train)} n_test={len(test)} clusters={k}")
print(f"RMSE={rmse:.4f}  R2={r2:.4f}")


plt.figure(figsize=(6,6))
plt.scatter(test["y"], pred)
plt.xlabel("True y")
plt.ylabel("Predicted y")
plt.title(f"Scatter plot - {TARGET_QUERY}")
plt.plot([test["y"].min(), test["y"].max()],
         [test["y"].min(), test["y"].max()],
         linestyle="--")  # đường y=x
plt.tight_layout()
scatter_path = TARGET_OUT_DIR / "scatter_thrombin_test.png"
plt.savefig(scatter_path, dpi=300, bbox_inches="tight")
plt.close()
print("Saved", scatter_path)

# ========== 7) Save ranking ==========
df["pred_y"] = model.predict(df)
df["pred_Kd_nM"] = 1e9 * (10 ** (-df["pred_y"]))  # đổi sang Kd nM 

out_csv = TARGET_OUT_DIR / "ranked_thrombin_aptamers.csv"
df.to_csv(out_csv, index=False)
print("Saved", out_csv)