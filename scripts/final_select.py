import re
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parents[1]  # thư mục khóa luận

IN_CSV = ROOT / "outputs" / "design" / "candidates_top.csv"
OUT_CSV = ROOT / "outputs" / "design" / "candidates_final.csv"
OUT_FASTA = ROOT / "outputs" / "design" / "candidates_final.fasta"

FINAL_N = 12
NGRAM = (3, 6)
K_DIVERSITY = 8

def norm_seq(s: str) -> str:
    s = str(s).upper().strip()
    s = re.sub(r"[^ACGTU]", "", s)
    s = s.replace("T", "U")
    return s

def pick_col(df, candidates):
    cols = {c.strip().lower(): c for c in df.columns}
    for k in candidates:
        if k.lower() in cols:
            return cols[k.lower()]
    return None

def main():
    if not IN_CSV.exists():
        raise SystemExit(f"Không thấy {IN_CSV}. Hãy chạy select_candidates trước.")

    df = pd.read_csv(IN_CSV)
    df.columns = df.columns.str.strip()

    col_seq = pick_col(df, ["seq", "sequence", "aptamer sequence", "seq_clean"])
    col_predy = pick_col(df, ["pred_y", "pred y", "pred"])

    if col_seq is None or col_predy is None:
        raise SystemExit(f"Thiếu cột seq/pred_y. Columns hiện có: {list(df.columns)}")

    df = df.copy()
    df["seq"] = df[col_seq].apply(norm_seq)
    df["pred_y"] = pd.to_numeric(df[col_predy], errors="coerce")
    df = df.dropna(subset=["seq", "pred_y"]).copy()
    df = df[df["seq"].str.len() > 0].copy()

    # nếu chưa có pred_Kd_nM thì tính
    if "pred_Kd_nM" not in df.columns:
        df["pred_Kd_nM"] = 1e9 * (10 ** (-df["pred_y"]))

    # bổ sung len/gc nếu thiếu
    if "len" not in df.columns:
        df["len"] = df["seq"].str.len()
    if "gc" not in df.columns:
        df["gc"] = df["seq"].apply(lambda s: (s.count("G")+s.count("C"))/len(s))

    # lọc nhẹ
    df = df[(df["len"] >= 15) & (df["len"] <= 80)].copy()
    df = df[(df["gc"] >= 0.25) & (df["gc"] <= 0.75)].copy()

    # diversity bằng clustering ngram
    X = TfidfVectorizer(analyzer="char", ngram_range=NGRAM).fit_transform(
        df["seq"].str.replace("U", "T", regex=False)
    )

    k = min(K_DIVERSITY, len(df))
    if k < 2:
        final = df.sort_values("pred_y", ascending=False).head(FINAL_N).copy()
    else:
        labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X)
        df["cluster"] = labels

        reps = (
            df.sort_values("pred_y", ascending=False)
              .groupby("cluster", as_index=False)
              .head(1)
        )

        if len(reps) < FINAL_N:
            remaining = df.sort_values("pred_y", ascending=False)
            remaining = remaining[~remaining["seq"].isin(reps["seq"])]
            reps = pd.concat([reps, remaining.head(FINAL_N - len(reps))], ignore_index=True)

        final = reps.sort_values("pred_y", ascending=False).head(FINAL_N).copy()

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    final.to_csv(OUT_CSV, index=False)

    with open(OUT_FASTA, "w", encoding="utf-8") as f:
        for i, r in enumerate(final.itertuples(index=False), 1):
            f.write(f">cand_{i}_predKd_nM={getattr(r,'pred_Kd_nM',np.nan)}\n")
            f.write(f"{getattr(r,'seq')}\n")

    print(f"Saved: {OUT_CSV} (rows={len(final)})")
    print(f"Saved: {OUT_FASTA}")

if __name__ == "__main__":
    main()