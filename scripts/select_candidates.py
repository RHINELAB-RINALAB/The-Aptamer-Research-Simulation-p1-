import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # thư mục khóa luận

INP = ROOT / "outputs" / "design" / "mutants_ranked.csv"
OUT = ROOT / "outputs" / "design" / "candidates_top.csv"

TOP_GLOBAL = 20
TOP_PER_SEED = 10
ONLY_IMPROVED = True

def main():
    if not INP.exists():
        raise SystemExit(f"Missing input: {INP}")

    df = pd.read_csv(INP)
    df.columns = df.columns.str.strip()

    # chỉ lấy mutant cải thiện
    if ONLY_IMPROVED and "delta_pred_y" in df.columns:
        df = df[df["delta_pred_y"] > 0].copy()

    # sort theo pred_y (cao tốt hơn)
    df = df.sort_values("pred_y", ascending=False)

    # bỏ trùng sequence mutant
    df = df.drop_duplicates(subset=["seq"])

    top_global = df.head(TOP_GLOBAL)

    top_per_seed = (
        df.sort_values(["seed_rank", "pred_y"], ascending=[True, False])
          .groupby("seed_rank", as_index=False)
          .head(TOP_PER_SEED)
    )

    cand = pd.concat([top_global, top_per_seed], ignore_index=True).drop_duplicates(subset=["seq"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    cand.to_csv(OUT, index=False)

    print("Saved:", OUT, "rows=", len(cand))

if __name__ == "__main__":
    main()