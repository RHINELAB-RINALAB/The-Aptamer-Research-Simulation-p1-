import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # thư mục khóa luận

INP = ROOT / "outputs" / "design" / "mutants_ranked.csv"
OUT_CSV = ROOT / "outputs" / "design" / "candidates_final_from_mutants.csv"
OUT_FASTA = ROOT / "outputs" / "design" / "candidates_final_from_mutants.fasta"

MAX_PER_SEED = 3
TOPK = 10
ONLY_IMPROVED = True


def main():
    if not INP.exists():
        raise SystemExit(f"Không thấy input: {INP} (hãy chạy step_design.py trước)")

    df = pd.read_csv(INP)
    df.columns = df.columns.str.strip()

    # ép numeric cho chắc
    for col in ["pred_y", "delta_pred_y", "pred_Kd_nM", "seed_rank", "pos"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["seed_rank", "pred_y", "seq"]).copy()

    if ONLY_IMPROVED and "delta_pred_y" in df.columns:
        df = df[df["delta_pred_y"] > 0].copy()

    df = df.sort_values("pred_y", ascending=False)

    picked = []
    seed_count = {}

    for _, r in df.iterrows():
        seed = int(r["seed_rank"])
        seed_count.setdefault(seed, 0)
        if seed_count[seed] >= MAX_PER_SEED:
            continue
        picked.append(r)
        seed_count[seed] += 1
        if len(picked) >= TOPK:
            break

    out = pd.DataFrame(picked)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False)
    print("Saved:", OUT_CSV, "rows=", len(out))
    print("Per-seed counts:", seed_count)

    # FASTA
    with open(OUT_FASTA, "w", encoding="utf-8") as f:
        for i, r in out.reset_index(drop=True).iterrows():
            predKd = float(r["pred_Kd_nM"]) if "pred_Kd_nM" in out.columns else float("nan")
            header = (
                f">cand{i+1} seed_rank={int(r['seed_rank'])} pos={int(r['pos'])} "
                f"{r['from']}>{r['to']} predKd_nM={predKd:.3f}"
            )
            f.write(header + "\n")
            f.write(str(r["seq"]).strip() + "\n")

    print("Saved:", OUT_FASTA)


if __name__ == "__main__":
    main()