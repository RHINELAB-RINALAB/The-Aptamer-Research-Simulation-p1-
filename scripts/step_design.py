import re
import subprocess
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

# ================== CONFIG ==================
ROOT = Path(__file__).resolve().parents[1]  # thư mục "khóa luận"

INPUT_RANKED = ROOT / "outputs" / "target" / "ranked_thrombin_aptamers.csv"
OUT_MUT = ROOT / "outputs" / "design" / "mutants_ranked.csv"

TOP_N_SEEDS = 3
DISTRO = "Ubuntu"
TIMEOUT = 20
NGRAM = (3, 6)
ALPHA = 1.0
MAX_MUTANTS_PER_SEED = None  # None = tạo hết single mutants
# ===========================================


def gc_content(seq: str) -> float:
    seq = seq.upper()
    return (seq.count("G") + seq.count("C")) / len(seq) if len(seq) else float("nan")


def run_rnafold_mfe(seq_u: str, distro: str = DISTRO) -> float:
    """Run RNAfold inside WSL and return MFE (kcal/mol). seq_u must be RNA (A/C/G/U)."""
    cmd = f'printf "{seq_u}\\n" | RNAfold --noPS'
    try:
        out = subprocess.check_output(
            ["wsl", "-d", distro, "-u", "root", "bash", "-lc", cmd],
            text=True,
            timeout=TIMEOUT,
        )
    except Exception:
        return float("nan")

    lines = out.strip().splitlines()
    if not lines:
        return float("nan")
    last = lines[-1]

    # match only numeric energy at end of line: ".... ( -3.40)"
    m = re.search(r"\(\s*(-?\d+(?:\.\d+)?)\s*\)\s*$", last)
    return float(m.group(1)) if m else float("nan")


def gen_single_mutants(seq: str):
    """Generate all single-point mutants for RNA seq (A/C/G/U)."""
    bases = ["A", "C", "G", "U"]
    seq = seq.upper()
    for i, b in enumerate(seq):
        if b not in bases:
            continue
        for nb in bases:
            if nb == b:
                continue
            mut = seq[:i] + nb + seq[i + 1 :]
            yield (i + 1, b, nb, mut)  # pos_1based, from, to, seq


def ensure_required_cols(df: pd.DataFrame):
    need = {"seq", "y", "len", "gc", "mfe"}
    missing = need - set(df.columns)
    if missing:
        raise SystemExit(
            f"File {INPUT_RANKED} thiếu cột {missing}. "
            f"Columns hiện có: {list(df.columns)}"
        )


def train_scoring_model(df: pd.DataFrame) -> Pipeline:
    """Train TFIDF(seq)+numeric(len,gc,mfe) -> Ridge on full data for scoring mutants."""
    pre = ColumnTransformer(
        transformers=[
            ("seq", TfidfVectorizer(analyzer="char", ngram_range=NGRAM), "seq"),
            ("num", Pipeline([("sc", StandardScaler())]), ["len", "gc", "mfe"]),
        ],
        remainder="drop",
    )
    model = Pipeline([("pre", pre), ("ridge", Ridge(alpha=ALPHA))])
    model.fit(df, df["y"])
    return model


def main():
    if not INPUT_RANKED.exists():
        raise SystemExit(f"Không thấy file input: {INPUT_RANKED}")

    df = pd.read_csv(INPUT_RANKED)
    df.columns = df.columns.str.strip()
    ensure_required_cols(df)

    # Ensure RNA alphabet U
    df["seq"] = df["seq"].astype(str).str.upper().str.replace("T", "U", regex=False)

    # Train scoring model on full thrombin subset
    model = train_scoring_model(df)

    # Pick TOP seeds
    if "pred_y" in df.columns:
        seeds_df = df.sort_values("pred_y", ascending=False).head(TOP_N_SEEDS).copy()
    else:
        seeds_df = df.sort_values("y", ascending=False).head(TOP_N_SEEDS).copy()

    seeds = seeds_df["seq"].tolist()

    # quick RNAfold sanity check
    test_mfe = run_rnafold_mfe("GGGAAAUCC")
    if np.isnan(test_mfe):
        raise SystemExit(
            "RNAfold call failed (MFE=NaN). "
            "Hãy kiểm tra: wsl -d Ubuntu -u root -- RNAfold --version"
        )

    rows = []
    mfe_cache = {}

    for seed_rank, seed in enumerate(seeds, 1):
        # compute seed mfe (cache) and seed_pred_y
        if seed not in mfe_cache:
            mfe_cache[seed] = run_rnafold_mfe(seed)

        seed_feat = pd.DataFrame([{
            "seq": seed,
            "len": len(seed),
            "gc": gc_content(seed),
            "mfe": mfe_cache[seed],
            "y": float(seeds_df.iloc[seed_rank - 1]["y"]),
        }])

        seed_pred_y = float(model.predict(seed_feat)[0])

        count = 0
        for pos, frm, to, mut in gen_single_mutants(seed):
            count += 1
            if MAX_MUTANTS_PER_SEED is not None and count > MAX_MUTANTS_PER_SEED:
                break

            if mut not in mfe_cache:
                mfe_cache[mut] = run_rnafold_mfe(mut)

            mfe = mfe_cache[mut]
            if np.isnan(mfe):
                continue

            rows.append({
                "seed_rank": seed_rank,
                "seed_seq": seed,
                "seed_pred_y": seed_pred_y,
                "pos": pos,
                "from": frm,
                "to": to,
                "seq": mut,
                "len": len(mut),
                "gc": gc_content(mut),
                "mfe": mfe,
            })

    mut_df = pd.DataFrame(rows)
    if len(mut_df) == 0:
        raise SystemExit("Không tạo được mutant nào (RNAfold fail hoặc seed rỗng).")

    # Predict scores for mutants
    mut_df["pred_y"] = model.predict(mut_df)
    mut_df["delta_pred_y"] = mut_df["pred_y"] - mut_df["seed_pred_y"]
    mut_df["pred_Kd_nM"] = 1e9 * (10 ** (-mut_df["pred_y"]))

    # Save
    OUT_MUT.parent.mkdir(parents=True, exist_ok=True)
    mut_df = mut_df.sort_values(["seed_rank", "pred_y"], ascending=[True, False])
    mut_df.to_csv(OUT_MUT, index=False)
    print("Saved", OUT_MUT)

    # Print top 5 mutants per seed
    print("\nTop mutants per seed (first 5 each):")
    for sr in range(1, TOP_N_SEEDS + 1):
        topk = mut_df[mut_df["seed_rank"] == sr].head(5)
        print(f"\nSeed #{sr}:")
        cols = ["pos", "from", "to", "delta_pred_y", "pred_y", "pred_Kd_nM"]
        print(topk[cols].to_string(index=False))


if __name__ == "__main__":
    main()