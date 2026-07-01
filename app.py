import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

# ===================== CONFIG =====================
ROOT = Path(__file__).resolve().parent
RUN_ALL = ROOT / "run_all.py"

# Outputs bạn đã có từ pipeline
TARGET_RANKED = ROOT / "outputs" / "target" / "ranked_thrombin_aptamers.csv"
GLOBAL_RANKED = ROOT / "outputs" / "global" / "ranked_global_rnafold.csv"
CACHE_DIR = ROOT / "outputs" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
MFE_CACHE_PATH = CACHE_DIR / "mfe_cache.csv"

DISTRO_DEFAULT = "Ubuntu"
TIMEOUT_DEFAULT = 20
NGRAM_DEFAULT = (3, 6)
ALPHA_DEFAULT = 1.0
# ==================================================


# ---------- Utilities ----------
def clean_seq(s: str) -> str:
    s = str(s).upper().strip()
    s = re.sub(r"[^ACGTU]", "", s)
    return s.replace("T", "U")


def gc_content(seq: str) -> float:
    if not seq:
        return float("nan")
    seq = seq.upper()
    return (seq.count("G") + seq.count("C")) / len(seq)


def load_mfe_cache() -> dict:
    if not MFE_CACHE_PATH.exists():
        return {}
    df = pd.read_csv(MFE_CACHE_PATH)
    if "seq" not in df.columns or "mfe" not in df.columns:
        return {}
    return dict(zip(df["seq"].astype(str), df["mfe"].astype(float)))


def save_mfe_cache(cache: dict):
    df = pd.DataFrame({"seq": list(cache.keys()), "mfe": list(cache.values())})
    df.to_csv(MFE_CACHE_PATH, index=False)


def run_rnafold_mfe(seq_u: str, distro: str, timeout_s: int) -> float:
    """Call RNAfold (ViennaRNA) inside WSL and parse MFE."""
    cmd = f'printf "{seq_u}\\n" | RNAfold --noPS'
    try:
        out = subprocess.check_output(
            ["wsl", "-d", distro, "-u", "root", "bash", "-lc", cmd],
            text=True,
            timeout=timeout_s,
        )
    except Exception:
        return float("nan")

    lines = out.strip().splitlines()
    if not lines:
        return float("nan")
    last = lines[-1]
    m = re.search(r"\(\s*(-?\d+(?:\.\d+)?)\s*\)\s*$", last)
    return float(m.group(1)) if m else float("nan")


def build_model(df_train: pd.DataFrame, ngram=(3, 6), alpha=1.0) -> Pipeline:
    """Train TFIDF(seq)+numeric(len,gc,mfe)->Ridge on df_train (must have seq,len,gc,mfe,y)."""
    pre = ColumnTransformer(
        transformers=[
            ("seq", TfidfVectorizer(analyzer="char", ngram_range=ngram), "seq"),
            ("num", Pipeline([("sc", StandardScaler())]), ["len", "gc", "mfe"]),
        ],
        remainder="drop",
    )
    model = Pipeline([("pre", pre), ("ridge", Ridge(alpha=alpha))])
    model.fit(df_train, df_train["y"])
    return model


def ensure_cols(df: pd.DataFrame, needed: list[str], name="data"):
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"{name} missing columns: {missing}. Has: {list(df.columns)}")


def kd_from_y(pred_y: np.ndarray) -> np.ndarray:
    # y = -log10(Kd_M) => Kd_nM = 1e9 * 10^{-y}
    return 1e9 * (10 ** (-pred_y))


# ---------- UI ----------
st.set_page_config(page_title="Aptamer ML Pipeline", layout="wide")
st.title("Aptamer ML Pipeline (Scoring → Mutation Scan → Shortlist) 🧬")

st.caption(
    "Có thể nhập thêm sequence để dự đoán (có RNAfold MFE qua WSL)."
)

with st.sidebar:
    st.header("Cấu hình")
    distro = st.text_input("WSL distro", DISTRO_DEFAULT)
    timeout_s = st.number_input("RNAfold timeout (s)", min_value=5, max_value=120, value=TIMEOUT_DEFAULT, step=5)
    ngram_min = st.number_input("n-gram min", min_value=1, max_value=10, value=NGRAM_DEFAULT[0], step=1)
    ngram_max = st.number_input("n-gram max", min_value=1, max_value=10, value=NGRAM_DEFAULT[1], step=1)
    alpha = st.number_input("Ridge alpha", min_value=0.0, max_value=100.0, value=float(ALPHA_DEFAULT), step=0.5)
    mode = st.selectbox("Model nguồn", ["Target-specific (thrombin)", "Global"], index=0)

    st.divider()
    st.subheader("Pipeline")
    if st.button("▶ Run pipeline (run_all.py)"):
        if not RUN_ALL.exists():
            st.error(f"Không thấy {RUN_ALL}")
        else:
            st.info("Đang chạy pipeline... (có thể mất thời gian do RNAfold)")
            try:
                out = subprocess.check_output(
                    ["python", str(RUN_ALL)],
                    cwd=str(ROOT),
                    text=True,
                    stderr=subprocess.STDOUT
                )
                st.success("Xong!")
                st.code(out)
            except subprocess.CalledProcessError as e:
                st.error("Pipeline lỗi.")
                st.code(e.output)

col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.subheader("1) Nạp dữ liệu train (từ outputs/)")
    if mode.startswith("Target"):
        src_path = TARGET_RANKED
        st.write("Dùng:", str(src_path))
    else:
        src_path = GLOBAL_RANKED
        st.write("Dùng:", str(src_path))

    if not src_path.exists():
        st.warning("Chưa thấy file output. Hãy chạy pipeline trước (run_all.py).")
        df_train = None
    else:
        df_train = pd.read_csv(src_path)
        df_train.columns = df_train.columns.str.strip()

        # chuẩn hoá cột
        if "Seq_clean" in df_train.columns and "seq" not in df_train.columns:
            df_train = df_train.rename(columns={"Seq_clean": "seq"})
        if "pred_y" in df_train.columns and "y" not in df_train.columns:
            # global ranked có thể không còn y; nếu không có y thì không train được
            df_train = df_train.rename(columns={"pred_y": "y"})

        st.write("Shape:", df_train.shape)
        st.dataframe(df_train.head(20), use_container_width=True)

with col2:
    st.subheader("2) Train model (nhanh)")
    if df_train is None:
        st.info("Chưa có dữ liệu train.")
        model_obj = None
    else:
        # cần có y/seq/len/gc/mfe để train
        try:
            ensure_cols(df_train, ["seq", "len", "gc", "mfe"], name="train df")
            if "y" not in df_train.columns:
                st.warning(
                    "File này không có cột y nên không train được. "
                    "Hãy dùng file có y (thường là outputs/target/ranked_thrombin_aptamers.csv "
                    "hoặc chỉnh step_global để lưu y)."
                )
                model_obj = None
            else:
                df_train["seq"] = df_train["seq"].astype(str).apply(clean_seq)
                df_train = df_train.dropna(subset=["seq", "y", "len", "gc", "mfe"]).copy()
                ngram = (int(ngram_min), int(ngram_max))
                model_obj = build_model(df_train, ngram=ngram, alpha=float(alpha))
                st.success("Model trained ✅")
        except Exception as ex:
            st.error(str(ex))
            model_obj = None

st.divider()
st.subheader("3) Dự đoán cho sequence mới (nhập thêm aptamer)")

left, right = st.columns([1, 1], gap="large")

with left:
    st.write("Nhập mỗi sequence 1 dòng (RNA U hoặc DNA T đều được, app sẽ đổi T→U).")
    user_text = st.text_area(
        "Sequences",
        height=220,
        placeholder="VD:\nCAGUCCGUGGUAGGGCAGGUUGGGGUGACUUCGUGGAA\nGGGAAAUCC\n..."
    )
    uploaded = st.file_uploader("Hoặc upload CSV có cột seq/sequence", type=["csv"])

with right:
    st.write("Tùy chọn")
    only_unique = st.checkbox("Chỉ giữ unique sequences", value=True)
    run_mfe = st.checkbox("Tính MFE (RNAfold) cho sequences mới", value=True)
    show_raw = st.checkbox("Hiện bảng raw", value=False)

    if st.button("🔮 Predict"):
        if model_obj is None:
            st.error("Chưa train được model (thiếu dữ liệu train hoặc thiếu cột y).")
        else:
            # Collect sequences
            seqs = []
            if user_text.strip():
                seqs += [line.strip() for line in user_text.splitlines() if line.strip()]
            if uploaded is not None:
                df_up = pd.read_csv(uploaded)
                df_up.columns = df_up.columns.str.strip()
                col = None
                for c in df_up.columns:
                    if c.lower() in ["seq", "sequence", "aptamer sequence", "seq_clean"]:
                        col = c
                        break
                if col is None:
                    st.error(f"Không thấy cột seq/sequence trong file upload. Columns: {list(df_up.columns)}")
                else:
                    seqs += df_up[col].astype(str).tolist()

            seqs = [clean_seq(s) for s in seqs]
            seqs = [s for s in seqs if len(s) > 0]
            if only_unique:
                seqs = list(dict.fromkeys(seqs))

            if len(seqs) == 0:
                st.warning("Chưa có sequence hợp lệ.")
            else:
                mfe_cache = load_mfe_cache()

                rows = []
                progress = st.progress(0)
                for i, s in enumerate(seqs, 1):
                    mfe = mfe_cache.get(s, float("nan"))
                    if run_mfe and (np.isnan(mfe)):
                        mfe = run_rnafold_mfe(s, distro=distro, timeout_s=int(timeout_s))
                        mfe_cache[s] = mfe

                    rows.append({
                        "seq": s,
                        "len": len(s),
                        "gc": gc_content(s),
                        "mfe": mfe,
                    })
                    progress.progress(i / len(seqs))

                save_mfe_cache(mfe_cache)

                df_new = pd.DataFrame(rows)
                # Nếu không tính MFE thì model vẫn cần mfe -> sẽ NaN, nên drop
                df_new = df_new.dropna(subset=["len", "gc", "mfe"]).copy()

                if len(df_new) == 0:
                    st.error("Tất cả MFE bị NaN. Kiểm tra WSL/RNAfold distro hoặc sequence input.")
                else:
                    pred_y = model_obj.predict(df_new)
                    df_new["pred_y"] = pred_y
                    df_new["pred_Kd_nM"] = kd_from_y(pred_y)
                    df_new = df_new.sort_values("pred_y", ascending=False)

                    st.success(f"Xong! Predicted {len(df_new)} sequences.")
                    st.dataframe(df_new, use_container_width=True)

                    # Download
                    out_csv = df_new.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "⬇ Download predictions CSV",
                        data=out_csv,
                        file_name="predicted_new_aptamers.csv",
                        mime="text/csv"
                    )

                    if show_raw:
                        st.write("MFE cache path:", str(MFE_CACHE_PATH))
                        st.write("Preview cache:", pd.read_csv(MFE_CACHE_PATH).head(10))