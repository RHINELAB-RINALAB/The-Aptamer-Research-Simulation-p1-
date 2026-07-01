from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Callable, Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ===================== PATHS =====================
ROOT = Path(__file__).resolve().parent

OUT_DIR = ROOT / "outputs" / "app_infectious_v3"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CACHE_DIR = ROOT / "outputs" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
MFE_CACHE_PATH = CACHE_DIR / "mfe_cache.csv"

DEFAULT_DB = ROOT / "data" / "infectious_aptamer_db.csv"
DEFAULT_DB.parent.mkdir(parents=True, exist_ok=True)
# ================================================


# ----------------- Constants -----------------
MIN_SEQUENCE_LENGTH = 4
MISSING_TEXT = {
    "",
    "nan",
    "none",
    "null",
    "na",
    "n/a",
    "not available",
    "not reported",
    "unknown",
    "-",
}


# ----------------- General helpers -----------------
def normalize_col_name(value: object) -> str:
    text = str(value).strip().lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def find_col(cols: Iterable[object], candidates: Iterable[str], allow_contains: bool = True):
    """Find a column with exact normalized matching first, then phrase matching."""
    cols = list(cols)
    normalized = [normalize_col_name(c) for c in cols]
    wanted = [normalize_col_name(c) for c in candidates]

    for candidate in wanted:
        for index, col in enumerate(normalized):
            if col == candidate:
                return cols[index]

    if allow_contains:
        for candidate in wanted:
            for index, col in enumerate(normalized):
                if candidate and candidate in col:
                    return cols[index]
    return None


def read_table(source) -> pd.DataFrame:
    """Read CSV, XLSX or XLS from a Streamlit upload or a filesystem path."""
    name = str(getattr(source, "name", source)).lower()

    if hasattr(source, "seek"):
        source.seek(0)

    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(source)

    attempts = [
        {"sep": None, "engine": "python", "encoding": "utf-8-sig"},
        {"sep": None, "engine": "python", "encoding": "utf-8"},
        {"sep": None, "engine": "python", "encoding": "latin-1"},
    ]
    last_error: Exception | None = None
    for kwargs in attempts:
        try:
            if hasattr(source, "seek"):
                source.seek(0)
            return pd.read_csv(source, **kwargs)
        except Exception as exc:  # Try the next common encoding.
            last_error = exc

    raise ValueError(f"Không đọc được file dữ liệu: {last_error}")


def clean_seq(value: object) -> str:
    """Clean a DNA/RNA sequence and normalize T to U.

    Missing cells are returned as an empty string instead of accidentally
    becoming a false sequence such as 'A' from the string 'nan'.
    """
    if value is None or pd.isna(value):
        return ""

    raw = str(value).strip()
    if raw.lower() in MISSING_TEXT:
        return ""

    raw = raw.upper()
    raw = raw.replace("5′", "").replace("3′", "")
    raw = raw.replace("5’", "").replace("3’", "")
    raw = raw.replace("5'", "").replace("3'", "")
    seq = re.sub(r"[^ACGTU]", "", raw).replace("T", "U")

    if len(seq) < MIN_SEQUENCE_LENGTH:
        return ""
    return seq


def clean_seq_for_display(value: object) -> str:
    """Clean a sequence while preserving whether the user entered T or U."""
    if value is None or pd.isna(value):
        return ""
    raw = str(value).strip()
    if raw.lower() in MISSING_TEXT:
        return ""
    raw = raw.upper()
    raw = raw.replace("5′", "").replace("3′", "")
    raw = raw.replace("5’", "").replace("3’", "")
    raw = raw.replace("5'", "").replace("3'", "")
    seq = re.sub(r"[^ACGTU]", "", raw)
    return seq if len(seq) >= MIN_SEQUENCE_LENGTH else ""


def gc_content(seq: str) -> float:
    if not seq:
        return float("nan")
    return (seq.count("G") + seq.count("C")) / len(seq)


def parse_number(value: object) -> float:
    if value is None or pd.isna(value):
        return float("nan")
    text = str(value).strip().replace(",", ".")
    match = re.search(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", text)
    return float(match.group(0)) if match else float("nan")


def y_from_kd_nm(kd_nm):
    kd_nm = np.asarray(kd_nm, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return 9.0 - np.log10(kd_nm)


def kd_nm_from_y(y):
    y = np.asarray(y, dtype=float)
    return np.power(10.0, 9.0 - y)


def ensure_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["seq"] = out["seq"].apply(clean_seq)
    out["len"] = out["seq"].str.len()
    out["gc"] = out["seq"].apply(gc_content)
    return out


def safe_mode(series: pd.Series) -> str | None:
    if series is None or len(series) == 0:
        return None
    values = series.dropna().astype(str)
    values = values[~values.str.lower().isin({"", "unknown", "nan", "none"})]
    if values.empty:
        return None
    mode = values.mode()
    return None if mode.empty else str(mode.iloc[0])


def validate_ngram_range(ngram_min: int, ngram_max: int) -> tuple[int, int]:
    ngram_min = int(ngram_min)
    ngram_max = int(ngram_max)
    if ngram_min > ngram_max:
        raise ValueError("n-gram min phải nhỏ hơn hoặc bằng n-gram max.")
    return ngram_min, ngram_max


# ----------------- RNAfold helpers -----------------
def load_mfe_cache() -> dict[str, tuple[str, float]]:
    if not MFE_CACHE_PATH.exists():
        return {}

    try:
        df = pd.read_csv(MFE_CACHE_PATH)
    except Exception:
        return {}

    if "seq" not in df.columns or "mfe" not in df.columns:
        return {}

    df["mfe"] = pd.to_numeric(df["mfe"], errors="coerce")
    df = df[df["mfe"].notna() & np.isfinite(df["mfe"])].copy()
    if "dot_bracket" not in df.columns:
        df["dot_bracket"] = ""

    return {
        str(row.seq): (str(row.dot_bracket) if pd.notna(row.dot_bracket) else "", float(row.mfe))
        for row in df.itertuples(index=False)
    }


def save_mfe_cache(cache: dict[str, tuple[str, float]]) -> None:
    rows = []
    for seq, (dot, mfe) in cache.items():
        if np.isfinite(mfe):
            rows.append({"seq": seq, "dot_bracket": dot, "mfe": float(mfe)})
    pd.DataFrame(rows, columns=["seq", "dot_bracket", "mfe"]).to_csv(
        MFE_CACHE_PATH, index=False
    )


def _rnafold_command(distro: str) -> list[str]:
    native = shutil.which("RNAfold")
    if native:
        return [native, "--noPS"]

    wsl = shutil.which("wsl") or shutil.which("wsl.exe")
    if wsl:
        if distro.strip():
            return [wsl, "-d", distro.strip(), "bash", "-lc", "RNAfold --noPS"]
        return [wsl, "bash", "-lc", "RNAfold --noPS"]

    raise FileNotFoundError(
        "Không tìm thấy RNAfold trong PATH và cũng không tìm thấy lệnh WSL."
    )


def run_rnafold(seq_u: str, distro: str = "Ubuntu", timeout_s: int = 20):
    """Run RNAfold natively or through WSL and return (dot_bracket, mfe)."""
    seq_u = clean_seq(seq_u)
    if not seq_u:
        return "", float("nan")

    try:
        result = subprocess.run(
            _rnafold_command(distro),
            input=seq_u + "\n",
            capture_output=True,
            text=True,
            timeout=int(timeout_s),
            check=True,
        )
    except Exception as exc:
        print(f"[RNAfold ERROR] seq={seq_u[:30]}... | {exc}")
        return "", float("nan")

    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if not lines:
        print(f"[RNAfold EMPTY OUTPUT] seq={seq_u[:30]}...")
        return "", float("nan")

    struct_line = lines[-1]
    dot = struct_line.split()[0] if struct_line.split() else ""
    match = re.search(r"\(\s*([-+]?\d+(?:\.\d+)?)\s*\)\s*$", struct_line)
    mfe = float(match.group(1)) if match else float("nan")

    if not np.isfinite(mfe):
        print(f"[RNAfold PARSE FAIL] seq={seq_u[:30]}... | output={struct_line}")
    return dot, mfe


def add_mfe(
    df: pd.DataFrame,
    distro: str = "Ubuntu",
    timeout_s: int = 20,
    progress_callback: Callable[[int, int], None] | None = None,
) -> pd.DataFrame:
    """Add MFE with a persistent cache. Failed values are not cached."""
    out = df.copy()
    cache = load_mfe_cache()
    unique_sequences = list(dict.fromkeys(out["seq"].astype(str).tolist()))
    results: dict[str, tuple[str, float]] = {}
    total = len(unique_sequences)

    for done, seq in enumerate(unique_sequences, start=1):
        cached = cache.get(seq)
        if cached is not None and np.isfinite(cached[1]):
            results[seq] = cached
        else:
            dot, mfe = run_rnafold(seq, distro=distro, timeout_s=timeout_s)
            results[seq] = (dot, mfe)
            if np.isfinite(mfe):
                cache[seq] = (dot, mfe)

        if progress_callback is not None:
            progress_callback(done, total)

    save_mfe_cache(cache)
    out["dot_bracket"] = out["seq"].map(lambda s: results.get(str(s), ("", np.nan))[0])
    out["mfe"] = out["seq"].map(lambda s: results.get(str(s), ("", np.nan))[1])
    return out


# ----------------- Model helpers -----------------
def build_preprocessor(feature_cols: list[str], ngram: tuple[int, int]) -> ColumnTransformer:
    transformers = [
        ("seq", TfidfVectorizer(analyzer="char", ngram_range=ngram), "seq")
    ]
    if feature_cols:
        transformers.append(
            (
                "num",
                Pipeline([("scaler", StandardScaler())]),
                feature_cols,
            )
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_regression_model(
    df_train: pd.DataFrame,
    feature_cols: list[str],
    ngram: tuple[int, int] = (3, 6),
    alpha: float = 1.0,
):
    model = Pipeline(
        [
            ("pre", build_preprocessor(feature_cols, ngram)),
            # lsqr avoids sparse-matrix incompatibilities seen with solver='auto'.
            ("ridge", Ridge(alpha=float(alpha), solver="lsqr")),
        ]
    )
    model.fit(df_train, df_train["y"])
    return model


def build_classifier_model(
    df_train: pd.DataFrame,
    label_col: str,
    feature_cols: list[str],
    ngram: tuple[int, int] = (3, 6),
):
    model = Pipeline(
        [
            ("pre", build_preprocessor(feature_cols, ngram)),
            (
                "logreg",
                LogisticRegression(
                    max_iter=4000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )
    model.fit(df_train, df_train[label_col].astype(str))
    return model


def prepare_classifier_frame(
    df: pd.DataFrame, label_col: str, min_samples_per_class: int = 2
) -> pd.DataFrame:
    out = df.dropna(subset=[label_col]).copy()
    out[label_col] = out[label_col].astype(str).str.strip()
    out = out[~out[label_col].str.lower().isin(MISSING_TEXT | {"unknown"})].copy()

    counts = out[label_col].value_counts()
    keep = counts[counts >= int(min_samples_per_class)].index
    out = out[out[label_col].isin(keep)].copy()
    return out


def apply_unknown_threshold(labels, probs, threshold: float):
    labels = np.asarray(labels, dtype=object)
    probs = np.asarray(probs, dtype=float)
    best_prob = probs.max(axis=1)
    output = np.where(best_prob >= float(threshold), labels, "Unknown")
    return output, best_prob


def build_similarity_reference(df_db: pd.DataFrame, ngram: tuple[int, int] = (3, 6)):
    if df_db.empty:
        raise ValueError("Database tham chiếu đang rỗng.")
    vec = TfidfVectorizer(analyzer="char", ngram_range=ngram)
    matrix = vec.fit_transform(df_db["seq"])
    return vec, matrix


def nearest_reference(
    input_df: pd.DataFrame,
    ref_df: pd.DataFrame,
    ref_vec,
    ref_matrix,
    top_k: int = 3,
):
    if input_df.empty or ref_df.empty:
        return pd.DataFrame()

    query_matrix = ref_vec.transform(input_df["seq"])
    similarities = cosine_similarity(query_matrix, ref_matrix)
    top_k = max(1, min(int(top_k), len(ref_df)))

    rows = []
    for query_index in range(similarities.shape[0]):
        best_indices = np.argsort(-similarities[query_index])[:top_k]
        for rank, ref_index in enumerate(best_indices, start=1):
            row = {
                "query_index": query_index,
                "match_rank": rank,
                "similarity": float(similarities[query_index, ref_index]),
                "ref_seq": ref_df.iloc[ref_index]["seq"],
            }
            for col in ["target", "disease", "kd_nM", "y"]:
                if col in ref_df.columns:
                    row[col] = ref_df.iloc[ref_index][col]
            rows.append(row)
    return pd.DataFrame(rows)


# ----------------- Sequence and report helpers -----------------
def collect_sequences(text: str, upload_file) -> list[str]:
    values: list[object] = []
    if text and text.strip():
        values.extend(line.strip() for line in text.splitlines() if line.strip())

    if upload_file is not None:
        uploaded = read_table(upload_file)
        uploaded.columns = [str(c).strip() for c in uploaded.columns]
        seq_col = find_col(
            uploaded.columns,
            ["seq", "sequence", "aptamer sequence", "seq clean"],
        )
        if seq_col is None:
            raise ValueError(
                "Không tìm thấy cột sequence trong file upload. "
                f"Các cột hiện có: {list(uploaded.columns)}"
            )
        values.extend(uploaded[seq_col].tolist())

    sequences = [clean_seq_for_display(value) for value in values]
    sequences = [seq for seq in sequences if seq]
    return list(dict.fromkeys(sequences))


def gen_single_mutants(seq: str):
    bases = ("A", "C", "G", "U")
    seq = clean_seq(seq)
    for index, old_base in enumerate(seq):
        for new_base in bases:
            if new_base == old_base:
                continue
            mutant = seq[:index] + new_base + seq[index + 1 :]
            yield index + 1, old_base, new_base, mutant


def shortlist_mutants(
    mut_df: pd.DataFrame, top_per_seed: int, prefer_disease: str | None = None
):
    df = mut_df.copy()
    if prefer_disease and "pred_disease" in df.columns:
        df["_disease_bonus"] = (
            df["pred_disease"].astype(str) == str(prefer_disease)
        ).astype(int)
        df = df.sort_values(
            ["seed_rank", "_disease_bonus", "pred_y"],
            ascending=[True, False, False],
        )
    else:
        df = df.sort_values(["seed_rank", "pred_y"], ascending=[True, False])

    final_df = (
        df.groupby("seed_rank", group_keys=False)
        .head(int(top_per_seed))
        .sort_values("pred_y", ascending=False)
        .reset_index(drop=True)
    )
    return final_df.drop(columns=["_disease_bonus"], errors="ignore")


def save_plot(fig, path: Path) -> None:
    fig.savefig(path, dpi=200, bbox_inches="tight")


def show_and_save_plot(fig, path: Path) -> None:
    # Save before handing the figure to Streamlit so clear_figure cannot blank it.
    save_plot(fig, path)
    st.pyplot(fig, clear_figure=False)
    plt.close(fig)


def _safe_filename(value: object, fallback: str = "plot") -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")
    return text[:80] or fallback


def sequence_base_counts(seq: str) -> dict[str, int]:
    seq = clean_seq_for_display(seq)
    return {base: seq.count(base) for base in ("A", "C", "G", "T", "U")}


def parse_dot_bracket_pairs(dot_bracket: str, max_len: int | None = None) -> list[tuple[int, int]]:
    """Parse standard and extended dot-bracket notation into zero-based pairs."""
    dot = str(dot_bracket or "").strip().split()[0] if str(dot_bracket or "").strip() else ""
    if max_len is not None:
        dot = dot[: int(max_len)]

    open_to_close = {"(": ")", "[": "]", "{": "}", "<": ">"}
    close_to_open = {close: open_ for open_, close in open_to_close.items()}
    stacks: dict[str, list[int]] = {symbol: [] for symbol in open_to_close}
    pairs: list[tuple[int, int]] = []

    for index, symbol in enumerate(dot):
        if symbol in open_to_close:
            stacks[symbol].append(index)
        elif symbol in close_to_open:
            opener = close_to_open[symbol]
            if stacks[opener]:
                left = stacks[opener].pop()
                pairs.append((left, index))

    return sorted(pairs)


def plot_sequence_map(seq: str, title: str = "Sơ đồ trình tự", bases_per_line: int = 60):
    """Draw the exact normalized sequence entered by the user, with positions."""
    seq = clean_seq_for_display(seq)
    if not seq:
        raise ValueError("Không có sequence hợp lệ để vẽ.")

    bases_per_line = max(10, int(bases_per_line))
    n_rows = int(np.ceil(len(seq) / bases_per_line))
    width = min(20.0, max(8.0, bases_per_line * 0.22))
    height = max(2.4, n_rows * 1.5 + 0.8)
    fig, ax = plt.subplots(figsize=(width, height))

    for row_index in range(n_rows):
        start = row_index * bases_per_line
        end = min(len(seq), start + bases_per_line)
        segment = seq[start:end]
        y = float(n_rows - row_index - 1)
        x = np.arange(1, len(segment) + 1, dtype=float)
        ax.plot(x, np.full_like(x, y), marker="o", linewidth=1)
        for local_index, base in enumerate(segment, start=1):
            ax.text(local_index, y + 0.16, base, ha="center", va="bottom", fontfamily="monospace")
        ax.text(0.15, y, str(start + 1), ha="right", va="center", fontsize=8)
        ax.text(len(segment) + 0.85, y, str(end), ha="left", va="center", fontsize=8)

    ax.set_title(f"{title} (n={len(seq)} nt)")
    ax.set_xlim(-1, bases_per_line + 2)
    ax.set_ylim(-0.55, n_rows - 0.1 + 0.75)
    ax.axis("off")
    fig.tight_layout()
    return fig


def plot_secondary_structure_arc(
    seq: str,
    dot_bracket: str,
    title: str = "Cấu trúc thứ cấp dự đoán",
):
    """Draw a sequence arc diagram directly from RNAfold dot-bracket output."""
    seq = clean_seq(seq)
    dot = str(dot_bracket or "").strip().split()[0] if str(dot_bracket or "").strip() else ""
    if not seq:
        raise ValueError("Không có sequence hợp lệ để vẽ cấu trúc.")
    if len(dot) != len(seq):
        raise ValueError(
            f"Dot-bracket dài {len(dot)} ký tự nhưng sequence dài {len(seq)} nt. "
            "Hãy tính lại RNAfold cho đúng sequence."
        )

    pairs = parse_dot_bracket_pairs(dot, max_len=len(seq))
    n = len(seq)
    max_span = max((right - left for left, right in pairs), default=2)
    fig_width = min(24.0, max(9.0, n * 0.20))
    fig_height = min(12.0, max(3.8, max_span * 0.07 + 2.5))
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    x = np.arange(1, n + 1, dtype=float)
    ax.plot(x, np.zeros(n), marker="o", linewidth=1)

    for left, right in pairs:
        radius = (right - left) / 2.0
        center = (left + right) / 2.0 + 1.0
        theta = np.linspace(0.0, np.pi, 100)
        arc_x = center + radius * np.cos(theta)
        arc_y = radius * np.sin(theta)
        ax.plot(arc_x, arc_y, linewidth=1)

    if n <= 100:
        for index, base in enumerate(seq, start=1):
            ax.text(index, -0.18, base, ha="center", va="top", fontfamily="monospace", fontsize=8)
    else:
        tick_step = max(5, int(np.ceil(n / 20)))
        ticks = np.arange(1, n + 1, tick_step)
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(int(value)) for value in ticks], fontsize=8)

    ax.set_title(f"{title} — {len(pairs)} cặp base")
    ax.set_xlim(0, n + 1)
    ax.set_ylim(-0.55, max(1.2, max_span / 2.0 + 0.75))
    ax.set_ylabel("Khoảng ghép cặp")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", left=False, labelleft=False)
    fig.tight_layout()
    return fig


def plot_nucleotide_composition(df: pd.DataFrame, label_prefix: str = "Aptamer"):
    if df is None or df.empty or "seq" not in df.columns:
        raise ValueError("Không có dữ liệu sequence để vẽ thành phần nucleotide.")

    counts = pd.DataFrame([sequence_base_counts(seq) for seq in df["seq"]])
    labels = [f"{label_prefix} {index + 1}" for index in range(len(counts))]
    fig, ax = plt.subplots(figsize=(max(8.0, len(counts) * 0.75), 4.8))
    bottom = np.zeros(len(counts), dtype=float)
    for base in ("A", "C", "G", "T", "U"):
        values = counts[base].to_numpy(dtype=float)
        ax.bar(labels, values, bottom=bottom, label=base)
        bottom += values
    ax.set_ylabel("Số nucleotide")
    ax.set_title("Thành phần nucleotide của dữ liệu đang chọn")
    ax.tick_params(axis="x", rotation=45)
    ax.legend(title="Base")
    fig.tight_layout()
    return fig


def plot_feature_relationship(df: pd.DataFrame):
    if df is None or df.empty:
        raise ValueError("Không có dữ liệu để vẽ mối liên hệ đặc trưng.")

    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    x = pd.to_numeric(df.get("gc"), errors="coerce")
    if "pred_Kd_nM" in df.columns:
        y = pd.to_numeric(df["pred_Kd_nM"], errors="coerce")
        ylabel = "Kd dự đoán (nM)"
        title = "GC content và Kd dự đoán"
    else:
        y = pd.to_numeric(df.get("len"), errors="coerce")
        ylabel = "Chiều dài (nt)"
        title = "GC content và chiều dài"

    sizes = pd.to_numeric(df.get("len", pd.Series(np.ones(len(df)))), errors="coerce").fillna(1)
    sizes = 30.0 + 3.0 * sizes.to_numpy(dtype=float)
    ax.scatter(x, y, s=sizes, alpha=0.75)
    for index, (x_value, y_value) in enumerate(zip(x, y), start=1):
        if np.isfinite(x_value) and np.isfinite(y_value):
            ax.annotate(str(index), (x_value, y_value), xytext=(4, 4), textcoords="offset points", fontsize=8)
    ax.set_xlabel("GC content")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig


def plot_similarity_for_query(nearest_df: pd.DataFrame, query_index: int):
    subset = nearest_df[nearest_df["query_index"] == int(query_index)].copy()
    if subset.empty:
        raise ValueError("Không có aptamer tham chiếu gần cho sequence đang chọn.")
    subset = subset.sort_values("similarity", ascending=True)
    labels = []
    for row in subset.itertuples(index=False):
        target = getattr(row, "target", "")
        disease = getattr(row, "disease", "")
        label = str(target or disease or f"Match {int(row.match_rank)}")
        labels.append(label[:35])
    fig, ax = plt.subplots(figsize=(8.0, max(3.2, len(subset) * 0.75)))
    ax.barh(labels, subset["similarity"].to_numpy(dtype=float))
    ax.set_xlim(0, 1)
    ax.set_xlabel("Cosine similarity")
    ax.set_title(f"Các aptamer tham chiếu gần nhất — input {query_index + 1}")
    for y_index, value in enumerate(subset["similarity"].to_numpy(dtype=float)):
        ax.text(value, y_index, f" {value:.3f}", va="center")
    fig.tight_layout()
    return fig


def mutation_delta_matrix(mut_df: pd.DataFrame, seed_rank: int) -> pd.DataFrame:
    subset = mut_df[mut_df["seed_rank"] == int(seed_rank)].copy()
    if subset.empty:
        return pd.DataFrame()
    matrix = subset.pivot_table(
        index="to",
        columns="pos",
        values="delta_pred_y",
        aggfunc="max",
    )
    return matrix.reindex(index=["A", "C", "G", "U"])


def plot_mutation_heatmap(mut_df: pd.DataFrame, seed_rank: int):
    matrix = mutation_delta_matrix(mut_df, seed_rank)
    if matrix.empty:
        raise ValueError("Không có dữ liệu mutation cho seed đã chọn.")

    values = matrix.to_numpy(dtype=float)
    masked = np.ma.masked_invalid(values)
    fig, ax = plt.subplots(figsize=(max(9.0, matrix.shape[1] * 0.42), 4.6))
    image = ax.imshow(masked, aspect="auto")
    ax.set_yticks(np.arange(len(matrix.index)))
    ax.set_yticklabels(matrix.index)
    ax.set_xticks(np.arange(len(matrix.columns)))
    ax.set_xticklabels([str(int(value)) for value in matrix.columns], rotation=90)
    ax.set_xlabel("Vị trí nucleotide")
    ax.set_ylabel("Base thay thế")
    ax.set_title(f"Bản đồ thay đổi điểm dự đoán — seed {seed_rank}")
    fig.colorbar(image, ax=ax, label="Δ pred_y")

    if matrix.shape[1] <= 40:
        for row_index in range(values.shape[0]):
            for col_index in range(values.shape[1]):
                value = values[row_index, col_index]
                if np.isfinite(value):
                    ax.text(col_index, row_index, f"{value:.2f}", ha="center", va="center", fontsize=7)
    fig.tight_layout()
    return fig


def plot_pipeline_flow(session_state):
    stages = [
        ("Input", len(session_state.get("seqs") or [])),
        ("Database", 0 if session_state.get("db_df") is None else len(session_state["db_df"])),
        ("Scored", 0 if session_state.get("input_df") is None else len(session_state["input_df"])),
        ("Mutants", 0 if session_state.get("mut_df") is None else len(session_state["mut_df"])),
        ("Shortlist", 0 if session_state.get("final_df") is None else len(session_state["final_df"])),
    ]
    fig, ax = plt.subplots(figsize=(13.0, 3.0))
    x_positions = np.arange(len(stages), dtype=float) * 2.3
    for index, ((name, count), x_value) in enumerate(zip(stages, x_positions)):
        status = "Đã có dữ liệu" if count > 0 else "Chưa chạy"
        box = plt.Rectangle((x_value, 0.25), 1.75, 1.15, fill=False, linewidth=2)
        ax.add_patch(box)
        ax.text(x_value + 0.875, 1.03, name, ha="center", va="center", fontweight="bold")
        ax.text(x_value + 0.875, 0.70, f"n = {count}", ha="center", va="center")
        ax.text(x_value + 0.875, 0.43, status, ha="center", va="center", fontsize=8)
        if index < len(stages) - 1:
            ax.annotate(
                "",
                xy=(x_positions[index + 1], 0.825),
                xytext=(x_value + 1.75, 0.825),
                arrowprops={"arrowstyle": "->", "linewidth": 1.8},
            )
    ax.set_xlim(-0.3, x_positions[-1] + 2.1)
    ax.set_ylim(0, 1.75)
    ax.set_title("Sơ đồ pipeline theo trạng thái dữ liệu hiện tại")
    ax.axis("off")
    fig.tight_layout()
    return fig


def dataframe_for_visual_stage(stage: str, session_state) -> pd.DataFrame | None:
    if stage == "Input ban đầu":
        sequences = session_state.get("seqs") or []
        if not sequences:
            return None
        frame = pd.DataFrame({"seq": sequences})
        frame["len"] = frame["seq"].map(lambda value: len(clean_seq_for_display(value)))
        frame["gc"] = frame["seq"].map(lambda value: gc_content(clean_seq_for_display(value)))
        return frame
    if stage == "Input đã chấm điểm":
        return session_state.get("input_df")
    if stage == "Mutants":
        return session_state.get("mut_df")
    if stage == "Shortlist cuối":
        return session_state.get("final_df")
    return None


def make_txt_report(
    input_df: pd.DataFrame | None,
    mut_df: pd.DataFrame | None,
    final_df: pd.DataFrame | None,
    out_path: Path,
) -> None:
    lines = ["APTAMER INFECTIOUS DISEASE REPORT", "=" * 50, ""]

    if input_df is not None:
        lines.append(f"Input aptamers: {len(input_df)}")
        if "pred_disease" in input_df.columns:
            top_disease = safe_mode(input_df["pred_disease"])
            if top_disease:
                lines.append(f"Top disease: {top_disease}")
        if "pred_target" in input_df.columns:
            top_target = safe_mode(input_df["pred_target"])
            if top_target:
                lines.append(f"Top target: {top_target}")
        lines.append("")

    if mut_df is not None:
        lines.extend([f"Mutants retained: {len(mut_df)}", ""])

    if final_df is not None and not final_df.empty:
        best = final_df.iloc[0]
        lines.extend(["Best candidate:", f"Sequence: {best['seq']}"])
        if "pred_y" in best.index:
            lines.append(f"pred_y: {float(best['pred_y']):.4f}")
        if "pred_Kd_nM" in best.index:
            lines.append(f"pred_Kd_nM: {float(best['pred_Kd_nM']):.4f}")
        if "pred_disease" in best.index:
            lines.append(f"Disease: {best['pred_disease']}")
        if "pred_target" in best.index:
            lines.append(f"Target: {best['pred_target']}")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def reset_model_state() -> None:
    for key in [
        "db_df",
        "reg_model",
        "disease_model",
        "target_model",
        "disease_col",
        "target_col",
        "feature_cols",
        "use_mfe_model",
        "ref_vec",
        "ref_X",
        "input_df",
        "mut_df",
        "final_df",
        "nearest_df",
        "preferred_disease",
    ]:
        st.session_state[key] = None


def initialize_state() -> None:
    keys = [
        "db_df",
        "reg_model",
        "disease_model",
        "target_model",
        "seqs",
        "input_df",
        "mut_df",
        "final_df",
        "disease_col",
        "target_col",
        "feature_cols",
        "use_mfe_model",
        "ref_vec",
        "ref_X",
        "nearest_df",
        "preferred_disease",
    ]
    for key in keys:
        st.session_state.setdefault(key, None)


# ----------------- Streamlit app -----------------
def main() -> None:
    st.set_page_config(page_title="Infectious Disease Aptamer App", layout="wide")
    st.title("Aptamer App cho bệnh truyền nhiễm 🧬🦠")
    st.info(
        "Pipeline hỗ trợ nhập aptamer, huấn luyện mô hình, dự đoán affinity, "
        "gợi ý disease/target, mutation scan, shortlist và xuất FASTA/report."
    )

    initialize_state()

    with st.sidebar:
        st.header("Cấu hình")
        use_mfe = st.checkbox(
            "Dùng RNAfold/MFE",
            value=True,
            help=(
                "Tắt lựa chọn này để chạy mô hình chỉ với sequence, chiều dài và GC "
                "khi máy chưa cài ViennaRNA/WSL."
            ),
        )
        distro = st.text_input("WSL distro", "Ubuntu", disabled=not use_mfe)
        timeout_s = st.number_input(
            "RNAfold timeout (s)",
            min_value=5,
            max_value=120,
            value=20,
            step=5,
            disabled=not use_mfe,
        )

        if st.button("🔍 Test RNAfold", disabled=not use_mfe):
            dot_test, mfe_test = run_rnafold(
                "GGGAAAUCC", distro=distro, timeout_s=int(timeout_s)
            )
            if np.isfinite(mfe_test):
                st.success(f"RNAfold OK | dot={dot_test} | MFE={mfe_test}")
            else:
                st.error(
                    "RNAfold chưa chạy được. Kiểm tra ViennaRNA, WSL và tên distro, "
                    "hoặc tắt 'Dùng RNAfold/MFE'."
                )

        st.divider()
        st.header("Model")
        ngram_min = st.number_input(
            "n-gram min", min_value=1, max_value=10, value=3, step=1
        )
        ngram_max = st.number_input(
            "n-gram max", min_value=1, max_value=10, value=6, step=1
        )
        alpha = st.number_input(
            "Ridge alpha", min_value=0.0001, max_value=100.0, value=1.0, step=0.5
        )
        confidence_threshold = st.slider(
            "Ngưỡng confidence classifier", 0.0, 1.0, 0.55, 0.01
        )
        min_class_samples = st.number_input(
            "Số mẫu tối thiểu mỗi lớp",
            min_value=2,
            max_value=100,
            value=2,
            step=1,
            help="Loại các disease/target chỉ xuất hiện một lần trước khi train classifier.",
        )

        st.divider()
        st.header("Mutation scan")
        top_seeds = st.number_input(
            "Top seeds", min_value=1, max_value=10, value=3, step=1
        )
        max_mut_per_seed = st.number_input(
            "Max mutants/seed (0=all)",
            min_value=0,
            max_value=100000,
            value=0,
            step=100,
        )
        only_improved = st.checkbox("Chỉ giữ mutant cải thiện", value=True)
        top_per_seed = st.number_input(
            "Top mutant mỗi seed", min_value=1, max_value=20, value=3, step=1
        )

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
        [
            "1. Input aptamer",
            "2. Train database",
            "3. Score + disease/target",
            "4. Mutation scan",
            "5. Final report",
            "6. Sơ đồ trực quan",
        ]
    )

    # ============================================================
    # TAB 1
    # ============================================================
    with tab1:
        st.subheader("Nhập chuỗi aptamer RNA hoặc DNA")
        left, right = st.columns([1, 1], gap="large")

        with left:
            seq_text = st.text_area(
                "Nhập mỗi dòng một chuỗi",
                height=220,
                placeholder=(
                    "VD:\nCAGTCCGTGGTAGGGCAGGTTGGGGTGACTTCGTGGAA\nGGGAAAUCC"
                ),
            )

        with right:
            seq_upload = st.file_uploader(
                "Hoặc upload CSV/XLSX có cột seq/sequence",
                type=["csv", "xlsx", "xls"],
                key="sequence_upload_v3",
            )

        if st.button("✅ Lưu input aptamer"):
            try:
                sequences = collect_sequences(seq_text, seq_upload)
                if not sequences:
                    st.warning("Chưa có sequence hợp lệ.")
                else:
                    st.session_state["seqs"] = sequences
                    for key in ["input_df", "mut_df", "final_df", "nearest_df"]:
                        st.session_state[key] = None
                    st.success(f"Đã lưu {len(sequences)} aptamer.")
            except Exception as exc:
                st.error(str(exc))

        if st.session_state["seqs"]:
            preview = "\n".join(st.session_state["seqs"][:10])
            if len(st.session_state["seqs"]) > 10:
                preview += "\n..."
            st.code(preview)
            st.caption(
                "Tab này giữ nguyên T/U như bạn nhập. Khi đưa vào mô hình và RNAfold, "
                "chuỗi DNA sẽ được chuẩn hóa T → U; các bảng sau sẽ hiển thị chuỗi đã chuẩn hóa."
            )

            st.markdown("### Sơ đồ đúng theo chuỗi vừa nhập")
            input_options = [
                f"Input {index + 1} | {seq[:28]}{'…' if len(seq) > 28 else ''}"
                for index, seq in enumerate(st.session_state["seqs"])
            ]
            selected_input_label = st.selectbox(
                "Chọn chuỗi để xem",
                input_options,
                key="tab1_visual_sequence",
            )
            selected_input_index = input_options.index(selected_input_label)
            selected_input_seq = st.session_state["seqs"][selected_input_index]
            fig = plot_sequence_map(selected_input_seq, title=f"Input {selected_input_index + 1}")
            show_and_save_plot(fig, OUT_DIR / f"input_{selected_input_index + 1}_sequence_map.png")

            composition_df = ensure_features(
                pd.DataFrame({"seq": st.session_state["seqs"][:30]})
            )
            fig = plot_nucleotide_composition(composition_df, label_prefix="Input")
            show_and_save_plot(fig, OUT_DIR / "input_nucleotide_composition.png")

    # ============================================================
    # TAB 2
    # ============================================================
    with tab2:
        st.subheader("Nạp database và train models")
        db_upload = st.file_uploader(
            "Upload database CSV/XLSX (nên có Sequence, Kd (nM), Target, Disease)",
            type=["csv", "xlsx", "xls"],
            key="db_upload_v3",
        )
        st.caption(f"Default DB: {DEFAULT_DB}")
        st.caption(
            "File UTexas dùng được trực tiếp. Cột 'Application as quoted...' không "
            "được tự động coi là Disease vì đó là văn bản ứng dụng, không phải nhãn bệnh."
        )

        if st.button("🧪 Nạp DB và train models"):
            try:
                ngram = validate_ngram_range(ngram_min, ngram_max)
                reset_model_state()

                if db_upload is not None:
                    df_db = read_table(db_upload)
                elif DEFAULT_DB.exists():
                    df_db = read_table(DEFAULT_DB)
                else:
                    raise FileNotFoundError(
                        "Không thấy database mặc định. Hãy upload file CSV/XLSX."
                    )

                df_db.columns = [str(col).strip() for col in df_db.columns]

                seq_col = find_col(
                    df_db.columns,
                    ["seq", "sequence", "aptamer sequence", "seq clean"],
                )
                kd_col = find_col(
                    df_db.columns,
                    ["kd nm", "kd n m", "kd (nm)", "kd_nM", "kd"],
                )
                target_col = find_col(df_db.columns, ["target", "target name"])
                disease_col = find_col(
                    df_db.columns,
                    ["disease", "disease name", "infectious disease", "condition"],
                    allow_contains=False,
                )

                if seq_col is None:
                    raise ValueError("Database phải có cột sequence/aptamer sequence.")

                rename_map = {seq_col: "seq"}
                if target_col is not None and target_col != "target":
                    rename_map[target_col] = "target"
                if disease_col is not None and disease_col != "disease":
                    rename_map[disease_col] = "disease"

                df_train = df_db.rename(columns=rename_map).copy()
                df_train = ensure_features(df_train)
                df_train = df_train[df_train["len"] >= MIN_SEQUENCE_LENGTH].copy()
                df_train = df_train.drop_duplicates().reset_index(drop=True)

                feature_cols = ["len", "gc"]
                if use_mfe:
                    progress = st.progress(0, text="Đang tính MFE cho database...")

                    def update_db_progress(done: int, total: int) -> None:
                        progress.progress(
                            0 if total == 0 else min(1.0, done / total),
                            text=f"Đang tính MFE: {done}/{total}",
                        )

                    df_train = add_mfe(
                        df_train,
                        distro=distro,
                        timeout_s=int(timeout_s),
                        progress_callback=update_db_progress,
                    )
                    progress.empty()

                    failed = int(df_train["mfe"].isna().sum())
                    if failed == len(df_train):
                        raise RuntimeError(
                            "Toàn bộ MFE đều lỗi. Kiểm tra RNAfold hoặc tắt tùy chọn MFE."
                        )
                    if failed:
                        st.warning(
                            f"Có {failed}/{len(df_train)} sequence không tính được MFE; "
                            "các dòng này bị loại."
                        )
                    df_train = df_train.dropna(subset=["mfe"]).copy()
                    feature_cols.append("mfe")
                else:
                    df_train["mfe"] = np.nan
                    df_train["dot_bracket"] = ""

                if kd_col is not None:
                    # kd_col still names the source column because only sequence/labels were renamed.
                    source_kd_col = kd_col
                    df_train["kd_nM"] = df_train[source_kd_col].apply(parse_number)
                    df_train.loc[df_train["kd_nM"] <= 0, "kd_nM"] = np.nan
                    df_train["y"] = y_from_kd_nm(df_train["kd_nM"])

                required = ["seq"] + feature_cols
                df_train = df_train.dropna(subset=required).copy()
                if df_train.empty:
                    raise ValueError("Không còn dòng hợp lệ sau bước tiền xử lý.")

                st.session_state["db_df"] = df_train
                st.session_state["feature_cols"] = feature_cols
                st.session_state["use_mfe_model"] = bool(use_mfe)
                st.session_state["disease_col"] = (
                    "disease" if "disease" in df_train.columns else None
                )
                st.session_state["target_col"] = (
                    "target" if "target" in df_train.columns else None
                )

                st.write("Preview database đã xử lý:")
                st.dataframe(df_train.head(30), use_container_width=True)
                st.write(f"Số dòng hợp lệ: **{len(df_train)}**")

                if "y" in df_train.columns:
                    reg_df = df_train.dropna(subset=["y"]).copy()
                    if len(reg_df) >= 5:
                        reg_model = build_regression_model(
                            reg_df,
                            feature_cols=feature_cols,
                            ngram=ngram,
                            alpha=float(alpha),
                        )
                        st.session_state["reg_model"] = reg_model
                        train_pred = reg_model.predict(reg_df)
                        mae = mean_absolute_error(reg_df["y"], train_pred)
                        rmse = np.sqrt(mean_squared_error(reg_df["y"], train_pred))
                        r2 = r2_score(reg_df["y"], train_pred)
                        st.success("Đã train regression model ✅")
                        st.write(
                            f"Chỉ số trên tập huấn luyện: MAE={mae:.4f}, "
                            f"RMSE={rmse:.4f}, R²={r2:.4f}"
                        )
                    else:
                        st.warning("Không đủ ít nhất 5 dòng Kd hợp lệ để train regression.")
                else:
                    st.warning("Không tìm thấy cột Kd (nM); regression chưa được train.")

                disease_label_col = st.session_state["disease_col"]
                if disease_label_col:
                    disease_df = prepare_classifier_frame(
                        df_train,
                        disease_label_col,
                        min_samples_per_class=int(min_class_samples),
                    )
                    if disease_df[disease_label_col].nunique() >= 2:
                        disease_model = build_classifier_model(
                            disease_df,
                            disease_label_col,
                            feature_cols=feature_cols,
                            ngram=ngram,
                        )
                        st.session_state["disease_model"] = disease_model
                        st.success(
                            "Đã train disease classifier ✅ "
                            f"({len(disease_df)} mẫu, "
                            f"{disease_df[disease_label_col].nunique()} lớp)"
                        )
                    else:
                        st.warning(
                            "Không đủ tối thiểu 2 lớp disease sau khi lọc số mẫu/lớp."
                        )

                target_label_col = st.session_state["target_col"]
                if target_label_col:
                    target_df = prepare_classifier_frame(
                        df_train,
                        target_label_col,
                        min_samples_per_class=int(min_class_samples),
                    )
                    if target_df[target_label_col].nunique() >= 2:
                        target_model = build_classifier_model(
                            target_df,
                            target_label_col,
                            feature_cols=feature_cols,
                            ngram=ngram,
                        )
                        st.session_state["target_model"] = target_model
                        st.success(
                            "Đã train target classifier ✅ "
                            f"({len(target_df)} mẫu, "
                            f"{target_df[target_label_col].nunique()} lớp)"
                        )
                    else:
                        st.warning(
                            "Không đủ tối thiểu 2 lớp target sau khi lọc số mẫu/lớp."
                        )

                ref_vec, ref_matrix = build_similarity_reference(df_train, ngram=ngram)
                st.session_state["ref_vec"] = ref_vec
                st.session_state["ref_X"] = ref_matrix

            except Exception as exc:
                st.error(f"Không thể xử lý/train database: {exc}")

    # ============================================================
    # TAB 3
    # ============================================================
    with tab3:
        st.subheader("Score aptamer đầu vào và suy luận disease/target")

        if st.button("▶ Score input aptamers"):
            try:
                if not st.session_state["seqs"]:
                    raise ValueError("Bạn cần nhập sequence ở tab 1.")
                if st.session_state["reg_model"] is None:
                    raise ValueError("Bạn cần train regression model ở tab 2.")

                df_input = ensure_features(
                    pd.DataFrame({"seq": st.session_state["seqs"]})
                )
                feature_cols = list(st.session_state["feature_cols"] or ["len", "gc"])

                if "mfe" in feature_cols:
                    progress = st.progress(0, text="Đang tính MFE cho input...")

                    def update_input_progress(done: int, total: int) -> None:
                        progress.progress(
                            0 if total == 0 else min(1.0, done / total),
                            text=f"Đang tính MFE: {done}/{total}",
                        )

                    df_input = add_mfe(
                        df_input,
                        distro=distro,
                        timeout_s=int(timeout_s),
                        progress_callback=update_input_progress,
                    )
                    progress.empty()
                    failed = int(df_input["mfe"].isna().sum())
                    if failed:
                        st.warning(
                            f"Có {failed}/{len(df_input)} input không tính được MFE và bị loại."
                        )
                else:
                    df_input["mfe"] = np.nan
                    df_input["dot_bracket"] = ""

                df_input = df_input.dropna(subset=feature_cols).copy()
                if df_input.empty:
                    raise ValueError("Không còn input hợp lệ để dự đoán.")

                reg_model = st.session_state["reg_model"]
                disease_model = st.session_state["disease_model"]
                target_model = st.session_state["target_model"]

                df_input["pred_y"] = reg_model.predict(df_input)
                df_input["pred_Kd_nM"] = kd_nm_from_y(df_input["pred_y"])

                if disease_model is not None:
                    raw = disease_model.predict(df_input)
                    probs = disease_model.predict_proba(df_input)
                    labels, confidence = apply_unknown_threshold(
                        raw, probs, confidence_threshold
                    )
                    df_input["pred_disease"] = labels
                    df_input["disease_confidence"] = confidence

                if target_model is not None:
                    raw = target_model.predict(df_input)
                    probs = target_model.predict_proba(df_input)
                    labels, confidence = apply_unknown_threshold(
                        raw, probs, confidence_threshold
                    )
                    df_input["pred_target"] = labels
                    df_input["target_confidence"] = confidence

                df_input = df_input.sort_values(
                    "pred_y", ascending=False
                ).reset_index(drop=True)

                st.session_state["nearest_df"] = None
                if (
                    st.session_state["db_df"] is not None
                    and st.session_state["ref_vec"] is not None
                    and st.session_state["ref_X"] is not None
                ):
                    st.session_state["nearest_df"] = nearest_reference(
                        df_input,
                        st.session_state["db_df"],
                        st.session_state["ref_vec"],
                        st.session_state["ref_X"],
                        top_k=3,
                    )

                st.session_state["input_df"] = df_input
                st.session_state["mut_df"] = None
                st.session_state["final_df"] = None
            except Exception as exc:
                st.error(f"Không thể score input: {exc}")

        if st.session_state["input_df"] is not None:
            df_input = st.session_state["input_df"]
            st.dataframe(df_input.head(50), use_container_width=True)
            st.markdown("### Biểu đồ Step 3")

            fig = plt.figure()
            plt.bar(range(len(df_input)), df_input["pred_Kd_nM"].to_numpy())
            plt.xlabel("Aptamer index")
            plt.ylabel("Predicted Kd (nM)")
            plt.title("Predicted Kd of input aptamers")
            show_and_save_plot(fig, OUT_DIR / "plot_pred_kd_input.png")

            if "mfe" in df_input.columns and df_input["mfe"].notna().any():
                fig = plt.figure()
                bins = min(20, max(5, len(df_input) // 2))
                plt.hist(df_input["mfe"].dropna().to_numpy(), bins=bins)
                plt.xlabel("MFE")
                plt.ylabel("Count")
                plt.title("Distribution of MFE in input aptamers")
                show_and_save_plot(fig, OUT_DIR / "plot_mfe_input.png")

            if "pred_disease" in df_input.columns:
                counts = df_input["pred_disease"].value_counts()
                fig = plt.figure()
                plt.bar(counts.index.astype(str), counts.values)
                plt.xticks(rotation=45, ha="right")
                plt.ylabel("Count")
                plt.title("Predicted disease summary")
                show_and_save_plot(fig, OUT_DIR / "plot_disease_summary.png")

            if "pred_target" in df_input.columns:
                counts = df_input["pred_target"].value_counts()
                fig = plt.figure()
                plt.bar(counts.index.astype(str), counts.values)
                plt.xticks(rotation=45, ha="right")
                plt.ylabel("Count")
                plt.title("Predicted target summary")
                show_and_save_plot(fig, OUT_DIR / "plot_target_summary.png")

            st.markdown("### Sơ đồ sequence và cấu trúc của aptamer đã chấm điểm")
            score_options = [
                f"Rank {index + 1} | {row.seq[:28]}{'…' if len(row.seq) > 28 else ''}"
                for index, row in enumerate(df_input.itertuples(index=False))
            ]
            selected_score_label = st.selectbox(
                "Chọn aptamer để vẽ",
                score_options,
                key="tab3_visual_sequence",
            )
            selected_score_index = score_options.index(selected_score_label)
            selected_score_row = df_input.iloc[selected_score_index]

            fig = plot_sequence_map(
                str(selected_score_row["seq"]),
                title=f"Aptamer xếp hạng {selected_score_index + 1}",
            )
            show_and_save_plot(fig, OUT_DIR / f"scored_{selected_score_index + 1}_sequence_map.png")

            dot_value = str(selected_score_row.get("dot_bracket", "") or "")
            if dot_value and len(dot_value.split()[0]) == len(str(selected_score_row["seq"])):
                try:
                    fig = plot_secondary_structure_arc(
                        str(selected_score_row["seq"]),
                        dot_value,
                        title=f"Cấu trúc RNAfold — aptamer {selected_score_index + 1}",
                    )
                    show_and_save_plot(
                        fig,
                        OUT_DIR / f"scored_{selected_score_index + 1}_secondary_structure.png",
                    )
                except ValueError as exc:
                    st.warning(str(exc))
            else:
                st.caption("Chưa có dot-bracket hợp lệ; hãy bật RNAfold/MFE và chấm điểm lại.")

            fig = plot_feature_relationship(df_input)
            show_and_save_plot(fig, OUT_DIR / "input_feature_relationship.png")

            nearest_df = st.session_state["nearest_df"]
            if nearest_df is not None and not nearest_df.empty:
                st.markdown("### Aptamer tham chiếu gần nhất")
                st.dataframe(nearest_df.head(30), use_container_width=True)
                try:
                    fig = plot_similarity_for_query(nearest_df, selected_score_index)
                    show_and_save_plot(
                        fig,
                        OUT_DIR / f"input_{selected_score_index + 1}_nearest_similarity.png",
                    )
                except ValueError as exc:
                    st.caption(str(exc))

    # ============================================================
    # TAB 4
    # ============================================================
    with tab4:
        st.subheader("Mutation scan cho bệnh truyền nhiễm")

        preferred_disease = None
        input_df = st.session_state["input_df"]
        if input_df is not None and "pred_disease" in input_df.columns:
            disease_options = sorted(
                value
                for value in input_df["pred_disease"].dropna().astype(str).unique()
                if value != "Unknown"
            )
            selected = st.selectbox(
                "Ưu tiên shortlist theo disease",
                ["(không ưu tiên)"] + disease_options,
            )
            preferred_disease = None if selected == "(không ưu tiên)" else selected

        if st.button("▶ Generate and score mutants"):
            try:
                if st.session_state["input_df"] is None:
                    raise ValueError("Bạn cần score input ở tab 3 trước.")
                if st.session_state["reg_model"] is None:
                    raise ValueError("Cần regression model ở tab 2.")

                st.session_state["mut_df"] = None
                st.session_state["final_df"] = None

                seeds_df = st.session_state["input_df"].head(int(top_seeds)).copy()
                rows = []
                for seed_rank, row in enumerate(seeds_df.itertuples(index=False), start=1):
                    seed = str(row.seq)
                    seed_pred_y = float(row.pred_y)
                    for count, (pos, old, new, mutant) in enumerate(
                        gen_single_mutants(seed), start=1
                    ):
                        if int(max_mut_per_seed) and count > int(max_mut_per_seed):
                            break
                        rows.append(
                            {
                                "seed_rank": seed_rank,
                                "seed_seq": seed,
                                "seed_pred_y": seed_pred_y,
                                "pos": pos,
                                "from": old,
                                "to": new,
                                "seq": mutant,
                            }
                        )

                mut_df = ensure_features(pd.DataFrame(rows))
                if mut_df.empty:
                    raise ValueError("Không tạo được mutant hợp lệ nào.")

                feature_cols = list(st.session_state["feature_cols"] or ["len", "gc"])
                if "mfe" in feature_cols:
                    progress = st.progress(0, text="Đang tính MFE cho mutants...")

                    def update_mut_progress(done: int, total: int) -> None:
                        progress.progress(
                            0 if total == 0 else min(1.0, done / total),
                            text=f"Đang tính MFE: {done}/{total}",
                        )

                    mut_df = add_mfe(
                        mut_df,
                        distro=distro,
                        timeout_s=int(timeout_s),
                        progress_callback=update_mut_progress,
                    )
                    progress.empty()
                else:
                    mut_df["mfe"] = np.nan
                    mut_df["dot_bracket"] = ""

                mut_df = mut_df.dropna(subset=feature_cols).copy()
                if mut_df.empty:
                    raise ValueError(
                        "Không còn mutant hợp lệ sau bước tính đặc trưng/RNAfold."
                    )

                reg_model = st.session_state["reg_model"]
                disease_model = st.session_state["disease_model"]
                target_model = st.session_state["target_model"]

                mut_df["pred_y"] = reg_model.predict(mut_df)
                mut_df["pred_Kd_nM"] = kd_nm_from_y(mut_df["pred_y"])
                mut_df["delta_pred_y"] = mut_df["pred_y"] - mut_df["seed_pred_y"]

                if disease_model is not None:
                    raw = disease_model.predict(mut_df)
                    probs = disease_model.predict_proba(mut_df)
                    labels, confidence = apply_unknown_threshold(
                        raw, probs, confidence_threshold
                    )
                    mut_df["pred_disease"] = labels
                    mut_df["disease_confidence"] = confidence

                if target_model is not None:
                    raw = target_model.predict(mut_df)
                    probs = target_model.predict_proba(mut_df)
                    labels, confidence = apply_unknown_threshold(
                        raw, probs, confidence_threshold
                    )
                    mut_df["pred_target"] = labels
                    mut_df["target_confidence"] = confidence

                if only_improved:
                    mut_df = mut_df[mut_df["delta_pred_y"] > 0].copy()

                if mut_df.empty:
                    raise ValueError(
                        "Không còn mutant nào sau khi lọc 'Chỉ giữ mutant cải thiện'."
                    )

                mut_df = mut_df.sort_values(
                    ["seed_rank", "pred_y"], ascending=[True, False]
                ).reset_index(drop=True)
                st.session_state["mut_df"] = mut_df
                st.session_state["preferred_disease"] = preferred_disease
            except Exception as exc:
                st.error(f"Mutation scan thất bại: {exc}")

        if st.session_state["mut_df"] is not None:
            mut_df = st.session_state["mut_df"]
            st.dataframe(mut_df.head(50), use_container_width=True)

            st.markdown("### Biểu đồ mutation scan")
            fig = plt.figure()
            plt.hist(mut_df["delta_pred_y"].to_numpy(), bins=30)
            plt.xlabel("delta_pred_y")
            plt.ylabel("Count")
            plt.title("Distribution of predicted improvement")
            show_and_save_plot(fig, OUT_DIR / "plot_mutation_delta.png")

            seed_values = sorted(mut_df["seed_rank"].dropna().astype(int).unique().tolist())
            selected_seed = st.selectbox(
                "Chọn seed để xem bản đồ mutation",
                seed_values,
                key="tab4_seed_heatmap",
            )
            try:
                fig = plot_mutation_heatmap(mut_df, int(selected_seed))
                show_and_save_plot(
                    fig,
                    OUT_DIR / f"mutation_heatmap_seed_{int(selected_seed)}.png",
                )
            except ValueError as exc:
                st.caption(str(exc))

    # ============================================================
    # TAB 5
    # ============================================================
    with tab5:
        st.subheader("Final shortlist, FASTA và báo cáo")

        if st.button("▶ Export final FASTA + report"):
            try:
                mut_df = st.session_state["mut_df"]
                if mut_df is None or mut_df.empty:
                    raise ValueError("Bạn cần chạy mutation scan trước.")

                final_df = shortlist_mutants(
                    mut_df,
                    int(top_per_seed),
                    prefer_disease=st.session_state.get("preferred_disease"),
                )
                if final_df.empty:
                    raise ValueError("Shortlist cuối đang rỗng.")

                out_csv = OUT_DIR / "final_candidates_infectious.csv"
                out_fasta = OUT_DIR / "final_candidates_infectious.fasta"
                out_txt = OUT_DIR / "final_report.txt"

                final_df.to_csv(out_csv, index=False)
                with out_fasta.open("w", encoding="utf-8") as handle:
                    for index, row in final_df.iterrows():
                        header = (
                            f">cand{index + 1}|seed={int(row['seed_rank'])}"
                            f"|mutation={row['from']}{int(row['pos'])}{row['to']}"
                            f"|predKd_nM={float(row['pred_Kd_nM']):.3f}"
                        )
                        if "pred_disease" in final_df.columns:
                            disease = str(row["pred_disease"]).replace(" ", "_")
                            header += f"|disease={disease}"
                        if "pred_target" in final_df.columns:
                            target = str(row["pred_target"]).replace(" ", "_")
                            header += f"|target={target}"
                        handle.write(header + "\n")
                        handle.write(str(row["seq"]).strip() + "\n")

                make_txt_report(
                    st.session_state.get("input_df"),
                    st.session_state.get("mut_df"),
                    final_df,
                    out_txt,
                )

                st.session_state["final_df"] = final_df
                st.success(f"Đã lưu kết quả tại: {OUT_DIR}")
            except Exception as exc:
                st.error(f"Không thể xuất kết quả: {exc}")

        final_df = st.session_state["final_df"]
        if final_df is not None and not final_df.empty:
            st.dataframe(final_df, use_container_width=True)
            best = final_df.iloc[0]

            st.markdown("### Kết luận cuối")
            st.success(
                "Pipeline đã hoàn thành: xử lý sequence, tạo đặc trưng, dự đoán "
                "affinity, gợi ý disease/target nếu đủ dữ liệu, mutation scan và shortlist."
            )
            st.write(f"**Best sequence:** `{best['seq']}`")
            st.write(f"**pred_y:** {float(best['pred_y']):.4f}")
            st.write(f"**pred_Kd_nM:** {float(best['pred_Kd_nM']):.4f}")
            if "pred_disease" in best.index:
                st.write(f"**Disease gợi ý:** {best['pred_disease']}")
            if "pred_target" in best.index:
                st.write(f"**Target gợi ý:** {best['pred_target']}")

            outputs = [
                (
                    "⬇ Download FASTA",
                    OUT_DIR / "final_candidates_infectious.fasta",
                    "final_candidates_infectious.fasta",
                    "text/plain",
                ),
                (
                    "⬇ Download CSV",
                    OUT_DIR / "final_candidates_infectious.csv",
                    "final_candidates_infectious.csv",
                    "text/csv",
                ),
                (
                    "⬇ Download TXT report",
                    OUT_DIR / "final_report.txt",
                    "final_report.txt",
                    "text/plain",
                ),
            ]
            for label, path, filename, mime in outputs:
                if path.exists():
                    st.download_button(
                        label,
                        data=path.read_bytes(),
                        file_name=filename,
                        mime=mime,
                    )


    # ============================================================
    # TAB 6
    # ============================================================
    with tab6:
        st.subheader("Sơ đồ trực quan theo đúng dữ liệu đang có")
        st.caption(
            "Các hình trong tab này được dựng trực tiếp từ sequence, dot-bracket, "
            "điểm dự đoán và mutation hiện có trong session; không dùng dữ liệu mẫu cố định."
        )

        fig = plot_pipeline_flow(st.session_state)
        show_and_save_plot(fig, OUT_DIR / "pipeline_current_state.png")

        stage_options = ["Input ban đầu"]
        if st.session_state.get("input_df") is not None:
            stage_options.append("Input đã chấm điểm")
        if st.session_state.get("mut_df") is not None:
            stage_options.append("Mutants")
        if st.session_state.get("final_df") is not None:
            stage_options.append("Shortlist cuối")

        selected_stage = st.selectbox(
            "Chọn tầng dữ liệu cần trực quan hóa",
            stage_options,
            key="visual_stage",
        )
        stage_df = dataframe_for_visual_stage(selected_stage, st.session_state)

        if stage_df is None or stage_df.empty:
            st.info("Chưa có dữ liệu ở tầng này.")
        else:
            stage_df = stage_df.reset_index(drop=True).copy()
            display_options = [
                f"{index + 1} | {str(row.seq)[:34]}{'…' if len(str(row.seq)) > 34 else ''}"
                for index, row in enumerate(stage_df.itertuples(index=False))
            ]
            selected_label = st.selectbox(
                "Chọn sequence để vẽ chi tiết",
                display_options,
                key="visual_sequence_index",
            )
            selected_index = display_options.index(selected_label)
            selected_row = stage_df.iloc[selected_index]
            sequence = str(selected_row["seq"])

            metric_cols = st.columns(4)
            metric_cols[0].metric("Chiều dài", f"{len(sequence)} nt")
            metric_cols[1].metric("GC content", f"{gc_content(sequence):.3f}")
            if "mfe" in selected_row.index and pd.notna(selected_row["mfe"]):
                metric_cols[2].metric("MFE", f"{float(selected_row['mfe']):.3f}")
            else:
                metric_cols[2].metric("MFE", "N/A")
            if "pred_Kd_nM" in selected_row.index and pd.notna(selected_row["pred_Kd_nM"]):
                metric_cols[3].metric("Kd dự đoán", f"{float(selected_row['pred_Kd_nM']):.4g} nM")
            else:
                metric_cols[3].metric("Kd dự đoán", "N/A")

            safe_stage = _safe_filename(selected_stage)
            fig = plot_sequence_map(sequence, title=f"{selected_stage} — sequence {selected_index + 1}")
            sequence_plot_path = OUT_DIR / f"{safe_stage}_{selected_index + 1}_sequence.png"
            show_and_save_plot(fig, sequence_plot_path)

            dot_bracket = str(selected_row.get("dot_bracket", "") or "")
            structure_plot_path = None
            if dot_bracket and len(dot_bracket.split()[0]) == len(sequence):
                try:
                    fig = plot_secondary_structure_arc(
                        sequence,
                        dot_bracket,
                        title=f"{selected_stage} — cấu trúc {selected_index + 1}",
                    )
                    structure_plot_path = OUT_DIR / f"{safe_stage}_{selected_index + 1}_structure.png"
                    show_and_save_plot(fig, structure_plot_path)
                except ValueError as exc:
                    st.warning(str(exc))
            else:
                st.info(
                    "Sequence này chưa có dot-bracket cùng độ dài. Sơ đồ cấu trúc chỉ xuất hiện "
                    "sau khi RNAfold chạy thành công."
                )

            compact_df = stage_df.head(40).copy()
            fig = plot_nucleotide_composition(compact_df, label_prefix=selected_stage)
            composition_path = OUT_DIR / f"{safe_stage}_composition.png"
            show_and_save_plot(fig, composition_path)

            if "gc" in stage_df.columns and ("pred_Kd_nM" in stage_df.columns or "len" in stage_df.columns):
                fig = plot_feature_relationship(stage_df.head(200))
                relationship_path = OUT_DIR / f"{safe_stage}_feature_relationship.png"
                show_and_save_plot(fig, relationship_path)

            if selected_stage == "Mutants" and "seed_rank" in stage_df.columns:
                seed_rank = int(selected_row["seed_rank"])
                try:
                    fig = plot_mutation_heatmap(stage_df, seed_rank)
                    heatmap_path = OUT_DIR / f"{safe_stage}_seed_{seed_rank}_heatmap.png"
                    show_and_save_plot(fig, heatmap_path)
                except ValueError as exc:
                    st.caption(str(exc))

            st.markdown("### Tải sơ đồ")
            download_paths = [("Sơ đồ sequence", sequence_plot_path)]
            if structure_plot_path is not None:
                download_paths.append(("Sơ đồ cấu trúc", structure_plot_path))
            download_paths.append(("Biểu đồ thành phần", composition_path))
            for label, path in download_paths:
                if path.exists():
                    st.download_button(
                        f"⬇ {label}",
                        data=path.read_bytes(),
                        file_name=path.name,
                        mime="image/png",
                        key=f"download_{_safe_filename(label)}_{selected_stage}_{selected_index}",
                    )


if __name__ == "__main__":
    main()
