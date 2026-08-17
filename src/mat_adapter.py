"""
Integration with Nini's (2019) Multi-Dimensional Analysis Tagger (MAT).

MAT is a Java application; it cannot be driven head-less in a portable way, so
the canonical path is semi-manual and documented in the README:

  1.  export the corpus to one .txt per text:
          python -m src.mat_adapter export
      (writes config.CORPUS_TXT_DIR / <id>.txt)
  2.  run MAT over that folder in the MAT GUI, which writes tagged files and a
      statistics CSV of Biber's six dimension scores per text.
  3.  point config.MAT_RESULTS_DIR at MAT's output folder and re-run the pipeline.

When MAT results are present, `attach_dimensions` uses MAT's D1–D6; otherwise it
falls back to the in-house MDA-lite composites in features.add_biber_dimensions.

The MAT statistics CSV layout has varied across MAT versions, so the loader is
deliberately tolerant: it locates a text-id column and any columns whose names
denote Biber dimensions 1–6. If your MAT export uses different headers, adjust
`_DIM_PATTERNS` / `_ID_HINTS` below.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as cfg
from src import capabilities as caps
from src import generation, features

DIMS = ["D1", "D2", "D3", "D4", "D5", "D6"]
_ID_HINTS = ("filename", "file", "text", "id", "name", "title")
_DIM_PATTERNS = [re.compile(rf"(dim(?:ension)?\.?\s*0*{i})\b", re.I) for i in range(1, 7)]


# ---------------------------------------------------------------------------
# 1. export corpus for MAT
# ---------------------------------------------------------------------------
def export_corpus_for_mat(out_dir: Path | None = None) -> Path:
    out_dir = Path(out_dir or cfg.CORPUS_TXT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = generation.get_corpus()
    for _, r in df.iterrows():
        (out_dir / f"{r['id']}.txt").write_text(r["text"], encoding="utf-8")
    return out_dir


# ---------------------------------------------------------------------------
# 2/3. load MAT dimension output
# ---------------------------------------------------------------------------
def load_mat_dimensions(results_dir: Path | None = None) -> pd.DataFrame | None:
    """Return DataFrame[id, D1..D6] from MAT output, or None if unparseable."""
    results_dir = Path(results_dir or (caps.mat_results() or ""))
    if not results_dir or not results_dir.exists():
        return None
    csvs = list(results_dir.rglob("*.csv")) + list(results_dir.rglob("*.txt"))
    for path in csvs:
        df = _try_read(path)
        if df is None:
            continue
        parsed = _extract_dims(df)
        if parsed is not None and len(parsed) > 0:
            return parsed
    return None


def _try_read(path):
    for sep in (",", "\t", ";"):
        try:
            df = pd.read_csv(path, sep=sep)
            if df.shape[1] >= 7:
                return df
        except Exception:
            continue
    return None


def _extract_dims(df):
    cols = {c.lower().strip(): c for c in df.columns}
    # id column
    id_col = None
    for hint in _ID_HINTS:
        for low, orig in cols.items():
            if hint in low:
                id_col = orig
                break
        if id_col:
            break
    if id_col is None:
        id_col = df.columns[0]
    # dimension columns
    dim_cols = {}
    for i, pat in enumerate(_DIM_PATTERNS, start=1):
        for low, orig in cols.items():
            if pat.search(low):
                dim_cols[f"D{i}"] = orig
                break
    if len(dim_cols) < 6:
        return None
    out = pd.DataFrame({"id": df[id_col].astype(str).map(_strip_ext)})
    for d in DIMS:
        out[d] = pd.to_numeric(df[dim_cols[d]], errors="coerce")
    return out


def _strip_ext(s):
    return re.sub(r"\.txt$", "", str(s).strip(), flags=re.I)


# ---------------------------------------------------------------------------
# unified entry point used by the pipeline
# ---------------------------------------------------------------------------
def attach_dimensions(feat_df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Attach D1–D6 to feat_df. Returns (df, source) where source is 'mat' or
    'mda-lite'."""
    mat = load_mat_dimensions()
    if mat is not None:
        merged = feat_df.merge(mat, on="id", how="left")
        if merged[DIMS].notna().all().all():
            return merged, "mat"
        # incomplete coverage -> fall back rather than emit NaNs
    return features.add_biber_dimensions(feat_df), "mda-lite"


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "export":
        d = export_corpus_for_mat()
        print(f"Exported corpus to {d} ({len(list(d.glob('*.txt')))} files). "
              "Now run MAT over this folder (see README).")
    else:
        mat = load_mat_dimensions()
        print("MAT results found." if mat is not None
              else "No parseable MAT results; pipeline will use MDA-lite.")
