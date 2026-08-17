"""
Runtime capability detection.

Central place that decides which backend each stage uses, so the rest of the
pipeline can simply ask `caps.spacy_model()` / `caps.mat_results()` /
`caps.reference_source()` and get either the canonical tool or the documented
fallback. Nothing here installs anything; it only detects what is present.

Run `python -m src.capabilities` for a human-readable report.
"""
from __future__ import annotations

import importlib.util
import shutil
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as cfg


# ---------------------------------------------------------------------------
# spaCy
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def spacy_available() -> bool:
    return importlib.util.find_spec("spacy") is not None


@lru_cache(maxsize=1)
def spacy_model() -> str | None:
    """Return the name of an installed spaCy model (preferred first), or None."""
    if not (cfg.USE_SPACY and spacy_available()):
        return None
    import spacy
    candidates = [cfg.SPACY_MODEL] + [m for m in cfg.SPACY_MODEL_FALLBACKS
                                      if m != cfg.SPACY_MODEL]
    for name in candidates:
        if spacy.util.is_package(name):
            return name
    return None


# ---------------------------------------------------------------------------
# Java + MAT
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def java_available() -> bool:
    return shutil.which(getattr(cfg, "JAVA_BIN", "java") or "java") is not None


@lru_cache(maxsize=1)
def mat_results() -> Path | None:
    """Return the MAT results directory if configured and present, else None."""
    if not cfg.USE_MAT or not cfg.MAT_RESULTS_DIR:
        return None
    p = Path(cfg.MAT_RESULTS_DIR)
    return p if p.exists() else None


# ---------------------------------------------------------------------------
# Reference corpus
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def reference_source() -> str:
    """Resolve which human-reference source to use: bnc/coca/bawe or brown."""
    src = (cfg.REFERENCE_SOURCE or "auto").lower()
    if src in ("bnc", "coca", "bawe"):
        if _path_ok(cfg.REFERENCE_PATHS.get(src)):
            return src
        return "brown"            # forced licensed source missing -> fallback
    if src == "brown":
        return "brown"
    # auto: first available licensed corpus, else brown
    for name in ("bnc", "coca", "bawe"):
        if _path_ok(cfg.REFERENCE_PATHS.get(name)):
            return name
    return "brown"


def _path_ok(p) -> bool:
    if not p:
        return False
    if isinstance(p, dict):
        return any(_path_ok(v) for v in p.values())
    return Path(p).exists()


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def summary() -> dict:
    sm = spacy_model()
    return {
        "pos_parser": f"spaCy ({sm})" if sm else "NLTK (fallback)",
        "spacy_available": spacy_available(),
        "spacy_model": sm,
        "biber_dimensions": "MAT" if mat_results() else "MDA-lite (fallback)",
        "java_available": java_available(),
        "mat_results_dir": str(mat_results()) if mat_results() else None,
        "reference_source": reference_source(),
    }


def report() -> str:
    s = summary()
    lines = [
        "Prompt-Stylometry — active backends",
        "-" * 40,
        f"  POS / parsing     : {s['pos_parser']}",
        f"  Biber dimensions  : {s['biber_dimensions']}",
        f"  Human reference   : {s['reference_source']}"
        + ("" if s["reference_source"] != "brown" else "  (licensed corpora not configured)"),
        "",
        "Detail:",
        f"  spaCy installed   : {s['spacy_available']}  model={s['spacy_model']}",
        f"  Java on PATH      : {s['java_available']}",
        f"  MAT results dir   : {s['mat_results_dir']}",
    ]
    if not s["spacy_model"]:
        lines += ["", "To enable spaCy (canonical):",
                  "  pip install spacy && python -m spacy download en_core_web_trf"]
    if not s["mat_results_dir"]:
        lines += ["", "To enable MAT (canonical): see README 'Reproducing with MAT'."]
    if s["reference_source"] == "brown":
        lines += ["", "To use BNC/COCA/BAWE: set paths in config.REFERENCE_PATHS."]
    return "\n".join(lines)


if __name__ == "__main__":
    print(report())
