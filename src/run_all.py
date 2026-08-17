"""
End-to-end pipeline for the Prompt-Induced Stylometric Drift study.

  load LLM corpus  ->  featurize  ->  add Biber dimensions
  build human reference  ->  featurize
  RQ1 (sensitivity, mixed-effects, MANOVA, LDA, dimension gradients)
  RQ2 (random-forest LLM-vs-human on prompt-invariant features)
  write results.json + CSV tables + PNG figures

Run:  python -m src.run_all     (from the project root)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
from src import generation, reference_corpus, features, mat_adapter, capabilities
from src import figures
from src import analysis_rq1 as rq1
from src import analysis_rq2 as rq2


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(str(type(o)))


def main():
    C.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print(capabilities.report())
    print()

    print("[1/6] Loading LLM corpus ...")
    llm = generation.get_corpus()
    print(f"      {len(llm)} LLM texts "
          f"({llm['topic'].nunique()} topics x {llm['prompt'].nunique()} prompts "
          f"x {llm['seed'].nunique()} seeds)")
    llm["n_words"] = llm["text"].str.split().apply(len)

    print("[2/6] Building length-matched human reference corpus ...")
    length_targets = llm.groupby("topic_kind")["n_words"].apply(list).to_dict()
    human = reference_corpus.build_reference(length_targets=length_targets, force=True)
    human["n_words"] = human["text"].str.split().apply(len)
    print(f"      {len(human)} human texts; mean words "
          f"{human['n_words'].mean():.1f} (LLM {llm['n_words'].mean():.1f})")

    print("[3/6] Extracting features (this is the slow step) ...")
    llm_feat = features.featurize(llm)
    llm_feat, dim_source = mat_adapter.attach_dimensions(llm_feat)
    print(f"      Biber dimensions from: {dim_source}")
    human_feat = features.featurize(human)

    cols = features.feature_columns(llm_feat)
    print(f"      {len(cols)} numeric features per text")
    llm_feat.to_csv(C.TABLES_DIR / "llm_features.csv", index=False)
    human_feat.to_csv(C.TABLES_DIR / "human_features.csv", index=False)

    print("[4/6] RQ1: prompt-induced variation ...")
    r1 = rq1.run_rq1(llm_feat, cols)
    r1["sensitivity"].to_csv(C.TABLES_DIR / "rq1_sensitivity.csv", index=False)
    r1["mixed_effects"].to_csv(C.TABLES_DIR / "rq1_mixed_effects.csv", index=False)
    r1["lda_projection"].to_csv(C.TABLES_DIR / "rq1_lda_projection.csv", index=False)
    r1["dimension_table"].to_csv(C.TABLES_DIR / "rq1_dimension_by_group.csv")

    print("[5/6] RQ2: residual fingerprint vs. human reference ...")
    inv = rq2.invariant_features(r1["sensitivity"])
    r2 = rq2.run_rq2(llm_feat, human_feat, cols, inv)
    r2["feature_importance"].to_csv(C.TABLES_DIR / "rq2_feature_importance.csv", index=False)
    r2["marker_means"].to_csv(C.TABLES_DIR / "rq2_marker_means.csv", index=False)

    print("[6/6] results.json + figures ...")

    sig_mixed = int((r1["mixed_effects"]["p_fdr"] < 0.05).sum())
    n_features = len(cols)
    summary = {
        "model_under_study": C.MODEL_UNDER_STUDY,
        "backends": {**capabilities.summary(), "biber_dimensions_used": dim_source},
        "decoding": C.DECODING,
        "corpus": {
            "n_llm_texts": int(len(llm)),
            "n_human_texts": int(len(human)),
            "n_topics": int(llm["topic"].nunique()),
            "n_prompts": int(llm["prompt"].nunique()),
            "n_seeds": int(llm["seed"].nunique()),
            "llm_total_words": int(llm["n_words"].sum()),
            "llm_mean_words": round(float(llm["n_words"].mean()), 1),
            "human_mean_words": round(float(human["n_words"].mean()), 1),
            "n_features": n_features,
        },
        "rq1": {
            "n_features_sig_mixed_fdr05": sig_mixed,
            "pct_features_sig_mixed_fdr05": round(100 * sig_mixed / n_features, 1),
            "manova": r1["manova"],
            "lda_cv_accuracy": round(r1["lda_cv_accuracy"], 4),
            "top10_sensitive": r1["sensitivity"].head(10)[
                ["feature", "F_prompt", "p_fdr"]].to_dict("records"),
            "bottom10_invariant": r1["sensitivity"].tail(10)[
                ["feature", "F_prompt", "p_fdr"]].to_dict("records"),
            "dimension_by_group": json.loads(r1["dimension_table"].to_json(orient="index")),
        },
        "rq2": {
            "n_degenerate_dropped": r2["n_degenerate_dropped"],
            "degenerate_features": r2["degenerate_features"],
            "human_mean_words": round(float(human["n_words"].mean()), 1),
            "n_invariant_features": r2["n_invariant_features"],
            "invariant_clf_accuracy": round(r2["invariant_clf"]["cv_accuracy"], 4),
            "invariant_clf_ci95": r2["invariant_clf"]["ci95"],
            "full_clf_accuracy": round(r2["full_clf"]["cv_accuracy"], 4),
            "full_clf_ci95": r2["full_clf"]["ci95"],
            "top_markers": r2["marker_means"].to_dict("records"),
        },
    }
    (C.RESULTS_DIR / "results.json").write_text(
        json.dumps(summary, indent=2, default=_jsonable), encoding="utf-8")

    figures.generate_all()   # publication-quality figure set from saved artifacts

    print("\n==== SUMMARY ====")
    print(json.dumps(summary, indent=2, default=_jsonable))
    return summary


if __name__ == "__main__":
    main()
