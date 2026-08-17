"""
RQ2: Does a residual stylometric fingerprint persist across all prompt
conditions when LLM output is compared against human reference texts?

Procedure (article 3.4, RQ2):
  Train a random forest (500 trees) to separate LLM output (all texts) from a
  length-matched human reference corpus, using ONLY the bottom-quartile prompt-
  sensitive features identified in RQ1 (i.e. the prompt-invariant features).
  Report 10-fold CV accuracy + 95% CI and feature importances. A full-feature
  classifier is also reported as a ceiling for comparison.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C


def invariant_features(sensitivity_df: pd.DataFrame, quantile=None):
    """Bottom-quartile (least prompt-sensitive) features by F_prompt."""
    q = C.INVARIANT_QUANTILE if quantile is None else quantile
    thr = sensitivity_df["F_prompt"].quantile(q)
    inv = sensitivity_df[sensitivity_df["F_prompt"] <= thr]["feature"].tolist()
    return inv


def _classify(X, y, n_trees=None):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    n_trees = n_trees or C.RF_N_TREES
    clf = RandomForestClassifier(n_estimators=n_trees, random_state=C.RANDOM_STATE,
                                 n_jobs=-1)
    skf = StratifiedKFold(n_splits=C.CV_FOLDS, shuffle=True, random_state=C.RANDOM_STATE)
    scores = cross_val_score(clf, X, y, cv=skf, scoring="accuracy")
    clf.fit(X, y)   # refit on all data for importances
    mean = float(scores.mean())
    sd = float(scores.std(ddof=1))
    ci = 1.96 * sd / np.sqrt(len(scores))
    return {
        "cv_accuracy": mean,
        "cv_sd": sd,
        "ci95": [round(mean - ci, 4), round(mean + ci, 4)],
        "fold_scores": [round(s, 4) for s in scores],
        "clf": clf,
    }


def run_rq2(llm_feat: pd.DataFrame, human_feat: pd.DataFrame, cols,
            invariant_cols):
    # pooled dataset
    a = llm_feat.copy(); a["label"] = "llm"
    b = human_feat.copy(); b["label"] = "human"
    common = [c for c in cols if c in a.columns and c in b.columns]

    # Feature hygiene: drop features that are degenerate (≈zero variance) WITHIN
    # the LLM corpus. In a self-authored corpus their separating power is an
    # orthographic artifact (e.g. the model never emitting dashes/parentheses)
    # rather than a robustly sampled model property, which would otherwise
    # inflate the human-vs-model classifier. See Methodology §3.4 / Limitations §6.
    eps = 1e-9
    degenerate = [c for c in common if a[c].std(ddof=0) <= eps]
    common = [c for c in common if c not in degenerate]

    pooled = pd.concat([a[common + ["label"]], b[common + ["label"]]],
                       ignore_index=True)
    y = (pooled["label"] == "llm").astype(int).values

    inv = [c for c in invariant_cols if c in common]

    res_inv = _classify(pooled[inv].values, y)
    res_full = _classify(pooled[common].values, y)

    imp = pd.DataFrame({
        "feature": inv,
        "importance": res_inv["clf"].feature_importances_,
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    # also report human vs llm means on top invariant markers
    marker_means = []
    for feat in imp["feature"].head(15):
        marker_means.append({
            "feature": feat,
            "llm_mean": round(float(a[feat].mean()), 4),
            "human_mean": round(float(b[feat].mean()), 4),
        })

    return {
        "n_llm": int(len(a)), "n_human": int(len(b)),
        "n_degenerate_dropped": len(degenerate),
        "degenerate_features": degenerate,
        "n_invariant_features": len(inv),
        "invariant_features": inv,
        "invariant_clf": {k: v for k, v in res_inv.items() if k != "clf"},
        "full_clf": {k: v for k, v in res_full.items() if k != "clf"},
        "feature_importance": imp,
        "marker_means": pd.DataFrame(marker_means),
    }
