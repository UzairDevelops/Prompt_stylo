"""
RQ1: To what extent does prompt wording produce statistically distinguishable
stylometric profiles, and which features carry that variation vs. stay invariant?

Procedures (article 3.4, RQ1):
  (i)  per-feature linear mixed-effects model: feature ~ prompt (fixed) + (1|topic)
       -> likelihood-ratio test of the prompt fixed effect vs. a null model;
       a one-way MANOVA-style test (Pillai) on a reduced feature set; and an LDA
       projection of the corpus in feature space coloured by prompt.
  (ii) per-feature prompt-sensitivity score = between-prompt / within-prompt
       variance (one-way F over prompt), ranking features most->least sensitive.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as cfg  # NB: not 'C' — that name is patsy's categorical fn used in formulas
import src.features as feats  # noqa: E402

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# (ii) prompt-sensitivity F-ratios  (also identifies invariant features)
# ---------------------------------------------------------------------------
def sensitivity_scores(df: pd.DataFrame, cols) -> pd.DataFrame:
    rows = []
    groups_idx = [g.index for _, g in df.groupby("prompt")]
    for c in cols:
        samples = [df.loc[idx, c].values for idx in groups_idx]
        # guard against all-constant feature
        if np.allclose(np.concatenate(samples), np.concatenate(samples)[0]):
            F, p = 0.0, 1.0
        else:
            F, p = stats.f_oneway(*samples)
        rows.append({"feature": c, "F_prompt": float(F), "p_value": float(p)})
    out = pd.DataFrame(rows).sort_values("F_prompt", ascending=False).reset_index(drop=True)
    # Benjamini-Hochberg FDR
    out["p_fdr"] = _bh_fdr(out["p_value"].values)
    return out


def _bh_fdr(pvals):
    p = np.asarray(pvals, float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(ranked, 0, 1)
    return out


# ---------------------------------------------------------------------------
# (i) per-feature mixed-effects models with topic random effect
# ---------------------------------------------------------------------------
def mixed_effects_prompt(df: pd.DataFrame, cols) -> pd.DataFrame:
    import statsmodels.formula.api as smf
    rows = []
    for c in cols:
        d = df[[c, "prompt", "topic"]].rename(columns={c: "y"}).copy()
        if d["y"].std() == 0:
            rows.append({"feature": c, "lrt_chi2": 0.0, "df": 0, "p_value": 1.0})
            continue
        try:
            full = smf.mixedlm("y ~ C(prompt)", d, groups=d["topic"]).fit(reml=False)
            null = smf.mixedlm("y ~ 1", d, groups=d["topic"]).fit(reml=False)
            lr = 2 * (full.llf - null.llf)
            ddf = len(cfg.PROMPTS) - 1
            p = stats.chi2.sf(lr, ddf) if lr > 0 else 1.0
            rows.append({"feature": c, "lrt_chi2": float(lr), "df": ddf, "p_value": float(p)})
        except Exception:
            rows.append({"feature": c, "lrt_chi2": np.nan, "df": np.nan, "p_value": np.nan})
    out = pd.DataFrame(rows)
    valid = out["p_value"].notna()
    out.loc[valid, "p_fdr"] = _bh_fdr(out.loc[valid, "p_value"].values)
    return out.sort_values("lrt_chi2", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# (i) multivariate test (MANOVA, Pillai's trace) on a reduced feature set
# ---------------------------------------------------------------------------
def manova_prompt(df: pd.DataFrame, cols, k=12):
    from statsmodels.multivariate.manova import MANOVA
    # pick the k most variable, low-collinearity features to keep MANOVA stable
    sub = _select_for_manova(df, cols, k)
    safe = {f"v{i}": c for i, c in enumerate(sub)}
    dd = df[["prompt"]].copy()
    for v, c in safe.items():
        dd[v] = df[c].values
    formula = " + ".join(safe.keys()) + " ~ C(prompt)"
    m = MANOVA.from_formula(formula, data=dd)
    res = m.mv_test()
    tbl = res.results["C(prompt)"]["stat"]
    pillai = tbl.loc["Pillai's trace"]
    return {
        "features_used": list(sub),
        "pillai_trace": float(pillai["Value"]),
        "F": float(pillai["F Value"]),
        "num_df": float(pillai["Num DF"]),
        "den_df": float(pillai["Den DF"]),
        "p_value": float(pillai["Pr > F"]),
    }


def _select_for_manova(df, cols, k):
    var = df[cols].var().sort_values(ascending=False)
    selected = []
    for c in var.index:
        if len(selected) >= k:
            break
        if all(abs(np.corrcoef(df[c], df[s])[0, 1]) < 0.85 for s in selected):
            selected.append(c)
    return selected


# ---------------------------------------------------------------------------
# (i) LDA projection coloured by prompt
# ---------------------------------------------------------------------------
def lda_projection(df: pd.DataFrame, cols):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import cross_val_score
    X = StandardScaler().fit_transform(df[cols].values)
    y = df["prompt"].values
    lda = LinearDiscriminantAnalysis(n_components=2)
    coords = lda.fit_transform(X, y)
    # leave-one-out-ish CV accuracy of prompt recovery from features
    acc = cross_val_score(
        LinearDiscriminantAnalysis(), X, y, cv=5).mean()
    proj = pd.DataFrame({"id": df["id"].values, "prompt": y,
                         "prompt_group": df["prompt_group"].values,
                         "topic": df["topic"].values,
                         "LD1": coords[:, 0], "LD2": coords[:, 1]})
    return proj, float(acc)


# ---------------------------------------------------------------------------
# Dimension means by prompt group (for register-gradient claims)
# ---------------------------------------------------------------------------
def dimension_table(df: pd.DataFrame):
    dims = [d for d in ["D1", "D2", "D3", "D4", "D5", "D6"] if d in df.columns]
    return df.groupby("prompt_group")[dims].mean().round(3)


def run_rq1(df: pd.DataFrame, cols):
    sens = sensitivity_scores(df, cols)
    mixed = mixed_effects_prompt(df, cols)
    manova = manova_prompt(df, cols)
    proj, lda_acc = lda_projection(df, cols)
    dim_tbl = dimension_table(df)
    return {
        "sensitivity": sens,
        "mixed_effects": mixed,
        "manova": manova,
        "lda_projection": proj,
        "lda_cv_accuracy": lda_acc,
        "dimension_table": dim_tbl,
    }
