"""
Publication-quality figure generation.

Produces a 7-figure set (300 dpi) from the saved analysis artifacts in
results/tables/ and results/results.json, so figures can be regenerated without
re-running the whole pipeline:

    python -m src.figures

Figure set (each self-explanatory, non-redundant — see results/figures/figure_captions.md):
    1  corpus design: text length by prompt cline
    2  LDA of stylometric space, coloured by prompt cline (RQ1)
    3  Biber 6-dimension heatmap by prompt cline (RQ1)
    4  Biber Dimension 1 gradient by prompt cline (RQ1, headline)
    5  prompt-sensitivity ranking of features (RQ1)
    6  RQ2 detection accuracy: invariant vs full feature set
    7  RQ2 residual-fingerprint markers: model vs human means
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C

DPI = 300
PALETTE = "colorblind"
GROUP_ORDER = C.PROMPT_GROUPS                       # baseline, formality, ...
NICE = {"baseline": "baseline", "formality": "formality", "audience": "audience",
        "involvement": "involvement", "density": "density", "persona": "persona"}


def _style():
    sns.set_theme(context="paper", style="whitegrid", palette=PALETTE,
                  font_scale=1.15)
    plt.rcParams.update({
        "figure.dpi": DPI, "savefig.dpi": DPI, "savefig.bbox": "tight",
        "axes.titleweight": "bold", "axes.titlesize": 13,
        "axes.labelsize": 11, "font.family": "DejaVu Sans",
        "axes.edgecolor": "#444444", "axes.linewidth": 0.8,
    })


def _load():
    t = C.TABLES_DIR
    data = {
        "results": json.loads((C.RESULTS_DIR / "results.json").read_text(encoding="utf-8")),
        "llm": pd.read_csv(t / "llm_features.csv"),
        "sens": pd.read_csv(t / "rq1_sensitivity.csv"),
        "lda": pd.read_csv(t / "rq1_lda_projection.csv"),
        "dim": pd.read_csv(t / "rq1_dimension_by_group.csv", index_col=0),
        "markers": pd.read_csv(t / "rq2_marker_means.csv"),
    }
    return data


def _order(df, col="prompt_group"):
    present = [g for g in GROUP_ORDER if g in df[col].unique()]
    return present


# ---------------------------------------------------------------------------
def fig1_corpus_design(d):
    df = d["llm"].copy()
    order = _order(df)
    plt.figure(figsize=(8, 5))
    ax = sns.boxplot(data=df, x="prompt_group", y="n_words", order=order,
                     hue="prompt_group", legend=False, width=0.6, fliersize=0)
    sns.stripplot(data=df, x="prompt_group", y="n_words", order=order,
                  color="#222222", size=3, alpha=0.5, jitter=0.2)
    ax.set_xlabel("prompt cline"); ax.set_ylabel("text length (words)")
    ax.set_title("Fig 1. Corpus design: text length by prompt cline")
    plt.xticks(rotation=20)
    _save("fig1_corpus_design.png")


def fig2_lda(d):
    lda = d["lda"]; acc = d["results"]["rq1"]["lda_cv_accuracy"]
    plt.figure(figsize=(8, 6))
    ax = sns.scatterplot(data=lda, x="LD1", y="LD2", hue="prompt_group",
                         hue_order=_order(lda), style="prompt_group",
                         s=70, edgecolor="white", linewidth=0.4)
    ax.set_title("Fig 2. LDA of stylometric feature space by prompt cline")
    ax.set_xlabel("LD1"); ax.set_ylabel("LD2")
    ax.legend(title="prompt cline", bbox_to_anchor=(1.02, 1), loc="upper left",
              frameon=False)
    ax.text(0.02, 0.98, f"5-fold CV prompt recovery = {acc*100:.0f}%\n(chance = {100/16:.1f}%)",
            transform=ax.transAxes, va="top", ha="left", fontsize=9,
            bbox=dict(boxstyle="round", fc="white", ec="#888888", alpha=0.9))
    _save("fig2_lda_prompts.png")


def fig3_dimension_heatmap(d):
    dim = d["dim"].reindex(_order_index(d["dim"]))
    plt.figure(figsize=(8, 5))
    vmax = np.nanmax(np.abs(dim.values))
    ax = sns.heatmap(dim, cmap="RdBu_r", center=0, vmin=-vmax, vmax=vmax,
                     annot=True, fmt=".2f", linewidths=0.5, linecolor="white",
                     cbar_kws={"label": "mean standardized score"})
    ax.set_title("Fig 3. Biber dimensions by prompt cline")
    ax.set_xlabel("Biber dimension"); ax.set_ylabel("prompt cline")
    _save("fig3_dimension_heatmap.png")


def fig4_dimension1(d):
    df = d["llm"].copy()
    order = _order(df)
    dims = [c for c in ["D1", "D2", "D5"] if c in df.columns]
    titles = {"D1": "D1  Involved (+) vs Informational (-)",
              "D2": "D2  Narrative (+)", "D5": "D5  Abstract (+)"}
    fig, axes = plt.subplots(1, len(dims), figsize=(5.2 * len(dims), 5),
                             squeeze=False, sharex=True)
    for ax, dim in zip(axes[0], dims):
        sns.boxplot(data=df, x="prompt_group", y=dim, order=order, ax=ax,
                    hue="prompt_group", legend=False, width=0.6, fliersize=0)
        sns.stripplot(data=df, x="prompt_group", y=dim, order=order, ax=ax,
                      color="#222222", size=3, alpha=0.45, jitter=0.2)
        ax.axhline(0, color="#888888", lw=0.8, ls="--")
        ax.set_title(titles.get(dim, dim)); ax.set_xlabel(""); ax.set_ylabel("score")
        ax.tick_params(axis="x", rotation=35)
    fig.suptitle("Fig 4. Register gradients across prompt clines (Biber dimensions)",
                 fontweight="bold", fontsize=13)
    _save("fig4_dimension_gradients.png")


def fig5_sensitivity(d):
    sens = d["sens"].copy().sort_values("F_prompt", ascending=False)
    top = sens.head(15).iloc[::-1]
    plt.figure(figsize=(8, 6.5))
    colors = ["#cc6677" if p < 0.05 else "#bbbbbb" for p in top["p_fdr"]]
    plt.barh(top["feature"], top["F_prompt"], color=colors, edgecolor="#444444",
             linewidth=0.4)
    plt.xscale("log")
    plt.xlabel("prompt-sensitivity  (between/within F-ratio, log scale)")
    plt.title("Fig 5. Most prompt-sensitive stylometric features")
    plt.text(0.98, 0.04, "red = significant (FDR < .05)", transform=plt.gca().transAxes,
             ha="right", va="bottom", fontsize=9, color="#cc6677")
    _save("fig5_prompt_sensitivity.png")


def fig6_rq2_accuracy(d):
    r2 = d["results"]["rq2"]
    labels = [f"Invariant features\n(n={r2['n_invariant_features']})",
              "All features\n(n=%d)" % d["results"]["corpus"]["n_features"]]
    accs = [r2["invariant_clf_accuracy"], r2["full_clf_accuracy"]]
    cis = [r2["invariant_clf_ci95"], r2["full_clf_ci95"]]
    err = [[a - c[0] for a, c in zip(accs, cis)], [c[1] - a for a, c in zip(accs, cis)]]
    plt.figure(figsize=(6.5, 5.5))
    bars = plt.bar(labels, accs, yerr=err, capsize=8, width=0.55,
                   color=["#cc6677", "#4477aa"], edgecolor="#222222", linewidth=0.6)
    plt.axhline(0.5, color="#888888", ls="--", lw=1)
    plt.text(1.45, 0.51, "chance (0.5)", color="#666666", fontsize=9, ha="right")
    plt.ylim(0.4, 1.02); plt.ylabel("10-fold CV accuracy (model vs human)")
    plt.title("Fig 6. RQ2: a residual fingerprint survives prompt variation")
    for b, a in zip(bars, accs):
        plt.text(b.get_x() + b.get_width() / 2, a + 0.012, f"{a*100:.1f}%",
                 ha="center", va="bottom", fontweight="bold")
    _save("fig6_rq2_accuracy.png")


def fig7_rq2_markers(d):
    m = d["markers"].head(10).copy()
    long = m.melt(id_vars="feature", value_vars=["llm_mean", "human_mean"],
                  var_name="corpus", value_name="rate")
    long["corpus"] = long["corpus"].map({"llm_mean": "model (claude-opus-4-8)",
                                          "human_mean": "human (reference)"})
    plt.figure(figsize=(8.5, 6))
    ax = sns.barplot(data=long, y="feature", x="rate", hue="corpus",
                     palette=["#cc6677", "#4477aa"], edgecolor="#333333", linewidth=0.4)
    ax.set_xlabel("relative frequency"); ax.set_ylabel("")
    ax.set_title("Fig 7. RQ2 residual-fingerprint markers: model vs human")
    ax.legend(title="", frameon=False, loc="lower right")
    _save("fig7_rq2_markers.png")


# ---------------------------------------------------------------------------
def _order_index(dim_df):
    return [g for g in GROUP_ORDER if g in dim_df.index]


def _save(name):
    out = C.FIGURES_DIR / name
    plt.savefig(out)
    plt.close()
    print(f"  wrote {out.relative_to(C.RESULTS_DIR)}")


CAPTIONS = """# Figure captions

**Figure 1. Corpus design: text length by prompt cline.** Distribution of text
length (words) for each of the six prompt clines in the {n_llm}-text model corpus.
The density cline (very-concise / moderate / elaborative prompts) drives the
largest length variation; length is itself the single most prompt-sensitive
feature (Fig 5).

**Figure 2. LDA of the stylometric feature space, coloured by prompt cline.**
Linear-discriminant projection of all texts onto the first two discriminant axes.
Clines occupy partially distinct regions; a 5-fold cross-validated classifier
recovers the originating prompt at {lda:.0f}% (chance = {chance:.1f}%, 1 of 16),
confirming partial but incomplete separation (RQ1).

**Figure 3. Biber dimensions by prompt cline.** Mean standardized score for each
prompt cline on each of Biber's six dimensions. The strong left-to-right contrast
on Dimension 1 (Involved vs Informational) is the clearest register effect.

**Figure 4. Register gradients across prompt clines.** Per-text distributions on
Biber Dimensions 1, 2 and 5. Dimension 1 shows an orderly gradient from the
involvement and formality clines (involved pole) to the density, persona and
audience clines (informational pole) (RQ1, headline result).

**Figure 5. Most prompt-sensitive stylometric features.** Top 15 features ranked
by the between-prompt / within-prompt variance ratio (one-way F, log scale).
Content- and involvement-related features dominate; many function words rank low
(prompt-invariant), as predicted. Red bars are significant at FDR < .05.

**Figure 6. A residual fingerprint survives prompt variation (RQ2).** Ten-fold
cross-validated accuracy of a random forest separating model output from a
length-matched human reference, using only the prompt-invariant features versus
the full feature set. Both far exceed chance (0.5); even the invariant-only
classifier reaches {inv:.1f}%.

**Figure 7. Residual-fingerprint markers: model vs human.** Mean relative
frequency of the strongest discriminating features in the model corpus versus the
human reference, illustrating the lower third-person/past-tense function-word
density that characterises the model's prompt-invariant signature.
"""


def generate_all():
    _style()
    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    # clear stale figures
    for old in C.FIGURES_DIR.glob("*.png"):
        old.unlink()
    d = _load()
    print("Generating figures ...")
    fig1_corpus_design(d)
    fig2_lda(d)
    fig3_dimension_heatmap(d)
    fig4_dimension1(d)
    fig5_sensitivity(d)
    fig6_rq2_accuracy(d)
    fig7_rq2_markers(d)
    caps = CAPTIONS.format(
        n_llm=d["results"]["corpus"]["n_llm_texts"],
        lda=d["results"]["rq1"]["lda_cv_accuracy"] * 100,
        chance=100 / 16,
        inv=d["results"]["rq2"]["invariant_clf_accuracy"] * 100,
    )
    (C.FIGURES_DIR / "figure_captions.md").write_text(caps, encoding="utf-8")
    print(f"  wrote {(C.FIGURES_DIR / 'figure_captions.md').relative_to(C.RESULTS_DIR)}")


if __name__ == "__main__":
    generate_all()
