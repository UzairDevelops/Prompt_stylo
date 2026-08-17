# Prompt-Induced Stylometric Drift — executable pipeline

This repository implements and executes the study described in `../Article.txt`:
*does prompt wording reshape an LLM's stylometric profile, and does a residual
model-specific fingerprint survive prompt variation?*

It is a complete, reproducible pipeline: corpus → feature extraction → RQ1/RQ2
analysis → tables, figures, and `results.json`.

## What actually ran

The article's design calls for ~480 texts from a frontier model via API, scored
with spaCy + Nini's MAT against the BNC/COCA/BAWE. No inference API or those
tools were available in the build environment, so the executed run made four
transparent substitutions (all documented in the updated Methodology, §3, and
Limitations, §6):

| Article design | Executed run |
|---|---|
| Claude Opus 4.7 / GPT-5.2 via API | **claude-opus-4-8** (the model running the pipeline) |
| 10 seeds → 480 texts | **3 seeds → 144 texts** (~14k words) |
| spaCy 3.7 `en_core_web_trf` | **NLTK** punkt + perceptron POS tagger |
| Nini's MAT (67 Biber features) | **"MDA-lite"**: documented Biber-feature subset + z-score dimension composites |
| BNC / COCA / BAWE reference | **NLTK Brown** corpus, genre- **and length-matched** |

The Anthropic-API generation path is retained in `src/generation.py`, so setting
`ANTHROPIC_API_KEY` and raising `SEEDS` in `config.py` re-runs the full design
unchanged.

## Headline results (this run)

- **RQ1** — 98/179 features (54.7%) show a significant prompt effect (topic-controlled
  mixed-effects, FDR < .05). MANOVA Pillai's trace = 4.71, F(180,1536) = 5.51, p < .001.
  LDA recovers the prompt at 59% (chance 6.25%). Clear Biber **Dimension 1** gradient:
  involvement cline +6.80 → density cline −3.57.
- **RQ2** — against a **length-matched** human reference, and after dropping 5 features
  that are degenerate in the (self-authored) model corpus (dash/parenthesis rates +
  era-specific tokens), a random forest on only the 40 *least* prompt-sensitive features
  still separates model from human at **89.2%** (95% CI 84.0–94.4); full-feature 96.5%.
  Evidence for a residual "aidiolect". (Earlier unmatched version gave an inflated 94.4%;
  a residual era/genre difference in Brown remains — see §6.)

## Layout

```
config.py              topics, prompts, decoding, run parameters
src/generation.py      API generator + embedded-corpus loader
src/reference_corpus.py human reference from Brown (genre-matched)
src/features.py        Layer 1 (classical) / 2 (Biber MDA-lite) / 3 (diversity)
src/analysis_rq1.py    sensitivity F-ratios, mixed-effects, MANOVA, LDA
src/analysis_rq2.py    random-forest LLM-vs-human on invariant features
src/run_all.py         orchestrator
src/figures.py         publication-quality figure set (300 dpi) from saved results
src/capabilities.py    runtime backend detection (spaCy / MAT / corpora)
src/mat_adapter.py     export corpus for MAT + read MAT dimension output
data/corpus/           the 144 authored LLM texts (JSON)
data/reference/        cached human reference
results/               results.json, tables/, figures/
```

## Figures (`results/figures/`, regenerate with `python -m src.figures`)

A 7-figure set (300 dpi), captions in `results/figures/figure_captions.md`:

| # | File | Shows |
|---|------|-------|
| 1 | `fig1_corpus_design.png` | text length by prompt cline (design + density-cline effect) |
| 2 | `fig2_lda_prompts.png` | LDA of feature space by prompt cline (RQ1 separability) |
| 3 | `fig3_dimension_heatmap.png` | Biber 6 dimensions × 6 clines heatmap (RQ1) |
| 4 | `fig4_dimension_gradients.png` | Biber D1/D2/D5 distributions by cline (RQ1 headline gradient) |
| 5 | `fig5_prompt_sensitivity.png` | most prompt-sensitive features (F-ratio) |
| 6 | `fig6_rq2_accuracy.png` | RQ2 detection accuracy: invariant vs full features |
| 7 | `fig7_rq2_markers.png` | RQ2 residual-fingerprint markers: model vs human |

## Run it

```bash
pip install -r requirements.txt
python scripts/setup_environment.py     # downloads NLTK data, prints active backends
python -m src.run_all                   # writes results/results.json, tables/, figures/
```

Deterministic given the corpus (`RANDOM_STATE = 42`). Check which backends are
active at any time with:

```bash
python -m src.capabilities
```

## Reproducing with the canonical tools

The pipeline **auto-detects** the canonical tools named in the paper and uses
them when present, falling back to the substitutes otherwise. Nothing else in
the code changes — the same `python -m src.run_all` picks them up, and
`results.json → backends` records exactly which were used. Force any backend via
the flags in `config.py`.

**1. spaCy (canonical POS tagging + dependency parse).** Either:
```bash
python scripts/setup_environment.py --spacy          # installs spaCy + the model
# or manually:
pip install spacy && python -m spacy download en_core_web_trf
```
Once a model is installed, `features.py` switches from NLTK to spaCy
automatically and computes *true* dependency-tree-shape diversity instead of the
POS-trigram proxy. Override the model name with `config.SPACY_MODEL`.

**2. MAT (canonical Biber dimensions; Nini 2019).** MAT is a Java GUI app, so the
step is semi-manual:
```bash
python -m src.mat_adapter export        # writes data/corpus_txt/<id>.txt
```
Run MAT over that folder (needs a JDK), let it produce its statistics output,
then set `config.MAT_RESULTS_DIR` to MAT's output folder and re-run
`python -m src.run_all`. The pipeline reads MAT's six dimension scores per text
and uses them in place of the in-house "MDA-lite" composites. The loader is
tolerant of MAT's CSV header variations (see `src/mat_adapter.py`).

**3. BNC / COCA / BAWE (canonical human reference).** These are licensed and not
redistributed here. Obtain local copies, then point `config.REFERENCE_PATHS` at
them, e.g.:
```python
REFERENCE_PATHS = {
    "bnc":  {"description": r"D:\corpora\bnc\desc", "exposition": r"D:\corpora\bnc\expo"},
    "coca": r"D:\corpora\coca",      # a single dir is shared across topic-kinds
    "bawe": r"D:\corpora\bawe",
}
REFERENCE_SOURCE = "auto"            # or force "bnc"/"coca"/"bawe"
```
Each path may be a directory of `.txt` files or a `{topic_kind: dir}` mapping.
The reference is length-matched to the model corpus regardless of source.

> The results checked in here were produced on the **fallback** stack (NLTK +
> MDA-lite + Brown), because the build environment had none of the canonical
> tools. Re-running with the tools above is expected to shift the exact numbers
> (especially the Biber dimension scale and the RQ2 markers) while leaving the
> qualitative findings intact.
