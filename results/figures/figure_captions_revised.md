# Figure captions (revised manuscript)

**Figure 1. Corpus design: text length by prompt cline.** Distribution of text
length (words) for each of the six prompt clines in the 144-text model corpus.
The density cline (very-concise / moderate / elaborative prompts) drives the
largest length variation; length is itself the single most prompt-sensitive
feature (Fig 5). Note that only the elaborative prompt approaches the 150-word
target set in the system prompt (Section 4.4).

**Figure 2. LDA of the stylometric feature space, coloured by prompt cline.**
Linear-discriminant projection of all texts onto the first two discriminant axes
under the pre-specified unregularised estimator, which recovers the originating
prompt at 59.0% under 5-fold cross-validation (chance = 6.25%, 1 of 16). With
179 features and 144 texts this estimator is not properly identified; a
Ledoit-Wolf shrinkage solution reaches 83.3%, and cell-grouped folds 65.3%,
against a label-permutation null of 6.3% (Table 1). Clines occupy partially
distinct regions, confirming partial but incomplete separation (RQ1).

**Figure 3. Biber dimensions by prompt cline.** Mean standardized score for each
prompt cline on each of Biber's six dimensions. The strong left-to-right contrast
on Dimension 1 (Involved vs Informational) is the clearest register effect.
Scores are MDA-lite composites in corpus-internal units and are not on Biber's
published scale (Section 3.4.2); ordering and spacing, not magnitude, are the
finding.

**Figure 4. Register gradients across prompt clines.** Per-text distributions on
Biber Dimensions 1, 2 and 5, in corpus-internal units. Dimension 1 shows an
orderly gradient from the involvement and formality clines (involved pole) to the
density, persona and audience clines (informational pole). The rank order is
unchanged when text length is partialled out (Spearman rho = 1.00; Table 1).
This is the study's headline RQ1 result.

**Figure 5. Most prompt-sensitive stylometric features.** Top 15 features ranked
by the between-prompt / within-prompt variance ratio (one-way F, log scale).
Content- and involvement-related features dominate; many function words rank low
(prompt-invariant), as predicted. Red bars are significant at FDR < .05.

**Figure 6. A prompt-invariant signal separates model output from the human
reference (RQ2).** Ten-fold cross-validated accuracy of a random forest
separating model output from a length-matched human reference, using only the
prompt-invariant features versus the full feature set, against a majority-class
baseline of 0.5. The invariant-only classifier reaches 89.2% (Wilson 85.1-92.3%).
Because the reference is the Brown corpus (1961) and only one model was sampled,
this figure is an upper bound on machine-human discriminability and is not
evidence of a model-specific signature (Sections 4.3 and 7.1).

**Figure 7. Prompt-invariant discriminating markers: model vs human.** Mean
relative frequency of the strongest discriminating features in the model corpus
versus the human reference. The lower third-person and past-tense function-word
density in the model corpus is consistent with an authorship difference but is
also exactly what a 1961-versus-2026 era difference would produce; the two are
not separable in this design (Section 3.6).
