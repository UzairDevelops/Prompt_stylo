# Figure captions

**Figure 1. Corpus design: text length by prompt cline.** Distribution of text
length (words) for each of the six prompt clines in the 144-text model corpus.
The density cline (very-concise / moderate / elaborative prompts) drives the
largest length variation; length is itself the single most prompt-sensitive
feature (Fig 5).

**Figure 2. LDA of the stylometric feature space, coloured by prompt cline.**
Linear-discriminant projection of all texts onto the first two discriminant axes.
Clines occupy partially distinct regions; a 5-fold cross-validated classifier
recovers the originating prompt at 59% (chance = 6.2%, 1 of 16),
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
classifier reaches 89.2%.

**Figure 7. Residual-fingerprint markers: model vs human.** Mean relative
frequency of the strongest discriminating features in the model corpus versus the
human reference, illustrating the lower third-person/past-tense function-word
density that characterises the model's prompt-invariant signature.
