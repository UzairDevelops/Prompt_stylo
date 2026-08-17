"""
Feature extraction (article Section 3.3), three layers:

  Layer 1  Classical stylometric features
  Layer 2  Biber Multi-Dimensional features + 6 dimension composites ("MDA-lite")
  Layer 3  Diversity / naturalness features

IMPLEMENTATION NOTES (deviations from article 3.3, documented in Methodology):
  * Tokenisation/POS tagging use NLTK (punkt + averaged_perceptron_tagger,
    Penn Treebank tags) rather than spaCy 3.7 en_core_web_trf, because the
    transformer model was not installable offline. Penn tags are mapped to a
    coarse set for the POS-distribution feature.
  * Layer 2 is a faithful re-implementation of a subset of Biber's (1988) 67
    features and his 6 dimensions, not Nini's MAT/Java tagger. Dimension scores
    are z-score composites with Biber's sign loadings, standardised over the
    pooled corpus. They are internally consistent and directionally comparable
    to the MDA literature but are not numerically identical to MAT output.
  * Layer 3 collocational naturalness is scored against Brown bigrams (log-Dice)
    rather than the BNC.
"""
from __future__ import annotations

import math
import re
import sys
import zlib
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C

# ---------------------------------------------------------------------------
# Lexicons
# ---------------------------------------------------------------------------
FUNCTION_WORDS = [
    "the", "of", "and", "a", "to", "in", "is", "was", "he", "for", "it", "with",
    "as", "his", "on", "be", "at", "by", "i", "this", "had", "not", "are", "but",
    "from", "or", "have", "an", "they", "which", "one", "you", "were", "her",
    "all", "she", "there", "would", "their", "we", "him", "been", "has", "when",
    "who", "will", "more", "no", "if", "out", "so", "said", "what", "up", "its",
    "about", "into", "than", "them", "can", "only", "other", "new", "some",
    "could", "time", "these", "two", "may", "then", "do", "first", "any", "my",
    "now", "such", "like", "our", "over", "man", "me", "even", "most", "made",
    "after", "also", "did", "many", "before", "must", "through", "back", "years",
    "where", "much", "your", "way", "well", "down", "should", "because", "each",
    "just", "those", "people", "mr", "how", "too", "little", "state", "good",
    "very", "make", "world", "still", "own", "see", "men", "work", "long", "here",
]

FIRST_PERSON = {"i", "me", "my", "mine", "myself", "we", "us", "our", "ours", "ourselves"}
SECOND_PERSON = {"you", "your", "yours", "yourself", "yourselves"}
THIRD_PERSON = {"he", "him", "his", "himself", "she", "her", "hers", "herself",
                "it", "its", "itself", "they", "them", "their", "theirs", "themselves"}
DEMONSTRATIVES = {"this", "that", "these", "those"}

PRIVATE_VERBS = {"think", "believe", "know", "feel", "felt", "assume", "doubt",
                 "imagine", "suppose", "guess", "realize", "realise", "wonder",
                 "remember", "hope", "mean", "understand", "consider", "decide"}
PUBLIC_VERBS = {"say", "said", "tell", "told", "announce", "claim", "report",
                "state", "declare", "explain", "mention", "argue", "suggest", "note"}
SUASIVE_VERBS = {"agree", "ask", "command", "demand", "propose", "recommend",
                 "suggest", "urge", "insist", "request", "require", "advise"}

POSSIBILITY_MODALS = {"can", "may", "might", "could"}
NECESSITY_MODALS = {"must", "should", "ought"}
PREDICTION_MODALS = {"will", "would", "shall", "'ll", "'d"}

CONJUNCTS = {"however", "therefore", "thus", "moreover", "furthermore", "hence",
             "nevertheless", "consequently", "accordingly", "besides", "instead",
             "meanwhile", "otherwise", "nonetheless", "indeed", "overall"}
CAUSATIVE_SUB = {"because", "since", "as"}
CONDITIONAL_SUB = {"if", "unless"}
OTHER_SUB = {"although", "though", "while", "whereas", "whether", "until", "before",
             "after", "when", "whenever", "wherever", "so"}
EMPHATICS = {"just", "really", "so", "very", "real", "most", "more", "such",
             "simply", "certainly", "definitely"}
HEDGES = {"maybe", "perhaps", "somewhat", "somehow", "kind", "sort", "almost",
          "apparently", "roughly", "probably", "possibly"}
AMPLIFIERS = {"absolutely", "completely", "totally", "utterly", "entirely",
              "extremely", "highly", "deeply", "fully", "greatly", "incredibly"}
DISCOURSE_PARTICLES = {"well", "now", "anyway", "anyhow", "ok", "okay"}
NOMINAL_SUFFIXES = ("tion", "sion", "ment", " ness", "ness", "ity", "ities",
                    "ance", "ence", "ship", "ism")

PUNCT_MARKS = [",", ";", ":", "-", "--", "(", ")", "!", "?", ".", "'", '"']

# ---------------------------------------------------------------------------
# PTB -> coarse POS map
# ---------------------------------------------------------------------------
def _coarse(tag: str) -> str:
    if tag.startswith("NN"):
        return "NOUN"
    if tag.startswith("VB") or tag == "MD":
        return "VERB"
    if tag.startswith("JJ"):
        return "ADJ"
    if tag.startswith("RB") or tag == "WRB":
        return "ADV"
    if tag.startswith("PRP") or tag in ("WP", "WP$"):
        return "PRON"
    if tag in ("DT", "PDT", "WDT"):
        return "DET"
    if tag == "IN":
        return "ADP"
    if tag == "CC":
        return "CONJ"
    if tag == "CD":
        return "NUM"
    if tag in (".", ",", ":", "(", ")", "``", "''", "#", "$",
               "-LRB-", "-RRB-", "HYPH", "NFP", "SYM"):   # last group: spaCy/PTB punct
        return "PUNCT"
    return "X"

COARSE_TAGS = ["NOUN", "VERB", "ADJ", "ADV", "PRON", "DET", "ADP", "CONJ", "NUM", "X"]


# ---------------------------------------------------------------------------
# NLTK helpers
# ---------------------------------------------------------------------------
def _ensure_nltk():
    import nltk
    needed = [("punkt", "tokenizers/punkt"),
              ("punkt_tab", "tokenizers/punkt_tab"),
              ("averaged_perceptron_tagger", "taggers/averaged_perceptron_tagger"),
              ("averaged_perceptron_tagger_eng", "taggers/averaged_perceptron_tagger_eng")]
    for pkg, path in needed:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg, quiet=True)


@lru_cache(maxsize=1)
def _spacy_nlp():
    """Load the configured spaCy model once, or return None if unavailable."""
    from src import capabilities as caps
    name = caps.spacy_model()
    if not name:
        return None
    import spacy
    # parser + tagger needed; disable NER for speed
    return spacy.load(name, disable=["ner", "lemmatizer"])


def _analyze(text):
    """Dispatch to the spaCy backend if available, else NLTK.

    Returns (sents, sent_word_counts, all_tokens, tagged, words_lower, doc),
    where `tagged` is a list of (token, Penn-Treebank-tag) aligned to
    `all_tokens`, and `doc` is the spaCy Doc (for dependency features) or None.
    Both backends emit Penn-Treebank tags, so all downstream logic is identical.
    """
    nlp = _spacy_nlp()
    if nlp is not None:
        return _analyze_spacy(text, nlp)
    return _analyze_nltk(text)


def _analyze_nltk(text):
    from nltk.tokenize import sent_tokenize, word_tokenize
    from nltk import pos_tag
    sents = sent_tokenize(text)
    sent_word_counts = []
    all_tokens = []
    for s in sents:
        toks = word_tokenize(s)
        words = [t for t in toks if re.search(r"[A-Za-z]", t)]
        sent_word_counts.append(len(words))
        all_tokens.extend(toks)
    tagged = pos_tag(all_tokens)
    words_lower = [t.lower() for t in all_tokens if re.search(r"[A-Za-z]", t)]
    return sents, sent_word_counts, all_tokens, tagged, words_lower, None


def _analyze_spacy(text, nlp):
    doc = nlp(text)
    sents = [s.text for s in doc.sents]
    sent_word_counts = [sum(1 for t in s if re.search(r"[A-Za-z]", t.text))
                        for s in doc.sents]
    all_tokens = [t.text for t in doc]
    tagged = [(t.text, t.tag_) for t in doc]            # tag_ is Penn Treebank
    words_lower = [t.text.lower() for t in doc if re.search(r"[A-Za-z]", t.text)]
    return sents, sent_word_counts, all_tokens, tagged, words_lower, doc


def _rate(count, total, per=100.0):
    return per * count / total if total else 0.0


# ---------------------------------------------------------------------------
# Brown bigram reference for Layer-3 naturalness
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _brown_bigram_stats():
    import nltk
    try:
        nltk.data.find("corpora/brown")
    except LookupError:
        nltk.download("brown", quiet=True)
    from nltk.corpus import brown
    words = [w.lower() for w in brown.words() if re.search(r"[a-z]", w.lower())]
    uni = Counter(words)
    bi = Counter(zip(words, words[1:]))
    return uni, bi, len(words)


# ---------------------------------------------------------------------------
# Main per-text extractor
# ---------------------------------------------------------------------------
def extract_features(text: str) -> dict:
    _ensure_nltk()
    sents, swc, tokens, tagged, words, doc = _analyze(text)
    n_words = len(words) or 1
    n_sents = len(sents) or 1
    tags = [t for _, t in tagged]
    coarse = [_coarse(t) for t in tags]
    wl = words  # alias

    f = {}

    # ---- Layer 1: lexical ----
    types = set(wl)
    f["ttr"] = len(types) / n_words
    f["mattr"] = _mattr(wl, window=50)
    hapax = sum(1 for w, c in Counter(wl).items() if c == 1)
    f["hapax_rate"] = hapax / n_words
    f["mean_word_len"] = np.mean([len(w) for w in wl]) if wl else 0.0

    # ---- Layer 1: syntactic ----
    f["mean_sent_len"] = float(np.mean(swc)) if swc else 0.0
    f["sent_len_sd"] = float(np.std(swc)) if len(swc) > 1 else 0.0   # burstiness
    # clauses ~ finite verbs + subordinators
    n_finite = sum(1 for t in tags if t in ("VBD", "VBP", "VBZ", "MD"))
    f["clauses_per_sent"] = n_finite / n_sents

    # ---- Layer 1: POS distribution (coarse, rel. freq) ----
    cc = Counter(c for c in coarse if c != "PUNCT")
    tot_pos = sum(cc.values()) or 1
    for tg in COARSE_TAGS:
        f[f"pos_{tg.lower()}"] = cc.get(tg, 0) / tot_pos

    # ---- Layer 1: function words (top-N rel. freq) ----
    wc = Counter(wl)
    for fw in FUNCTION_WORDS:
        f[f"fw_{fw}"] = wc.get(fw, 0) / n_words

    # ---- Layer 1: punctuation ----
    punct_counter = Counter(t for t in tokens if t in PUNCT_MARKS)
    f["comma_rate"] = _rate(punct_counter.get(",", 0), n_words)
    f["semicolon_rate"] = _rate(punct_counter.get(";", 0), n_words)
    f["dash_rate"] = _rate(punct_counter.get("--", 0) + punct_counter.get("-", 0), n_words)
    f["paren_rate"] = _rate(punct_counter.get("(", 0) + punct_counter.get(")", 0), n_words)
    f["punct_entropy"] = _entropy(list(punct_counter.values()))

    # ---- Layer 2: Biber features (rate per 100 words unless noted) ----
    def cnt(words_set):
        return sum(1 for w in wl if w in words_set)

    f["b_noun"] = _rate(cc.get("NOUN", 0), n_words)
    f["b_prep"] = _rate(sum(1 for t in tags if t == "IN"), n_words)
    f["b_attr_adj"] = _rate(_attr_adj(tags), n_words)
    f["b_first_person"] = _rate(cnt(FIRST_PERSON), n_words)
    f["b_second_person"] = _rate(cnt(SECOND_PERSON), n_words)
    f["b_third_person"] = _rate(cnt(THIRD_PERSON), n_words)
    f["b_demonstrative"] = _rate(cnt(DEMONSTRATIVES), n_words)
    f["b_private_verb"] = _rate(cnt(PRIVATE_VERBS), n_words)
    f["b_public_verb"] = _rate(cnt(PUBLIC_VERBS), n_words)
    f["b_suasive_verb"] = _rate(cnt(SUASIVE_VERBS), n_words)
    f["b_present"] = _rate(sum(1 for t in tags if t in ("VBP", "VBZ")), n_words)
    f["b_past"] = _rate(sum(1 for t in tags if t == "VBD"), n_words)
    f["b_perfect"] = _rate(_perfect_aspect(wl, tags), n_words)
    f["b_poss_modal"] = _rate(cnt(POSSIBILITY_MODALS), n_words)
    f["b_nec_modal"] = _rate(cnt(NECESSITY_MODALS), n_words)
    f["b_pred_modal"] = _rate(cnt(PREDICTION_MODALS), n_words)
    f["b_infinitive"] = _rate(_infinitives(wl, tags), n_words)
    f["b_nominalization"] = _rate(_nominalizations(wl, tags), n_words)
    f["b_passive"] = _rate(_passives(wl, tags), n_words)
    f["b_conjunct"] = _rate(cnt(CONJUNCTS), n_words)
    f["b_causative_sub"] = _rate(cnt(CAUSATIVE_SUB), n_words)
    f["b_conditional_sub"] = _rate(cnt(CONDITIONAL_SUB), n_words)
    f["b_other_sub"] = _rate(cnt(OTHER_SUB), n_words)
    f["b_emphatic"] = _rate(cnt(EMPHATICS), n_words)
    f["b_hedge"] = _rate(cnt(HEDGES), n_words)
    f["b_amplifier"] = _rate(cnt(AMPLIFIERS), n_words)
    f["b_discourse_particle"] = _rate(cnt(DISCOURSE_PARTICLES), n_words)
    f["b_contraction"] = _rate(_contractions(tokens), n_words)
    f["b_wh_relative"] = _rate(sum(1 for t in tags if t in ("WP", "WDT", "WP$")), n_words)
    f["b_adverb"] = _rate(cc.get("ADV", 0), n_words)
    f["b_word_len"] = f["mean_word_len"]
    f["b_ttr"] = f["ttr"]

    # ---- Layer 3: diversity / naturalness ----
    f["compression_ratio"] = _compression_ratio(text)
    # True dependency-tree-shape diversity when spaCy parsed the text (article
    # spec); otherwise a coarse-POS-trigram proxy (documented fallback).
    f["syntactic_diversity"] = (_dep_tree_diversity(doc) if doc is not None
                                else _pos_trigram_diversity(coarse))
    f["collocational_naturalness"] = _logdice_naturalness(wl)

    return f


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _mattr(words, window=50):
    if len(words) < window:
        return len(set(words)) / len(words) if words else 0.0
    ratios = []
    for i in range(len(words) - window + 1):
        win = words[i:i + window]
        ratios.append(len(set(win)) / window)
    return float(np.mean(ratios))


def _entropy(counts):
    total = sum(counts)
    if total == 0:
        return 0.0
    ps = [c / total for c in counts if c > 0]
    return float(-sum(p * math.log2(p) for p in ps))


def _attr_adj(tags):
    n = 0
    for i in range(len(tags) - 1):
        if tags[i].startswith("JJ") and tags[i + 1].startswith("NN"):
            n += 1
    return n


def _perfect_aspect(words, tags):
    n = 0
    for i in range(len(words) - 1):
        if words[i] in ("have", "has", "had"):
            # find next verb tag
            if i + 1 < len(tags) and tags[i + 1] == "VBN":
                n += 1
    return n


def _infinitives(words, tags):
    n = 0
    for i in range(len(words) - 1):
        if words[i] == "to" and i + 1 < len(tags) and tags[i + 1] == "VB":
            n += 1
    return n


def _nominalizations(words, tags):
    n = 0
    for w, t in zip(words, tags):
        if t.startswith("NN") and len(w) > 5 and w.endswith(
                ("tion", "sion", "ment", "ness", "ity", "ities", "ance", "ence", "ism")):
            n += 1
    return n


def _passives(words, tags):
    be = {"be", "been", "being", "is", "are", "was", "were", "am"}
    n = 0
    for i in range(len(words) - 1):
        if words[i] in be:
            for j in (i + 1, i + 2):
                if j < len(tags) and tags[j] == "VBN":
                    n += 1
                    break
    return n


def _contractions(tokens):
    return sum(1 for t in tokens if t.startswith("'") or t in ("n't", "'s", "'re",
              "'ve", "'ll", "'d", "'m"))


def _compression_ratio(text):
    raw = text.encode("utf-8")
    if not raw:
        return 0.0
    comp = zlib.compress(raw, 9)
    return len(comp) / len(raw)   # lower => more repetitive/redundant


def _pos_trigram_diversity(coarse):
    seq = [c for c in coarse if c != "PUNCT"]
    if len(seq) < 3:
        return 0.0
    tris = list(zip(seq, seq[1:], seq[2:]))
    return len(set(tris)) / len(tris)


def _dep_tree_diversity(doc):
    """Proportion of unique dependency 'productions' (head POS -> sorted child
    deps) over all productions in the text. The canonical syntactic-tree
    diversity measure, available only when spaCy has parsed the text."""
    productions = []
    for tok in doc:
        children = sorted(c.dep_ for c in tok.children)
        productions.append(f"{tok.pos_}:{tok.dep_}->({','.join(children)})")
    if not productions:
        return 0.0
    return len(set(productions)) / len(productions)


def _logdice_naturalness(words):
    uni, bi, _ = _brown_bigram_stats()
    scores = []
    for a, b in zip(words, words[1:]):
        fa, fb, fab = uni.get(a, 0), uni.get(b, 0), bi.get((a, b), 0)
        if fa and fb:
            ld = 14 + math.log2((2 * fab + 1) / (fa + fb))   # smoothed log-Dice
            scores.append(ld)
    return float(np.mean(scores)) if scores else 0.0


# ---------------------------------------------------------------------------
# Biber dimensions (z-score composites with Biber sign loadings)
# ---------------------------------------------------------------------------
DIMENSIONS = {
    # D1 Involved (+) vs Informational (-)
    "D1": {"+": ["b_private_verb", "b_first_person", "b_second_person",
                 "b_present", "b_contraction", "b_emphatic", "b_hedge",
                 "b_discourse_particle", "b_demonstrative", "b_poss_modal"],
           "-": ["b_noun", "b_word_len", "b_prep", "b_ttr", "b_attr_adj"]},
    # D2 Narrative (+) vs non-narrative (-)
    "D2": {"+": ["b_past", "b_third_person", "b_perfect", "b_public_verb"],
           "-": ["b_present", "b_attr_adj"]},
    # D3 Explicit/elaborated (+) vs situation-dependent (-) reference
    "D3": {"+": ["b_wh_relative", "b_nominalization", "b_prep"],
           "-": ["b_adverb"]},
    # D4 Overt persuasion / argumentation
    "D4": {"+": ["b_infinitive", "b_pred_modal", "b_suasive_verb",
                 "b_conditional_sub", "b_nec_modal", "b_poss_modal"],
           "-": []},
    # D5 Abstract (+) vs non-abstract (-)
    "D5": {"+": ["b_conjunct", "b_passive", "b_other_sub", "b_nominalization"],
           "-": []},
    # D6 On-line informational elaboration
    "D6": {"+": ["b_causative_sub", "b_demonstrative", "b_wh_relative",
                 "b_conjunct"],
           "-": []},
}


def add_biber_dimensions(feat_df: pd.DataFrame) -> pd.DataFrame:
    """Standardise Biber features over the pooled set, then form signed composites."""
    df = feat_df.copy()
    bcols = sorted({c for d in DIMENSIONS.values() for c in d["+"] + d["-"]})
    z = (df[bcols] - df[bcols].mean()) / df[bcols].std(ddof=0).replace(0, 1)
    for dim, loads in DIMENSIONS.items():
        score = np.zeros(len(df))
        for c in loads["+"]:
            score += z[c].values
        for c in loads["-"]:
            score -= z[c].values
        df[dim] = score
    return df


# ---------------------------------------------------------------------------
# Batch
# ---------------------------------------------------------------------------
def featurize(df_texts: pd.DataFrame, text_col="text", id_col="id") -> pd.DataFrame:
    feats = []
    for _, row in df_texts.iterrows():
        d = extract_features(row[text_col])
        d[id_col] = row[id_col]
        feats.append(d)
    fdf = pd.DataFrame(feats).set_index(id_col)
    # carry metadata columns
    meta_cols = [c for c in df_texts.columns if c not in (text_col,)]
    meta = df_texts.set_index(id_col)[[c for c in meta_cols if c != id_col]]
    out = meta.join(fdf)
    return out.reset_index()


FEATURE_PREFIXES = ("ttr", "mattr", "hapax", "mean_", "sent_", "clauses",
                    "pos_", "fw_", "comma", "semicolon", "dash", "paren",
                    "punct_", "b_", "compression", "collocational")


def feature_columns(df: pd.DataFrame):
    drop = {"id", "topic", "topic_kind", "prompt", "prompt_group", "seed",
            "text", "source", "label"}
    return [c for c in df.columns if c not in drop and not c.startswith("D")
            and df[c].dtype != object]


if __name__ == "__main__":
    s = ("I really think this little cup of coffee is just wonderful. "
         "It warms my hands and I love how it smells in the morning.")
    fe = extract_features(s)
    print(f"{len(fe)} features extracted. Sample:")
    for k in ["ttr", "mean_sent_len", "b_first_person", "compression_ratio",
              "collocational_naturalness"]:
        print(f"  {k}: {fe[k]:.4f}")
