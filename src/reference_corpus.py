"""
Human reference corpus for RQ2.

The article uses BNC/COCA (descriptive, expository) and BAWE (narrative). Those
are not redistributable, so this self-contained replication substitutes genre-
matched passages from the NLTK Brown corpus, a standard balanced corpus of
published American English:

    descriptive / expository  ->  Brown 'news', 'learned', 'belles_lettres'
    narrative                 ->  Brown 'fiction', 'romance', 'adventure'

To remove the length confound flagged in an earlier version, the reference is
LENGTH-MATCHED to the LLM corpus: for every LLM text we assemble one human
passage of the same topic-kind and (very nearly) the same word count, by
consuming a shuffled stream of Brown sentences and trimming to the target word
count. This yields a 1:1, length- and genre-matched human corpus. Cached to
data/reference/reference.json.
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
from src import capabilities as caps

GENRE_MAP = {
    "description": ["news", "belles_lettres", "learned"],
    "exposition": ["learned", "news", "belles_lettres"],
    "narration": ["fiction", "romance", "adventure"],
}

CACHE = C.REFERENCE_DIR / "reference.json"


def _ensure_nltk():
    import nltk
    for pkg, path in [("brown", "corpora/brown"), ("punkt", "tokenizers/punkt"),
                      ("punkt_tab", "tokenizers/punkt_tab")]:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg, quiet=True)


def _brown_stream(categories, rng):
    """Shuffled list of token-lists drawn from the given Brown categories."""
    from nltk.corpus import brown
    fileids = []
    for cat in categories:
        fileids.extend(brown.fileids(categories=cat))
    rng.shuffle(fileids)
    sents = []
    for fid in fileids:
        sents.extend([list(s) for s in brown.sents(fid)])
    return sents


# --- licensed corpora (BNC / COCA / BAWE), read from user-provided paths ------
def _list_txt(path):
    p = Path(path)
    if p.is_dir():
        return sorted(p.rglob("*.txt"))
    if p.is_file():
        return [p]
    return []


def _resolve_source_paths(source):
    """Return {topic_kind: [files]} for a licensed source, honouring either a
    {topic_kind: dir} mapping or a single directory shared across kinds."""
    p = C.REFERENCE_PATHS.get(source)
    if isinstance(p, dict):
        return {k: _list_txt(v) for k, v in p.items() if v}
    files = _list_txt(p) if p else []
    return {k: files for k in GENRE_MAP}     # shared pool across kinds


def _files_stream(files, rng):
    """Sentence-tokenise plain-text files into shuffled token-lists."""
    from nltk.tokenize import sent_tokenize, word_tokenize
    sents = []
    for f in files:
        try:
            txt = Path(f).read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        for s in sent_tokenize(txt):
            sents.append(word_tokenize(s))
    rng.shuffle(sents)
    return sents


def _build_streams(source, rng):
    """Return {topic_kind: [token_list, ...]} for the resolved source."""
    if source == "brown":
        return {k: _brown_stream(GENRE_MAP[k], rng) for k in GENRE_MAP}
    by_kind = _resolve_source_paths(source)
    streams = {}
    for k in GENRE_MAP:
        files = by_kind.get(k, [])
        # different shuffle per kind so a shared pool yields distinct passages
        r = random.Random(hash((source, k)) & 0xFFFFFFFF)
        streams[k] = _files_stream(files, r)
    return streams


def _wordcount(tokens):
    return sum(1 for t in tokens if any(ch.isalnum() for ch in t))


def _passage_of_length(stream, cursor, target, rng):
    """Consume sentences from stream[cursor:] until ~target words; trim to target.

    Returns (passage_text, new_cursor). Wraps to the start of the stream (with a
    reshuffle) if it runs out, so the builder never starves."""
    buf, wc = [], 0
    n = len(stream)
    steps = 0
    while wc < target and steps < n:
        if cursor >= n:               # wrap around
            rng.shuffle(stream)
            cursor = 0
        s = stream[cursor]
        cursor += 1
        steps += 1
        buf.extend(s)
        wc += _wordcount(s)
    # trim token buffer so its word count == target (keep trailing punctuation)
    out, words = [], 0
    for tok in buf:
        out.append(tok)
        if any(ch.isalnum() for ch in tok):
            words += 1
            if words >= target:
                break
    # include any immediately following punctuation
    j = len(out)
    while j < len(buf) and not any(ch.isalnum() for ch in buf[j]):
        out.append(buf[j]); j += 1
    return _detokenize(out), cursor


def _detokenize(tokens):
    text = " ".join(tokens)
    text = re.sub(r"\s+([,.;:!?')\]])", r"\1", text)
    text = re.sub(r"([(\[])\s+", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_reference(length_targets=None, seed=None, force=False) -> pd.DataFrame:
    """Build a length- and genre-matched human reference.

    length_targets: dict {topic_kind: [word_count, ...]} taken from the LLM
    corpus. If None, falls back to a fixed target for the standard cell count.
    """
    if CACHE.exists() and not force:
        return pd.DataFrame(json.loads(CACHE.read_text(encoding="utf-8")))

    _ensure_nltk()
    seed = C.RANDOM_STATE if seed is None else seed
    rng = random.Random(seed)

    source = caps.reference_source()          # bnc / coca / bawe / brown
    streams = _build_streams(source, rng)

    if length_targets is None:
        n = len(C.PROMPTS) * len(C.SEEDS)
        length_targets = {k: [C.DECODING["target_words"]] * n for k in GENRE_MAP}

    rows = []
    for kind, targets in length_targets.items():
        stream = streams.get(kind) or _brown_stream(GENRE_MAP[kind], rng)
        cursor = 0
        for i, target in enumerate(targets):
            passage, cursor = _passage_of_length(stream, cursor, int(target), rng)
            rows.append({
                "id": f"H_{kind[:4]}_{i:03d}",
                "source": source,
                "topic_kind": kind,
                "label": "human",
                "text": passage,
            })
    df = pd.DataFrame(rows)
    CACHE.write_text(df.to_json(orient="records", indent=2), encoding="utf-8")
    return df


if __name__ == "__main__":
    df = build_reference(force=True)
    print(f"Built {len(df)} human reference texts.")
    print(df.groupby("topic_kind").size())
    print("Mean words:", df["text"].str.split().apply(len).mean().round(1))
