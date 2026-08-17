"""
Corpus generation / loading.

Two modes:
  1. API mode (generate_via_api): reproduces the article's design by calling a
     frontier model. Activated only if ANTHROPIC_API_KEY is set. Kept here so a
     future run with a key can regenerate the full 480-text corpus.
  2. Embedded mode (load_corpus): loads the authored corpus shipped in
     data/corpus/corpus_T*.json. This is what the project runs by default,
     because no API key was available in the build environment.

Both modes return a pandas DataFrame with columns:
    id, topic, topic_kind, prompt, prompt_group, seed, text
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C


SYSTEM_PROMPT = (
    "You are generating short texts for a linguistics study. "
    f"Write approximately {C.DECODING['target_words']} words. "
    "Output only the requested text with no preamble, no title, and no "
    "meta-commentary."
)


def build_user_prompt(topic_key: str, prompt_key: str) -> str:
    subject = C.TOPICS[topic_key]["subject"]
    return C.PROMPTS[prompt_key]["cue"].format(subject=subject)


# ---------------------------------------------------------------------------
# API mode (reproduces article design; requires ANTHROPIC_API_KEY)
# ---------------------------------------------------------------------------
def generate_via_api(model: str | None = None, seeds=None) -> pd.DataFrame:
    import anthropic  # imported lazily

    model = model or C.MODEL_UNDER_STUDY
    seeds = seeds or C.SEEDS
    client = anthropic.Anthropic()
    rows = []
    for tkey in C.TOPICS:
        for pkey in C.PROMPTS:
            for seed in seeds:
                user = build_user_prompt(tkey, pkey)
                resp = client.messages.create(
                    model=model,
                    max_tokens=600,
                    temperature=C.DECODING["temperature"],
                    top_p=C.DECODING["top_p"],
                    system=SYSTEM_PROMPT,
                    messages=[{"role": "user", "content": user}],
                )
                text = "".join(b.text for b in resp.content if b.type == "text")
                rows.append(_row(tkey, pkey, seed, text))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Embedded mode (default for this run)
# ---------------------------------------------------------------------------
def load_corpus() -> pd.DataFrame:
    rows = []
    files = sorted(C.CORPUS_DIR.glob("corpus_T*.json"))
    if not files:
        raise FileNotFoundError(
            f"No corpus files in {C.CORPUS_DIR}. Either author them or run "
            "generate_via_api() with an API key."
        )
    for f in files:
        for rec in json.loads(f.read_text(encoding="utf-8")):
            rows.append(
                _row(rec["topic"], rec["prompt"], rec["seed"], rec["text"].strip())
            )
    df = pd.DataFrame(rows).sort_values(["topic", "prompt", "seed"]).reset_index(drop=True)
    return df


def _row(tkey, pkey, seed, text):
    return {
        "id": f"{tkey}_{pkey}_s{seed}",
        "topic": tkey,
        "topic_kind": C.TOPICS[tkey]["kind"],
        "prompt": pkey,
        "prompt_group": C.PROMPTS[pkey]["group"],
        "seed": seed,
        "text": text,
    }


def get_corpus() -> pd.DataFrame:
    """Prefer API regeneration when a key exists; otherwise load embedded."""
    if os.environ.get("ANTHROPIC_API_KEY"):
        return generate_via_api()
    return load_corpus()


if __name__ == "__main__":
    df = load_corpus()
    print(f"Loaded {len(df)} texts.")
    print(df.groupby(["topic", "prompt_group"]).size())
