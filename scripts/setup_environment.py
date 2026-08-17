"""
One-shot environment setup for replicators.

  python scripts/setup_environment.py            # NLTK data + capability report
  python scripts/setup_environment.py --spacy    # also install spaCy + model (canonical)

This script never installs anything unless you pass an explicit flag, so it is
safe to run for a quick capability check. The default run only downloads the
small NLTK datasets the fallback pipeline needs, then prints which backends are
active. Use --spacy to bring the pipeline up to the canonical spaCy backend.

MAT and the licensed reference corpora (BNC/COCA/BAWE) cannot be auto-installed
(MAT is a Java GUI; the corpora are licensed); the report tells you how to wire
them in via config.py. See README 'Reproducing with the canonical tools'.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

NLTK_DATA = ["punkt", "punkt_tab", "averaged_perceptron_tagger",
             "averaged_perceptron_tagger_eng", "brown", "gutenberg"]


def install_nltk_data():
    import nltk
    for pkg in NLTK_DATA:
        ok = nltk.download(pkg, quiet=True)
        print(f"  nltk:{pkg:<35} {'ok' if ok else 'FAILED'}")


def install_spacy(model: str):
    print(f"Installing spaCy and model '{model}' ...")
    subprocess.run([sys.executable, "-m", "pip", "install", "spacy"], check=True)
    r = subprocess.run([sys.executable, "-m", "spacy", "download", model])
    if r.returncode != 0:
        print(f"  '{model}' download failed; trying en_core_web_sm ...")
        subprocess.run([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spacy", action="store_true",
                    help="install spaCy and the configured model (canonical POS/parse backend)")
    args = ap.parse_args()

    print("Downloading NLTK data ...")
    install_nltk_data()

    if args.spacy:
        import config as cfg
        install_spacy(cfg.SPACY_MODEL)

    print()
    from src import capabilities
    print(capabilities.report())


if __name__ == "__main__":
    main()
