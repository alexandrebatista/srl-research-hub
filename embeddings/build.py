"""Build ``fasttext-wiki-en.json``: the words of every predicate name and their vectors.

The preprocessing is TransBoostler's (Luca et al., 2021–2024): split the name into words
with ekphrasis' English word statistics, expand the abbreviations below, tag the parts of
speech with NLTK and lemmatize each word (verbs as verbs, the rest as nouns), keeping
"as". The vectors are fastText's, pre-trained on Wikipedia. It needs packages the
library does not:

    pip install ekphrasis nltk
    python -c "import nltk; [nltk.download(p) for p in ('wordnet', 'omw-1.4', 'averaged_perceptron_tagger_eng', 'stopwords')]"

and reads the vector file from standard input, so the 6.6 GB file need not be kept. It
stops once every word has a vector, usually well before the end of the file:

    curl -sSL https://dl.fbaipublicfiles.com/fasttext/vectors-wiki/wiki.en.vec | python embeddings/build.py

Words with no vector are left out of ``vectors``.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATASETS = HERE.parent / "datasets"

# TransBoostler's abbreviations.py.
ABBREVIATIONS = {
    "ta": "teaching assistant", "temp": "temporary", "bib": "bibliography", "chem": "chemical",
    "aff": "affiliation", "gp": "genotype phenotype", "loc": "location", "com": "complex",
    "enz": "enzyme", "fun": "function", "phe": "phenotype",
}


def predicate_names() -> list[str]:
    names = set()
    for modes in DATASETS.glob("*/fold00/modes.pl"):
        names |= {line.split("(")[0].strip() for line in modes.read_text().split() if "(" in line}
    return sorted(names)


def words_of(names: list[str]) -> dict[str, list[str]]:
    from ekphrasis.classes.segmenter import Segmenter
    from nltk import pos_tag
    from nltk.corpus import wordnet
    from nltk.stem import WordNetLemmatizer

    segmenter, lemmatizer = Segmenter(corpus="english"), WordNetLemmatizer()
    tags = defaultdict(lambda: wordnet.NOUN, {"V": wordnet.VERB})
    out = {}
    for name in names:
        words = []
        for word in segmenter.segment(name).split():
            words += ABBREVIATIONS.get(word, word).split()
        out[name] = [w if w == "as" else lemmatizer.lemmatize(w, tags[tag[0]]) for w, tag in pos_tag(words)]
    return out


def vectors_of(words: set[str], lines) -> dict[str, list[float]]:
    """Read a word2vec text file; keep the first vector of each wanted word."""
    out = {}
    next(lines)  # header: count and dimension
    for raw in lines:
        word, _, rest = raw.decode("utf-8", "ignore").rstrip().partition(" ")
        if word in words and word not in out:
            out[word] = [float(x) for x in rest.split()]
            if len(out) == len(words):  # the file is sorted by frequency: stop early
                break
    return out


def main() -> None:
    tokens = words_of(predicate_names())
    wanted = {w.lower().strip() for ws in tokens.values() for w in ws}
    vectors = vectors_of(wanted, iter(sys.stdin.buffer))
    (HERE / "fasttext-wiki-en.json").write_text(json.dumps(
        {"tokens": tokens, "vectors": dict(sorted(vectors.items()))}, separators=(",", ":")
    ) + "\n")
    missing = sorted(wanted - set(vectors))
    print(f"{len(tokens)} predicates, {len(vectors)} words with a vector, missing: {missing}")


if __name__ == "__main__":
    main()
