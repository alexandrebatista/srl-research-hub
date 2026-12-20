# Word embeddings of predicate names

`fasttext-wiki-en.json` holds what TransBoostler (Luca et al., 2021–2024) needs to map
predicates by meaning, for every predicate of the hub's [datasets](../datasets/README.md):

- `tokens`: each predicate name split into words, as TransBoostler's code does it:
  `workedunder` → `work`, `under`; `ta` → `teach`, `assistant`.
- `vectors`: each of those words' fastText vector (300 numbers), pre-trained on English
  Wikipedia: [`wiki.en.vec`](https://fasttext.cc/docs/en/pretrained-vectors.html)
  (Bojanowski et al., 2017), the file TransBoostler loads.

The `srltransfer.transboostler` module reads it, so running TransBoostler needs neither
the 6.6 GB vector file nor any NLP library.

## Rebuilding it

`build.py` redoes the preprocessing (ekphrasis word segmentation, TransBoostler's
abbreviations, NLTK part-of-speech tagging and lemmatization) and keeps the vectors of
the resulting words while reading `wiki.en.vec` from standard input, stopping once every
word is found. Its first lines say which packages and NLTK data it needs.

```bash
curl -sSL https://dl.fbaipublicfiles.com/fasttext/vectors-wiki/wiki.en.vec | python embeddings/build.py
```

Run it again after adding a dataset. The words it produced on 2026-12-20 match, for all
58 predicate names, those of TransBoostler's own `Preprocessing` class.
