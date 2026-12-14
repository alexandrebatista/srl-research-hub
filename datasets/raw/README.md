# Raw data

The files the folds in [datasets/](../README.md) were built from, where they come from and
how they became relational folds. Rebuild any dataset with
`srltransfer.build_folds("<name>")` ([raw.py](../../src/srltransfer/raw.py)).

## Sources

| Dataset | Files | Origin | Reference |
| --- | --- | --- | --- |
| `imdb` | `imdb.pl` | [Alchemy](http://alchemy.cs.washington.edu/data/imdb/) | Mihalkova and Mooney (2007) |
| `cora` | `coralearn.pl` | [Alchemy](http://alchemy.cs.washington.edu/data/cora/) | Singla and Domingos (2005) |
| `uwcse` | `uwcselearn.pl` | [Alchemy](http://alchemy.cs.washington.edu/data/uw-cse/), anonymized by its authors | Richardson and Domingos (2006); the file header cites Kok and Domingos (2005) |
| `twitter` | `twitter/*.db` | Example data of the TODTLER package, [copied here](https://github.com/rodrigoazs/todtler_experiments/tree/master/domains) | Van Haaren et al. (2015) |
| `yeast` | `yeast/*.db` | Same TODTLER package; derived from the MIPS Comprehensive Yeast Genome Database | Mewes et al. (2002), Van Haaren et al. (2015) |
| `nell_finances` | `nell/NELL.finances.08m.1115.small.csv` | [NELL](http://rtw.ml.cmu.edu/) beliefs up to iteration 1115 | Carlson et al. (2010) |
| `nell_sports` | `nell/NELL.sports.08m.1070.small.csv` | [NELL](http://rtw.ml.cmu.edu/) beliefs up to iteration 1070 | Carlson et al. (2010) |

- **The three `.pl` files are not the Alchemy originals.** They are conversions to the
  input format of SLIPCOVER, by Bellodi and Riguzzi; each file's header names the Alchemy
  page it was downloaded from and the papers that used it.
- **The NELL files are extracts** of the full knowledge base, limited to finance and sports
  relations. How they were filtered is not documented (unverified), and the NELL site did
  not respond on 2026-12-14. [Hugging Face](https://huggingface.co/datasets/rtw-cmu/nell)
  hosts a copy of iteration 1115.
- **How they got here:** copied from
  [util-brdn](https://github.com/cainafigueiredo/util-brdn/tree/c351877/data/raw)
  (Pereira, 2024). They are byte-identical to those of
  [TreeBoostler](https://github.com/MeLLL-UFF/TreeBoostler/tree/4de68f5/datasets/files)
  (Santos et al., 2020). `SHA256SUMS` holds their checksums.
- **License:** we found no explicit license for any of these datasets. They are stored here
  for research reproducibility; cite the references above when using them.

## From raw files to folds

1. **Parse.** Each line is a literal. Spaces, underscores, hyphens and quotes are removed
   from names. `twitter` and `yeast` are lowercased; NELL names are lowercased and keep only
   the letters a to z, so names that differ in digits or punctuation become the same constant.
   NELL rows `(Entity, Relation, Value)` become `relation(entity,value)`; the probability
   is ignored.
2. **Filter.** Relations with no mode in `modes.pl` are dropped. The modes were written by
   hand, not derived from the data.
3. **Split into folds.**
   - `imdb` and `cora`: one fold per `begin(model(...))` block of the file.
   - `uwcse`: one fold per research area, the first argument of every literal, which is
     then removed.
   - `twitter` and `yeast`: one fold per file.
   - NELL: the examples are shuffled and cut in three. Every fold gets all the facts.
4. **Separate the target.** Literals of the target predicate become the positives, the
   others the facts.
5. **Negatives.** `imdb`, `cora` and `uwcse` bring theirs in the file. For the others, each
   positive's first argument is paired with every constant of the positives it is not
   related to, which includes constants of the wrong type (see
   [Known caveats](../README.md#known-caveats)). At most two per positive are kept, at
   random, with seed 441773.

## What can be rebuilt exactly

Facts and positives of all seven datasets, and the negatives of `imdb`, `cora` and `uwcse`.

The negatives of `twitter`, `yeast`, `nell_finances` and `nell_sports` cannot: the original
script sampled them from a Python set, whose order changes between runs even with a fixed
seed. The stored `neg.pl` files are the only copy of the ones used in the published
results. `build_folds` samples others by the same rule, and always the same ones.
