# Datasets

The relational benchmarks used across the group's work, stored here fold-split and ready to use:
`datasets/<name>/foldNN/`.

Format (BoostSRL): each fold directory holds `facts.pl` (background facts), `pos.pl` and
`neg.pl` (labelled examples of the target predicate) and `modes.pl` (typed vocabulary in
BoostSRL mode syntax).

**Provenance:** copied from `graph-embedding/preprocessed/` of the
[mestrado](https://github.com/alexandrebatista/mestrado) repository at commit `d5f5c97`, the
version used in Silva (2026). They come from the preprocessing of
[UTIL-BRDN](https://github.com/cainafigueiredo/util-brdn) (Pereira, 2024), which descends
from TreeBoostler and TransBoostler. The raw files, their sources and each preprocessing
step are in [raw/](raw/README.md).

**Differences from UTIL-BRDN** (its `data/preprocessed/` at commit `c351877`). Positives and
negatives are identical in all seven datasets, and so is everything in `cora`, `imdb`,
`twitter` and `uwcse`. The versions here differ in:

- `yeast`: no `classprotein` facts, the inverse of the target `proteinclass`.
- `nell_finances`: no `ceoeconomicsector` facts; `economicsectorcompany` has the usual `+`/`-`
  modes instead of modes with `` ` ``, which changes results (see [Known caveats](#known-caveats)).
- `nell_sports`: no extra `teamplayssport` modes with `` ` ``.

Do not edit these files in place. A corrected version (for example with type-valid
negatives) goes in a new folder with its own row in the table, so published results stay
reproducible.

## Summary

Counts are for `fold00`.

| Dataset         | Domain                | Target predicate          | Folds | Recursion | Pos | Neg |
| --------------- | --------------------- | ------------------------- | ----: | :-------: | --: | --: |
| `imdb`          | Movies                | `workedunder/2`           |     5 | No        |  56 | 112 |
| `cora`          | Publications          | `samevenue/2`             |     5 | No        | 368 | 688 |
| `uwcse`         | University            | `advisedby/2`             |     5 | No        |  35 |  70 |
| `twitter`       | Social media          | `accounttype/2`           |     2 | Yes       | 126 | 252 |
| `yeast`         | Biology               | `proteinclass/2`          |     4 | Yes       |  87 | 174 |
| `nell_finances` | Economics             | `companyeconomicsector/2` |     3 | Yes       | 259 | 518 |
| `nell_sports`   | Sports                | `teamplayssport/2`        |     3 | Yes       | 132 | 264 |

The full predicate vocabulary of each dataset is in Appendix B of Silva (2026)
(see [its page](../works/multi-mapping-gfl.md)).

## Transfer scenarios used so far

imdb ↔ cora, imdb ↔ uwcse, twitter → yeast, nell_finances ↔ nell_sports. The mappings
for each pair are in [../mappings](../mappings/README.md).

## Known caveats

Read these before comparing absolute numbers across works.

- **`nell_finances` facts contain the answer.** `economicsectorcompany(sector,company)` is the
  inverse of the target `companyeconomicsector(company,sector)`. It is in the facts of every
  fold and covers 100% of the positives and none of the negatives. With the modes stored
  here, RDN-B without any transfer reaches an AUC-PR of 1.000 by reading it; without that
  predicate it drops to 0.567. With UTIL-BRDN's modes it gets 0.658. (Trained on one fold,
  tested on another, with recursion; mean of three runs.) Before using `nell_finances` as a
  target, remove the predicate from the facts and modes, and do not compare results
  obtained with different modes. In the other six datasets no relation
  repeats or inverts the target.
- **`twitter` cannot be a target** under a protocol that draws a validation fold from the
  test folds: it has only 2 folds.
- **Negatives are sampled at about 2 per positive**, not all negatives. TreeBoostler and
  TransBoostler test with all negatives, so their absolute AUC-PR is not directly
  comparable; compare gains over each work's own baseline.
- **Cora test negatives are about 1.3:1**, not 2:1: the stored negatives are fewer than
  twice the positives in 4 of 5 folds. The other, `fold02`, was cut to 2 per positive: it has
  1,162 of the 2,222 negatives in TransBoostler's repository. The cut changes results:
  training on that fold, TransBoostler's AUC-ROC is 0.55 with the stored negatives and mostly
  about 0.84 with all of them ([check](../experiments/README.md#transfer-to-cora)). The facts
  and the positives of `cora`, `imdb` and `uwcse` are the same in both repositories; the
  negatives of every `imdb` and `uwcse` fold were also cut to 2 per positive.
- **Type-invalid negatives:** in `twitter`, `yeast`, `nell_finances` and `nell_sports`,
  65–98% of target `neg.pl` negatives violate the predicate's argument types (for example
  `accounttype(account, account)`). They come from the `generateAllNeg` step inherited
  from TreeBoostler/TransBoostler preprocessing. With recursion they
  probably raise AUC-PR a lot: RDN-B gets 0.98 on `twitter` with them and 0.57 with type-valid
  ones ([measurement](../experiments/README.md#recursion-and-test-labels)).

