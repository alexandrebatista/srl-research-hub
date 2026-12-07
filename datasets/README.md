# Datasets

Relational benchmarks used by the group, stored here fold-split and ready to use:
`datasets/<name>/foldNN/`.

Format (BoostSRL): each fold directory holds `facts.pl` (background facts), `pos.pl` and
`neg.pl` (labelled examples of the target predicate) and `modes.pl` (typed vocabulary in
BoostSRL mode syntax).

**Provenance:** copied from `graph-embedding/preprocessed/` of the
[mestrado](https://github.com/alexandrebatista/mestrado) repository at commit `d5f5c97`, the version used in
the M.Sc. dissertation. Those files match the preprocessing of
[UTIL-BRDN](https://github.com/cainafigueiredo/util-brdn) (Pereira, 2024), which uses the
same datasets and folds. Link to the original public sources: TODO.

Do not edit these files in place. A corrected version (for example with type-valid
negatives) goes in a new folder with its own row in the table, so published results stay
reproducible.

## Summary

Counts are for `fold00`.

| Dataset         | Domain                | Target predicate          | Folds | Recursion | Pos | Neg |
| --------------- | --------------------- | ------------------------- | ----: | :-------: | --: | --: |
| `imdb`          | Movies                | `workedunder/2`           |     5 | No        |  55 | 111 |
| `cora`          | Publications          | `samevenue/2`             |     5 | No        | 367 | 687 |
| `uwcse`         | University            | `advisedby/2`             |     5 | No        |  34 |  69 |
| `twitter`       | Social media          | `accounttype/2`           |     2 | Yes       | 125 | 251 |
| `yeast`         | Biology               | `proteinclass/2`          |     4 | Yes       |  86 | 173 |
| `nell_finances` | Economics             | `companyeconomicsector/2` |     3 | Yes       | 258 | 517 |
| `nell_sports`   | Sports                | `teamplayssport/2`        |     3 | Yes       | 131 | 263 |

The full predicate vocabulary of each dataset is in Appendix B of the M.Sc. dissertation
(see [theses](../theses/README.md)).

## Transfer scenarios used so far

imdb ↔ cora, imdb ↔ uwcse, twitter → yeast, nell_finances ↔ nell_sports. The mappings
for each pair are in [../mappings](../mappings/README.md).

## Known caveats

Read these before comparing absolute numbers across works.

- **`twitter` cannot be a target** under a protocol that draws a validation fold from the
  test folds: it has only 2 folds.
- **Negatives are sampled at about 2 per positive**, not all negatives. TreeBoostler and
  TransBoostler test with all negatives, so their absolute AUC-PR is not directly
  comparable; compare gains over each work's own baseline.
- **Cora test negatives are about 1.3:1**, not 2:1: the stored negatives are fewer than
  twice the positives in 4 of 5 folds.
- **Type-invalid negatives:** in `twitter`, `yeast`, `nell_finances` and `nell_sports`,
  65–98% of target `neg.pl` negatives violate the predicate's argument types (for example
  `accounttype(account, account)`). They come from the `generateAllNeg` step inherited
  from TreeBoostler/TransBoostler preprocessing. The effect on AUC-PR was never measured.

## Other benchmarks

Public relational datasets in the same BoostSRL format, not stored here. They are in
[srlearn/datasets](https://github.com/srlearn/datasets) (MIT license) and can be loaded by
name with the [relational-datasets](https://github.com/srlearn/relational-datasets) Python
package, for example `relational_datasets.load("webkb", "v0.0.4", fold=2)`.

| Dataset | Folder |
| --- | --- |
| WebKB (university web pages) | [Datasets/WebKB](https://github.com/srlearn/datasets/tree/main/Datasets/WebKB) |
| CiteSeer (citations) | [Datasets/CiteSeer](https://github.com/srlearn/datasets/tree/main/Datasets/CiteSeer) |
| DDI (drug–drug interactions) | [Datasets/DDI](https://github.com/srlearn/datasets/tree/main/Datasets/DDI) |
| ICML co-authorship | [Datasets/ICML_CoAuthor](https://github.com/srlearn/datasets/tree/main/Datasets/ICML_CoAuthor) |
| Financial NLP | [Datasets/Financial-NLP](https://github.com/srlearn/datasets/tree/main/Datasets/Financial-NLP) |
| Boston Housing (relational version) | [Datasets/Boston-Housing](https://github.com/srlearn/datasets/tree/main/Datasets/Boston-Housing) |
| Toy problems (Cancer, Father, Advice) | [Datasets](https://github.com/srlearn/datasets/tree/main/Datasets) |
| ILP classics (Trains, Chess, AdvisedBy and others) | [ILP-Datasets](https://github.com/srlearn/datasets/tree/main/ILP-Datasets) |
