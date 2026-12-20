# A Utility-Driven Approach to Instance-Based Transfer Learning for Boosted Relational Dependency Networks (2024)

Method: **UTIL-BRDN**.

**Cainã Figueiredo Pereira**, M.Sc. dissertation, COPPE/UFRJ, August 2024. Advisors: Gerson
Zaverucha and Daniel Sadoc Menasché.

- Dissertation: "A Utility-Driven Approach to Instance-Based Transfer Learning for Boosted
  Relational Dependency Networks". PDF: https://pesc.coppe.ufrj.br/uploadfile/publicacao/3176.pdf
- Paper: Pereira, C. F., Menasché, D. S., Zaverucha, G., Paes, A., Barbosa, V. C. "A
  utility-driven approach to instance-based transfer learning for relational domains".
  *Machine Learning* 114, 261 (2025).
- Code: https://github.com/cainafigueiredo/util-brdn

## The problem

Model-based transfer needs a model learned in the source, and an imperfect source model
carries its errors into the target. Simply concatenating source and target instances is
likely to fail, because irrelevant or poor-quality instances can hurt the target model.

## The idea

Transfer the source *instances* instead of a model, and treat instance selection as fair
resource allocation: each instance gets a utility whose parameters capture how relevant it
is.

## How it works

1. Translate the source examples and facts into the target vocabulary with one legal
   mapping.
2. Train RDN-Boost on both domains, with an α-fair utility per domain in place of the usual
   conditional log-likelihood. α-fairness covers max-throughput, proportional and max-min
   fairness; the conditional log-likelihood is the proportional-fairness case.
3. Instance weights add an explicit selection mechanism on top of the implicit one given by
   the utilities.

## What it showed

From the dissertation's key results:

- With parameters found by grid search, UTIL-BRDN improved AUC-PR over learning from
  scratch in some scenarios, for example +0.31 from IMDB to Cora and +0.18 from Twitter to
  Yeast; in others it was comparable to learning from scratch.
- Without the utilities, the method was less robust and efficient.
- It showed some robustness to poor mapping choices, and some mappings were consistently
  better than others.

## Running it

`srltransfer.util_brdn` runs the method under the dissertation's protocol: the model
trains on one target fold plus the whole source dataset, translated by the mapping, and
is tested on the other target folds; AUC-PR is averaged over the folds. Without a mapping
it is the RDN-B baseline. The engine needs the initial log-prior of -1.8 used in the
dissertation, which is `util_brdn`'s default (see the
[engine notes](https://github.com/alexandrebatista/srl-research-hub/blob/main/src/srltransfer/jars/README.md)).

```python
from srltransfer import load_mappings, util_brdn

mapping = next(m for m in load_mappings("twitter", "yeast") if m.id == 14)
results = util_brdn("yeast", mapping, source_alpha=0, target_alpha=0.6, alpha_from_tree=1, seed=12345)
```

Table 5.4's best settings (UTIL-BRDN(B), Appendix A) and Table 5.3's baseline (RDN-B,
small data), rerun on the hub's folds with seed 12345, one run each. AUC-PR, mean ±
standard deviation over the folds:

| Scenario | Mapping | αS / αT / K_w | RDN-B, published | RDN-B, rerun | UTIL-BRDN(B), published | UTIL-BRDN(B), rerun |
| --- | --- | --- | --- | --- | --- | --- |
| Cora → IMDB | 6 | 0 / 1 / 1 | 1 ± 0 | 1.000 ± 0.000 | 1 ± 0 | 1.000 ± 0.000 |
| IMDB → Cora | 0 | 0.3 / 1 / 3 | 0.47 ± 0.15 | 0.459 ± 0.041 | 0.78 ± 0.02 | 0.766 ± 0.024 |
| IMDB → UW-CSE | 23 | 1 / 0.6 / 1 | 0.78 ± 0.10 | 0.787 ± 0.102 | 0.84 ± 0.06 | 0.814 ± 0.056 |
| Yeast → Twitter | 16 | 0 / 1.3 / 1 | 0.98 ± 0.01 | 0.977 ± 0.002 | 0.987 ± 0.009 | 0.980 ± 0.007 |
| Twitter → Yeast | 14 | 0 / 0.6 / 1 | 0.81 ± 0.11 | 0.890 ± 0.059 | 0.990 ± 0.007 | 0.985 ± 0.001 |
| NELL Sports → NELL Finances | 36 | 0 / 1.3 / 7 | 0.63 ± 0.07 | 1.000 ± 0.000 | 0.72 ± 0.01 | 1.000 ± 0.000 |
| NELL Finances → NELL Sports | 30–34 | 0 / 0 / 5 | 0.97 ± 0.03 | 0.972 ± 0.019 | 0.992 ± 0.004 | 0.950–0.977 |

- **Five scenarios reproduce** within the spread over folds. The yeast baseline comes out
  higher than published (0.890 vs 0.81); the gain from transfer is then smaller.
- **NELL Finances as target does not reproduce on these folds.** Its facts contain the
  inverse of the target, and the hub's modes let RDN-B read it (see
  [Known caveats](../datasets/README.md#known-caveats)), so every model reaches 1.000.
  The dissertation's folds had different modes.
- **NELL Finances → NELL Sports:** Table A.7's mapping matches none of the five stored
  for this pair, so the row shows the range over all five with Table A.7's alphas.
- Runs with the same seed repeat exactly; another seed gives other values.

## Future work

From Chapter 6 of the dissertation. Each item is also listed, with what is known since, in
[open problems](../open-problems.md#from-pereira-2024-util-brdn).

- **Other SRL models:** adapt the method to models such as Markov logic networks
  ([entry](../open-problems.md#instance-based-transfer-for-other-srl-models)).
- **Searching for good mappings:** replace the random choice of mapping with a search
  algorithm or a heuristic such as TransBoostler's ranking ([entry](../open-problems.md#searching-for-good-mappings)).
- **Other instance-weighting strategies:** weight instances by their relevance to the
  target, or balance groups differently ([entry](../open-problems.md#other-instance-weighting-strategies)).
- **Multiple source domains:** transfer from several source domains at once
  ([entry](../open-problems.md#multiple-source-domains)).
- **Outside SRL:** use utility-based instance selection in propositional transfer learning
  ([entry](../open-problems.md#utility-based-instance-selection-outside-srl)).

## Where it leads

Each experiment uses one mapping at a time. The next work combines several mappings: see
[Utility-Driven Multi-Mapping Transfer Learning for Relational Domains](multi-mapping-gfl.md).
