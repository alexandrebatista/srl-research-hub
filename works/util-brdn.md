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
