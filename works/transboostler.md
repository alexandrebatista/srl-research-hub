# Word embeddings-based transfer learning for boosted relational dependency networks (2021–2024)

Method: **TransBoostler**.

**Thais Luca**, M.Sc. dissertation, COPPE/UFRJ, December 2021, then journal and
conference papers. Advisors: Gerson Zaverucha and Aline Paes.

- Dissertation: "Word Embeddings-Based Transfer Learning for Boosted Relational Dependency
  Networks". PDF: https://pesc.coppe.ufrj.br/uploadfile/publicacao/3026.pdf

- Luca, T., Paes, A., Zaverucha, G. "Mapping Across Relational Domains for Transfer
  Learning with Word Embeddings-Based Similarity". ILP 2021, pp. 167–182. Springer.
- Luca, T., Paes, A., Zaverucha, G. "Combining Word Embeddings-Based Similarity Measures
  for Transfer Learning Across Relational Domains". ILP 2022, LNCS 13779, pp. 84–99.
  https://doi.org/10.1007/978-3-031-55630-2_7
- Luca, T., Paes, A., Zaverucha, G. "Word embeddings-based transfer learning for boosted
  relational dependency networks". *Machine Learning* 113, 1269–1302 (2024).
  https://doi.org/10.1007/s10994-023-06404-y
- Code: https://github.com/MeLLL-UFF/TransBoostler (may be behind the papers)

## The problem

TreeBoostler searches the space of legal mappings. TransBoostler asks whether the
*meaning* of predicate names can point to a good mapping directly.

## The idea

Assume predicates have meaningful names, embed them with pre-trained word vectors, and map
each source predicate to the most similar target predicate of the same arity.

## How it works

It keeps TreeBoostler's top-level pipeline (transfer the source trees, then revise them by
pruning and expansion) and changes only the mapping step:

1. Embed source and target predicate names with fastText Skip-gram vectors pre-trained on
   Wikipedia (pre-trained vectors matter because a dataset's own vocabulary is tiny).
2. Build a list of predicate pairs ordered by similarity. Four similarity measures were
   tested.
3. Map either in tree order, giving priority to predicates near the root (*depth-first*),
   or by following the ranked list (*ranked-first*), keeping variables consistent.

## What it showed

As summarized in the D.Sc. thesis: TransBoostler succeeds for most source–target pairs,
with results competitive with TreeBoostler in less training time, though it underperforms
TreeBoostler on some pairs. Depth-first mapping with Euclidean distance gave the best
results in most experiments.

## Where it leads

The thesis continues with the question of *which* source domain to use: see
[SMART-TL](smart-tl.md).
