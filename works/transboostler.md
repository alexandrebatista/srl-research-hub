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

## Future work

From Section 5.1 of the M.Sc. dissertation (2021). Each item is also listed, with what is
known since, in [open problems](../open-problems.md#from-luca-2021-transboostler).

- **Top-N most similar predicates:** keep the N most similar target predicates and pick
  the one whose node gives the best split ([entry](../open-problems.md#choosing-among-the-top-n-most-similar-predicates)).
- **Optimal matching:** use the Hungarian algorithm instead of the greedy approach
  ([entry](../open-problems.md#optimal-predicate-matching)).
- **Richer information for mapping:** add argument types or the height of a predicate in
  the tree, or test other similarity metrics ([entry](../open-problems.md#richer-information-for-mapping)).
- **Word embedding methods and contexts:** results depend on the embedding method used
  ([entry](../open-problems.md#word-embedding-methods-and-contexts)).
- **Whether to transfer at all:** later taken up by SMART-TL ([entry](../open-problems.md#whether-to-transfer-at-all)).
- **Other SRL models:** apply the mapping component to other relational models
  ([entry](../open-problems.md#the-mapping-component-in-other-srl-models)).

## Where it leads

The thesis continues with the question of *which* source domain to use: see
[SMART-TL](smart-tl.md).
