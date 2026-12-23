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

## Running it

The hub's `srltransfer` library reimplements TransBoostler's Python side and runs it on
Luca's engine, rebuilt from source
([src/srltransfer/jars/README.md](../src/srltransfer/jars/README.md)):

```python
from srltransfer import transboostler

for r in transboostler("imdb", "uwcse", seed=1):
    print(r.train_fold, r.parameter_learning.auc_pr, r.evaluation.auc_pr, r.revision_kept)
```

Results are as in [TreeBoostler](treeboostler.md#running-it): `parameter_learning` is the
mapped model before revision (TransBoostler* in the papers), `evaluation` the final one.
The settings are those of the paper's code: fastText vectors, depth-first mapping with
Euclidean distance (the best setting in Luca et al., 2024), one target per source
predicate, the revision and engine settings of TreeBoostler, and recursion on twitter
and yeast.

The other similarity measures are not implemented. Cosine similarity cannot be checked
against the code: since June 2021 (commit `4c6cedc`) its loop reads the names' first
letters instead of the names, because it iterates over dictionary keys, and the cosine
setup is commented out in `experiments.py`. Soft cosine, WMD and relaxed WMD need
further packages (relaxed WMD reads similarities precomputed on a cluster).

The words of every predicate name and their vectors are stored in
[embeddings/](../embeddings/README.md), so the library needs neither the 6.6 GB vector file
nor any NLP package. `map_predicates` gives the mapping alone:

```python
from srltransfer import map_predicates

map_predicates(["director(person)", "workedunder(person,person)"],
               ["professor(person)", "student(person)", "advisedby(person,person)"])
```

The mapping keeps three behaviors of the original code that the papers do not describe:

- A tree node with several literals is mapped by its first predicate only; the others
  are mapped only if they come first in some other node.
- Only arity is checked: argument types do not restrict which target a source predicate
  can take (the code has a type check, `__is_compatible`, that the mapping does not call).
- For Euclidean distance, two names with different numbers of words are compared after
  laying each over the words of both names, zero where a word is not its own: words the
  two names share cancel out, and every other word adds its whole vector to the
  distance, however close its meaning. Names with the same number of words are compared
  word by word, in order.

**Checked against the original code.** TransBoostler's own Python code
(`Transfer.map_predicates` and `write_to_file_closest_distance`, at the repository's
latest commit), given the same source trees, the hub's modes and the stored vectors,
writes the same transfer file as the hub, line for line, for all 8 pairs tried
(2026-12-20, 10 source trees): imdb ↔ uwcse, imdb ↔ cora, yeast ↔ twitter and
nell_sports ↔ nell_finances. The stored words match those of its `Preprocessing` class
for all 58 predicate names. The steps after the mapping (relearning, revision, testing)
are TreeBoostler's: the revision code of the two repositories differs only in variable
names, and the hub's TreeBoostler was checked against the original
([TreeBoostler](treeboostler.md#running-it)). On imdb → cora, the hub's whole pipeline
repeats the published AUC-ROC (0.587 and 0.589, 2026-12-23) when it uses the original
negatives; the ones stored in the hub give 0.553, because one fold was cut
([Transfer to cora](../experiments/README.md#transfer-to-cora)).

**Differences from the published setup.** The hub runs on its own folds, whose test sets
have about two negatives per positive, while TransBoostler's code tests on all negatives
(`balanced = False`), so the published values are not reproduced as such.

## Where it leads

The thesis continues with the question of *which* source domain to use: see
[SMART-TL](smart-tl.md).
