# Transfer learning by mapping and revising boosted relational dependency networks (2019–2020)

Method: **TreeBoostler**.

**Rodrigo Azevedo Santos**, M.Sc. dissertation, COPPE/UFRJ, June 2019. Advisors: Gerson
Zaverucha and Aline Paes.

- Dissertation: "Transfer Learning by Mapping and Revising Boosted Relational Dependency
  Networks". PDF: https://pesc.coppe.ufrj.br/uploadfile/publicacao/2903.pdf
- Paper: Azevedo Santos, R., Paes, A., Zaverucha, G. "Transfer learning by mapping and
  revising boosted relational dependency networks". *Machine Learning* 109, 1435–1463 (2020).
- Code: https://github.com/MeLLL-UFF/TreeBoostler

## The problem

An RDN-Boost model learned in a source domain cannot be applied to a target domain
directly: the two domains use different predicates and types.

## The idea

Translate the source model's vocabulary into the target's, then repair the translated
model with target data.

## How it works

1. **Learn** boosted relational regression trees in the source domain.
2. **Map** the predicates in the trees to target predicates. A mapping is *legal* when each
   source predicate goes to a target predicate of the same arity and compatible argument
   types, or to an empty predicate. Type correspondences are fixed as predicates are
   mapped, so earlier choices restrict later ones. Starting at the root of each tree, the
   algorithm searches the legal mappings for a node and keeps the one that gives the best
   split (weighted variance).
3. **Revise** the mapped trees on the target data (theory revision): find paths that
   predict badly, apply *pruning* (generalize) or *expansion* (specialize), and keep the
   revised version only if it is better.

## What it showed

From the dissertation's conclusion: mapping the predicates and learning their parameters,
without revision, can already beat learning from scratch in less training time; revision
improves the transferred models further but costs more time, since it is another search;
transfer can also hurt when the domains differ. TreeBoostler also compared well with
TODTLER, an earlier transfer method, in accuracy and runtime.

## Future work

From Section 5.1 of the dissertation. Each item is also listed, with what is known since, in
[open problems](../open-problems.md#from-santos-2019-treeboostler).

- **Stochastic search in revision:** generate different prunings at random and expand nodes
  from these candidates, and allow several expansions of a path instead of only the best
  split, to escape local optima
  ([entry](../open-problems.md#stochastic-search-in-revision)).
- **Constants and numeric values:** transfer trees whose clauses contain constants or
  numeric values, which neither TreeBoostler nor related work allows
  ([entry](../open-problems.md#transfer-with-constants-and-numeric-values)).
- **New revision operators for boosted trees:** paths share inner nodes and each tree
  depends on the previous ones, so clause-revision operators do not carry over directly
  ([entry](../open-problems.md#new-revision-operators-for-boosted-trees)).
- **Domain similarity before transfer:** measure how similar two domains are before
  transferring, to avoid negative transfer. Luca (2026), SMART-TL, takes this up
  ([entry](../open-problems.md#measuring-domain-similarity-before-transferring)).

## Running it

The hub's `srltransfer` library reimplements TreeBoostler's Python side and runs it on
Rodrigo's engine, rebuilt from source
([src/srltransfer/jars/README.md](../src/srltransfer/jars/README.md)):

```python
from srltransfer import treeboostler

for r in treeboostler("imdb", "uwcse", seed=1):
    print(r.train_fold, r.parameter_learning.auc_pr, r.evaluation.auc_pr, r.revision_kept)
```

Each result holds the mapped model before revision (`parameter_learning`, TreeBoostler*
in the papers) and the final one (`evaluation`). Revision runs once: prune the mapped trees,
expand every leaf that is left, keep the revised model only if its CLL on the training fold
is higher. The settings are those of the paper's code: 10 trees of depth 3 with at most 8
leaves and 2 literals per node, 2 negatives per positive in training, every argument
permutation searched, no two source predicates mapped to the same target predicate. The
source model predicts the source dataset's target predicate, and the target is the target
dataset's, as in the dissertation (Section 4.2).

**Checked against the original code.** On the hub's folds, with the same engine and seed,
the original Python code and the hub's give the same AUC-PR, AUC-ROC and CLL, before and
after revision, in all 14 cases tried (2026-12-20, 2 trees): imdb → uwcse and uwcse → imdb,
5 folds each, and twitter → yeast, 4 folds. On imdb → cora, the hub repeats the AUC-ROC that
Luca (2021) reports for TreeBoostler (0.600 and 0.606), and what is transferred there says
little about the target: see [Transfer to cora](../experiments/README.md#transfer-to-cora).

**Differences from the published setup.** The hub runs on its own folds, whose test sets
have about two negatives per positive (see
[Comparing results across works](README.md#comparing-results-across-works)), so the
published values are not reproduced as such. The setup of the published runs is itself
unclear: the dissertation (Section 4.3) says testing used all negatives, while the code in
the repository samples one negative per positive for training and testing
(`balanced = 1` in `transfer_experiment.py`, since December 2018). The published values fit
the text better: a random ranking gives an AUC-PR of about 0.5 on a test set with one
negative per positive, and several published values are far lower (0.083 for RDN-B on
nell_finances).

## Where it leads

The legal-mapping definition and the benchmark setup are reused by every later work.
TransBoostler replaces step 2; UTIL-BRDN drops the source model altogether.
