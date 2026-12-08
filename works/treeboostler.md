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

## Where it leads

The legal-mapping definition and the benchmark setup are reused by every later work.
TransBoostler replaces step 2; UTIL-BRDN drops the source model altogether.
