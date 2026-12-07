# Transfer learning by mapping and revising boosted relational dependency networks (2020)

Method: **TreeBoostler**.

**Rodrigo Azevedo Santos**, with Aline Paes and Gerson Zaverucha.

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

As summarized in Thais Luca's D.Sc. thesis (2026): mapping plus parameter learning alone
already beat learning from scratch while training faster; revision improved the
transferred models further at a higher computational cost; and transfer could hurt when
the domains were very different.

## Where it leads

The legal-mapping definition and the benchmark setup are reused by every later work.
TransBoostler replaces step 2; UTIL-BRDN drops the source model altogether.
