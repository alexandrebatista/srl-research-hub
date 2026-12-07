# Vocabulary mappings

Legal (type-consistent) vocabulary mappings between the datasets in
[../datasets](../datasets/README.md), as used in the M.Sc. dissertation.

## Format

`mappings.json` is a list of 40 mappings. Each one has:

- `id`: the Mapping ID used in the dissertation tables (Appendix A and the complete
  results appendix). It is also the mapping's position in the list.
- `source`, `target`: dataset names, as in `datasets/`.
- `relation_mapping`: source predicate → target predicate, or `null` when the predicate
  is not mapped. Entries named `recursion_<pred>` map the recursive copy of the target
  predicate in domains trained with recursion; the dissertation appendix leaves them out.
- `term_type_mapping`: source type → target type.

When mapped source datasets are merged, every constant is prefixed with its Mapping ID
(for example `0_david`) to avoid name collisions.

## Index

| IDs   | Source → target              | Used in the dissertation |
| ----- | ---------------------------- | :----------------------: |
| 0–4   | imdb → cora                  | yes |
| 5–9   | cora → imdb                  | yes |
| 10–14 | twitter → yeast              | yes |
| 15–19 | yeast → twitter              | no (twitter has 2 folds; the method needs 3) |
| 20–24 | imdb → uwcse                 | yes |
| 25–29 | uwcse → imdb                 | yes |
| 30–34 | nell_finances → nell_sports  | yes |
| 35–39 | nell_sports → nell_finances  | yes |

## Provenance

The mappings were generated with `mapping.mapping.generate_mappings` from
[mestrado](https://github.com/alexandrebatista/mestrado) (see section 6.2 of that
repository's README). The `id` field was added here, numbered by list position. The 35
mappings in use were checked against the dissertation's Appendix A: they match exactly,
apart from the `recursion_*` entries that the appendix omits.

Do not edit mappings in place: results tables refer to them by ID. Add new mappings
with new IDs.
