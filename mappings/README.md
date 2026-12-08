# Vocabulary mappings

Legal (type-consistent) vocabulary mappings between the datasets in
[../datasets](../datasets/README.md), five per source–target pair. They are the mappings of
Pereira (2024), UTIL-BRDN, who drew them at random from the legal mappings of each pair,
and Silva (2026) reused them, so results in both works refer to the same mappings.

## Format

`mappings.json` is a list of 40 mappings. Each one has:

- `id`: the Mapping ID used in the tables of Silva (2026) (Appendix A and the complete
  results appendix). It is also the mapping's position in the list.
- `source`, `target`: dataset names, as in `datasets/`.
- `relation_mapping`: source predicate → target predicate, or `null` when the predicate
  is not mapped. Entries named `recursion_<pred>` map the recursive copy of the target
  predicate in domains trained with recursion; that appendix leaves them out.
- `term_type_mapping`: source type → target type.

When mapped source datasets are merged, every constant is prefixed with its Mapping ID
(for example `0_david`) to avoid name collisions.

## Index

| IDs   | Source → target              | Reported in Pereira (2024) | Used in Silva (2026) |
| ----- | ---------------------------- | :---: | :---: |
| 0–4   | imdb → cora                  | yes | yes |
| 5–9   | cora → imdb                  | yes | yes |
| 10–14 | twitter → yeast              | yes | yes |
| 15–19 | yeast → twitter              | yes | no (twitter has 2 folds; the method needs 3) |
| 20–24 | imdb → uwcse                 | yes | yes |
| 25–29 | uwcse → imdb                 | no (configured in its code, not reported) | yes |
| 30–34 | nell_finances → nell_sports  | yes | yes |
| 35–39 | nell_sports → nell_finances  | yes | yes |

## Provenance

The mappings were generated with `mapping.mapping.generate_mappings` from
[mestrado](https://github.com/alexandrebatista/mestrado) (see section 6.2 of that
repository's README). The `id` field was added here, numbered by list position. The 35
mappings in use were checked against Appendix A of Silva (2026): they match exactly,
apart from the `recursion_*` entries that the appendix omits. All 40 were also checked
against the experiment configuration of
[cainafigueiredo/util-brdn](https://github.com/cainafigueiredo/util-brdn)
(`oneUtilityAlphaPerDomainWithWarmUp/experiments-transferCrossValidation.json`, checked on
2026-12-08): each pair there has the same five mappings as here.

Do not edit mappings in place: results tables refer to them by ID. Add new mappings
with new IDs.
