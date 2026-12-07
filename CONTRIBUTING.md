# Contributing

Add entries through a pull request. Use the templates in [templates/](templates/) so all
entries carry the same fields.

- **Dataset:** add a row to [datasets/README.md](datasets/README.md) using
  [templates/dataset.md](templates/dataset.md). Small text datasets (a few MB) go in `datasets/<name>/`;
  link to anything larger instead of committing it.
- **Repository:** add an entry to [repositories.md](repositories.md) using
  [templates/repository.md](templates/repository.md).
- **Paper:** add the BibTeX to [literature/references.bib](literature/references.bib) and
  a line to [literature/reading-list.md](literature/reading-list.md).
- **Thesis:** add an entry to [theses/README.md](theses/README.md) using
  [templates/thesis.md](templates/thesis.md), and move its future-work items into
  [open-problems.md](open-problems.md).
- **Open problem:** say where it came from, what is already known and what a first
  experiment would be.

Mark anything you did not verify with `(unverified)`.

The [hub page](https://alexandrebatista.github.io/srl-research-hub/) renders these Markdown
files directly, so a merged change shows up there without editing `index.html`. Keep the
existing headings: the page selects some sections by name (`Research lines` in the README,
`Known caveats` and `Other benchmarks` in `datasets/README.md`), and the literature section
reads BibTeX keys written as `key` in `literature/reading-list.md`.
