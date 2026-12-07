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
- **New work of the group** (thesis, dissertation or paper): add a page under
  [works/](works/README.md) using [templates/work.md](templates/work.md), add a row to the
  table in `works/README.md`, and move its future-work items into
  [open-problems.md](open-problems.md).
- **Open problem:** say where it came from, what is already known and what a first
  experiment would be.

Mark anything you did not verify with `(unverified)`.

The [hub page](https://alexandrebatista.github.io/srl-research-hub/) renders these Markdown
files directly, so a merged change shows up there without editing `index.html`. Keep the
structure the page relies on:

- `README.md`: the section `What this is about`.
- `works/README.md`: the table (one row per work, `| year | [title](file.md) | method | author |
  question |`) and the sections `How they connect` and `Comparing results across works`.
- `datasets/README.md`: the section `Known caveats`.
- `literature/reading-list.md`: BibTeX keys written as `key`, under `##` headings.
