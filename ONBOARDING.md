# Getting started

Pointers for anyone starting work in this area. Take them in any order that suits the
question you are working on.

## Background

- The essential papers in [literature/reading-list.md](literature/reading-list.md), in the
  listed order, cover relational learning, RDN-Boost and the transfer methods built on it.
- [The group's work](works/README.md) explains each method in the order it was developed,
  and how each one builds on the previous ones. The theses behind them describe complete
  experimental protocols on the datasets stored here.

## Environment

- The transfer code in [repositories.md](repositories.md) runs on Python and Java
  (BoostSRL runs on the JVM). Each repository's README describes its setup.
- The datasets in [datasets/](datasets/README.md) are already split into folds and can be
  passed to BoostSRL as they are.

## A first experiment

- Running a target-only baseline on a small dataset (`imdb` or `uwcse`) and comparing it
  with a published table is a quick check that the setup works.
- Reproducing one published transfer result (one source → target pair, one mapping)
  exercises the whole pipeline: [mappings](mappings/README.md), training and evaluation.
- The dataset caveats in [datasets/README.md](datasets/README.md#known-caveats) matter before
  comparing absolute numbers across works.
- [open-problems.md](open-problems.md) lists questions that are still open, each with a
  possible first experiment.

## Conventions used so far

- Metric: AUC-PR on the target test folds, reported as mean and standard deviation over
  folds.
- Simulated low-data setting: one fold trains, the remaining folds test.
- Each experiment keeps a results table with the exact commit, seed and command.
