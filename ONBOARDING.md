# Onboarding

A suggested path for a new member. Adjust to your topic.

## Week 1: background

1. Read the essentials in [literature/reading-list.md](literature/reading-list.md),
   in the listed order.
2. Read one group thesis end to end (see [theses/README.md](theses/README.md)). The most
   recent one has the most current experimental protocol.

## Week 2: environment

1. Clone the code of the most recent thesis (see [repositories.md](repositories.md)) and
   follow its README to set up Python and Java (BoostSRL runs on the JVM).
2. Run the target-only baseline on one small dataset (`imdb` or `uwcse`) and check that
   the AUC-PR matches the thesis table.

## Week 3: first experiment

1. Reproduce one transfer result from the thesis (one source → target pair, one mapping).
2. Read the dataset caveats in [datasets/README.md](datasets/README.md) before trusting
   any absolute number.
3. Pick a question from [open-problems.md](open-problems.md) and discuss it with your
   advisor.

## Conventions

- Metric: AUC-PR on the target test folds. Report mean and standard deviation over folds.
- Low-resource setting: one fold trains, the remaining folds test.
- Keep a results table per experiment with the exact commit, seed and command.
