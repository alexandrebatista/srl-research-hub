# Similarity-based Source Selection for Transfer Learning in Symbolic and Neural Relational Representations (2026)

Method: **SMART-TL**.

**Thais Luca Marques de Almeida**, D.Sc. thesis, COPPE/UFRJ, August 2026. Advisors: Gerson
Zaverucha and Aline Paes.

- Thesis: "Similarity-based Source Selection for Transfer Learning in Symbolic and Neural
  Relational Representations". PDF:
  https://pesc.coppe.ufrj.br/uploadfile/publicacao/Tese_Thais_Luca_Marques_de_Almeida2.pdf
- Luca, T., Paes, A., Zaverucha, G. "Select First, Transfer Later: Choosing Proper Datasets
  for Statistical Relational Transfer Learning". ILP 2023, pp. 62–76.
  https://doi.org/10.1007/978-3-031-49299-0_5
- Luca, T., Paes, A., Zaverucha, G. "Select First, Transfer Later: Choosing a Proper Dataset
  for SRL and GNN Based Transfer Learning". *Machine Learning* 115, 32 (2026).
  https://doi.org/10.1007/s10994-025-06940-9

## The problem

Most work studies *what* to transfer and *how*; source–target pairs are often chosen ad
hoc. Trying every candidate source is expensive.

## The idea

Estimate beforehand which pre-trained source domain is closest to a new target domain, by
comparing their probability distributions.

## How it works

1. Represent the target domain in a feature space with propositionalization (bottom-clause
   propositionalization), so that relational domains can be compared.
2. Obtain probabilities for the target from that representation and for each source from
   its pre-trained model.
3. Rank the sources by Kullback–Leibler divergence to the target: the lower, the better.

## What it showed

Evaluated with two SRL transfer algorithms (TreeBoostler and TransBoostler) and one GNN
algorithm (GraphBridge) on 13 relational datasets: the algorithms performed best when
transferring between the most similar source–target pairs. In the GNN setting, the method
can take more time than trying every source.

## Running it

The hub's `srltransfer` library reimplements SMART-TL from the thesis (Algorithms 4.1 and
4.2 and the settings of Chapter 5), consulting the thesis's exploratory code
([ThaisLuca/semi-propositionalization](https://github.com/ThaisLuca/semi-propositionalization)):

```python
from srltransfer import smart_tl

for source, kl in smart_tl("uwcse", ["imdb", "cora", "twitter"], seed=1):
    print(source, kl)   # lowest KL first: the source to try first
```

Each source learns RDN-B on one fold (10 trees, initial potential -1.8, recursion on
twitter and yeast) and its probabilities on another fold are P_S. The target's examples
become bottom clauses of one layer with recall 1, each turned into features: its literals
(`propositionalization="bcp"`) or its semi-propositional groups of literals
(`"semi_prop"`, the default). A Bernoulli Naive Bayes trained on one target fold gives
P_T on another fold. Both samples become density histograms with as many bins as the
smaller one, 1e-10 is added to every density, and the sources are ranked by KL(P_S ‖ P_T).
`train_fold` and `test_fold` choose the folds (default: each dataset's first and second);
`target_distribution`, `bottom_clause`, `semi_prop_features` and `kl_divergence` give
each step alone.

Where the thesis and its code differ, the hub follows the thesis:

- **Bottom clauses.** The code builds them with Aleph under SWI-Prolog, with
  `set(depth,3)`; the thesis describes one cycle with recall 1. The hub builds one layer
  in Python: for each mode, the first fact that matches the head's constants by type.
  It was not compared with Aleph's output.
- **Histogram bins.** Algorithm 4.1 calls `numpy.histogram` without a range, so each
  sample's bins span its own minimum to maximum; the text says both samples must use the
  same bins. The hub uses the same bins on [0, 1].
- **Divergence.** The code's notebook compares distributions with the Jensen–Shannon
  divergence and √n bins per sample; the thesis uses KL with the bins above.
- **Examples.** The code keeps the first third of the positive and negative examples and
  evaluates Naive Bayes with stratified shuffle splits; the hub uses every example of
  the hub's folds, training on one and scoring another.

The Naive Bayes follows scikit-learn's `BernoulliNB` with the code's `alpha=0.08`, and the
semi-propositional grouping follows the code's `semi_prop.py` loop, including its order
of passes. Neither was run against the original (they need scikit-learn and SWI-Prolog),
and the thesis's rankings were not reproduced: the hub's folds are not the thesis's.

## Future work

From Chapter 8 of the thesis (Section 8.4, and the limitations in Sections 8.2 and 8.3).
Each item is also listed, with what is known since, in
[open problems](../open-problems.md#from-luca-2026-smart-tl).

- **Whether to transfer at all:** a measure, starting with a divergence threshold
  ([entry](../open-problems.md#deciding-whether-to-transfer-at-all)).
- **Better divergence estimates:** Hellinger distance, shrinkage, and a more robust way to
  learn the underlying probabilities ([entry](../open-problems.md#better-divergence-estimates)).
- **Larger relational datasets:** sample bottom clauses, try other propositionalization
  methods and feature selection ([entry](../open-problems.md#representing-larger-relational-datasets)).
- **Logic data as graphs:** other conversions to heterogeneous graphs, graph sampling and
  more datasets ([entry](../open-problems.md#logic-data-as-graphs)).
- **TransBoostler and word embeddings:** vary the pre-trained embeddings used for mapping
  ([entry](../open-problems.md#sensitivity-of-transboostler-to-the-word-embeddings)).
