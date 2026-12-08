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
