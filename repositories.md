# Repositories

## Group code

### mestrado

- **URL:** https://github.com/alexandrebatista/mestrado (check visibility before sharing)
- **Purpose:** multi-mapping instance-based transfer with the Generalized Focal Loss
  (M.Sc. dissertation code). Mapping generation, target-guided selector, channel-based
  pipeline, RDN-Boost training, HTCondor submitters.
- **Status:** archived after the defense (2026-12).
- **Language / runtime:** Python + Java (BoostSRL).
- **Entry point:** `graph-embedding/multisource_job.py`, launched by
  `graph-embedding/submit_experiments.py`.
- **Known issues:** listed in the repository README, section "Known gaps and caveats"
  (legacy entry points that do not import, a missing `dependencies/` folder in HTCondor
  submitters, hardcoded paths).
- **Related thesis:** Utility-Driven Multi-Mapping Transfer Learning for Relational Domains.

### srlearn (fork)

- **URL:** https://github.com/alexandrebatista/srlearn
- **Purpose:** fork of srlearn (Python wrapper around BoostSRL) used by `mestrado`.
- **Status:** archived. Document how it differs from upstream: TODO.

### GFL loss experiments

- **URL:** not published (local, `~/Projetos/mestrado`).
- **Purpose:** post-dissertation study of the GFL on non-relational data (XGBoost custom
  objective, imbalanced-learn and OpenML datasets).
- **Status:** paused. See [open-problems.md](open-problems.md#gfl-outside-relational-data).

## Third-party code

| Name | Purpose | URL |
| --- | --- | --- |
| BoostSRL | Java engine for RDN-Boost | TODO |
| srlearn (upstream) | Python wrapper for BoostSRL | TODO |
| UTIL-BRDN | Instance-based relational transfer (Pereira, 2024/2025) | TODO |
| TreeBoostler | Model-based transfer for RDN-Boost (Santos et al., 2020) | TODO |
| TransBoostler | Embedding-based mapping + revision (Luca et al., 2024); public repo may be outdated | TODO |
| Robust-GBDT | Robust focal loss for GBDT (arXiv 2310.05067) | TODO |
