# Repositories

Code of the group's work, in the order the methods were developed. See
[works](works/README.md) for what each method does.

| Work | Repository | Last push | Notes |
| --- | --- | --- | --- |
| Santos et al. (2020), TreeBoostler | [MeLLL-UFF/TreeBoostler](https://github.com/MeLLL-UFF/TreeBoostler) | 2020-09 | |
| Luca et al. (2021–2024), TransBoostler | [MeLLL-UFF/TransBoostler](https://github.com/MeLLL-UFF/TransBoostler) | 2026-01 | The public code may be behind the papers. |
| Pereira (2024), UTIL-BRDN | [cainafigueiredo/util-brdn](https://github.com/cainafigueiredo/util-brdn) | 2024-11 | |
| Silva (2026) | [alexandrebatista/mestrado](https://github.com/alexandrebatista/mestrado) | 2026-11 | Known issues are listed in its README ("Known gaps and caveats"). |

"Last push" is the month of the latest commit, checked on 2026-12-07. For Luca (2026),
SMART-TL, the target side (propositionalization and Naive Bayes) is in
[ThaisLuca/semi-propositionalization](https://github.com/ThaisLuca/semi-propositionalization)
(last push 2026-01, no license, checked on 2026-12-20), exploratory code rather than a
packaged method.

## Libraries

Every work below trains RDN-Boost with **BoostSRL**, a Java library, driven from Python through a
wrapper that is now called **srlearn**. Each work runs on its own modified copy of both, so
start from the copy its repository names, not from the upstream release.

| Library | Language | Upstream | What it does |
| --- | --- | --- | --- |
| BoostSRL | Java | [starling-lab/BoostSRL](https://github.com/starling-lab/BoostSRL) ([site](https://starling.utdallas.edu)) | Gradient boosting for SRL models, including RDN-Boost. |
| srlearn | Python | [srlearn/srlearn](https://github.com/srlearn/srlearn) ([docs](https://srlearn.readthedocs.io)) | Python wrappers around BoostSRL with a scikit-learn-style interface (`pip install srlearn`). |

Both are GPL-3.0. Upstream activity, checked on 2026-12-08: BoostSRL's last push was in
2023-09; srlearn's latest release is v0.5.5 (2022-04).

### The group's modified copies

| Work | BoostSRL copy (Java) | Python wrapper copy |
| --- | --- | --- |
| Santos (2019), TreeBoostler | [rodrigoazs/BoostSRL](https://github.com/rodrigoazs/BoostSRL), adds transfer and theory revision; shipped as a jar in TreeBoostler's `tboostsrl/` | [rodrigoazs/boostsrl-python-package](https://github.com/rodrigoazs/boostsrl-python-package), a fork of srlearn/srlearn |
| Luca (2021–2024), TransBoostler | [ThaisLuca/BoostSRL](https://github.com/ThaisLuca/BoostSRL), branch `development`, adds Rodrigo's transfer and revision with a given mapping; a fork of starling-lab/BoostSRL, shipped as a jar in TransBoostler's `boostsrl/` | [ThaisLuca/boostsrl-python-package](https://github.com/ThaisLuca/boostsrl-python-package), a fork of Rodrigo's |
| Pereira (2024), UTIL-BRDN | [cainafigueiredo/UtilityMultiDomainRDNBoost](https://github.com/cainafigueiredo/UtilityMultiDomainRDNBoost), adds utilities and multiple domains; a fork of starling-lab/BoostSRL | [cainafigueiredo/srlearn](https://github.com/cainafigueiredo/srlearn/tree/instanceLevelUtility), branch `instanceLevelUtility`, a fork of srlearn/srlearn |
| Silva (2026) | [alexandrebatista/UtilityMultiDomainRDNBoost](https://github.com/alexandrebatista/UtilityMultiDomainRDNBoost), a fork of Cainã's | [alexandrebatista/srlearn](https://github.com/alexandrebatista/srlearn), a fork of Cainã's |

The hub's `srltransfer` library ships three of these copies as jars: Silva's fork for the
instance-based methods, and Rodrigo's and Luca's, each with a small patch, for TreeBoostler
and TransBoostler (see
[src/srltransfer/jars/README.md](src/srltransfer/jars/README.md)).

Silva (2026) pulls both copies into
[mestrado](https://github.com/alexandrebatista/mestrado) as git submodules. The UTIL-BRDN
README lists packaging its srlearn copy properly as pending work.
