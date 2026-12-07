# Repositories

Code of the group's work, in the order the methods were developed. See
[works](works/README.md) for what each method does.

| Work | Repository | Last push | Notes |
| --- | --- | --- | --- |
| TreeBoostler (2020) | [MeLLL-UFF/TreeBoostler](https://github.com/MeLLL-UFF/TreeBoostler) | 2020-09 | |
| TransBoostler (2021–2024) | [MeLLL-UFF/TransBoostler](https://github.com/MeLLL-UFF/TransBoostler) | 2026-01 | The public code may be behind the papers. |
| UTIL-BRDN (2024) | [cainafigueiredo/util-brdn](https://github.com/cainafigueiredo/util-brdn) | 2024-11 | |
| Utility-Driven Multi-Mapping Transfer Learning for Relational Domains (2026) | [alexandrebatista/mestrado](https://github.com/alexandrebatista/mestrado) | 2026-11 | Known issues are listed in its README ("Known gaps and caveats"). |

"Last push" is the month of the latest commit, checked on 2026-12-07. No public code was
found for SMART-TL.

## What the code runs on

UTIL-BRDN and the multi-mapping code train RDN-Boost with BoostSRL, a Java engine
([starling-lab/BoostSRL](https://github.com/starling-lab/BoostSRL)), called from Python
through a fork of srlearn:
[alexandrebatista/srlearn](https://github.com/alexandrebatista/srlearn) is forked from
[cainafigueiredo/srlearn](https://github.com/cainafigueiredo/srlearn), itself a fork of
[srlearn/srlearn](https://github.com/srlearn/srlearn).
