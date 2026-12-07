# Repositories

Code of the group's work, in the order the methods were developed. See
[works](works/README.md) for what each method does.

| Work | Repository | Last push | Notes |
| --- | --- | --- | --- |
| Santos et al. (2020), TreeBoostler | [MeLLL-UFF/TreeBoostler](https://github.com/MeLLL-UFF/TreeBoostler) | 2020-09 | |
| Luca et al. (2021–2024), TransBoostler | [MeLLL-UFF/TransBoostler](https://github.com/MeLLL-UFF/TransBoostler) | 2026-01 | The public code may be behind the papers. |
| Pereira (2024), UTIL-BRDN | [cainafigueiredo/util-brdn](https://github.com/cainafigueiredo/util-brdn) | 2024-11 | |
| Silva (2026) | [alexandrebatista/mestrado](https://github.com/alexandrebatista/mestrado) | 2026-11 | Known issues are listed in its README ("Known gaps and caveats"). |

"Last push" is the month of the latest commit, checked on 2026-12-07. No public code was
found for Luca (2026), SMART-TL.

## What the code runs on

UTIL-BRDN and the multi-mapping code train RDN-Boost with BoostSRL, a Java engine
([starling-lab/BoostSRL](https://github.com/starling-lab/BoostSRL)), called from Python
through a fork of srlearn:
[alexandrebatista/srlearn](https://github.com/alexandrebatista/srlearn) is forked from
[cainafigueiredo/srlearn](https://github.com/cainafigueiredo/srlearn), itself a fork of
[srlearn/srlearn](https://github.com/srlearn/srlearn).
