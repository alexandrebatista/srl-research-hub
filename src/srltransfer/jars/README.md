# Engine jars

| File | What it is | Source |
| --- | --- | --- |
| `boostsrl.jar` | BoostSRL with per-example domain and weight and the alpha-fairness gradient of Pereira (2024), plus the generalized focal loss gradient, an external weights file and an initial log-prior of -0.69 (Silva, 2026). `srltransfer` does not use the last two options yet | [alexandrebatista/UtilityMultiDomainRDNBoost](https://github.com/alexandrebatista/UtilityMultiDomainRDNBoost), branch `improving-hash-usage` at `133c42c`, the commit Silva (2026) pins; a fork of [starling-lab/BoostSRL](https://github.com/starling-lab/BoostSRL) (GPL-3.0) |
| `auc.jar` | AUCCalculator (Davis and Goadrich, 2006), which BoostSRL calls for AUC-ROC and AUC-PR | copied from [srlearn](https://github.com/srlearn/srlearn) |

The engine is not deterministic: two runs on the same input can break ties between
candidate literals differently, so trees and CLL vary slightly. Compared with the
`BoostSRL.jar` of Silva (2026) over 5 runs each, this build gave the same metrics within
that variation (uwcse, plain RDN-B: AUC-PR 0.965 ± 0.005 vs 0.963 ± 0.010; imdb → cora,
mapping 1, source weight 0.3: AUC-PR 0.6043 in both).

## Rebuilding `boostsrl.jar`

Maven does not package BoostSRL's logic libraries (`*.fopcLibrary`), so add them to the
jar after building:

```bash
git clone https://github.com/alexandrebatista/UtilityMultiDomainRDNBoost engine && cd engine && git checkout 133c42c
```

```bash
mvn -q package -DskipTests
```

```bash
cp target/BoostSRL-0.0.1-SNAPSHOT.jar boostsrl.jar && (cd src && jar uf ../boostsrl.jar $(find . -name '*.fopcLibrary' | sed 's|^\./||'))
```
