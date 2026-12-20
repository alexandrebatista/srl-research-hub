# Engine jars

| File | What it is | Source |
| --- | --- | --- |
| `boostsrl.jar` | BoostSRL with per-example domain and weight and the alpha-fairness gradient of Pereira (2024), plus the generalized focal loss gradient and an external weights file (Silva, 2026), and options for the initial log-prior and the random seed. `srltransfer` does not use the focal loss gradient | [alexandrebatista/UtilityMultiDomainRDNBoost](https://github.com/alexandrebatista/UtilityMultiDomainRDNBoost) at `af9378f`, which adds to `133c42c`, the commit Silva (2026) pins, the `-logPrior` and `-seed` options (`773dd60`) and a fix that makes the weights file apply (`af9378f`); a fork of [starling-lab/BoostSRL](https://github.com/starling-lab/BoostSRL) (GPL-3.0) |
| `auc.jar` | AUCCalculator (Davis and Goadrich, 2006), which BoostSRL calls for AUC-ROC and AUC-PR | copied from [srlearn](https://github.com/srlearn/srlearn) |

Engine options that change results:

- `-rdnVersion utilRdn`: without it, the engine ignores the alphas and the per-example
  weights. `RDNBoost` always passes it.
- `-logPrior`: every example's initial log-odds. The default, -0.69, is Silva (2026)'s;
  Pereira (2024) used -1.8. With -0.69, UTIL-BRDN's published results are not reproduced
  (twitter → yeast, mapping 14: AUC-PR 0.81 instead of 0.99).
- `-seed`: without it the engine seeds itself from the clock and runs on the same input
  differ. With it, they repeat exactly.
- `-weights <file>`: each listed example's weight in the trees' regression fit
  (`RDNBoost.fit(example_weights=...)`). Before `af9378f` the engine matched no line of
  the file, so every example weighed 1, whatever the file said.

## Rebuilding `boostsrl.jar`

Maven does not package BoostSRL's logic libraries (`*.fopcLibrary`), so add them to the
jar after building:

```bash
git clone https://github.com/alexandrebatista/UtilityMultiDomainRDNBoost engine && cd engine && git checkout af9378f
```

```bash
mvn -q package -DskipTests
```

```bash
cp target/BoostSRL-0.0.1-SNAPSHOT.jar boostsrl.jar && (cd src && jar uf ../boostsrl.jar $(find . -name '*.fopcLibrary' | sed 's|^\./||'))
```
