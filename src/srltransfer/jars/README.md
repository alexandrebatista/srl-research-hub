# Engine jars

| File | What it is | Source |
| --- | --- | --- |
| `boostsrl.jar` | BoostSRL with per-example domain and weight and the alpha-fairness gradient of Pereira (2024), plus the generalized focal loss gradient and an external weights file (Silva, 2026), and options for the initial log-prior and the random seed. `srltransfer` does not use the focal loss gradient | [alexandrebatista/UtilityMultiDomainRDNBoost](https://github.com/alexandrebatista/UtilityMultiDomainRDNBoost) at `af9378f`, which adds to `133c42c`, the commit Silva (2026) pins, the `-logPrior` and `-seed` options (`773dd60`) and a fix that makes the weights file apply (`af9378f`); a fork of [starling-lab/BoostSRL](https://github.com/starling-lab/BoostSRL) (GPL-3.0) |
| `boostsrl-transfer.jar` | BoostSRL with the `-transfer` (map source trees to the target vocabulary, node by node) and `-refine` (keep given trees, relearn their leaves, expand marked branches) options of Santos (2019), TreeBoostler, plus a `-seed` option. Used by `treeboostler` | [rodrigoazs/BoostSRL](https://github.com/rodrigoazs/BoostSRL) at `d024541`, the source of TreeBoostler's `tboostsrl/v1-0.jar`, with `boostsrl-transfer.patch` applied; a fork of [boost-starai/RDN-Boost](https://github.com/boost-starai/RDN-Boost) (GPL-3.0) |
| `boostsrl-transboostler.jar` | BoostSRL with `-transfer` and `-refine` as ported by Thais Luca for TransBoostler (Luca et al., 2021–2024): the transfer file gives the mapping of each source predicate, found by word-embedding similarity, instead of letting the engine search for one. Adds a `-seed` option. Used by `transboostler` | [ThaisLuca/BoostSRL](https://github.com/ThaisLuca/BoostSRL) at `5b12b9f` (branch `development`), the source of TransBoostler's `boostsrl/v1-0.jar`, with `boostsrl-transboostler.patch` applied; a fork of [starling-lab/BoostSRL](https://github.com/starling-lab/BoostSRL) (GPL-3.0) |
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

## Rebuilding `boostsrl-transfer.jar`

`boostsrl-transfer.patch` changes no learning code. It adds a Maven build (Jena 3.8.0, the
version Rodrigo's NetBeans project used), removes imports of JDK-internal classes that
the code never uses, so that it compiles on Java 11+, and adds `-seed`. Without `-seed`
the engine seeds itself from the clock, as before.

```bash
git clone https://github.com/rodrigoazs/BoostSRL transfer-engine && cd transfer-engine && git checkout d024541
```

```bash
git apply /path/to/srl-research-hub/src/srltransfer/jars/boostsrl-transfer.patch
```

```bash
cd code && mvn -q package -DskipTests && cp target/BoostSRL-transfer-0.0.1-SNAPSHOT.jar boostsrl-transfer.jar
```

The logic libraries are packaged by the patched build, so nothing has to be added by
hand. Checked on 2026-12-20: on IMDB (3 trees), the rebuilt jar learns the same trees,
byte for byte, as `v1-0.jar`, with and without `-seed`.

## Rebuilding `boostsrl-transboostler.jar`

`boostsrl-transboostler.patch` changes no learning code: it removes imports of JDK-internal
classes that the code never uses, so that it compiles on Java 11+, and adds `-seed`. The
repository already has a Maven build that packages the logic libraries.

```bash
git clone https://github.com/ThaisLuca/BoostSRL transboostler-engine && cd transboostler-engine && git checkout 5b12b9f
```

```bash
git apply /path/to/srl-research-hub/src/srltransfer/jars/boostsrl-transboostler.patch
```

```bash
mvn -q package -DskipTests && cp target/BoostSRL-v1-0.jar boostsrl-transboostler.jar
```

Checked on 2026-12-20: the rebuilt jar learns the same trees, byte for byte, as
TransBoostler's `v1-0.jar`, on IMDB (3 trees) and on a transfer from IMDB to UW-CSE, with
and without `-seed`.
