# Result figures

All figures from `results/`, one section per dataset, ordered from the smallest corpus to the largest.

## Contents

| # | Dataset | Documents | Queries (split) |
|---:|---|---:|---:|
| 1 | [nfcorpus](#nfcorpus) | 3,633 | 323 (test) |
| 2 | [scifact](#scifact) | 5,183 | 300 (test) |
| 3 | [arguana](#arguana) | 8,674 | 1,406 (test) |
| 4 | [scidocs](#scidocs) | 25,657 | 1,000 (test) |
| 5 | [fiqa](#fiqa) | 57,638 | 648 (test) |
| 6 | [trec-covid](#trec-covid) | 171,332 | 50 (test) |
| 7 | [webis-touche2020](#webis-touche2020) | 382,545 | 49 (test) |
| 8 | [quora](#quora) | 522,931 | 10,000 (test) |
| 9 | [nq](#nq) | 2,681,468 | 3,452 (test) |
| 10 | [dbpedia-entity](#dbpedia-entity) | 4,635,922 | 400 (test) |
| 11 | [hotpotqa](#hotpotqa) | 5,233,329 | 7,405 (test) |
| 12 | [fever](#fever) | 5,416,568 | 6,666 (test) |
| 13 | [climate-fever](#climate-fever) | 5,416,593 | 1,535 (test) |
| 14 | [msmarco](#msmarco) | 8,841,823 | 6,980 (dev) |

## All datasets: break-even maps

### Measured time

![Break-even map, measured time](break_even_map_measured.png)

### FLOP estimate

![Break-even map, FLOP estimate](break_even_map_flops.png)

## nfcorpus

3,633 documents, 323 test queries.

### Retrieval accuracy: PCA vs. random removal

![nfcorpus: Retrieval accuracy: PCA vs. random removal](nfcorpus/nfcorpus_pca_analysis.png)

### Accuracy vs. cost

![nfcorpus: Accuracy vs. cost](nfcorpus/nfcorpus_accuracy_vs_cost.png)

### Cumulative cost: when PCA becomes cheaper

![nfcorpus: Cumulative cost: when PCA becomes cheaper](nfcorpus/nfcorpus_cumulative_cost.png)

### Centered vs. uncentered PCA

![nfcorpus: Centered vs. uncentered PCA](nfcorpus/nfcorpus_centering.png)

## scifact

5,183 documents, 300 test queries.

### Retrieval accuracy: PCA vs. random removal

![scifact: Retrieval accuracy: PCA vs. random removal](scifact/scifact_pca_analysis.png)

### Accuracy vs. cost

![scifact: Accuracy vs. cost](scifact/scifact_accuracy_vs_cost.png)

### Cumulative cost: when PCA becomes cheaper

![scifact: Cumulative cost: when PCA becomes cheaper](scifact/scifact_cumulative_cost.png)

### Centered vs. uncentered PCA

![scifact: Centered vs. uncentered PCA](scifact/scifact_centering.png)

## arguana

8,674 documents, 1,406 test queries.

### Retrieval accuracy: PCA vs. random removal

![arguana: Retrieval accuracy: PCA vs. random removal](arguana/arguana_pca_analysis.png)

### Accuracy vs. cost

![arguana: Accuracy vs. cost](arguana/arguana_accuracy_vs_cost.png)

### Cumulative cost: when PCA becomes cheaper

![arguana: Cumulative cost: when PCA becomes cheaper](arguana/arguana_cumulative_cost.png)

### Centered vs. uncentered PCA

![arguana: Centered vs. uncentered PCA](arguana/arguana_centering.png)

## scidocs

25,657 documents, 1,000 test queries.

### Retrieval accuracy: PCA vs. random removal

![scidocs: Retrieval accuracy: PCA vs. random removal](scidocs/scidocs_pca_analysis.png)

### Accuracy vs. cost

![scidocs: Accuracy vs. cost](scidocs/scidocs_accuracy_vs_cost.png)

### Cumulative cost: when PCA becomes cheaper

![scidocs: Cumulative cost: when PCA becomes cheaper](scidocs/scidocs_cumulative_cost.png)

### Centered vs. uncentered PCA

![scidocs: Centered vs. uncentered PCA](scidocs/scidocs_centering.png)

## fiqa

57,638 documents, 648 test queries.

### Retrieval accuracy: PCA vs. random removal

![fiqa: Retrieval accuracy: PCA vs. random removal](fiqa/fiqa_pca_analysis.png)

### Accuracy vs. cost

![fiqa: Accuracy vs. cost](fiqa/fiqa_accuracy_vs_cost.png)

### Cumulative cost: when PCA becomes cheaper

![fiqa: Cumulative cost: when PCA becomes cheaper](fiqa/fiqa_cumulative_cost.png)

### Centered vs. uncentered PCA

![fiqa: Centered vs. uncentered PCA](fiqa/fiqa_centering.png)

## trec-covid

171,332 documents, 50 test queries.

### Retrieval accuracy: PCA vs. random removal

![trec-covid: Retrieval accuracy: PCA vs. random removal](trec-covid/trec-covid_pca_analysis.png)

### Accuracy vs. cost

![trec-covid: Accuracy vs. cost](trec-covid/trec-covid_accuracy_vs_cost.png)

### Cumulative cost: when PCA becomes cheaper

![trec-covid: Cumulative cost: when PCA becomes cheaper](trec-covid/trec-covid_cumulative_cost.png)

### Centered vs. uncentered PCA

![trec-covid: Centered vs. uncentered PCA](trec-covid/trec-covid_centering.png)

## webis-touche2020

382,545 documents, 49 test queries.

### Retrieval accuracy: PCA vs. random removal

![webis-touche2020: Retrieval accuracy: PCA vs. random removal](webis-touche2020/webis-touche2020_pca_analysis.png)

### Accuracy vs. cost

![webis-touche2020: Accuracy vs. cost](webis-touche2020/webis-touche2020_accuracy_vs_cost.png)

### Cumulative cost: when PCA becomes cheaper

![webis-touche2020: Cumulative cost: when PCA becomes cheaper](webis-touche2020/webis-touche2020_cumulative_cost.png)

### Centered vs. uncentered PCA

![webis-touche2020: Centered vs. uncentered PCA](webis-touche2020/webis-touche2020_centering.png)

## quora

522,931 documents, 10,000 test queries.

### Retrieval accuracy: PCA vs. random removal

![quora: Retrieval accuracy: PCA vs. random removal](quora/quora_pca_analysis.png)

### Accuracy vs. cost

![quora: Accuracy vs. cost](quora/quora_accuracy_vs_cost.png)

### Cumulative cost: when PCA becomes cheaper

![quora: Cumulative cost: when PCA becomes cheaper](quora/quora_cumulative_cost.png)

### Centered vs. uncentered PCA

![quora: Centered vs. uncentered PCA](quora/quora_centering.png)

## nq

2,681,468 documents, 3,452 test queries.

### Retrieval accuracy: PCA vs. random removal

![nq: Retrieval accuracy: PCA vs. random removal](nq/nq_pca_analysis.png)

### Accuracy vs. cost

![nq: Accuracy vs. cost](nq/nq_accuracy_vs_cost.png)

### Cumulative cost: when PCA becomes cheaper

![nq: Cumulative cost: when PCA becomes cheaper](nq/nq_cumulative_cost.png)

### Centered vs. uncentered PCA

![nq: Centered vs. uncentered PCA](nq/nq_centering.png)

## dbpedia-entity

4,635,922 documents, 400 test queries.

### Retrieval accuracy: PCA vs. random removal

![dbpedia-entity: Retrieval accuracy: PCA vs. random removal](dbpedia-entity/dbpedia-entity_pca_analysis.png)

### Accuracy vs. cost

![dbpedia-entity: Accuracy vs. cost](dbpedia-entity/dbpedia-entity_accuracy_vs_cost.png)

### Cumulative cost: when PCA becomes cheaper

![dbpedia-entity: Cumulative cost: when PCA becomes cheaper](dbpedia-entity/dbpedia-entity_cumulative_cost.png)

### Centered vs. uncentered PCA

![dbpedia-entity: Centered vs. uncentered PCA](dbpedia-entity/dbpedia-entity_centering.png)

## hotpotqa

5,233,329 documents, 7,405 test queries.

### Retrieval accuracy: PCA vs. random removal

![hotpotqa: Retrieval accuracy: PCA vs. random removal](hotpotqa/hotpotqa_pca_analysis.png)

### Accuracy vs. cost

![hotpotqa: Accuracy vs. cost](hotpotqa/hotpotqa_accuracy_vs_cost.png)

### Cumulative cost: when PCA becomes cheaper

![hotpotqa: Cumulative cost: when PCA becomes cheaper](hotpotqa/hotpotqa_cumulative_cost.png)

### Centered vs. uncentered PCA

![hotpotqa: Centered vs. uncentered PCA](hotpotqa/hotpotqa_centering.png)

## fever

5,416,568 documents, 6,666 test queries.

### Retrieval accuracy: PCA vs. random removal

![fever: Retrieval accuracy: PCA vs. random removal](fever/fever_pca_analysis.png)

### Accuracy vs. cost

![fever: Accuracy vs. cost](fever/fever_accuracy_vs_cost.png)

### Cumulative cost: when PCA becomes cheaper

![fever: Cumulative cost: when PCA becomes cheaper](fever/fever_cumulative_cost.png)

### Centered vs. uncentered PCA

![fever: Centered vs. uncentered PCA](fever/fever_centering.png)

## climate-fever

5,416,593 documents, 1,535 test queries.

### Retrieval accuracy: PCA vs. random removal

![climate-fever: Retrieval accuracy: PCA vs. random removal](climate-fever/climate-fever_pca_analysis.png)

### Accuracy vs. cost

![climate-fever: Accuracy vs. cost](climate-fever/climate-fever_accuracy_vs_cost.png)

### Cumulative cost: when PCA becomes cheaper

![climate-fever: Cumulative cost: when PCA becomes cheaper](climate-fever/climate-fever_cumulative_cost.png)

### Centered vs. uncentered PCA

![climate-fever: Centered vs. uncentered PCA](climate-fever/climate-fever_centering.png)

## msmarco

8,841,823 documents, 6,980 dev queries.

### Retrieval accuracy: PCA vs. random removal

![msmarco: Retrieval accuracy: PCA vs. random removal](msmarco/msmarco_pca_analysis.png)

### Accuracy vs. cost

![msmarco: Accuracy vs. cost](msmarco/msmarco_accuracy_vs_cost.png)

### Cumulative cost: when PCA becomes cheaper

![msmarco: Cumulative cost: when PCA becomes cheaper](msmarco/msmarco_cumulative_cost.png)

### Centered vs. uncentered PCA

![msmarco: Centered vs. uncentered PCA](msmarco/msmarco_centering.png)
