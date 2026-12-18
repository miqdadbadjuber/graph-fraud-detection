<div align="center">

![Project Banner](assets/banner.png)

# Graph Fraud Ring Detection with NetworkX & LightGBM

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![NetworkX](https://img.shields.io/badge/NetworkX-3.0+-blue?style=flat-square)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-2E7D32?style=flat-square&logo=lightgbm&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

</div>

Fraud syndicates frequently blend in on standalone KYC metrics (account age, average monthly balance, risk score) while forming tight structural motifs across payment graphs. This project builds a directed weighted transaction graph in NetworkX from simulated account and transfer logs (`dataset/accounts.csv` and `dataset/transactions.csv`), extracts unsupervised topological features, and compares a graph-augmented LightGBM classifier against a tabular baseline.

## Simulated Banking Network & Embedded Crime Patterns

The synthetic graph covers 2,500 accounts and 12,416 directed transfers (11,874 unique edges), containing 90 confirmed syndicate accounts (3.60% prevalence) alongside overlapping benign merchant and P2P flows. Three coordination topologies exist inside the syndicate cohort: money mule funnels (sub-threshold transfers aggregated into cash-out hubs), circular layering loops designed to mimic genuine payment history, and dense collusive cliques with high bidirectional flow.

```mermaid
flowchart LR
    A[accounts.csv + transactions.csv] --> B[NetworkX DiGraph]
    B --> C[Unsupervised Graph Features<br/>Degree ratios, PageRank, Clustering,<br/>Reciprocity, Louvain Community Size]
    A --> D[Tabular Baseline<br/>Age, Balance, KYC]
    C --> E[LightGBM Feature Fusion<br/>community_id excluded]
    D --> E
```

<p align="center">
  <img src="assets/graph-network-topology.png" alt="Sampled NetworkX transaction graph highlighting syndicate clusters" width="740">
</p>

## Ego-Subgraph & Louvain Community Analysis

Inspecting the 2-hop neighborhood around a high in-degree hub (Account #1285) reveals clustered orange syndicate accounts routing transfers through the central hub with sparse external links to benign accounts.

<p align="center">
  <img src="assets/ego-subgraph-inspection.png" alt="2-hop ego subgraph around syndicate account #1285" width="720">
</p>

Running unsupervised Louvain modularity detection (random seed 42, without label access) partitions the graph so that three detected communities capture all 90 syndicate accounts:

| Louvain Community ID | Total Accounts | Fraud Accounts | Empirical Fraud Density | Mean PageRank |
| :---: | :---: | :---: | :---: | :---: |
| 9 | 45 | 35 | 77.78% | 0.000256 |
| 17 | 35 | 25 | 71.43% | 0.000345 |
| 3 | 45 | 30 | 66.67% | 0.000747 |
| Top 5 Benign Communities (0, 2, 1, 6, 4) | 383 | 0 | 0.00% | 0.000332 to 0.000483 |

<p align="center">
  <img src="assets/community-risk-heatmap.png" alt="Fraud density across Louvain graph communities" width="680">
</p>

## Tabular Baseline vs Graph-Augmented LightGBM

To stop classifiers from memorizing cluster identifiers, `community_id` is omitted from training inputs. Instead, 11 structural features (community size, in/out/total degree, degree ratio, incoming and outgoing volumes, amount ratio, reciprocal partner count, PageRank, and clustering coefficient) are merged with the 3 tabular KYC attributes on a stratified 75/25 holdout split.

| Model | Features | PR-AUC (Primary) | ROC-AUC | Lift vs Test Prevalence (3.52%) |
| :--- | :---: | :---: | :---: | :---: |
| Tabular Baseline | 3 account fields | 0.0383 | 0.5021 | 1.1x |
| Graph-Augmented LightGBM | 3 account + 11 NetworkX features | 0.9776 | 0.9992 | 27.8x |

<p align="center">
  <img src="assets/performance-comparison.png" alt="Precision-Recall and ROC curves comparing tabular and graph LightGBM models" width="760">
</p>

<p align="center">
  <img src="assets/topological-feature-importance.png" alt="LightGBM split count importance across graph and tabular features" width="700">
</p>

Top split contributors are `community_size` (403 splits), `account_age_days` (353), `out_tx_amount` (272), `pagerank` (245), and `kyc_risk_score` (201).

## Caveats & Reproduce Locally

Graph centrality, Louvain community size, and degree statistics are calculated transductively over the static snapshot without target leakage; production streaming deployment would maintain rolling time-window graph snapshots.

```bash
pip install -r requirements.txt
jupyter notebook graph_fraud_detection.ipynb
```

LICENSE: [MIT](LICENSE)
