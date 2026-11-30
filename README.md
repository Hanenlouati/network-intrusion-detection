# Network Intrusion Detection with Machine Learning (NFS-2023-TE)

Supervised detection of network attacks (DoS, DDoS, port scanning, brute force, web attacks, botnet, infiltration, Heartbleed) from flow features, based on my paper:

> **H. Louati, Y. Al Mtawa**, *"Enhancing Network Security: Machine Learning Meets Anomaly Detection"*, **IEEE IWCMC 2025** (International Wireless Communications and Mobile Computing), doi: [10.1109/IWCMC65282.2025.11059683](https://ieeexplore.ieee.org/document/11059683). Research carried out during a Mitacs Globalink internship at the University of Winnipeg.

**▶ Live demo: [huggingface.co/spaces/hanenlouati/network-intrusion-detection](https://huggingface.co/spaces/hanenlouati/network-intrusion-detection)**: upload flows (or use a sample) and every flow is classified in your browser.

This repository is a **clean, reproducible rewrite** of the paper's notebooks (kept in [`notebooks/original/`](notebooks/original)), with a stricter, leak-free evaluation and a deployed model.

## Dataset

[**NFS-2023-TE**](https://github.com/FlowFrontiers/CyberML-DataQuality/tree/main/4-NFS-2023) (Pekar & Jozsa, 2024): a corrected version of CIC-IDS2017 regenerated with NFStream, with realistic **TCP flag-based flow expiration** (FIN/RST). 76 bidirectional flow features, one file per weekday:

| Day | Flows | Attacks |
|---|---|---|
| Mon | 559,775 | none |
| Tue | 467,254 | FTP-Patator, SSH-Patator |
| Wed | 865,413 | DoS Hulk, GoldenEye, slowloris, Slowhttptest, Heartbleed |
| Thu | 485,224 | PortScan, Web Brute Force, XSS, SQL Injection, Infiltration |
| Fri | 775,694 | DDoS, PortScan, Bot |

**Data quality findings** (these motivated the rewrite):
- **About half of every day are exact duplicate flows** (45–53%), and up to **97% of the port-scan flows** (Friday PortScan: 160,310 → 4,809 unique). With a random split, the same flow ends up in training *and* test, which inflates scores.
- Thursday contains **2,767 flows with identical features but different labels**, a hard ceiling for any model, and part of why Thursday is the hardest day.
- The three URG-flag columns are always 0.

## Method (leak-free)

1. **Cleaning** (no statistics learned): drop identifiers and timestamps (IPs, MACs, flow IDs, client port, absolute times) so models learn *behaviour*, not hosts; drop constant columns; **remove duplicate flows before any split**.
2. **Models:** Random Forest, XGBoost, soft **Voting** (RF + XGBoost), and RF with **SMOTE** for the rare classes only.
3. **Evaluation:** stratified 5-fold cross-validation per day. Anything learned from data (oversampling) is fitted **inside the training folds only**.
4. **Deployment model:** one XGBoost classifier on **all five days** (1.4 M unique flows, 15 classes), with rare-class SMOTE, evaluated on a stratified 20% hold-out, exported to **ONNX** and served in the browser with ONNX Runtime Web.

## Results

### Deployment model: all days, 15 classes, hold-out of 283,050 unseen flows

**Accuracy 99.7% · macro-F1 0.935**

| Class | Precision | Recall | F1 | Test flows |
|---|---|---|---|---|
| BENIGN | 0.997 | 0.999 | 0.998 | 233,243 |
| DoS Hulk | 1.000 | 1.000 | 1.000 | 29,754 |
| DDoS | 1.000 | 1.000 | 1.000 | 14,681 |
| PortScan | 0.845 | 0.663 | 0.743 | 1,725 |
| DoS GoldenEye | 0.996 | 0.997 | 0.996 | 1,560 |
| FTP-Patator | 0.998 | 1.000 | 0.999 | 799 |
| SSH-Patator | 1.000 | 1.000 | 1.000 | 594 |
| DoS slowloris | 0.998 | 0.995 | 0.996 | 420 |
| DoS Slowhttptest | 0.992 | 0.959 | 0.975 | 122 |
| Bot | 1.000 | 1.000 | 1.000 | 107 |
| Web Attack - Brute Force | 0.906 | 0.967 | 0.935 | 30 |
| Infiltration | 0.833 | 0.833 | 0.833 | 6 |
| Web Attack - XSS | 1.000 | 0.600 | 0.750 | 5 |
| Heartbleed | 0.667 | 1.000 | 0.800 | 2 |
| Web Attack - SQL Injection | 1.000 | 1.000 | 1.000 | 2 |

**PortScan is the hardest class once duplicates are removed**: the remaining unique scan flows are tiny and look like short benign connections. The very rare classes (2–6 test flows) have noisy scores.

### Per-day re-evaluation (paper setting)

<!-- PER_DAY_RESULTS -->
*Running; results will be added here.*

## Run it

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
python scripts/download_data.py      # NFS-2023-TE from GitHub (~188 MB) -> data/raw/*.parquet
python evaluate.py                   # per-day CV, binary + multi-class -> results/cv_results.json
python train_deploy.py               # all-days XGBoost -> models/nids_xgboost.onnx
python make_samples.py               # demo samples from held-out flows -> web/samples/
cd web && python -m http.server      # demo at http://localhost:8000
```

## Project structure

```
├── src/nids/
│   ├── data.py              # loading, cleaning, de-duplication
│   └── models.py            # RF, XGBoost, Voting, rare-class SMOTE pipeline
├── evaluate.py              # per-day stratified 5-fold CV (binary and multi-class)
├── train_deploy.py          # all-days model + ONNX export
├── make_samples.py          # demo samples from the hold-out flows
├── scripts/download_data.py # dataset download
├── web/                     # in-browser demo (ONNX Runtime Web), deployed on Hugging Face
├── results/                 # metrics (JSON) and logs
├── notebooks/original/      # the paper's original notebooks (with outputs)
└── paper/                   # (local only) the paper PDF
```

## What changed from the original notebooks

The original notebooks are kept for reference. The rewrite fixes:
- **Leakage**: scaling, clipping and feature selection were fitted on the whole day before cross-validation, and duplicates were not removed.
- **Bugs**: IQR clipping turned the binary TCP FIN/RST flag features into all zeros in the multi-class notebook; port numbers were clipped to fractional values; the "binary" feature selection used multi-class labels.
- **Reproducibility**: one script per step, fixed seeds, no hand-made intermediate files.

The paper's main conclusions hold: tree ensembles (Random Forest, boosting, voting) perform best, and the rare Thursday web attacks are the hardest to detect.

## References

- H. Louati, Y. Al Mtawa, *Enhancing Network Security: Machine Learning Meets Anomaly Detection*, IEEE IWCMC 2025.
- A. Pekar, R. Jozsa, *Evaluating ML-Based Anomaly Detection Across Datasets of Varied Integrity: A Case Study*, arXiv:2401.16843, 2024 (NFS-2023 dataset).
- I. Sharafaldin, A. H. Lashkari, A. A. Ghorbani, *Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization*, ICISSP 2018 (CIC-IDS2017).
