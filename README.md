# TGF-RCIT

> Official-style PyTorch repository for **Topology-Aware Point Cloud Fusion via Manifold-Guided Representation Learning and Adaptive Cross-Modal Coupling**.

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="Task" src="https://img.shields.io/badge/Task-Multimodal%20Immunotherapy%20Response-2F855A">
  <img alt="License" src="https://img.shields.io/badge/License-MIT-lightgrey">
</p>

## Overview

TGF-RCIT is a multimodal learning framework for predicting **responsive** versus **non-responsive** kidney cancer immunotherapy outcomes from tumor point clouds and genomic profiles. The model jointly learns:

- **Topology-aware point-cloud morphology** with persistent-homology-inspired structural descriptors and a Point Transformer encoder.
- **Manifold-guided genomic representation** for nonlinear immune-regulatory gene dependencies.
- **Adaptive cross-modal coupling** that transfers structured information between morphology and molecular modalities.
- **Biological-constrained contrastive supervision** to encourage discriminative and biologically plausible fused distributions.

The repository is organized as a reproducible research codebase: model modules, configurable experiments, dataset interfaces, scripts, documentation, and citation metadata are separated cleanly.

## Method

```mermaid
flowchart LR
    A["Tumor point cloud<br/>2048 x point features"] --> B["PCT-ATE<br/>Topological-Attention Point Transformer"]
    C["Immune genomic profile<br/>RNA-seq / miRNA-seq"] --> D["GITEM<br/>Manifold-Guided Genomic Transformer"]
    B --> E["CMST-FM<br/>Cross-Modal Synergistic Transformer Fusion"]
    D --> E
    E --> F["Classifier<br/>Responsive / Non-responsive"]
    B --> G["BCC-Loss"]
    D --> G
    E --> G
    F --> G
```

### Core Components

| Component | Role |
| --- | --- |
| `PCTATE` | Encodes tumor point clouds with local attention and topology-conditioned features. |
| `GITEM` | Projects genomic expression vectors into a manifold-inspired latent space and models gene interactions with Transformer blocks. |
| `CMSTFM` | Computes adaptive cross-modal coupling and fuses point-cloud and genomic embeddings. |
| `BCCLoss` | Combines binary classification, compactness/separation regularization, and distribution alignment. |

## Repository Layout

```text
.
+-- configs/                 # YAML experiment configurations
+-- docs/                    # Dataset and reproduction notes
+-- scripts/                 # CLI entry points
+-- src/tgf_rcit/            # Python package
|   +-- data/                # Dataset schema and dataloading utilities
|   +-- losses/              # BCC-Loss implementation
|   +-- models/              # PCT-ATE, GITEM, CMST-FM, full model
|   +-- utils/               # Metrics, seeding, config helpers
+-- CITATION.cff
+-- LICENSE
+-- pyproject.toml
+-- requirements.txt
```

## Installation

```bash
git clone https://github.com/<your-org>/tgf-rcit.git
cd tgf-rcit
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

Optional persistent-homology backends such as `ripser` or `gudhi` can be added for full topological feature extraction. This repository includes a lightweight topology-feature interface so experiments can use either precomputed persistence descriptors or a backend-specific implementation.

## Data Format

Expected processed sample format:

```text
data/processed/
+-- manifest.csv
+-- point_clouds/
|   +-- patient_0001.npy
|   +-- ...
+-- genomics/
    +-- patient_0001.npy
    +-- ...
```

`manifest.csv` should contain:

| column | description |
| --- | --- |
| `sample_id` | Unique patient/sample identifier. |
| `point_cloud_path` | Path to a `.npy` point-cloud array, typically `[2048, 6]`. |
| `genomic_path` | Path to a `.npy` genomic feature vector. |
| `label` | Binary response label: `1` responsive, `0` non-responsive. |
| `split` | One of `train`, `val`, `test`. |
| `dataset` | Source dataset, e.g. `CPTAC-CCRCC` or `MMIST-CCRCC`. |

More details are in [docs/DATASET.md](docs/DATASET.md).

## Training

```bash
python scripts/train.py --config configs/tgf_rcit.yaml
```

## Evaluation

```bash
python scripts/evaluate.py \
  --config configs/tgf_rcit.yaml \
  --checkpoint outputs/tgf_rcit/best.pt
```

## Paper Configuration

The default configuration follows the paper setup:

- Point cloud size: `2048`
- Point feature dimension: `6`
- Genomic feature dimension: configurable, default `1500`
- Task: binary immunotherapy response prediction
- Split: `70% / 15% / 15%` stratified train/validation/test
- Metrics: accuracy, recall, ROC-AUC, F1-score, precision

## Results Reported in the Paper

| Dataset | Accuracy | Recall | ROC / Precision | F1-score |
| --- | ---: | ---: | ---: | ---: |
| CPTAC-CCRCC | 0.9737 | 0.9624 | 0.9731 ROC | 0.9734 |
| MMIST-CCRCC | 0.9379 | 0.9497 | 0.9385 Precision | 0.9490 |

## Citation

```bibtex
@article{yu2026tgfrcit,
  title   = {Topology-Aware Point Cloud Fusion via Manifold-Guided Representation Learning and Adaptive Cross-Modal Coupling},
  author  = {Yu, Yipeng and Cheng, Siyu and Gong, Xiaohui and Zhang, Yugui and Li, Mingyang},
  journal = {Preprint submitted to Elsevier},
  year    = {2026}
}
```

## License

This project is released under the MIT License. See [LICENSE](LICENSE).
