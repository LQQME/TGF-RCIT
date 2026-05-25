# Dataset Preparation

TGF-RCIT expects preprocessed point-cloud and genomic arrays. The paper describes two multimodal cohorts:

- **CPTAC-CCRCC**: clear cell renal cell carcinoma patients with CT-derived tumor point clouds, RNA-seq features, and immunotherapy response labels.
- **MMIST-CCRCC**: multimodal MRI-derived point clouds, RNA-seq / miRNA-seq features, and clinical response annotations.

This repository does not redistribute clinical data. Place authorized data under `data/processed/`.

## Point Clouds

Each point-cloud file should be a NumPy array:

```text
[num_points, point_features]
```

The paper uses `2048 x 6` arrays. Typical channels include coordinates and local geometric attributes.

## Genomic Features

Each genomic file should be a one-dimensional NumPy array:

```text
[num_genes]
```

The default config assumes `1500` immune-related genomic features. Update `model.genomic_dim` in `configs/tgf_rcit.yaml` if your processed data uses a different feature count.

## Manifest

Create `data/processed/manifest.csv` with the following columns:

```csv
sample_id,point_cloud_path,genomic_path,label,split,dataset
patient_0001,point_clouds/patient_0001.npy,genomics/patient_0001.npy,1,train,CPTAC-CCRCC
```

Paths may be absolute or relative to the directory containing the manifest.

## Splitting

The paper uses a stratified split:

- Train: 70%
- Validation: 15%
- Test: 15%

Keep samples from the same patient in a single split and avoid cross-dataset leakage.
