# Reproduction Notes

The repository provides a clean implementation scaffold for the TGF-RCIT paper. To reproduce full results, prepare authorized CPTAC-CCRCC and MMIST-CCRCC data, then update `configs/tgf_rcit.yaml`.

## Suggested Workflow

1. Convert segmented tumor volumes to normalized point clouds.
2. Normalize genomic expression data and apply batch-effect correction before saving `.npy` arrays.
3. Build `manifest.csv` with stratified train/validation/test splits.
4. Train TGF-RCIT with:

```bash
python scripts/train.py --config configs/tgf_rcit.yaml
```

5. Evaluate with:

```bash
python scripts/evaluate.py --config configs/tgf_rcit.yaml --checkpoint outputs/tgf_rcit/best.pt
```

## Reported Metrics

Use accuracy, recall, ROC-AUC, F1-score, and precision for comparison with the paper. For imbalanced response labels, report class distributions together with metrics.
