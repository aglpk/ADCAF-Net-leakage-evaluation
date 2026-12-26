# Patient-Level Evaluation of Hybrid CNN–Transformer Fusion with Mask-Supervised Tumor Attention for Brain Tumor MRI Classification

Code, notebooks, and results for the paper of the same title.

This repository contains:

- **ADCAF-Net**, a hybrid of ConvNeXtV2 and Swin Transformer V2 with channel-wise adaptive fusion (DP-FREM and ARF) and a tumor attention decoder (TAD) supervised with expert tumor masks.
- **A leakage audit** of the composite Brain Tumor MRI dataset (version 2, 7,200 images). Rotation- and mirror-invariant matching to the original Figshare collection recovers patient identities and expert tumor masks for 4,996 images. The masks are not stored here; notebook 1 regenerates them from the public Figshare files.
- **A patient- and copy-grouped split** (70/10/20) in which no recovered patient or image copy crosses partitions.
- **All experiments in the paper**: ten configurations × five seeds, paired tests with Holm correction, patient-level bootstrap intervals, gate analysis, localization against expert masks, occlusion, and shortcut tests.

## Main results (patient-grouped test set, 610 images, 154 groups)

| Model | Accuracy (%), mean ± SD over 5 seeds | 5-seed ensemble (%) |
|---|---|---|
| ADCAF-Net | 91.70 ± 0.82 | 93.61 |
| ConvNeXtV2 with mask-supervised TAD | 92.92 ± 0.27 | 94.59 |

The same ADCAF-Net code reaches 98.69% on a random slice split and 95.06% on the official testing folder (Table 5 of the paper). The mask-supervised decoder localizes tumors on held-out patients with a pointing-game hit rate of 0.556 ± 0.020 and Dice 0.521 ± 0.017 (five seeds). For comparison, Eigen-CAM reaches 0.300 and 0.267 (seed 0), and the same decoder trained without masks reaches only 0.057 and 0.063.

## Repository structure

```
notebooks/
  1_first_run_audit_split_initial_recipe.ipynb   leakage audit, patient recovery, split, initial recipe
  2_second_run_final_recipe_seeds_0-2.ipynb      final training recipe, seeds 0-2
  3_final_run_seeds_3-4_crop_audit.ipynb         seeds 3-4, decoder control, crop audit, all tables and figures
  4_additional_experiments_lambda2_localization_weights.ipynb   lambda_2 = 0 (5 seeds), localization of all decoders, model weights
code/
  adcaf2.py                                      complete script used by notebooks 2 and 3
results/
  README.md                                      link to the full results archive (Zenodo)
requirements.txt
LICENSE
```

Each notebook is stored with its outputs as produced on Kaggle, so the run logs and printed tables can be inspected without re-running.

## Data

The images are **not** included in this repository. Download them from their original sources:

- Composite Brain Tumor MRI dataset, version 2 (7,200 images): https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset
- Figshare brain tumor dataset (Cheng et al.; patient IDs and tumor masks), downloaded automatically by notebook 1: https://doi.org/10.6084/m9.figshare.1512427

The composite dataset combines the Figshare, SARTAJ, and Br35H collections.

## How to reproduce

The experiments were run on Kaggle with two NVIDIA Tesla T4 GPUs.

1. **Notebook 1.** Add the dataset as input and run with `QUICK = False` (about 9 h). This creates `split_manifest.csv` and the transferred tumor masks.
2. **Notebook 2.** Add the dataset and the output of notebook 1 as inputs, then run (seeds 0–2).
3. **Notebook 3.** Add the dataset and the output of notebook 2 as inputs, then run (seeds 3–4 and the report). It writes `adcaf_final_results.zip` with all tables, figures, logs, and per-image predictions.
4. **Notebook 4.** Add the dataset and the output of notebook 3 as inputs, then run (about 2 h). It trains ADCAF-Net with λ2 = 0, measures localization for every decoder variant over five seeds, and writes `adcaf_extra_results.zip` and `adcaf_model_weights.zip`.

If a Kaggle session reaches its time limit, attach the notebook's own output as an input and run it again. Finished models are skipped.

The script can also be run outside the notebooks:

```
pip install -r requirements.txt
python adcaf2.py --help
```

## Where each result appears in the paper

The script's report uses internal table numbers. They map to the paper as follows.

| Report output | Paper |
|---|---|
| Table 14 (validation and held-out performance) | Table 5; Table 13 (this work) |
| Table 3 and Tables 4–7 (seed 0, class-wise) | Table 6 |
| Tables 9–11 and Table 15 (paired tests, bootstrap) | Tables 7 and 11 |
| Table S1 (accuracy per seed) | Appendix Table A1 |
| Table 8 (gates) | Table 8 |
| Table 16a (gate response to degradation) | Table 9 |
| Tables 16b and 16c (localization, occlusion) | Table 10 |
| Table 16d (shortcut tests) | Table 12 |
| `fig2_3_curves.png`, `fig5_confusion.png`, `fig6_roc_pr.png` | Figs. 2, 3, 4 |
| `fig8_9_gates.png`, `fig_maps_best_worst.png`, `fig16_embedding.png` | Figs. 5, 6, 7 |
| Notebook 4: `lambda2_accuracy.csv`, `localization_all_decoders.csv` | Section 5.5; Table 10 (five-seed rows) |

## Full results archive

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25568031.svg)](https://doi.org/10.5281/zenodo.25568031)


The complete results are archived on Zenodo:

- Version 1, main results (notebooks 1–3): https://doi.org/10.5281/zenodo.25568032
- Version 2, adds the λ2 = 0 results and the model weights (notebook 4): https://doi.org/10.5281/zenodo.25648842
- All versions: https://doi.org/10.5281/zenodo.25568031
 The archive contains the split manifest with image IDs, copy groups, recovered patient IDs and source labels; the configuration; all logs; per-image predictions for every model and seed; and all tables and figures.

## Citation

If you use this code or the split, please cite the paper:

```
[Authors], "Patient-Level Evaluation of Hybrid CNN–Transformer Fusion with Mask-Supervised
Tumor Attention for Brain Tumor MRI Classification," [Journal], [Year].
```

## License

The code is released under the MIT License. The images remain under the licenses of their original sources.
