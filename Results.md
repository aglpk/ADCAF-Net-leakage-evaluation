# Results

The full results (91.5 MB) are archived on Zenodo, because they exceed GitHub's upload limit: https://doi.org/10.5281/zenodo.25568032

`adcaf_final_results.zip` contains:
- `split_manifest.csv`: image IDs, copy groups, recovered patient IDs, source labels, and partition of every image
- `config.json` and the training logs (`log_*.txt`)
- `runs/<protocol>/<model>_s<seed>/`: per-epoch history, configuration, and `pred.npz` (per-image predictions) for every model and seed
- `results/`: the report, all tables (CSV), and all figures
- `adcaf2.py`: the exact script used

Version 2 of the record (https://doi.org/10.5281/zenodo.25648842) adds `adcaf_extra_results.zip` (λ2 = 0 runs and localization of all decoders) and `adcaf_model_weights.zip` (weights of ADCAF-Net and ConvNeXtV2 with the decoder, five seeds each).
