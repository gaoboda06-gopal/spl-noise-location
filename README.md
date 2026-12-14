# Frequency-Location Dependence of Long-Kernel Robustness in Machinery Fault Classification

Code and result files for the IEEE Signal Processing Letters manuscript
*"Frequency-Location Dependence of Long-Kernel Robustness in Machinery Fault Classification"*
(C.-S. Gong and G. Mondal, National Central University, Taiwan).

The study compares 16- and 256-tap first-layer kernels of a selective state-space (S6-type) classifier
on MAFAULDA imbalance severity (7 classes, 333 recordings, recording-disjoint 3-fold split) under
equal-power noise placed inside, outside, and shifted away from a speed-derived band, with
complementary stride and parameter controls and a fixed band-pass baseline.

## Repository layout

```
src/
  mafaulda_protocol.py   data loading, preprocessing, folds, speed-derived bands, noise generator
  models.py              stem + selective SSM classifier, all model variants (K16, K256, controls, FIR + K16)
  spl_figures.py         plotting helpers for Fig. 1 and Fig. 2
notebooks/               analysis notebooks (run order below)
archive/notebooks/       earlier exploratory notebooks, kept for provenance (not needed to reproduce the paper)
data/                    result CSVs, fold definitions, labels and figure files produced by the notebooks
environment.yml          conda environment
```

## Notebooks and what they produce

Run in this order:

| # | Notebook | Purpose | Main outputs |
|---|---|---|---|
| 1 | `10_MAFAULDA_Preprocessing.ipynb` | Decimation (x10 to 5120 Hz), DC removal, high-pass, windowing | processed windows, `recording_table.csv` |
| 2 | `11_MAFAULDA_Folds.ipynb` | Class-stratified, recording-disjoint 3-fold split with validation recordings | `folds_imbalance.npz`, `imbalance_labels.csv` |
| 3 | `12_MAFAULDA_Protocol_check.ipynb` | Protocol checks (bands, masks, noise conditions) | check outputs |
| 4 | `13_MAFAULDA_Training.ipynb` | Training of K16 and K256 (3 folds x 3 seeds) | `mafaulda_results.csv`, recording predictions |
| 5 | `24_A8_Mechanism.ipynb` | Kernel controls (K256_S8, K256I16, K16D113) and mechanism measures (G_in, NSR, weight-based prediction) | `a8_*.csv` |
| 6 | `26 a10rev2 checks.ipynb` | Fixed band-pass baseline (FIR + K16), paired bootstrap (M0/M1/M2), Holm correction, validation checks, Fig. 1, Fig. 2 and Table II, ten-noise-draw replication (Cells S5a-1, S5a-2) | `a10r2/`, `data/figures/` |
| 7 | `25_SPL_Figures.ipynb` | Earlier figure set from a previous draft (not used in the final paper) | `data/spl_figures/` |
| 8 | `27_SamplingRate_Audit.ipynb` | Sampling-rate audit (tachometer vs file-name speed, mains line) | `a10r2_sr/` |
| 9 | `28_Revision_Analyses.ipynb` | Control-pair contrasts, rotational-speed tertiles, consolidated statistical table, mains eligibility, common-speed-range sensitivity (Cell S5b), results table from unrounded predictions (Cell R1), stem-prediction check (Cell V2), perturbation audit (Cell V4) | `a10r2_rev/` (incl. `T1_statistical_verification_table.csv`) |

`data/recording_predictions.csv` holds every recording-level prediction
(model, fold, seed, condition, recording, true label, prediction) used for all contrasts.

## Data

MAFAULDA is public and is **not** redistributed here. Download it from
https://www02.smt.ufrj.br/~offshore/mfs/page_01.html and point the code to it:

```
# Windows (PowerShell)
$env:MAFAULDA_DATA = "D:\path\to\mafaulda"
# Linux / macOS
export MAFAULDA_DATA=/path/to/mafaulda
```

If `MAFAULDA_DATA` is not set, the code looks in `data/raw/` inside the repository.
All frequencies assume a 51.2 kHz sampling rate (see Supplementary S3 and notebook 27).

## Environment

```
conda env create -f environment.yml
conda activate spl-noise-location
```

Tested with Python 3.10.20, PyTorch 2.7.0+cu128 (CUDA 12.8, cuDNN 9.7.1), NumPy 2.2.6, SciPy 1.15.3,
pandas 2.3.3, scikit-learn 1.7.2, Matplotlib 3.10.9 on Windows 11 with an NVIDIA RTX 5060.
For a different GPU or CUDA version, install the matching PyTorch build from https://pytorch.org.
The SSM layer is implemented in pure PyTorch (no `mamba_ssm` dependency).

## Trained checkpoints

Model checkpoints (`.pth`) are not stored in the git history. They are attached to the
latest GitHub release as `spl_checkpoints_v1.zip` (54 files: the six Letter models x 3 folds x 3 seeds).
Unzip it into `data/checkpoints/` before running notebook 28, Cell V2.

## Reproducibility notes

- Three training seeds per fold (3 folds x 3 seeds = 9 checkpoints per model); see the Reproducibility page of the manuscript for the full protocol.
- Bootstrap: class-stratified paired recording bootstrap, B = 5000, RNG seed 0.
- Results may differ slightly on other hardware or library versions because of floating-point
  non-determinism on GPU.

## Citation

If you use this code, please cite the paper (citation will be added after publication) and the
archived software release: https://doi.org/10.5281/zenodo.25130470 (all versions; v1.0.2: https://doi.org/10.5281/zenodo.25190035).

## License

MIT License. See `LICENSE`.