# HRTF reconstruction from vMF mixtures

MATLAB research code for reconstructing individual HRTF magnitudes from von Mises–Fisher (vMF) mixtures at selected frequencies using the HUTUBS dataset.

The main scripts implement the current PCA-based reconstruction pipeline. The `archive/` directory contains earlier experiments and alternative approaches. Only source code is included; datasets, generated intermediate files, trained models and experimental results are excluded.

## 1. General setup

- 96 HUTUBS entries, with the two ears processed separately in the current pipeline.
- FFT length: 4096 (2049 nonnegative-frequency bins).
- Spherical harmonics (SH): order 16.
- HRTF reconstruction and evaluation: 64 Fibonacci-sphere directions.
- vMF fitting: K = 10 components per frequency; the fitting grid is separate from the 64-direction evaluation grid.
- PCA rank R = 32 or 64; observed frequency count M = 8, 16, 32, 64 or 128.
- Six-fold evaluation: 70 training, 10 validation and 16 test entries per fold.

The code uses MATLAB, the SOFA API (`SOFAload`), `real_sh_matrix` and `fibonacci_sphere`. Neural experiments require Deep Learning Toolbox; some exploratory experiments require Statistics and Machine Learning Toolbox. Adjust the local paths in each script before running it.

## 2. Current pipeline

```text
Measured HRIRs (SOFA)
    -> FFT and SH interpolation
    -> vMF fitting + full-band PCA basis
    -> frequency selection
       |-- neural encoder -> PCA correction (optional)
       |-- direct vMF-to-PCA reconstruction (no neural network)
    -> full-band HRTF magnitude
    -> NMSE and visual evaluation
```

### Step 1 — vMF representation

**`run_vMF.m`**

Converts HRIRs to HRTFs, interpolates the spatial distribution using SH, and fits vMF mixtures independently for each subject, ear and frequency. Each mixture contains weights, mean directions, concentration parameters and an overall magnitude scale.

This is a multi-purpose research script. To run the fixed-K fitting sections, set `buildSHDataset=false`, `Kmode="fixed"`, `KGlobal=10` and `kStep=1`. The fixed-K section still contains a legacy adaptive-K data-loading step; it needs to be bypassed for an independent fixed-global-K run. The default configuration builds a separate SH dataset instead of fitting vMF mixtures. The generated fits are subsequently used by the remaining scripts; check that their input paths match the fitting output.

**`vmf_firstN_reconstruction_allfreq.m`** (optional)

Evaluates spatial reconstruction using the first N components of the existing K=10 mixtures, ranked by weight, for N=1 to 10. Reports relative L2 reconstruction error versus frequency and component count on the 64-direction grid. This is component truncation, not refitting a smaller mixture.

### Step 2 — Full-band PCA representation

**`hrtf_pca_linear_nmse_basis.m`**

Builds a fixed PCA basis from full-band linear HRTF magnitudes, separately for each fold and ear. Training samples are weighted by inverse HRTF energy to optimize average subject-wise NMSE. Run for R64 and, if comparing the earlier neural methods, R32.

**`hrtf_pca_linear_nmse_visual_check.m`** (optional)

Projects the complete original HRTF onto the PCA basis and reconstructs it from the resulting coefficients. Compares this reconstruction with the original HRTF and the training mean. This isolates the limitations of PCA itself, without sparse observations or neural prediction.

### Step 3 — Frequency selection

**`hrtf_select_frequencies.m`**

Selects informative frequencies from the training subjects' vMF spatial maps. Uses a shared spatial PC1 and ranks frequencies by inter-subject score variance, with spectral coverage and spacing constraints. Generates nested sets for M = 8, 16, 32, 64 and 128. Uses the R64 PCA metadata for the training split and frequency grid.

Set `cfg.rangeHz` to `[2000 10000]` or `[200 18000]`, depending on the experiment. The script rebuilds existing selections by default (`cfg.overwrite=true`), so use care when rerunning earlier configurations.

### Step 4A — Neural encoder and PCA correction

**`vmf_fixed_pca.m`**

Trains the current neural encoder using K=10 mixtures at selected frequencies. A shared component MLP and mixture-weighted pooling encode each frequency; the band embeddings and scale information are combined to predict R32 PCA coefficients. The PCA decoder is fixed.

**`hrtf_vmf_pca_correlation.m`**

Despite its name, implements vMF-aware PCA correction, not frequency selection. Evaluates the vMF mixtures on the 64 directions and adjusts the neural network's predicted PCA coefficients to better match these observations using regularized least squares. Also tests correction using original HRTF values at the selected frequencies instead of vMF maps. Validation only.

**`hrtf_vmf_pca_correction_comparison.m`**

Compares the original neural prediction, direct vMF-to-PCA reconstruction, neural prediction with correction, reliability-weighted correction and R64 correction using an R32 neural prior. Requires the M32 and M128 neural models for the matching fold, ear and frequency range. Validation only.

### Step 4B — Direct reconstruction without a neural network

This branch is independent of Step 4A. PCA coefficients are calculated directly from the vMF spatial maps by regularized least squares on the selected rows of the PCA basis. The complete basis is then used to reconstruct the entire HRTF. In R64, modes 33–64 receive a stronger regularization penalty. Regularization is selected on validation subjects.

**`hrtf_vmf_only_6fold_test.m`**

Compares R32 and R64 with M32 and M128 across six folds and both ears.

**`hrtf_vmf_only_R64_M8_to_M128_6fold.m`**

Main direct-reconstruction benchmark with R64 and M = 8, 16, 32, 64 and 128. Evaluates full-band, observed-frequency and unobserved-frequency NMSE, as well as the full-input PCA reconstruction error. Set `cfg.rangeHz` to match the desired frequency range.

**`hrtf_vmf_R64_M64_visual_check.m`**

Visual evaluation of the R64/M64 direct reconstruction. Section 1 calculates the reconstruction for a selected test example; Section 2 plots spectra, spatial maps and errors. Use the same frequency selection, fold and ear as in the benchmark.

### Execution order

For the current direct R64 method:

```text
run_vMF.m (fitting sections)
    -> hrtf_pca_linear_nmse_basis.m (R64)
    -> hrtf_select_frequencies.m
    -> hrtf_vmf_only_R64_M8_to_M128_6fold.m
    -> hrtf_vmf_R64_M64_visual_check.m
```

For the neural correction experiments, also build the R32 basis, run `vmf_fixed_pca.m` for M32 and M128, and then run the correction scripts. The two optional diagnostics can be run after their corresponding fitting or PCA step. The R32/R64 six-fold comparison requires both PCA ranks.

## 3. Earlier experiments (`archive/`)

These scripts document the previous research approaches. They are not required for the current direct R64 pipeline.

### vMF analysis and exploratory experiments

| Script | Description |
|---|---|
| `vMF.m` | Initial single-subject FFT, SH and vMF fitting experiments. |
| `run_dataset_evaluation.m` | Early dataset-level evaluation of fixed and adaptive K. |
| `run_subject_analysis.m` | Component alignment across subjects, PCA and classification experiments. |
| `run_vmf_projection.m` | Projects selected first-N vMF components onto 64 directions and prepares classification data. |
| `vmf_firstN_classification_bagged.m` | Subject identification with bagged trees using different numbers of vMF components and held-out frequencies. |
| `vmf_components_pca_distance_multifreq.m` | PCA and subject-distance analysis using selected components and frequencies. |
| `vmf_subject_centered_pca.m` | Subject-centered spatial PCA with a shared PC1 across frequencies. |
| `vmf_pc1_curve_clustering_v2.m` | Subject clustering based on PC1-versus-frequency curves from the previous script. |
| `vmf_two_clusters_contributions.m` | Analysis of component-rank contributions to two previously identified clusters; requires additional upstream analysis not included here. |
| `select_informative_pca_frequencies.m` | Earlier exploratory selection of 10 or 20 frequencies from PC1-score variance. |

### Direct neural reconstruction using K=1

| Script | Description |
|---|---|
| `hrtf_vmf_direct_fullband.m` | Direct MLP prediction of full-band linear HRTF magnitude. |
| `hrtf_vmf_model_A_only.m` | Standalone direct MLP predicting magnitude in dB. |
| `hrtf_vmf_compare_experiments.m` | Comparison of direct MLP, residual MLP and two CNN decoder variants. |

These experiments use separately fitted K=1 mixtures at frequencies selected from K=10 spatial maps. They do not use a PCA output decoder. The subject-centered PCA analysis supplies the K=10 maps; the neural scripts recompute frequency rankings on training subjects.

### Earlier PCA-based neural encoders

| Script | Description |
|---|---|
| `hrtf_complex_sh_pca_basis.m` | Builds earlier complex-SH or dB-magnitude PCA representations. |
| `hrtf_pca_visual_check.m` | Visual evaluation of full-input dB-PCA reconstruction. |
| `vmf_set_encoder_fixed_shared_v4.m` | Earlier permutation-aware vMF encoder with a fixed dB-PCA decoder. |
| `hrtf_encoder_visual_check.m` | Visual evaluation of the v4 dB encoder. |
| `vmf_set_encoder_nmse_linear_pca_v6.m` | Earlier set encoder using the weighted linear-magnitude PCA basis and linear NMSE. |

These are alternative experiments, not successive steps of the current pipeline.

## 4. Implementation notes

The primary metric is subject-wise NMSE in linear magnitude; dB plots are used to inspect spectral detail. PCA reconstruction and vMF-aware correction do not enforce exact equality at observed frequencies. The ground-truth correction experiment is implemented, but a separate mean-residual interpolation baseline is not yet included. Frequency selection and reconstruction currently use different vMF scaling conventions; this should be checked when comparing methods.
