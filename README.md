# NeuroGAMLSS

Vectorized GAMLSS normative models for voxel- and vertex-wise brain MRI, with z-maps and NormBrainAGE brain age.

> [!WARNING]
> This project is **currently under construction** and might contain bugs. **If you experience any issues, please [let me know](https://github.com/ChristianGaser/NeuroGAMLSS/issues)!**

NeuroGAMLSS fits a generalized additive model for location, scale and shape (GAMLSS) to every voxel or vertex of a reference sample at once. Each model describes how a brain measure is distributed as a function of age, sex, scanner site and optional covariates such as image quality measures. New subjects then get deviation maps (z-maps) at their chronological age. NormBrainAGE, the brain-age module, uses the same kind of models in the opposite direction: it estimates the age at which a subject's data are most likely.

- **Distribution families:** sinh-arcsinh (SHASH, the default) for skewed or heavy-tailed voxel data, normal for near-Gaussian data, and generalized gamma (GG) as in Brain Charts for positive data.
- **Age curves:** natural cubic splines for location and scale, whose flexibility is chosen for each training sample by cross-validation or, with `--penalized`, penalized splines whose smoothness is estimated for every voxel. The shape is constant or, where BIC prefers it, also a function of age.
- **Speed:** all voxels are fitted together, in parallel threads. SHASH models for 30,000 voxels and 2,241 subjects take about half a minute on a laptop, including the choice of the df.
- **Sites and covariates:** sites enter the mean, and optionally the standard deviation, as fixed effects or, with `--site-random`, as random effects, and new sites are adapted with their control subjects. Covariates such as image quality measures can enter the mean and the standard deviation.
- **Diagnostics:** Q statistics and worm plots by age group show how well the models fit.
- **Saved models:** fitted models are stored as `.mat` or `.npz` files with a JSON description, so new data can be scored without the training data.
- **NormBrainAGE:** maximum-likelihood brain age with a likelihood-ratio interval and a standard error, regional brain ages for the brain lobes and a deviation score that aging does not explain. With `--brainloss`, also BrainLOSS, the tissue loss that the brain age does not explain, and BrainLOSS_age, the total tissue loss at chronological age.
- **Images:** `mat2image.py` writes z-maps and diagnostics as NIfTI or GIFTI files that can be overlaid onto a template.

The statistical details are in [docs/models.md](docs/models.md). A draft methods section for NormBrainAGE is in [NDM_methods.md](NDM_methods.md).

## Installation

NeuroGAMLSS is a single Python file, [neurogamlss.py](neurogamlss.py), plus the lobe atlas and the voxel indices in [atlases/](atlases/) and the tool [mat2image.py](mat2image.py) for images. It needs Python 3.9 or newer.

| Package | Version | Needed for |
|---|---|---|
| NumPy | 1.21 or newer | everything |
| SciPy | 1.7 or newer | everything |
| h5py | 3.0 or newer | MATLAB v7.3 input files |
| nibabel | 3.0 or newer | lobe atlas of surface data, `--parcellation`; images with `mat2image.py` |
| matplotlib | 3.3 or newer | worm plots, `--diagnostics` |

The tests ran with Python 3.9, NumPy 2.0 and SciPy 1.13. [requirements.txt](requirements.txt) lists all packages, and [pyproject.toml](pyproject.toml) describes the project for pip. Either run the script from the cloned folder:

```bash
git clone https://github.com/ChristianGaser/NeuroGAMLSS.git
cd NeuroGAMLSS
pip install -r requirements.txt
python neurogamlss.py --help
```

Or install it in editable mode, which also adds the commands `neurogamlss` and `neurogamlss-mat2image`. The extra `all` adds the three optional packages, and `test` adds pytest:

```bash
pip install -e ".[all]"
neurogamlss --help
```

The lobe atlas and the voxel indices are read from the `atlases` folder next to the script, which an editable install keeps in place. `NEUROGAMLSS_ATLAS_DIR` points to another folder.

## Input data

The inputs are mat-files written by `BA_data2mat.m` of the [BrainAGE toolbox](https://github.com/ChristianGaser/BrainAGE), for example from CAT12 segmentations or surface measures.

| Variable | Content |
|---|---|
| `Y` | data, subjects × voxels or vertices |
| `age` | age in years; 0 or NaN for an unknown age |
| `male` | sex, 1 for male and 0 for female (optional) |
| `dim` | volume dimensions; for surface data the number of vertices of the mesh (optional) |
| `ind` | 1-based indices of the voxels or vertices in `Y`; surface data need them for `--parcellation` and `mat2image.py`, for volume data they are optional |

Subjects with an age of 0 or NaN count as of unknown age. They are left out of fitting, of the controls and of the evaluation. In test data, NormBrainAGE still estimates their brain age, which needs no age, but their BrainAGE and z-maps are NaN. In a cross-validation (`--kfold`) they are in no fold and get no estimate, like subjects outside `--age-range` or with missing covariates. NeuroGAMLSS reports how many subjects this affects, and it stops if fewer than 10 training subjects or no controls have a valid age.

File names follow the BrainAGE convention, for example `s4rp1_8mm_IXI547_CAT12.9.mat`. The part up to the resolution, here `s4rp1_8mm`, names the model. Surface data are recognized by `mesh` in the file name.

Files are combined in two ways:

- **`+` joins sites.** Files joined with `+` are concatenated into one sample, and each file becomes one site, for example `--train A.mat+B.mat+C.mat`. In `--test`, every file becomes a test site that is adapted with its own controls (see [Several test sites](#new-sites-and-covariates)).
- **Spaces separate models.** Several files after `--train` or `--test`, separated by spaces, are different models of the same subjects, for example gray and white matter. NeuroGAMLSS stops with a hint if their subjects differ.

### Voxels and vertices that are modelled

Near-empty voxels give z-scores without meaning, because a tiny absolute difference becomes a large z, and they cause almost all fits that do not converge. NeuroGAMLSS therefore models a voxel or vertex only if its values in the training sample are finite and not constant, and if their mean reaches a threshold. `--mask-threshold` sets the threshold in two forms:

- **A number** is an absolute value. The default for volume data is 0.05, a tissue density.
- **A percentage** such as `5%` refers to the median of the means of all voxels or vertices. This is the default for surface data, whose measures have different units.
- **Zero** keeps all voxels and vertices with finite, varying values.

| Default mask in the example data | Removed |
|---|---|
| Gray matter, 4 and 8 mm | 5.4–5.5% of voxels |
| White matter, 4 and 8 mm | 13.2–13.5% of voxels |
| Thickness, area, depth, fractal dimension, gyrification, toroGI | none |
| Sulc | 7.5% of vertices, the gyral crowns where most values are zero or negative |

The surface files of `BA_data2mat.m` already leave out the medial wall through the vertex index `ind`, and medial-wall values stored as NaN or as a constant zero are dropped anyway. The mean is used rather than the minimum. A minimum rule would drop border voxels where older subjects lose tissue, which is the effect of interest, and half of the sulc vertices.

The mask is fixed when the models are fitted and stored with them. Z-maps and brain age use the same mask. Masked voxels and vertices are NaN in the z-maps and left out of brain age. Low values of single test subjects are data and are not masked.

## Quick start

NeuroGAMLSS computes three kinds of results:

| Result | What it measures | Option |
|---|---|---|
| z-maps | deviation of every voxel or vertex from the normative models at chronological age | `--normative-only` (z-maps only) or `--zmaps` (together with brain age) |
| BrainAGE | global, age-related: brain age minus chronological age | default |
| BrainLOSS | global, not age-related: tissue loss that the brain age does not explain; `BrainLOSS_age` is the total tissue loss at chronological age | `--brainloss` (together with brain age) |

### Normative models and z-maps

Fit SHASH normative models to a lifespan sample of four sites, check the fit, and save the models:

```bash
python neurogamlss.py --normative-only \
    --train s4rp1_4mm_CamCan651_CAT12.9.mat+s4rp1_4mm_IXI547_CAT12.9.mat+s4rp1_4mm_OASIS3_549_CAT12.9.mat+s4rp1_4mm_SALD494_CAT12.9.mat \
    --save-model lifespan_gm4.npz --diagnostics --out lifespan_gm4
```

Score a new sample with the saved models. Here, its first 108 subjects are healthy controls, which adapt the models to the new scanner:

```bash
python neurogamlss.py --normative-only --model lifespan_gm4.npz \
    --test s4rp1_4mm_ADNI_CAT12.9.mat --adjust 1:108 --parcellation --out adni_gm4
```

This writes the z-maps to `adni_gm4_zmaps_s4rp1_4mm_ADNI_CAT12.9.mat` and the mean z of each lobe to `adni_gm4.csv`.

### NormBrainAGE

Estimate brain age with 10-fold cross-validation from two models of the same subjects, gray and white matter at 8 mm:

```bash
python neurogamlss.py --train s4rp1_8mm_NKIe1239_CAT12.9.mat s4rp2_8mm_NKIe1239_CAT12.9.mat \
    --kfold 10 --parcellation --out nkie
```

Train on one sample and test another, and also write z-maps. Each training file defines one model, and the test files must follow the same order:

```bash
python neurogamlss.py --train s4rp1_8mm_A_CAT12.9.mat s4rp2_8mm_A_CAT12.9.mat \
    --test s4rp1_8mm_B_CAT12.9.mat s4rp2_8mm_B_CAT12.9.mat --adjust 1:108 --zmaps --out B
```

## Distribution families

`--family` selects the distribution of the voxel- and vertex-wise models.

| Family | Parameters | Use |
|---|---|---|
| `shash` (default) | location μ, scale σ, skewness ν, tail weight τ | voxel and vertex maps |
| `normal` | mean μ, standard deviation σ | near-Gaussian data such as regional means, quick runs |
| `gg` | μ, σ, shape ν | positive data such as global volumes, compatibility with Brain Charts |

**SHASH** is the sinh-arcsinh distribution of Jones and Pewsey (2009) in the SHASHo2 form of the R package gamlss.dist. It contains the normal distribution as the special case ν = 0 and τ = 1. Each fit starts from the normal model. Priors shrink ν and log τ toward the normal distribution with a standard deviation of 1 (`--shape-prior`). τ stays between 0.2 and 2, and `--tau-max` sets the upper bound. The upper bound matters most, because very light tails make z-scores explode for values outside the training range. In SHASH, μ and σ are location and scale, not mean and standard deviation.

**Normal** is the classical location-scale model. It is roughly ten times faster than SHASH and is always used for the principal component scores of NormBrainAGE, which are close to Gaussian.

**GG** is the generalized gamma distribution that Brain Charts used (Bethlehem et al., 2022). It needs positive data, and features with values of zero or below get no model. The log-normal distribution is its special case ν = 0. On positive gray matter voxels, it removed most of the skewness left by the normal model, though less than SHASH.

**Flexibility of the age curves.** By default, NeuroGAMLSS chooses the spline degrees of freedom (df) of location and scale for each training sample and model by 5-fold cross-validation, with folds stratified by site and age. The same df apply to all voxels. In tests, one setting for all voxels did as well as choosing the df voxel by voxel, a proxy for penalized splines with automatic smoothing such as pb(). The criteria differ between the two kinds of models:

- **z-maps:** normal models of 1,000 random voxels are compared by their held-out likelihood, using the median over voxels. The df of location are chosen first, from 2 to 12, and then those of scale, from 1 to 5.
- **NormBrainAGE:** the models of the component scores are compared by the mean absolute error of the held-out brain age. The df of location range from 1 to 8 and those of scale from 1 to 4. An estimate that is shrunk toward the middle of the age range can have a smaller error than an unbiased one, so the search also lists, for every setting tried, the slope of the held-out BrainAGE on age and its mean in the youngest and the oldest 10% of the subjects.

In the example data, the choice took 20 to 80 s for each kind of model and picked 2 or 3 df for location and 1 or 2 for scale, stiffer than the former fixed 5 and 3. On an independent sample, this made brain age more accurate and its standard errors better calibrated. `--df-mu` and `--df-sigma` set fixed df instead. The chosen df are stored in the model file, its JSON description and the output mat-files. With `--kfold`, the df are chosen once on all subjects before the folds, so the cross-validated errors are slightly optimistic (in simulations by about 2% of the MAE at 150 subjects and 0.8% at 400). The GPR trend correction and the ensemble weights of every fold are estimated on the other folds.

**Penalized splines.** `--penalized` replaces the choice of the df by penalized splines: the age splines of location and scale get 10 and 6 df (`--df-mu` and `--df-sigma` set other sizes), and a penalty on the curvature with a smoothing parameter estimated for every voxel, vertex and component score by REML (the extended Fellner–Schall method of mgcv) sets their flexibility. No df search is needed, and the fits store the smoothing parameters and the effective df of every curve. In cross-validation on four data sets, they fit about as well as the chosen df: SHASH models gained 0.2 to 1.3 thousandths of a nat per subject on average, but the median over voxels was near 0, and about half of the voxels did worse. They did better at the ends of the age range and in children, and worse for the oldest subjects of the thickness data. For brain age they were 0.07 to 0.17 years less accurate, because the choice of the df optimizes the brain age directly. Details are in [docs/models.md](docs/models.md#penalized-splines).

**Boundary knots.** The splines of age and of the covariates are linear below the 5th and above the 95th percentile of the training values, as restricted cubic splines. Single very young or very old subjects therefore do not bend the curves. In the example data, this improved the fit of the oldest 5% of the subjects and reduced the standard error of the location curve at the oldest age by 11% to 41%, depending on the df. The mean absolute error of brain age rose by 0.01 to 0.03 years. Details are in [docs/models.md](docs/models.md#boundary-knots).

**Age-dependent shape.** By default, the shape parameters are constant for each voxel. `--shape-df 3` also fits ν and τ as natural splines of age and keeps them for a voxel only where the Bayesian information criterion (BIC) prefers them. In the example data, BIC chose age-dependent shape for about 8% of the voxels, and fitting took about twice as long. Use it where the diagnostics show that the shape misfit depends on age.

## Checking the fit

`--diagnostics` checks the fitted models on the training data in ten age groups of equal size. It needs `--test` or `--save-model`, which fit the models to all training subjects. For every voxel, Q statistics (Royston and Wright, 2000) test whether the mean, variance, skewness and kurtosis of the z-scores match the standard normal distribution. The summary table reports, for every model, the share of voxels with p < 0.05 for each moment, which is 5% for a perfect model. It also reports the median absolute skewness and excess kurtosis of the z-scores and the share of voxels whose fit did not converge.

Gray matter at 8 mm from 2,241 subjects of CamCAN, IXI, OASIS-3 and SALD gave these shares of voxels with p < 0.05, with the default mask and df:

| Family | Mean | Variance | Skewness | Kurtosis | Median absolute skewness |
|---|---|---|---|---|---|
| normal | 16% | 25% | 87% | 84% | 0.51 |
| shash | 23% | 13% | 38% | 34% | 0.02 |

Worm plots (van Buuren and Fredriks, 2001) show the same in more detail. Each panel is a detrended normal QQ plot of the z-scores in one of six age groups, summarized over voxels. A well-fitting model has a flat worm inside the dashed band.

![Worm plots of the normal model](docs/figures/wormplot_normal.png)

![Worm plots of the SHASH model](docs/figures/wormplot_shash.png)

With thousands of training subjects, the Q statistics detect even small misfit. Judge the size of a misfit by the worm plots and the skewness, not by the p-values alone.

## New sites and covariates

**Training sites.** Files joined with `+` are sites, which enter the location as fixed effects. Without adaptation, z-scores refer to the size-weighted average of the training sites. With `--site-sd`, the sites also enter the log standard deviation. A site with more or less noise then no longer bends the standard deviation curve in the age range it covers, and the reference is the size-weighted average of the site effects on both parameters. In the lifespan sample, this improved the fit only slightly and only with large sites, so it is off by default, see [Sites and image quality](docs/models.md#sites-and-image-quality). `--site-random` makes the site effects random, with a variance estimated for every voxel, as in Brain Charts: the effects of small sites are shrunk toward the mean, and new data refer to the population mean instead of the size-weighted average. In cross-validation with 13 and 20 sites of 11 to 1,238 subjects, this helped subjects of sites with up to 30 subjects a lot, especially with SHASH, and changed little for large sites. With `--site-sd`, the effects on the log scale are random as well, which no longer hurts small sites. See [Random site effects](docs/models.md#random-site-effects).

**New sites.** `--adjust` lists the healthy control subjects of the test sample as 1-based indices, for example `1:108,150,160:170`. For every voxel, the z-scores of the controls are then rescaled to mean 0 and standard deviation 1. This is the location and scale step of ComBat without empirical Bayes shrinkage. The controls' own z-maps are adapted leave-one-out, with the mean and SD of the other controls, so that they are on the same out-of-sample footing as the patients' (`--controls-in-sample` restores the former in-sample adaptation, under which the controls have fewer extreme values than new subjects). After adaptation, compare patients with the controls: the error of the estimated site offset is shared by all patients, so tests of patients against 0 are anti-conservative unless there are many more controls than patients. `--correction` chooses how brain age uses the controls:

| Value | Brain age | z-maps |
|---|---|---|
| `offset` (default) | subtract the controls' median BrainAGE | adapted |
| `adapt` | adapt the normative models | adapted |
| `agefree` | adapt the models at the controls' estimated brain ages, then subtract the offset | adapted at the estimated brain ages, not with `--normative-only` |
| `trend` | remove a linear trend of BrainAGE on age | adapted |
| `bias` | subtract the bias of the estimate at the chronological age, by parametric bootstrap from the models, then the controls' median BrainAGE; also without controls and in the cross-validation, then without the median | adapted, not with `--normative-only` |
| `none` | no correction | not adapted |

**Several test sites.** A test sample often comes from several scanners, as in ABIDE or ADNI. Files joined with `+` in `--test` are its sites, and `--test-site` gives the site of every subject in a text file with one label per line and no header, such as the scanner or the site ID; it applies to all `--test` files and replaces the sites of files joined with `+`. Every site is then adapted with its own controls among the `--adjust` subjects:

- **z-maps.** Every site gets its own offset: the mean of its controls' z-scores, shrunk toward the mean of all controls as a random site intercept whose variance is estimated for every voxel. The fewer controls a site has and the smaller the differences between the sites, the closer its offset stays to the mean of all controls. All sites share one scale. BrainLOSS and the brain age models of `--correction adapt` and `agefree` are adapted in the same way.
- **BrainAGE.** `offset` subtracts the median BrainAGE of the controls of every site, and `trend` fits a common slope with an intercept per site.
- **Image quality.** `--test-nuisance` estimates the effects of the nuisance variables within the sites, so that they are not confounded with the differences between the sites, which the adaptation removes.
- **Sites without controls.** Their subjects are adapted with the controls of all sites, and a note names them.
- **Several models.** The test inputs of all models share the sites of the inputs joined with `+`, for example `--test gm.mat wm_A.mat+wm_B.mat`. Inputs joined in different ways must split the subjects into the same sites.

A site is best defined as the scanner and protocol of a scan, not the study or the institution, and groups with the same scanner and protocol are best merged. In ABIDE, with 14 scanners of 5 to 52 controls, the adaptation per site fitted the z-maps of held-out controls better than one site for the whole sample, although slightly more of their z-scores lay beyond ±2.58 (1.25% instead of 1.04%), because the offsets of small sites are uncertain. Separate runs per scanner, with a mean and SD per scanner, were the worst choice (3.05%). BrainAGE offsets per scanner lowered the mean absolute error from 3.71 to 3.32 years. See [Several test sites](docs/models.md#several-test-sites).

```bash
python neurogamlss.py --normative-only --model A_norm.npz --test s4rp1_8mm_B_CAT12.9.mat \
    --test-site B_scanner.txt --adjust 1:108 --out B
```

**Covariates.** `--train-cov` and `--test-cov` give one table per sample with one row per subject, in the order of the mat-files. The tables are text files separated by commas, semicolons, tabs or spaces, with an optional header. Tables joined with `+` belong to samples joined with `+`. By default, every numeric column enters the mean. `--cov-mean` and `--cov-sd` choose the columns for the mean and for the log standard deviation, by name or number, and `--cov-df` uses natural splines instead of linear terms.

```bash
python neurogamlss.py --normative-only --train A.mat --train-cov A_iqm.csv \
    --cov-mean ICR,NCR,res_ECR,contrastr --save-model A_norm.npz
python neurogamlss.py --normative-only --model A_norm.npz --test B.mat --test-cov B_iqm.csv --out B
```

Covariates are centred at their training median, and z-scores condition on every subject's own values. Missing test values are replaced by the training median. Constant or collinear covariates are dropped with a note. A covariate that changes strongly with age competes with age and can make brain age less accurate.

**Image quality of the test data.** `--test-nuisance` gives a table of nuisance variables of the test subjects, such as image quality measures (IQMs), in the format of `--test-cov`. Their effects are estimated in the `--adjust` controls and removed from the test data before the brain age models are applied. For the z-maps, the same regression is fitted to the controls' z-scores, and its nuisance part is removed from the z-scores of all test subjects before the adaptation. The models themselves are fitted without these variables. The output reports the share of the controls' variance removed in-sample, which is optimistic, and the 5-fold cross-fitted reduction of the variance of held-out controls (`nuisance_explained_crossfit`). A cross-fitted value at or below 0 means the correction adds as much variance to new subjects as it removes. With several test sites, both shares refer to the variance within the sites, which is what the adaptation leaves. A note warns when there are fewer than 10 controls per regression term.

- **Regression.** Every voxel of the controls (for the z-maps, its z-score) is regressed on the nuisance variables, age, sex and, with several test sites, the sites. Age enters as a natural spline with up to 3 df, and not at all if the controls' ages span less than 5 years. Nuisance variables that do not vary within the sites are dropped.
- **What is removed.** Only the nuisance part, relative to the controls' mean, is removed from every test subject. Effects of age and sex stay, and so do effects of a disease, because the controls have none.
- **Options.** `--nuisance-cols` selects the columns, by default all numeric ones. The columns of a table without header are named by number, so `--nuisance-cols 1,2,3,5` selects ICR, NCR, res_ECR and contrastr of a CAT12 IQM table.
- **Curved effects.** By default (`--nuisance-model pspline`), the nuisance variables enter as penalized splines (P-splines) with one smoothing parameter for all variables and voxels, estimated by REML in the controls. With few controls, or without curvature in the data, the curves stay linear; with about 80 or more scans they removed curved effects that linear terms left. The output gives the effective df of the nuisance terms (`nuisance_edf`). `--nuisance-model linear` uses linear terms, the default of earlier versions. Unpenalized splines (the former `--nuisance-df`) added variance to new subjects and were removed.
- **Covariates of the models.** A covariate of the models cannot also be a nuisance. A column is refused if it has the covariate's name (where both tables have a header) or its values up to a linear transformation, such as TIV in other units.
- **Order.** The usual adaptation with the controls (`--correction`) follows.

```bash
python neurogamlss.py --normative-only --model A_norm.npz --test B.mat --adjust 1:108 \
    --test-nuisance B_iqm.csv --nuisance-cols ICR,NCR,res_ECR,contrastr --out B
```

**Image quality measures.** As covariates of the normative models, IQMs improved the fit within the training sample and the brain age of other samples. They made the z-maps of other samples less reproducible, because their effects are learned from the quality differences of the training sample. Effects estimated within the test sample (`--test-nuisance`) worked better for z-maps if the test sample has enough subjects. Harmonizing the test data with the earlier ComCat (seven IQMs, unpenalized B-splines, variance step with one site) looked better still on the harmonized scans themselves, partly because it shrinks all deviations, but it carried over less well to new subjects; the current ComCat is applied with `scripts/comcat_data.py` and compared held out with `scripts/harmonization_comparison.py`. Composite ratings such as the IQR add nothing to their components. See [Sites and image quality](docs/models.md#sites-and-image-quality).

## NormBrainAGE

NormBrainAGE standardizes every voxel or vertex of the training data to unit variance and reduces the data of each model by principal component analysis (PCA), by default to 100 components for the whole brain and, with `--parcellation`, for each lobe. Normal location-scale models describe the component scores as functions of age, and their residual correlation is estimated from the training sample. The brain age of a subject is the age that maximizes the likelihood of its scores. The method yields:

- **BrainAGE,** the difference between brain age and chronological age, with a 95% likelihood-ratio interval and a standard error from the curvature of the likelihood.
- **Regional BrainAGE** for the lobes with `--parcellation`.
- **A non-aging deviation,** the normal score of the Mahalanobis distance of the subject's z-scores at its brain age. It measures the atypicality that an older or younger brain does not explain.
- **BrainLOSS** with `--brainloss`, for Loss Of Substance beyond Senescence. It is the tissue loss that the brain age does not explain: the normal score of the mean of the whole brain, and with `--parcellation` of each lobe, below its normative value at the subject's brain age. Positive values mean less tissue than expected. With `--adjust`, it is standardized with the controls, unless `--correction none`.
- **BrainLOSS_age** with `--brainloss`, the same normal score at chronological age. It is the total tissue loss for the subject's age, including the part that an older-looking brain explains.
- **An ensemble** of all models, weighted by generalized least squares (`--ensemble`). The weights are estimated in the `--adjust` controls. Without `--adjust`, test data use equal weights: the status of the test subjects is unknown, and weights fitted to patients down-weight the models that carry the disease effect.

PCA is used only for brain age. The voxel-wise normative models of the z-maps never use it. `--pca 0` fits brain age to every voxel with a low-rank residual correlation instead. This is less accurate and gives standard errors that are too small.

**Standardization.** Without it, the voxels with the largest variance, for example at tissue borders, dominate the principal components, whether or not their variance relates to age. Standardization lowered the mean absolute error of brain age in all 12 comparisons of gray and white matter at 4 and 8 mm, by 0.07 to 0.65 years, in cross-validation and on an independent sample. For surface measures, the results were mixed: it helped for sulc, fractal dimension and area, but made thickness and gyrification slightly worse. `--no-standardize` uses the raw values, as earlier versions did. Details are in [docs/models.md](docs/models.md#principal-components-for-normbrainage).

**BrainLOSS.** BrainLOSS is signed and nearly uncorrelated with BrainAGE, so it adds information that an older-looking brain does not carry. In ADNI, it separated MCI patients who converted to Alzheimer's disease within three years from stable ones with an area under the curve of 0.60 for gray matter of the whole brain and 0.66 for the temporal lobes, against 0.50 for the non-aging deviation and 0.72 for BrainAGE. Together with BrainAGE, the temporal lobes raised it from 0.72 to 0.74, a gain that was not significant in 258 patients. White matter carried no such information. Details are in [docs/models.md](docs/models.md#brainloss).

BrainLOSS_age and BrainLOSS differ by the part of the tissue deficit that the brain age explains, about $`b \cdot \mathrm{BrainAGE}`$, where $`b`$ is the normative decline of the mean per year in standard deviations. BrainLOSS_age therefore overlaps with BrainAGE, and BrainLOSS hardly does. Report BrainLOSS next to BrainAGE, and BrainLOSS_age when the question is whether a subject has less tissue than people of the same age. BrainLOSS_age has not been evaluated in ADNI yet.

`--warp` transforms every voxel with a sinh-arcsinh function before PCA. Unlike SHASH, the warp does not depend on age, so it can be applied before PCA. In our tests, it made brain age less accurate than standardization alone, so it is off by default.

When the training data are given, a Python replica of the GPR BrainAGE of the BrainAGE toolbox runs for comparison, unless `--no-gpr` is set.

### Uncertainty and age bias

- **Interval.** Every brain age has a 95% likelihood-ratio interval: the ages whose log-likelihood lies within 1.92 of the maximum. It follows the shape of the likelihood and is therefore asymmetric where the age curves flatten on one side of the estimate. The likelihood is evaluated on an age grid from 5 years below the youngest to 5 years above the oldest training subject, not below 0, in steps of 0.25 years (`--grid-margin`, `--grid-step`), and the brain age lies within it. `ci_open` marks intervals that reach an end of the age grid, and `ci_parts` those that span several maxima of the likelihood. The accuracy tables report the share of subjects whose chronological age lies within the interval (`cover95`). In simulations, these intervals covered the true age more often than the brain age ± 1.96 standard errors (0.81 to 0.92 against 0.73 to 0.90 with 1,000 training subjects). Both stay below 95%, because neither includes the estimation error of the normative models.
- **Parametric bootstrap.** `--bias-replicates 200` asks what the estimate does if the fitted models are exactly true: at ages 2 years apart along the age grid, it draws the scores of hypothetical subjects of that age from the models and estimates their brain ages as for a subject. This gives the bias of the brain age along age, its actual standard error, the share of estimates at the ends of the age grid and the coverage of the intervals (`NDM.bootstrap`), without any real data. It takes a few seconds per model and shows the bias from little age information and from the ends of the grid, not that from the estimation error of the models. For every subject, the output holds the bias at its chronological age (`BrainAGE_bias`), which is the BrainAGE that the models let expect for a healthy subject of that age, and the bias at its brain age (`PredictedAge_bias`). Neither is subtracted unless `--correction bias` asks for the first. The first is a function of the chronological age, like the trend of a trend correction but derived from the models instead of the BrainAGE of controls; it suits BrainAGE in group comparisons, but a predicted age corrected with it no longer uses the image alone, so do not judge the accuracy of the prediction after subtracting it. The second uses the image alone and is the only one for subjects of unknown age, but it carries the error of the brain age into the correction.
- **Age bias.** The brain age maximizes the likelihood of the data without a prior on age, so it is not shrunk toward the mean training age as a regression of age on the image is. It is not free of an age bias, though. In simulated data with known ages that passed through the whole pipeline, the slope of the uncorrected BrainAGE on age in new subjects was −0.12, −0.07 and −0.03 years per year with 300, 1,000 and 3,000 training subjects of uniform ages and trajectories that change at every age, against −0.34, −0.24 and −0.17 for the GPR without trend correction. With 1,000 training subjects, it reached −0.18 with such trajectories and −0.35 with a trajectory that is flat in mid-adulthood, where the test ages lay beyond the ages that the training sample covers well. Three sources add up. The maximum likelihood estimate itself is biased where the age information is limited: a slope of −0.02 to −0.06 remained with models of 12,000 subjects. The estimation error of the normative models adds most with small training samples. The training scores took part in the PCA and are more dispersed than those of new subjects, which shifts the brain age of new subjects by 1 to 2 years toward younger ages, an offset that the controls remove, and changes the slope in either direction; the estimation error of the principal axes themselves does not matter. More components lowered the error but also the coverage of the intervals and, with trajectories that change at every age, raised the age bias; without PCA (`--pca 0`) the bias was larger. The training subjects themselves show almost no slope, so judge the bias out of fold or in controls, where the accuracy tables print it as `slope`.
- **True differences.** A BrainAGE that falls with age also shows true differences too small. In the simulation, NormBrainAGE recovered 82% to 98% of a true difference of 8 years in most settings, the GPR 26% to 82%; no additive correction changes this share.
- **Corrections.** `--correction trend` removes the linear part of the age bias with the controls; what then remained was smaller than or about equal to that of the GPR. Without controls, the bootstrap bias at the chronological age (`BrainAGE_bias`) and the trend of the out-of-fold BrainAGE of the training sample removed a large part of the age bias in the simulation, the first where the trajectories are flat, the second where the training sample covers the test ages; the bias at the brain age raised the error instead. `--correction bias` applies the first: it subtracts `BrainAGE_bias` from the brain age of every subject of known age and then, with `--adjust`, the median BrainAGE of the controls. It is off by default, because it is not tested on real data and is only as good as the normative models. The accuracy tables then show every model with and without it (`no bias corr.`); because it uses the chronological age, judge the accuracy of the prediction by the rows without it and the age bias by the slope of the rows with it. See [Uncertainty and age bias of NormBrainAGE](docs/models.md#uncertainty-and-age-bias-of-normbrainage).

```bash
python neurogamlss.py --train s4rp1_8mm_A_CAT12.9.mat --kfold 10 --bias-replicates 200 --out A
python neurogamlss.py --train s4rp1_8mm_A_CAT12.9.mat --kfold 10 --correction bias --out A_bias
python scripts/simulate_brainage.py --sizes 1000 --reps 5 --out sim     # the simulation
python scripts/simulate_brainage.py --sources --distributions uniform --out src   # sources of the bias
```

## Saved models

`--save-model` writes the fitted models to a `.npz` file (NumPy) or a `.mat` file (MATLAB struct `NDMmodel`). Neither format runs code when it is loaded. A JSON file with the same name describes the models. It records the settings, the training sample with its age range and sites, and the covariates. For every model, it also records the feature space, the mask with its threshold and the number of voxels or vertices used, and the chosen df with the scores of the cross-validation.

`--model` applies a saved file to `--test` data instead of fitting new models. NeuroGAMLSS stops with an error if the test data do not match the models: surface instead of volume data or the reverse, or a different number of voxels or vertices, resolution, volume dimensions or vertex indices. It also stops if the models use sex or covariates that the test data lack. It reports test subjects outside the training age range or covariate range, where the models extrapolate linearly. Models saved with `--brainloss` report BrainLOSS whenever they are applied.

## Outputs

`--out` sets the prefix of all output files.

| File | Content |
|---|---|
| `<out>_zmaps_<model>.mat` | struct `NDMzmap`: `Z` (subjects × features), `converged`, `family`, `df_mu`, `df_sigma`, `mask_threshold`, `age`, `male`, `model`, `ind`, `dim`, with `--parcellation` `regional_z`, `regions`, `region_names`, with several test sites `site`, `site_names` and, if adapted with controls, `site_controls`, `site_shrinkage`, `site_offset_rms`, and with `--test-nuisance` `nuisance`, `nuisance_model`, `nuisance_explained`, `nuisance_explained_crossfit`, `nuisance_edf` (of the z-scores) |
| `<out>.csv` | normative models only: mean z of each lobe for every subject (with `--parcellation`); with several test sites, a column `site` after age and sex |
| `<out>.mat`, `<out>.csv` | brain age: struct `NDM`, including the df and the mask threshold of every model in `df_mu`, `df_sigma` and `mask_threshold`, the likelihood-ratio intervals in `PredictedAge_lower`, `PredictedAge_upper`, `ci_open` and `ci_parts` and, with `--bias-replicates`, `bootstrap`, `BrainAGE_bias` and `PredictedAge_bias` (with `--correction bias` also `PredictedAge_nobias`); and a table with age, sex, the values of the ensemble (BrainAGE, the deviations at the brain age and at chronological age, with `--brainloss` BrainLOSS and BrainLOSS_age, and the BrainAGE of the GPR) and, for every model, BrainAGE, its standard error and interval limits, the non-aging deviation and, with `--brainloss`, BrainLOSS and BrainLOSS_age; with several test sites `site`, `site_names`, `site_controls`, `site_offset` and a column `site` in the table |
| `<out>_diagnostics.csv` | summary of the diagnostics for every model |
| `<out>_diagnostics_<model>.mat` | struct `NDMdiag`: `Q`, `p_Q` and `df_Q` (4 × features: mean, variance, skewness, kurtosis), `converged`, `age_groups`, `family`, `model`, `df_mu`, `df_sigma`, `mask_threshold`, `ind`, `dim` |
| `<out>_wormplot_<model>.png` | worm plots |

`<model>` in the file names is the name of the input file without `.mat`: for the z-maps that of the `--test` file, or of all files joined with `+` as given, and for the diagnostics and worm plots that of the first `--train` file. The columns of the tables carry the same names, such as `BrainAGE_<model>`.

The fields of `NDM` have one row per subject and, where several models were given, one column per model:

| Field | Content |
|---|---|
| `age`, `male`, `models` | chronological age, sex and the names of the models |
| `PredictedAge`, `BrainAGE` | brain age and BrainAGE after the correction |
| `PredictedAge_sd`, `PredictedAge_lower`, `PredictedAge_upper`, `ci_open`, `ci_parts`, `ci_level`, `at_bound` | standard error and likelihood-ratio interval of the brain age; `at_bound` marks estimates at an end of the age grid |
| `PredictedAge_ensemble`, `BrainAGE_ensemble`, `weights`, `ensemble_method` | ensemble of the models and its weights |
| `Deviation`, `Deviation_age`, `Deviation_ensemble`, `Deviation_age_ensemble` | non-aging deviation (at the brain age), the same score at chronological age, and their means over the models |
| `regions`, `region_names`, `BrainAGE_regional`, `BrainAGE_regional_ensemble`, `Deviation_regional`, `Deviation_age_regional`, `Deviation_regional_ensemble` | with `--parcellation`: the lobes and their values (subjects × lobes × models, ensembles subjects × lobes) |
| `BrainLOSS`, `BrainLOSS_age`, with the endings `_ensemble`, `_regional` and `_regional_ensemble` | with `--brainloss` |
| `PredictedAge_GPR`, `BrainAGE_GPR`, `BrainAGE_GPR_ensemble` | GPR baseline, if it was run |
| `ind_control`, `correction`, `offset` | 1-based indices of the subjects of the accuracy tables: the `--adjust` controls with a valid age, without `--adjust` and with `--kfold` all subjects with a valid age; for test data also the correction and the median BrainAGE of the controls of every model before it |
| `BrainAGE_crossfit`, `BrainAGE_ensemble_crossfit`, `BrainAGE_GPR_crossfit`, `BrainAGE_GPR_ensemble_crossfit`, `crossfit_folds` | with `--adjust`: BrainAGE of the controls from the cross-fitted accuracy table, NaN for the other subjects |
| `fold` | with `--kfold`: the fold of every subject, 0 for subjects in no fold |
| `nuisance`, `nuisance_model`, `nuisance_explained`, `nuisance_explained_crossfit`, `nuisance_edf` | with `--test-nuisance` |
| `covariates` | test data: names of the covariates of the models |

`PredictedAge_lower` and `PredictedAge_upper` (subjects × models) are the limits of the 95% likelihood-ratio intervals of the brain age, after the correction with the controls; the table gives them for BrainAGE. `ci_open` marks intervals that reach an end of the age grid, where the limit is the end of the grid and not a bound, and `ci_parts` is the number of separate intervals that an interval spans, more than 1 for a likelihood with several maxima. With `--bias-replicates`, `bootstrap` holds the curves of the parametric bootstrap of every model, `age`, `male` (the sexes of the columns) and `bias`, `bias_se`, `sd`, `at_bound` and `cover` (ages × sexes × models), and two values for every subject and model: `BrainAGE_bias`, the bias at its chronological age (NaN without age), which only `--correction bias` subtracts, and `PredictedAge_bias`, the bias at its brain age, which is never subtracted. With `--correction bias`, `PredictedAge_nobias` holds the estimates without the bias correction. See [Uncertainty and age bias](#uncertainty-and-age-bias).

`Z` has the same feature order as `Y` in the input file, so it maps back to the image or surface like the input data. Features without a model are NaN, such as voxels outside the mask. `converged` is 1 for voxels whose fit converged, 0 for the others and NaN without a model. The z-scores of non-converged voxels are kept by default. Non-convergence mostly marks heavy-tailed, strongly skewed voxels on the flat nu/tau ridge of the SHASH likelihood, where the z-scores hardly depend on the position along the ridge (on simulated data, at most 0.16 change in z after ten times more iterations). Use `--mask-nonconverged` to set them to NaN, which also removes them from `regional_z`, or apply `converged` as a mask in later analyses. `ind` and `dim` are copied from the input file: the vertex index and the number of vertices of surface data, and the volume dimensions of volume data.

With several test sites, `site` gives the site of every subject as a 1-based index into `site_names`, and `site_controls` the number of controls of every site. In `NDM`, `site_offset` is the median BrainAGE of the controls of every site and model before the correction. In `NDMzmap`, `site_shrinkage` is the median over voxels of the shrinkage factor of the offset of every site, from 0 for the mean of all controls to 1 for the mean of the site's own controls, and `site_offset_rms` is the RMS over voxels of the offset of every site from the mean of all controls, in units of z. Without `--adjust`, only `site` and `site_names` are written, in `NDMzmap` also with `--correction none`, which adapts no z-maps.

## Images of the maps

[mat2image.py](mat2image.py) writes the maps as images that can be overlaid onto a template, NIfTI files for volume data and GIFTI files for surface data:

| mat-file | Images |
|---|---|
| `<out>_zmaps_<model>.mat` | `<out>_zmaps_<model>.nii`: `Z`, one volume per subject |
| `<out>_diagnostics_<model>.mat` | `<name>_Q.nii` and `<name>_p_Q.nii` with four volumes each: mean, variance, skewness and kurtosis; `<name>_converged.nii` |
| input file of `BA_data2mat.m` | `<name>.nii`: `Y`, one volume per subject |

Surface data give `.gii` files with one data array per subject or map. Voxels and vertices without a value are NaN, such as those outside the mask or of the medial wall.

```bash
python mat2image.py adni_gm4_zmaps_s4rp1_4mm_ADNI_CAT12.9.mat
python mat2image.py adni_gm4_zmaps_s4rp1_4mm_ADNI_CAT12.9.mat --subjects 1:10 --split --outdir zmaps
```

| Option | Meaning |
|---|---|
| `--ind FILE` | indices of the voxels or vertices instead of the stored or default ones: `ind_<res>mm.mat` or a folder with it for volume data, the input mat-file for surface data |
| `--res MM` | resolution of volume data whose model name contains none such as `_8mm_` |
| `--mesh FILE` | surface stored in the metadata of the GIFTI files (`SurfaceID`), which SPM uses for display |
| `--subjects LIST` | 1-based indices of the subjects, for example `1:10,15`; default all |
| `--split` | one 3D NIfTI or GIFTI file per subject or map instead of one file with all of them |
| `--outdir DIR` | output folder; default the folder of each mat-file |

**Volume data.** `cat_io_data2mat.m` of CAT12, which `BA_data2mat.m` calls, resamples the images to a grid of `round([181 217 181]/r)` voxels of r mm whose first voxel lies at (−90, −126, −72) mm in MNI space. It keeps the voxels inside the brain mask in MATLAB order. The NIfTI files have this grid as sform and qform, so they overlay onto templates in MNI space. `mat2image.py` takes the indices `ind` of these voxels from the mat-files. Older versions of `cat_io_data2mat.m` stored them empty, and for such files `mat2image.py` reads them from `atlases/ind_4mm.mat` or `atlases/ind_8mm.mat`, chosen by the resolution in the model name. Other resolutions or masks then need `--ind`. For six IXI subjects, the images written from the mat-files matched the original segmentations, smoothed and resampled in the same way, with correlations of 0.9999 at 4 and 8 mm.

**Surface data.** The z-maps and diagnostics store the vertex index `ind` of the input files and the number of vertices of the mesh, 64,984 for both hemispheres of the 32k mesh of CAT12. CAT12 displays the GIFTI files on its template surface with the same number of vertices (`cat_surf_display`, `cat_surf_results`). SPM needs the surface in the metadata, for example `--mesh templates_surfaces_32k/mesh.central.freesurfer.gii` of the CAT12 folder. Diagnostics of surface data saved by earlier versions contain no `ind` and need the input mat-file with `--ind`.

## Command-line options

`python neurogamlss.py --help` lists all options. The most important ones:

| Option | Default | Meaning |
|---|---|---|
| `--train FILE ...` | | training mat-files, one per model with the same subjects; `+` joins the files of several sites |
| `--test FILE ...` | | test mat-files, one per model with the same subjects, in the order of `--train` or of the saved models |
| `--model FILE` | | apply saved models instead of `--train` |
| `--save-model FILE` | | save the fitted models as `.npz` or `.mat` |
| `--normative-only` | off | only voxel- or vertex-wise normative models and z-maps, no brain age |
| `--zmaps` | off | also write z-maps when estimating brain age |
| `--family` | `shash` | `shash`, `normal` or `gg` |
| `--shape-df` | 0 | spline degrees of freedom of the shape parameters, chosen by BIC per voxel |
| `--tau-max` | 2 | upper bound of the SHASH tail parameter τ |
| `--shape-prior` | 1 | standard deviation of the priors on the shape parameters |
| `--df-mu`, `--df-sigma` | `auto` | spline degrees of freedom of age for location and scale, chosen by cross-validation or given as numbers; with `--penalized` the basis size |
| `--bias-replicates` | 0 | NormBrainAGE only: replicates of a parametric bootstrap of the brain age along age, for example 200: bias, actual standard error and coverage of the intervals, and the bias of every subject at its chronological age and at its brain age; 0 for none, 200 with `--correction bias` |
| `--penalized` | off | penalized splines of age, with the smoothness estimated for every voxel or vertex (and component score) instead of the cross-validated df |
| `--mask-threshold` | 0.05 or 5% | voxels and vertices that are modelled: their training mean must reach this value or this percentage of the median mean; 0 for all |
| `--diagnostics` | off | Q statistics and worm plots of the training fit; with `--test` or `--save-model` |
| `--adjust` | | 1-based indices of the test controls |
| `--crossfit-folds` | 5 | with `--adjust`, folds of the cross-fitted accuracy table in the controls (correction, nuisance correction and ensemble weights from the other folds); the in-sample table is optimistic; 0 = off |
| `--controls-in-sample` | off | adapt the controls' own z-maps with all controls instead of leave-one-out |
| `--correction` | `offset` | use of the controls, see above |
| `--test-male` | | text file with the sex of the test subjects, if the mat-files lack it |
| `--test-site` | | text file with the site of every test subject, one label per line, instead of the sites of `+`-joined test files; every site is adapted with its own controls |
| `--train-cov`, `--test-cov` | | covariate tables |
| `--cov-mean`, `--cov-sd`, `--cov-df` | all, none, 1 | covariates in the mean and in the log SD, and their spline degrees of freedom |
| `--site-sd` | off | the training sites also enter the log SD |
| `--site-random` | off | the training sites are random effects, with a variance estimated for every voxel or vertex (and component score) |
| `--test-nuisance`, `--nuisance-cols`, `--nuisance-model` | off, all, pspline | nuisance variables of the test subjects, such as IQMs, whose effects are estimated in the controls and removed from the test data, as penalized splines or linear terms (`linear`) |
| `--parcellation` | off | lobe-wise brain age and lobe-wise mean z; volume data need the atlas resolutions of 4 or 8 mm (`_4mm_` or `_8mm_` in the file name); with `--model`, the lobe-wise brain age follows the saved models |
| `--pca` | 100 | NormBrainAGE only: principal components per model and region, 0 for every voxel |
| `--brainloss` | off | NormBrainAGE only: also BrainLOSS, the tissue loss that the brain age does not explain, and BrainLOSS_age, the total tissue loss at chronological age |
| `--warp` | off | NormBrainAGE only: sinh-arcsinh warp of every voxel before PCA |
| `--no-standardize` | off | NormBrainAGE only: PCA of the raw values instead of voxels or vertices standardized to unit variance |
| `--kfold` | 10 | folds of the cross-validation without `--test`, 0 with `--save-model` |
| `--age-range MIN MAX` | all | age range of the training subjects |
| `--ensemble` | `gls` | weights of the brain age ensemble: `gls`, `mae` or `mean`; estimated in the `--adjust` controls, equal weights for test data without `--adjust` |
| `--no-gpr` | off | skip the GPR comparison |
| `--jobs` | half the CPU count | threads for fitting the voxel- and vertex-wise models; the results do not depend on it |
| `--out` | `neurogamlss_results` | prefix of the output files |

## Python interface

The classes can also be used directly. `VoxelModel` handles mat-files, and `NormativeModel` works on arrays.

```python
import numpy as np
import neurogamlss as ng

train = ng.load_data('s4rp1_8mm_A_CAT12.9.mat+s4rp1_8mm_B_CAT12.9.mat')
df_mu, df_sigma, _ = ng.select_df_normative(train)    # as --df-mu auto; the classes default to 5 and 3
vm = ng.VoxelModel(df_mu, df_sigma, family='shash').fit(train)
test = ng.load_data('s4rp1_8mm_C_CAT12.9.mat')
z = vm.zmaps(test, ctrl=np.arange(50))['Z']     # adapted with the first 50 subjects
test2 = ng.load_data('s4rp1_8mm_D_CAT12.9.mat+s4rp1_8mm_E_CAT12.9.mat')   # two test sites
ctrl = np.r_[0:40, 100:140]                     # indices of the controls of both sites
z2 = vm.zmaps(test2, ctrl=ctrl)['Z']            # every site adapted with its controls

m = ng.NormativeModel(df_mu=5, df_sigma=3, family='shash').fit(Y, age, male, site)
z = m.zscores(Y_new, age_new, male_new)          # columns m.valid of Y_new
```

## Speed

NeuroGAMLSS fits chunks of voxels in parallel threads, by default as many as half the CPU count, which on most machines are the physical or performance cores. `--jobs` sets another number, and the results do not depend on it. On an Apple M2, four threads were 1.9 times faster than one core. More threads did not help there, because the other four cores are slower efficiency cores and the computation is limited by memory speed.

Times for fitting to 2,241 training subjects on an Apple M2 laptop, with four threads, the default mask and the df that cross-validation chose, given with `--df-mu` and `--df-sigma` (2 and 2, for white matter at 4 mm 3 and 2). The laptop was also running desktop applications:

| Data | Voxels in the mask, gray / white matter | normal, gray matter | normal, white matter | shash, gray matter | shash, white matter |
|---|---|---|---|---|---|
| 8 mm volume | 3,546 / 3,242 | 0.5 s | 0.6 s | 3 s | 4 s |
| 4 mm volume | 28,222 / 25,918 | 4 s | 4 s | 25 s | 27 s |

The normal fits pool subjects with the same age, sex and site, which helps where ages are given in whole years and no continuous covariates are used. Three of the four training samples here give whole years. The SHASH fits use modified Newton steps where the Hessian is indefinite, which made them 2.6 to 3.5 times faster on these data than the outer product of the scores used before ([docs/models.md](docs/models.md#shash-and-gg-penalized-newton-steps)). Memory is bounded by processing the voxels in chunks.

The automatic choice of the df adds the following times for gray matter. Fixed df given with `--df-mu` and `--df-sigma` skip it, and so do penalized splines (`--penalized`).

| Choice of the df | 8 mm | 4 mm |
|---|---|---|
| z-map models | 10 s | 10 s |
| brain age models | 9 s | 19 s |

### Methods for speed

- vectorized fits of all voxels with batched linear algebra
- parallel threads over chunks of voxels (`--jobs`)
- cells: subjects with the same design rows pooled into sufficient statistics
- active set: converged voxels leave the batch
- Newton steps with exact SHASH derivatives
- trial steps evaluated with their derivatives
- modified Newton steps with absolute eigenvalues where the Hessian is indefinite
- Newton steps across the bound of τ with its penalty
- backtracking by quadratic interpolation
- few exponentials and logarithms in the SHASH density, constant shape as one value per voxel
- arrowhead layout for many sites: sums per site and a Schur complement
- smoothing parameters by the extended Fellner–Schall update, without a search
- low-rank residual correlation from the smaller of the two cross-product matrices
- principal components from the Gram matrix
- brain-age likelihood on the age grid by matrix products

## Tests

```bash
pip install -e ".[all,test]"
python -m pytest
```

The tests use simulated data. They check the SHASH derivatives, the GG density and normal scores, parameter recovery, the τ bound, the convergence of strongly skewed fits, penalized splines and random site effects, the arrowhead layout for many sites, the BIC choice of age-dependent shape, the calibration of the Q statistics, the boundary knots of the splines, the choice of the df, the mask, site effects on the scale, the nuisance correction of test data, the adaptation of several test sites, saving and loading of all families in both formats, the command line, and the images of `mat2image.py`.

## Limitations

- **Independent voxels.** Every voxel is fitted on its own, without spatial smoothing of the parameters.
- **Site effects.** By default, sites are fixed effects of the location and, with `--site-sd`, of the scale. `--site-random` makes them random effects, which helps sites with few subjects; it does not replace the adaptation of new sites with their controls.
- **Test sites.** A test site without controls is adapted with the controls of all sites, which leaves its own offset in its z-scores and BrainAGE. A site with only a few controls keeps part of its offset, because its offset is shrunk toward the mean of all controls, and the scale is common to all sites.
- **Non-converged fits.** Without the mask, 0.3% of the SHASH fits of gray matter and 0.4% of white matter at 8 mm did not converge, all in near-empty voxels. With the default mask, all voxels of the lifespan sample converged, at 8 and at 4 mm. Such fits keep the best parameters found and are flagged in `converged`.
- **Bounded data.** Gray and white matter densities are bounded by 0 and 1. SHASH describes the resulting skewness well but is not bounded itself.

## References

- Bethlehem, R.A.I., Seidlitz, J., White, S.R., et al., 2022. Brain charts for the human lifespan. Nature 604, 525–533.
- de Boer, A.A.A., Bayer, J.M.M., Kia, S.M., et al., 2024. Non-Gaussian normative modelling with hierarchical Bayesian regression. Imaging Neuroscience 2, 1–36.
- Fortin, J.-P., Cullen, N., Sheline, Y.I., et al., 2018. Harmonization of cortical thickness measurements across scanners and sites. NeuroImage 167, 104–120.
- Fraza, C.J., Dinga, R., Beckmann, C.F., Marquand, A.F., 2021. Warped Bayesian linear regression for normative modelling of big data. NeuroImage 245, 118715.
- Gardner, M., Shinohara, R.T., Bethlehem, R.A.I., et al., 2024. ComBatLS: a location- and scale-preserving method for multi-site image harmonization. bioRxiv.
- Jones, M.C., Pewsey, A., 2009. Sinh-arcsinh distributions. Biometrika 96, 761–780.
- Kalc, P., Dahnke, R., Hoffstaedter, F., Gaser, C., Alzheimer's Disease Neuroimaging Initiative, 2024. BrainAGE: Revisited and reframed machine learning workflow. Human Brain Mapping 45, e26632.
- Rigby, R.A., Stasinopoulos, D.M., 2005. Generalized additive models for location, scale and shape. Journal of the Royal Statistical Society, Series C 54, 507–554.
- Rigby, R.A., Stasinopoulos, D.M., Heller, G.Z., De Bastiani, F., 2019. Distributions for Modeling Location, Scale, and Shape: Using GAMLSS in R. Chapman and Hall/CRC, Boca Raton.
- Royston, P., Wright, E.M., 2000. Goodness-of-fit statistics for age-specific reference intervals. Statistics in Medicine 19, 2943–2962.
- van Buuren, S., Fredriks, M., 2001. Worm plot: a simple diagnostic device for modelling growth reference curves. Statistics in Medicine 20, 1259–1277.
