#!/usr/bin/env python3
"""
neurogamlss.py - NeuroGAMLSS: vectorized GAMLSS normative models for brain MRI,
with NormBrainAGE, brain age from inverted normative models.

Normative models
----------------
Every voxel/vertex gets its own GAMLSS normative model

    y ~ D(mu(age, sex, site, covariates), sigma(age, sex, covariates), shape)

with natural cubic splines of age, fitted to all voxels/vertices at once.  With
--site-sd, the site also enters sigma.  The distribution D (--family) is

  shash   sinh-arcsinh (SHASHo2 of gamlss.dist, default) with skewness nu and tail
          weight tau.  It contains the normal distribution (nu = 0, tau = 1); normal
          priors (--shape-prior) shrink nu and log tau toward it, and tau is bounded
          (--tau-max), so that extrapolated tails stay plausible.
  normal  normal location-scale model: fast, for near-Gaussian data such as PCA
          scores or regional measures
  gg      generalized gamma (GG of gamlss.dist, as in Brain Charts) for positive
          data such as volumes

Only voxels/vertices whose mean over the training subjects reaches a threshold are
modelled (--mask-threshold; default 0.05 for volume data, 5% of the median of the
means for surface data), which removes near-empty voxels without meaningful
z-scores.  The spline df of age of mu and sigma are chosen per training sample by
cross-validation (--df-mu/--df-sigma auto, the default), the same for all
voxels/vertices: by the held-out likelihood for the z-maps and by the error of the
brain age for NormBrainAGE.  The choice is stored with the models and in the output
files.
The shape parameters are constant per voxel/vertex or, with --shape-df, splines of
age where BIC prefers them.  The normal model is fitted by the RS algorithm of
GAMLSS (ported from ComBatLS); shash and gg start from it and are refined by Newton
steps with exact (shash) or numerical (gg) derivatives, which are shortened until
the penalized likelihood increases, in chunks of voxels/vertices that run in
parallel threads (--jobs).  Test subjects get z-maps (normal scores) at
chronological age, adapted to a new site with its control subjects (--adjust).
Test data from several sites ('+'-joined test files or --test-site) are adapted per
site, with the offsets of the sites shrunk toward the mean of all controls and a
common scale.  Effects of nuisance variables such as image quality measures can be
estimated in these controls and removed from the test data first (--test-nuisance).
--diagnostics writes Q statistics and worm plots by age group of the training fit.

NormBrainAGE
------------
Brain age is the age at which a subject's data are most likely under normative
models of the leading principal component scores of the training data (of the whole
brain and of each lobe, --pca 100; every voxel/vertex standardized to unit variance
unless --no-standardize) with their full residual correlation R:

    age_hat = argmax_a  log N(z(a); 0, R) - sum_j log sigma_j(a)

These models use the normal family, as PCA scores are close to Gaussian.  --warp
applies a sinh-arcsinh warp to every voxel/vertex before PCA; unlike shash, a warp
is a transform of the data that does not depend on age.  With --pca 0 every
voxel/vertex is a feature, R is low-rank plus diagonal (overconfident and less
accurate), and with --family normal the voxel-wise model is shared with the z-maps.

The estimate comes with a likelihood-ratio interval and a standard error (Laplace
approximation).  A parametric bootstrap (--bias-replicates) gives its bias and its
actual standard error along age: the estimate is biased where the data say little
about age and at the ends of the age grid.  The estimation error of the normative
models and the principal component analysis add to this bias with finite training
samples (scripts/simulate_brainage.py), so the slope of BrainAGE on age is reported
with every accuracy table.  Further outputs are regional brain
ages for the lobes (--parcellation) and a non-aging deviation, the Mahalanobis
distance of the z-scores at the brain age (NDM.Deviation; at chronological age:
NDM.Deviation_age).  --brainloss adds BrainLOSS (Loss Of Substance beyond
Senescence), the tissue loss that the brain age does not explain: minus the
z-score of the mean of the whole brain and of each lobe at the brain age, from a
normal normative model of these means (NDM.BrainLOSS; at chronological age, the
total loss including the part that the brain age explains: NDM.BrainLOSS_age).
Several models (tissue, resolution, smoothing, surface measure) are combined by a
weighted average with weights that sum to one.  For a new site, its control
subjects (--adjust) correct the estimates (--correction).
A Python replica of the GPR BrainAGE (BA_gpr.m) is run for comparison when the
training data are given.

Covariates and saved models
---------------------------
Covariates such as image quality measures enter the mean and the log SD of all
normative models (--train-cov, --test-cov, --cov-mean, --cov-sd, --cov-df), and the
models condition on every subject's own values.  Fitted models are saved with
--save-model (.mat or .npz, with a JSON description) and applied with --model
instead of --train.

Inputs
------
Inputs are the mat-files of BA_data2mat.m (Y, age, male and, for surface data,
ind), named like s4rp1_8mm_<sample>_CAT12.9.mat.  --train and --test combine
files in two ways:

  A.mat+B.mat+C.mat   '+' joins the files of several sites into one sample; every
                      file becomes a site of the normative models (--train) or a
                      test site that is adapted with its own controls (--test)
  gm.mat wm.mat       spaces separate models of the same subjects, e.g. gray
                      (rp1) and white matter (rp2) or 4 and 8 mm; brain age
                      combines them, and --test needs one file per model in the
                      same order

Examples
--------
z-maps with SHASH normative models of a sample from two sites, A and B, saved
and applied to a new sample C whose first 108 subjects are controls:

    python neurogamlss.py --normative-only \\
        --train s4rp1_4mm_A_CAT12.9.mat+s4rp1_4mm_B_CAT12.9.mat \\
        --save-model AB_norm.npz --diagnostics --out AB
    python neurogamlss.py --normative-only --model AB_norm.npz --parcellation \\
        --test s4rp1_4mm_C_CAT12.9.mat --adjust 1:108 --out C

10-fold cross-validation of NormBrainAGE in one sample, NKIe1239, with 4 models
of the same subjects (gray and white matter at 4 and 8 mm) and lobe-wise brain
age:

    python neurogamlss.py --train s4rp1_4mm_NKIe1239_CAT12.9.mat \\
        s4rp1_8mm_NKIe1239_CAT12.9.mat s4rp2_4mm_NKIe1239_CAT12.9.mat \\
        s4rp2_8mm_NKIe1239_CAT12.9.mat --kfold 10 --parcellation --out NKIe

Brain age and z-maps of sample B with gray and white matter models of sample A,
corrected with the first 108 subjects of B as controls:

    python neurogamlss.py --train s4rp1_8mm_A_CAT12.9.mat s4rp2_8mm_A_CAT12.9.mat \\
        --test s4rp1_8mm_B_CAT12.9.mat s4rp2_8mm_B_CAT12.9.mat --adjust 1:108 --zmaps

See README.md for all options and outputs, and docs/models.md for the statistical
details.

Requirements: numpy, scipy, h5py (v7.3 files), nibabel (surface parcellation),
matplotlib (worm plots); see requirements.txt and pyproject.toml
(pip install -e ".[all]" installs them and the command neurogamlss)
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import time
import warnings
from dataclasses import asdict, dataclass, replace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# lobe atlas of BA_gpr_ui.m (another folder can be set with NEUROGAMLSS_ATLAS_DIR)
ATLAS_DIR = os.environ.get('NEUROGAMLSS_ATLAS_DIR', os.path.join(HERE, 'atlases'))

# regions of the lobe atlas that are not represented on the surface
_SURF_EXCLUDE = (5, 15)

# format of saved models (save_models, load_models)
MODEL_FORMAT, MODEL_VERSION = 'NeuroGAMLSS model', 1
LEGACY_FORMATS = ('BA_ndm model',)

# distribution families of the voxel/vertex-wise normative models
FAMILIES = ('shash', 'normal', 'gg')
VOXEL_DEFAULTS = dict(family='shash', shape_df=0, tau_max=2.0, shape_prior=1.0,
                      mask_threshold=None)

# voxels/vertices that are modelled (--mask-threshold): the mean over the training
# subjects must reach an absolute value (volume data: tissue densities) or a
# percentage of the median of the means (surface data: measures in any unit)
MASK_DEFAULT = dict(volume='0.05', surface='5%')
TAU_MIN = 0.2                  # lower bound of the shash tail parameter

# subjects with the same rows of the designs of mu and sigma (the same age, sex and site
# without continuous covariates) form cells; the normal fits work on the cells if there
# are at most this many per subject (fit_location_scale), below the break-even of about
# 0.8 on an Apple M2
CELL_SHARE = 0.7

# boundary knots of all natural splines (age, shape, covariates) at these quantiles of
# the training values; the splines are linear outside them, so that single extreme
# subjects do not bend the curves (as restricted cubic splines)
SPLINE_BOUNDARY = (0.05, 0.95)

# choice of the spline df of age per training sample (--df-mu/--df-sigma auto): grids
# searched, df of sigma while the df of mu is searched (z-maps), folds and the number
# of random features used for the z-map models
DF_AUTO = 'auto'
DF_GRID_VOXEL = dict(mu=(2, 3, 4, 5, 6, 8, 10, 12), sigma=(1, 2, 3, 4, 5))
DF_GRID_BRAINAGE = dict(mu=(1, 2, 3, 4, 5, 6, 8), sigma=(1, 2, 3, 4))
DF_START_SIGMA, DF_FOLDS, DF_MAX_FEATURES = 3, 5, 1000
# brain age: level of the likelihood-ratio intervals, spacing [years] of the ages at
# which the bias of the estimate is evaluated by parametric bootstrap (age_curves), the
# share of the youngest and of the oldest subjects whose mean BrainAGE is reported as
# the bias at the ends of the age range, and the bootstrap replicates of the bias
# correction
CI_LEVEL = 0.95
CURVE_STEP = 2.0
TAIL_SHARE = 0.1
BIAS_REPLICATES = 200          # of --correction bias, if --bias-replicates gives none

# penalized age splines (--penalized) and random site effects (--site-random): basis
# size of the penalized splines of mu and sigma, change of the effective df of every
# penalized term at convergence, and the range of the smoothing parameters relative to
# the information per unit of penalty at the start (at the ends, the penalized terms
# are practically free or zero; a wider range makes the joint Hessian of shash
# ill-conditioned)
DF_PENALIZED = dict(mu=10, sigma=6)
EDF_TOL, SP_RANGE = 0.01, (1e-6, 1e6)

# designs with at least this many site columns (fixed or random site effects) are
# fitted in the arrowhead layout (_Arrow): sums per site and a Schur complement
# instead of products and solves of all columns
SITE_ARROW = 8

# nuisance variables of the test data (--test-nuisance, --nuisance-model): penalized
# splines (P-splines, the default) with this many cubic B-spline functions per variable
# and one penalty for all variables and features, searched by REML on a grid of this
# many values over 14 decades, or linear terms
NUISANCE_MODELS = ('pspline', 'linear')
NUISANCE_DEFAULT = 'pspline'
NUISANCE_BASIS, NUISANCE_GRID = 10, 141
LOG2PI = np.log(2 * np.pi)

_NOTES = set()

# threads for the voxel/vertex-wise fits (--jobs); None: half the CPU count, which on
# most machines are the physical or performance cores
JOBS = None


def _jobs(jobs=None):
    """Number of threads: jobs, else JOBS, else half the CPU count (at least 1)."""
    if jobs is None:
        jobs = JOBS if JOBS is not None else (os.cpu_count() or 2) // 2
    return max(1, int(jobs))


def _map(func, items, jobs=None):
    """[func(x) for x in items], in parallel threads.  NumPy releases the GIL in its
    array operations, and the fits of different features are independent."""
    items = list(items)
    jobs = min(_jobs(jobs), len(items))
    if jobs <= 1:
        return [func(x) for x in items]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(func, items))


def _note(msg):
    """Print a message only once."""
    if msg not in _NOTES:
        _NOTES.add(msg)
        print(msg, flush=True)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

@dataclass
class Data:
    """Data of one model (segmentation/resolution/smoothing/surface measure)."""
    Y: np.ndarray                  # (n_subjects, n_features) float32
    age: np.ndarray                # (n_subjects,)
    male: np.ndarray               # (n_subjects,)
    site: np.ndarray               # (n_subjects,) index of '+'-joined file
    name: str
    ind: np.ndarray | None = None  # 1-based vertex/voxel indices (older volume files: none)
    is_surf: bool = False
    res: str | None = None         # resampling of volume data, e.g. '8'
    has_male: bool = True          # False if the mat-file contains no sex
    dim: np.ndarray | None = None  # volume dimensions stored in the mat-file
    C: np.ndarray | None = None    # (n_subjects, n_covariates) covariates
    cov_names: tuple = ()          # names of the columns of C
    site_names: tuple = ()         # names of the site codes 0, 1, ... (default: the codes)

    @property
    def n(self):
        return self.Y.shape[0]

    def subset(self, idx):
        return replace(self, Y=self.Y[idx], age=self.age[idx], male=self.male[idx],
                       site=self.site[idx], C=None if self.C is None else self.C[idx])


@dataclass(frozen=True)
class Covariates:
    """Covariates of the normative models.

    names : columns of Data.C, in this order
    mean  : covariates in mu; sd: covariates in log sigma (subsets of names)
    df    : degrees of freedom of their natural splines (1 = linear)
    """
    names: tuple = ()
    mean: tuple = ()
    sd: tuple = ()
    df: int = 1

    @classmethod
    def from_state(cls, s):
        return cls(tuple(s['names']), tuple(s['mean']), tuple(s['sd']), int(s['df']))


def _read_mat(path):
    """Read Y, age, male, ind and dim of a BA_data2mat mat-file (v5 or v7.3)."""
    keys = ('Y', 'age', 'male', 'ind', 'dim')
    try:
        from scipy.io import loadmat
        m = loadmat(path, variable_names=list(keys))
        out = {k: (m[k] if k in m and m[k].size else None) for k in keys}
    except NotImplementedError:    # v7.3 is HDF5 and stores arrays transposed
        import h5py
        out = {}
        with h5py.File(path, 'r') as h:
            for k in keys:
                if k not in h or h[k].attrs.get('MATLAB_empty', 0):
                    out[k] = None
                else:
                    out[k] = h[k][()].T
    if out['Y'] is None or out['age'] is None:
        raise ValueError(f"{path} must contain Y and age.")
    return out


def load_data(spec: str) -> Data:
    """Load a mat-file, or several files joined with '+' (one site per file).  Ages of
    0 or NaN mean an unknown age and become NaN."""
    parts = [os.path.expanduser(part) for part in spec.split('+')]   # '~' after '+' too
    Ys, ages, males, sites, ind, dim = [], [], [], [], None, None
    has_male = True
    for s, path in enumerate(parts):
        m = _read_mat(path)
        age = np.asarray(m['age'], dtype=np.float64).ravel()
        Y = m['Y']
        if Y.shape[0] != age.size and Y.shape[1] == age.size:
            Y = Y.T
        if Y.shape[0] != age.size:
            raise ValueError(f"{path}: Y {Y.shape} does not match {age.size} ages.")
        has_male &= m['male'] is not None
        male = (np.zeros_like(age) if m['male'] is None
                else np.asarray(m['male'], dtype=np.float64).ravel())
        if m['ind'] is not None:
            if ind is not None and not np.array_equal(ind, m['ind'].ravel()):
                raise ValueError(f"{path}: surface index differs between '+'-joined files.")
            ind = m['ind'].ravel()
        if m['dim'] is not None:
            dm = np.asarray(m['dim'], dtype=np.float64).ravel()
            if dim is not None and not np.array_equal(dim, dm):
                raise ValueError(f"{path}: volume dimensions differ between '+'-joined files.")
            dim = dm
        Ys.append(np.asarray(Y, dtype=np.float32))
        ages.append(age)
        males.append(male)
        sites.append(np.full(age.size, s))
    base = os.path.basename(parts[0])
    res = re.search(r'_(\d+)mm_', base)
    name = '+'.join(os.path.basename(p) for p in parts)
    samples = tuple(re.sub(r'\.mat$', '', b[len(_model_key(b)):].lstrip('_') or b)
                    for b in name.split('+'))
    age = np.concatenate(ages)
    bad = ~(np.isfinite(age) & (age > 0))
    if bad.any():                  # age 0 or NaN: unknown
        age[bad] = np.nan
        _note(f"{'+'.join(samples)}: {int(bad.sum())} subject(s) without a valid age (0 or "
              "NaN) are not used for fitting, as controls or for evaluation; their BrainAGE "
              "and z-maps are NaN.")
    return Data(np.vstack(Ys), age, np.concatenate(males), np.concatenate(sites), name,
                ind, 'mesh' in base, res.group(1) if res else None, has_male, dim,
                site_names=samples)


def read_table(spec):
    """Covariate table(s) with one row per subject: (names, values, numeric).

    Text files separated by commas, semicolons, tabs or white space.  A first row
    with a non-numeric cell is the header; without header the columns are named
    by their 1-based number.  Empty cells and NaN/NA are missing values; other
    non-numeric cells (e.g. subject IDs) mark their column as non-numeric.
    Files joined with '+' (e.g. one per '+'-joined sample) are concatenated and
    must have the same columns.
    """
    def num(c):
        try:
            return float(c)
        except ValueError:
            return None

    missing = ('', 'nan', 'na')
    names, blocks, numeric = None, [], None
    for path in (os.path.expanduser(part) for part in spec.split('+')):
        with open(path) as f:
            lines = [ln.rstrip('\r\n') for ln in f]
        lines = [ln for ln in lines if ln.strip() and not ln.lstrip().startswith('#')]
        if not lines:
            raise ValueError(f"{path}: empty table.")
        sep = next((s for s in (',', ';', '\t') if s in lines[0]), None)
        rows = [[c.strip().strip('"\'') for c in (ln.split(sep) if sep else ln.split())]
                for ln in lines]
        header = any(num(c) is None and c.lower() not in missing for c in rows[0])
        nm = rows[0] if header else [str(j + 1) for j in range(len(rows[0]))]
        body = rows[1:] if header else rows
        vals = np.full((len(body), len(nm)), np.nan)
        isnum = np.ones(len(nm), dtype=bool)
        for i, row in enumerate(body):
            if len(row) != len(nm):
                raise ValueError(f"{path}: line {i + 1 + header} has {len(row)} columns "
                                 f"instead of {len(nm)}.")
            for j, c in enumerate(row):
                v = num(c)
                if v is not None:
                    vals[i, j] = v
                elif c.lower() not in missing:
                    isnum[j] = False
        if names is not None and nm != names:
            raise ValueError(f"{path}: the columns differ from those of the first table.")
        names = nm
        numeric = isnum if numeric is None else numeric & isnum
        blocks.append(vals)
    return names, np.vstack(blocks), numeric


def _parse_columns(spec, names, numeric):
    """Column names of a comma-separated list of names or 1-based numbers."""
    out = []
    for tok in (t.strip() for t in spec.split(',')):
        if not tok:
            continue
        if tok in names:
            nm = tok
        elif tok.isdigit() and 1 <= int(tok) <= len(names):
            nm = names[int(tok) - 1]
        else:
            raise ValueError(f"Covariate {tok!r} is not a column of the table "
                             f"({', '.join(names)}).")
        if not numeric[names.index(nm)]:
            raise ValueError(f"Covariate {nm!r} has non-numeric values.")
        if nm not in out:
            out.append(nm)
    return out


def _same_variable(x, y):
    """True if x and y (n,) are the same variable up to a linear transformation, e.g. the
    TIV of two tables or in another unit: |correlation| above 0.999 where both are known."""
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return False
    return abs(np.corrcoef(x[ok], y[ok])[0, 1]) > 0.999


def covariates_from_table(names, values, numeric, mean=None, sd=None, df=1):
    """Covariates of a table (read_table).  mean and sd are comma-separated column
    names or numbers as for --cov-mean and --cov-sd; by default all numeric
    columns with values enter the mean and none the log SD ('none': none)."""
    def cols(spec, default):
        if spec is None:
            return default
        return [] if spec.strip().lower() == 'none' else _parse_columns(spec, names, numeric)

    m = cols(mean, [nm for j, nm in enumerate(names)
                    if numeric[j] and np.any(np.isfinite(values[:, j]))])
    s = cols(sd, [])
    if not m and not s:
        raise ValueError("No covariates selected.")
    if df < 1:
        raise ValueError("The spline df of the covariates must be at least 1.")
    return Covariates(tuple(dict.fromkeys(m + s)), tuple(m), tuple(s), int(df))


def covariate_matrix(names, values, cov, n, label, required=None):
    """The columns cov.names of a covariate table (n, n_covariates).  Columns that
    are not required (default: all are) may be missing and are then NaN."""
    required = cov.names if required is None else required
    missing = [nm for nm in required if nm not in names]
    if missing:
        raise ValueError(f"{label}: covariate(s) {', '.join(missing)} not in the table "
                         f"({', '.join(names)}).")
    if len(values) != n:
        raise ValueError(f"{label}: {len(values)} rows for {n} subjects.")
    return np.column_stack([values[:, names.index(nm)] if nm in names else np.full(n, np.nan)
                            for nm in cov.names])


def parse_mask_threshold(spec):
    """Check a mask threshold: a number (absolute) or a percentage such as '5%'."""
    text = str(spec).strip()
    try:
        value = float(text[:-1] if text.endswith('%') else text)
    except ValueError:
        value = -1.0
    if not (value >= 0):
        raise ValueError(f"invalid mask threshold {spec!r}: use a number such as 0.05, a "
                         "percentage such as 5% or 0")
    return text


def _varies(Y):
    """True for the columns of Y (n, p) whose values are not all equal (False with NaN).
    Their SD does not tell: that of a constant column such as 0.3 is its rounding
    error, not 0."""
    return np.max(Y, axis=0) > np.min(Y, axis=0)


def feature_mask(d, spec=None):
    """Voxels/vertices of the training data d that are modelled, and a record.

    A feature is used if its training values are finite and not constant and if
    their mean reaches the threshold spec: a number is an absolute value (tissue
    densities of volume data), a percentage such as '5%' is relative to the median
    of the means of all features (surface measures in any unit), and 0 keeps all
    features.  None gives the default of the data type (MASK_DEFAULT).  Low values
    of single subjects are data and do not matter.  Returns the mask (n_features,)
    and a record of the rule.
    """
    spec = parse_mask_threshold(MASK_DEFAULT['surface' if d.is_surf else 'volume']
                                if spec is None else spec)
    p = d.Y.shape[1]
    finite = np.all(np.isfinite(d.Y), axis=0)
    Yf = d.Y if finite.all() else d.Y[:, finite]
    mean, ok = np.full(p, np.nan), np.zeros(p, dtype=bool)
    mean[finite] = np.mean(Yf, axis=0, dtype=np.float64)
    ok[finite] = _varies(Yf)
    relative = spec.endswith('%')
    value = float(spec[:-1]) / 100 if relative else float(spec)
    median = float(np.median(mean[ok])) if relative and ok.any() else None
    if relative and value > 0 and not (median is not None and median > 0):
        _note(f"{d.name}: the median of the means is not positive; the relative mask "
              f"threshold {spec} is not used.")
        value = 0.0
    threshold = value * median if relative and value > 0 else value
    keep = ok & (mean >= threshold) if threshold > 0 else ok
    return keep, dict(spec=spec, threshold=float(threshold), median_of_means=median,
                      n_features=int(p), n_without_variance=int(np.sum(~ok)),
                      n_below_threshold=int(np.sum(ok & ~keep)), n_used=int(np.sum(keep)))


def _region_names(atlas_dir):
    names = {}
    path = os.path.join(atlas_dir, 'Brain_Lobes.csv')
    if os.path.isfile(path):
        with open(path) as f:
            for line in f.read().splitlines()[1:]:
                rid, _, nm = line.partition(';')
                if rid.strip():
                    names[int(rid)] = nm.strip()
    return names


def lobe_atlas(d: Data, atlas_dir=ATLAS_DIR):
    """Lobe label of every feature, the regions used, and their names.

    Same atlas files and conventions as BA_gpr_ui.m (D.parcellation = 1).
    """
    if not os.path.isdir(atlas_dir):
        raise FileNotFoundError(
            f"Lobe atlas not found in {atlas_dir}: run neurogamlss.py from the repository, "
            "install it with 'pip install -e .' or set NEUROGAMLSS_ATLAS_DIR.")
    names = _region_names(atlas_dir)
    if d.is_surf:
        import nibabel.freesurfer as fs
        if d.ind is None:
            raise ValueError(f"No index 'ind' of surface values found in {d.name}. "
                             "Please re-create the data using BA_data2mat.")
        # merged 32k meshes are ordered lh first, then rh
        lab = np.concatenate([
            fs.read_annot(os.path.join(atlas_dir, f'{h}.Brain_Lobes.annot'),
                          orig_ids=True)[0] for h in ('lh', 'rh')])
        atlas = lab[d.ind.astype(int) - 1]
        exclude = _SURF_EXCLUDE
    else:
        from scipy.io import loadmat
        if d.res is None:
            raise ValueError(f"Cannot infer resolution from {d.name}.")
        atlas = loadmat(os.path.join(atlas_dir, f'Brain_Lobes_{d.res}mm.mat'))['atlas'].ravel()
        exclude = ()
    if atlas.size != d.Y.shape[1]:
        raise ValueError(f"Atlas has {atlas.size} entries but {d.name} has "
                         f"{d.Y.shape[1]} features.")
    regions = [int(r) for r in np.unique(atlas[atlas > 0]) if r not in exclude]
    if not regions:
        raise ValueError("No regions found in lobe atlas.")
    return atlas.astype(int), regions, [names.get(r, str(r)) for r in regions]


# ---------------------------------------------------------------------------
# Normative model: splines, layouts and the fit of the normal family
# ---------------------------------------------------------------------------

class NaturalSpline:
    """Natural cubic spline basis (of age or a covariate) without intercept (The Elements of
    Statistical Learning eq. 5.4-5.5).

    Boundary knots at the quantiles SPLINE_BOUNDARY (5% and 95%) of the training
    values and inner knots at equally spaced quantiles between them, which are the
    default knots of restricted cubic splines (Harrell) for 4 to 6 knots.  The basis
    is linear outside the boundary knots, so that single extreme subjects do not bend
    the curves, and the model extrapolates linearly.  df=1 is linear.
    """

    def __init__(self, x, df):
        x = np.asarray(x, dtype=np.float64)
        knots = np.unique(np.quantile(x, np.linspace(*SPLINE_BOUNDARY, max(df, 1) + 1)))
        if knots.size < 2:          # nearly constant values, e.g. a rare binary covariate
            knots = np.array([x.min(), x.max()])
        self.lo, self.hi = knots[0], knots[-1]
        self.knots = (knots - self.lo) / (self.hi - self.lo)
        self.df = len(self.knots) - 1

    def __call__(self, x):
        t = (np.asarray(x, dtype=np.float64) - self.lo) / (self.hi - self.lo)
        k = self.knots
        if len(k) <= 2:
            return t[:, None]

        def d(i):
            return (np.maximum(t - k[i], 0) ** 3
                    - np.maximum(t - k[-1], 0) ** 3) / (k[-1] - k[i])
        d_last = d(len(k) - 2)
        return np.column_stack([t] + [d(i) - d_last for i in range(len(k) - 2)])

    def penalty(self):
        """Integrated squared second derivative of the curves of the basis, in units
        of the scaled values t: S (df, df) with c'Sc = int f''(t)^2 dt for f = basis @ c.
        The curves are linear outside the boundary knots, so the integral runs over
        [0, 1], where the second derivatives are piecewise linear between the knots
        and Simpson's rule per interval is exact.  The linear column is unpenalized."""
        k = self.knots
        if len(k) <= 2:
            return np.zeros((1, 1))
        t = np.unique(np.concatenate([k, 0.5 * (k[1:] + k[:-1])]))
        h = np.diff(k)
        w = np.zeros(t.size)                    # Simpson weights of knots and midpoints
        pos = np.searchsorted(t, k)
        w[pos[:-1]] += h / 6
        w[pos[1:]] += h / 6
        w[np.searchsorted(t, 0.5 * (k[1:] + k[:-1]))] += 4 * h / 6

        def d2(i):
            return 6 * np.maximum(t - k[i], 0) / (k[-1] - k[i])
        last = d2(len(k) - 2)
        D = np.column_stack([np.zeros_like(t)] + [d2(i) - last for i in range(len(k) - 2)])
        return D.T @ (D * w[:, None])

    def get_state(self):
        return dict(lo=float(self.lo), hi=float(self.hi),
                    knots=np.asarray(self.knots, dtype=np.float64))

    @classmethod
    def from_state(cls, s):
        self = cls.__new__(cls)
        self.lo, self.hi = float(s['lo']), float(s['hi'])
        self.knots = np.asarray(s['knots'], dtype=np.float64).ravel()
        self.df = len(self.knots) - 1
        return self


def _cells(X, W):
    """Cells of subjects with the same rows of X and W, which have the same mu and
    sigma: the cell of every subject, the first subject and the number of subjects
    of every cell; None if there are more than CELL_SHARE cells per subject."""
    _, first, cell, counts = np.unique(np.hstack([X, W]), axis=0, return_index=True,
                                       return_inverse=True, return_counts=True)
    if first.size > CELL_SHARE * len(X):
        return None
    return cell.ravel(), first, counts


def _deviance(S, eta, size=None):
    """-2 log-likelihood of N(mu, exp(eta)^2) given the sums S of the squared residuals
    y - mu of the subjects of every row (size: their number; None: one)."""
    base = np.log(2 * np.pi) + 2 * eta
    return np.sum((base if size is None else size * base) + S * np.exp(-2 * eta), axis=0)


def _penalty_stack(pens, k):
    """Penalties (cols, S) of the coefficients cols as full (n_pen, k, k) matrices,
    their ranks and the numbers of penalized coefficients."""
    P = np.zeros((len(pens), k, k))
    for j, (cols, S) in enumerate(pens):
        P[j][np.ix_(cols, cols)] = S
    rank = np.array([np.linalg.matrix_rank(S) for _, S in pens], dtype=np.float64)
    size = np.array([len(cols) for cols, _ in pens], dtype=np.float64)
    return P, rank, size


def _positive(A, scl, cols=slice(None)):
    """Modified Newton: absolute eigenvalues (at least 1e-8 scl) of the matrices of
    A (m, k, k) in cols that are not positive definite (eigenvalue below 1e-10 scl,
    scl (m,)); in place."""
    Ac = A[cols]
    bad = ~(np.linalg.eigvalsh(Ac)[:, 0] > 1e-10 * scl[cols])
    if np.any(bad):
        lam, V = np.linalg.eigh(Ac[bad])
        lam = np.maximum(np.abs(lam), 1e-8 * scl[cols][bad, None])
        Ac[bad] = (V * lam[:, None, :]) @ V.transpose(0, 2, 1)
        A[cols] = Ac


class _Arrow:
    """Symmetric matrices of m columns whose coefficients are q dense ones and then,
    per site, the r site effects of the parameters with site effects: A = [[D, C],
    [C', E]] with D (m, q, q), C (m, q, L, r) and E (m, L, r, r) block diagonal over
    the L sites, because two site columns are never nonzero in the same row.  Solves,
    the modified Newton step and the parts of the inverse that the smoothing
    parameters need go through the site blocks and the q x q Schur complement
    S = D - C E^-1 C' (the full matrix is never formed).  As for (m, k, k) arrays,
    A[cols] selects the matrices of columns and A[cols] = B replaces them."""

    def __init__(self, D, C, E):
        self.D, self.C, self.E = D, C, E
        self.Ei = self.CEi = self.S = None

    def __getitem__(self, cols):
        new = _Arrow(self.D[cols], self.C[cols], self.E[cols])
        if self.S is not None:
            new.Ei, new.CEi, new.S = self.Ei[cols], self.CEi[cols], self.S[cols]
        return new

    def __setitem__(self, cols, other):
        self.D[cols], self.C[cols], self.E[cols] = other.D, other.C, other.E

    def diag(self):
        """Diagonal elements (m, q + L r)."""
        m = self.D.shape[0]
        return np.concatenate([np.diagonal(self.D, axis1=1, axis2=2),
                               np.diagonal(self.E, axis1=2, axis2=3).reshape(m, -1)], axis=1)

    def factor(self, scl):
        """Modified Newton (as _positive) for the site blocks and then for the Schur
        complement; stores E^-1, C E^-1 and S."""
        m, L, r = self.E.shape[:3]
        E = self.E.reshape(m * L, r, r)
        _positive(E, np.repeat(scl, L))
        self.E = E.reshape(m, L, r, r)
        q = self.D.shape[1]
        self.Ei = np.linalg.inv(self.E)
        self.CEi = (self.C.transpose(0, 2, 1, 3) @ self.Ei).transpose(0, 2, 1, 3)
        self.S = self.D - self.CEi.reshape(m, q, -1) @ self.C.reshape(m, q, -1).transpose(0, 2, 1)
        _positive(self.S, scl)

    def solve(self, g, extra=None):
        """x (m, q + L r) with A x = g (m, q + L r), optionally with extra (m, q, q)
        added to the dense part (factor first)."""
        m, L, r = self.E.shape[:3]
        q = self.D.shape[1]
        gd, gs = g[:, :q], g[:, q:]
        rhs = gd - (self.CEi.reshape(m, q, -1) @ gs[..., None])[..., 0]
        S = self.S if extra is None else self.S + extra
        xd = np.linalg.solve(S, rhs[..., None])[..., 0]
        v = gs - (self.C.reshape(m, q, -1).transpose(0, 2, 1) @ xd[..., None])[..., 0]
        xs = self.Ei @ v.reshape(m, L, r, 1)
        return np.concatenate([xd, xs.reshape(m, -1)], axis=1)

    def traces(self, dense, sites):
        """tr(A^-1 P) of penalties P of the dense coefficients, dense (n_d, q, q), and
        of the identity on the site effects of the parameters sites (n_s,), (n, m)
        in this order (factor first)."""
        Si = np.linalg.inv(self.S)
        out = [np.einsum('mab,jba->jm', Si, dense)] if len(dense) else []
        for b in sites:
            M = self.CEi[:, :, :, b]                   # (m, q, L)
            out.append(np.sum(self.Ei[:, :, b, b], axis=1)
                       + np.sum(M * (Si @ M), axis=(1, 2))[None])
        return np.vstack(out) if out else np.zeros((0, self.D.shape[0]))


def _site_layout(code, n_cols):
    """Observations sorted by their site column (code; -1: none) and the start of every
    column, for sums per site (np.add.reduceat); None if a column has no observation."""
    counts = np.bincount(code[code >= 0], minlength=n_cols)
    if not np.all(counts > 0):
        return None
    order = np.flatnonzero(code >= 0)
    order = order[np.argsort(code[order], kind='stable')]
    return order, np.concatenate([[0], np.cumsum(counts)[:-1]])


class _Cross:
    """Weighted cross-products sum_ij D_i' diag(v_ij) D_j of the designs D_b of several
    parameter blocks for m columns, plus quadratic penalties, with their solves and the
    traces that the smoothing parameters need: the Hessians of fit_distribution (v_ij:
    second derivatives by the linear predictors) and M' diag(w) M of one design M in
    fit_location_scale.  The coefficients are those of the blocks in order; pens are
    the penalties (cols, S) of the coefficients cols.

    The matrices are dense (m, k, k) or, given the site columns of some blocks (sites:
    dict(code=site column of every row (-1: none), cols={block: its site columns}),
    one-hot with one column per site in each of these blocks), in the arrowhead layout
    (_Arrow): the dense coefficients, then per site the site effects of these blocks,
    whose cross-products are sums per site.  A site column without rows gives the dense
    layout.  Penalties are on dense coefficients or the identity on the site effects
    of a block (random effects).
    """

    def __init__(self, designs, pens=(), sites=None):
        n, nb = len(designs[0]), len(designs)
        self.ks = [D.shape[1] for D in designs]
        self.off = off = np.concatenate([[0], np.cumsum(self.ks)]).astype(int)
        self.k = k = int(off[-1])
        self.pairs = [(i, j) for i in range(nb) for j in range(i, nb)]
        self.pens = list(pens)
        self.P, self.rank, self.ncol = _penalty_stack(self.pens, k)
        self.layout = None
        if sites is not None and sites['cols']:
            sb = sorted(sites['cols'])
            self.rpos = {b: i for i, b in enumerate(sb)}
            self.scol = np.stack([off[b] + np.asarray(sites['cols'][b]) for b in sb], axis=1)
            self.layout = _site_layout(np.asarray(sites['code']), len(self.scol))
        if self.layout is None:
            self.OD = {(i, j): (designs[i][:, :, None] * designs[j][:, None, :]).reshape(n, -1)
                       for i, j in self.pairs}
            return
        isdense = np.ones(k, dtype=bool)
        isdense[self.scol.ravel()] = False
        self.didx = np.flatnonzero(isdense)
        self.perm = np.concatenate([self.didx, self.scol.ravel()])   # arrowhead order
        q = self.didx.size
        dcols = [np.flatnonzero(isdense[off[b]:off[b + 1]]) for b in range(nb)]
        self.dpos = [np.searchsorted(self.didx, off[b] + dcols[b]) for b in range(nb)]
        self.Xd = [designs[b][:, dcols[b]] for b in range(nb)]
        self.ODd = {(i, j): (self.Xd[i][:, :, None] * self.Xd[j][:, None, :]).reshape(n, -1)
                    for i, j in self.pairs}
        self.drow, self.srow, pen_d = [], [], []   # penalties of dense coefficients (q, q)
        for j, (cols, S) in enumerate(self.pens):  # and the identity on site effects
            hit = [b for b in sb
                   if np.array_equal(np.sort(cols), np.sort(self.scol[:, self.rpos[b]]))]
            if hit and np.allclose(S, np.eye(len(cols))):
                self.srow.append((j, self.rpos[hit[0]]))
            elif np.all(isdense[cols]):
                M = np.zeros((q, q))
                pc = np.searchsorted(self.didx, cols)
                M[np.ix_(pc, pc)] = S
                self.drow.append(j)
                pen_d.append(M)
            else:
                raise ValueError("A penalty mixes dense coefficients and site effects.")
        self.pen_d = np.array(pen_d).reshape(-1, q, q)
        self.trace_rows = np.argsort(self.drow + [j for j, _ in self.srow])

    def _sums(self, v):
        """Sums (L, m) of the rows of v (n, m) over the rows of every site column."""
        order, starts = self.layout
        return np.add.reduceat(v[order], starts, axis=0)

    def assemble(self, V, m):
        """Cross-products of the weights V = {(i, j): (n, m)} of pairs of blocks i <= j
        (pairs not in V are zero): (m, k, k) or _Arrow."""
        off = self.off
        if self.layout is None:
            M = np.zeros((m, self.k, self.k))
            for (i, j), v in V.items():
                h = (self.OD[(i, j)].T @ v).reshape(self.ks[i], self.ks[j], -1).transpose(2, 0, 1)
                M[:, off[i]:off[i + 1], off[j]:off[j + 1]] = h
                if i != j:
                    M[:, off[j]:off[j + 1], off[i]:off[i + 1]] = h.transpose(0, 2, 1)
            return M
        rpos, dpos = self.rpos, self.dpos
        q, (L, r) = self.didx.size, self.scol.shape
        D, C, E = np.zeros((m, q, q)), np.zeros((m, q, L, r)), np.zeros((m, L, r, r))
        for (i, j), v in V.items():
            h = (self.ODd[(i, j)].T @ v).reshape(dpos[i].size, dpos[j].size, -1).transpose(2, 0, 1)
            D[:, dpos[i][:, None], dpos[j]] = h
            if i != j:
                D[:, dpos[j][:, None], dpos[i]] = h.transpose(0, 2, 1)
            for a, b in ((i, j), (j, i)) if i != j else ((i, j),):
                if b in rpos:           # dense coefficients of a with the site effects of b
                    for c, pos in enumerate(dpos[a]):
                        C[:, pos, :, rpos[b]] = self._sums(v * self.Xd[a][:, c:c + 1]).T
            if i in rpos and j in rpos:
                E[:, :, rpos[i], rpos[j]] = E[:, :, rpos[j], rpos[i]] = self._sums(v).T
        return _Arrow(D, C, E)

    def diag(self, A):
        """Diagonals (k, m) of the matrices A, in the order of the coefficients."""
        if self.layout is None:
            return np.diagonal(A, axis1=1, axis2=2).T
        out = np.empty((self.k, A.D.shape[0]))
        out[self.perm] = A.diag().T
        return out

    def negative(self, H, prior):
        """-H plus the prior precisions prior (k,) on the diagonal (site effects have
        none), with non-finite elements set to 0, for the Hessians H (assemble)."""
        if self.layout is None:
            A = -H
            d = np.arange(self.k)
            A[:, d, d] += prior
            return np.where(np.isfinite(A), A, 0)
        A = _Arrow(-H.D, -H.C, -H.E)
        d = np.arange(self.didx.size)
        A.D[:, d, d] += prior[self.didx]
        for M in (A.D, A.C, A.E):
            M[~np.isfinite(M)] = 0
        return A

    def system(self, A, sp, positive=False):
        """A + sum_j sp_j P_j for the matrices A (assemble, negative; changed in place)
        and the smoothing parameters sp (n_pen, m), for solve and traces.  With
        positive, matrices that are not positive definite get the absolute values of
        their eigenvalues (modified Newton, _positive), judged on the scale of A
        without the penalties, whose large values would hide small curvatures.  The
        factorization of the arrowhead layout always does this (_Arrow.factor)."""
        if self.layout is None:
            if positive:
                d = np.arange(self.k)
                scl = np.max(np.abs(A[:, d, d]), axis=1) + 1e-12
            if len(self.P):
                A = A + np.einsum('jm,jab->mab', sp, self.P)
            if positive:
                _positive(A, scl)
            return A
        scl = np.max(np.abs(A.diag()), axis=1) + 1e-12
        if self.drow:
            A.D += np.einsum('jm,jab->mab', sp[self.drow], self.pen_d)
        for j, rb in self.srow:
            A.E[:, :, rb, rb] += sp[j][:, None]
        A.factor(scl)
        return A

    def solve(self, A, g, extra=None, block=None):
        """x (k, m) with A x = g (k, m) for the matrices A of system; extra (m, k_b, k_b)
        is added to the coefficients of a block without site effects."""
        off = self.off
        if self.layout is None:
            if extra is not None:
                sl = slice(off[block], off[block + 1])
                A = A.copy()
                A[:, sl, sl] += extra
            return np.linalg.solve(A, g.T[..., None])[..., 0].T
        ex = None
        if extra is not None:
            q = self.didx.size
            pos = np.searchsorted(self.didx, np.arange(off[block], off[block + 1]))
            ex = np.zeros((g.shape[1], q, q))
            ex[:, pos[:, None], pos] = extra
        x = A.solve(g.T[:, self.perm], ex)
        out = np.empty_like(x)
        out[:, self.perm] = x
        return out.T

    def traces(self, A):
        """tr(A^-1 P_j) of the penalties (n_pen, m) for the matrices A of system."""
        if self.layout is None:
            return np.einsum('mab,jba->jm', np.linalg.inv(A), self.P)
        return A.traces(self.pen_d, [rb for _, rb in self.srow])[self.trace_rows]


def _pen_quad(pens, B):
    """Quadratic forms B[cols]' S B[cols] (n_pen, m) of the penalties (cols, S)."""
    return (np.array([np.sum(B[cols] * (S @ B[cols]), axis=0) for cols, S in pens])
            .reshape(len(pens), B.shape[1]))


def _pen_terms(pens, B, sp):
    """Gradient (k, m) and value (m,) of the penalties sum_j sp_j B[cols]' S_j B[cols] / 2
    of (cols_j, S_j) with the smoothing parameters sp (n_pen, m)."""
    grad, val = np.zeros_like(B), np.zeros(B.shape[1])
    for j, (cols, S) in enumerate(pens):
        SB = S @ B[cols]
        grad[cols] += sp[j] * SB
        val += 0.5 * sp[j] * np.sum(B[cols] * SB, axis=0)
    return grad, val


def _efs_update(sp, tr, quad, rank, lo, hi):
    """Extended Fellner-Schall update of the smoothing parameters sp (n_pen, m) of
    penalties P_j with ranks rank (Wood and Fasiolo, 2017):
    sp_j <- (rank_j - sp_j tr(A^-1 P_j)) / (B' P_j B), within [lo, hi], given the
    traces tr = tr(A^-1 P_j) with the negative Hessian A of the penalized
    log-likelihood and the quadratic forms quad = B' P_j B of the coefficients (n_pen,
    m).  It increases the Laplace approximation of the restricted marginal likelihood
    (REML).  Returns the new sp and sp_j tr(A^-1 P_j), the df that the penalty removes
    from its coefficients."""
    with np.errstate(divide='ignore', invalid='ignore'):
        new = (rank[:, None] - sp * tr) / quad
    new = np.clip(np.where(np.isfinite(new), new, hi), lo, hi)
    return new, sp * tr


class _Smoothing:
    """Smoothing parameters sp (n_pen, m) of the penalties of m columns and the effective
    df edf of the penalized coefficients, estimated by the extended Fellner-Schall
    update (_efs_update).  scale (n_pen, m) is the information of the penalized
    coefficients per unit of penalty at the start; sp starts there or at the given
    values and stays within SP_RANGE of it.  rank and ncol are the ranks of the
    penalties and the numbers of their coefficients (_penalty_stack)."""

    def __init__(self, scale, rank, ncol, sp=None):
        self.lo, self.hi = SP_RANGE[0] * scale, SP_RANGE[1] * scale
        self.sp = (scale.copy() if sp is None
                   else np.clip(np.array(sp, np.float64), self.lo, self.hi))
        self.edf = np.full(self.sp.shape, np.nan)
        self.rank, self.ncol = rank, ncol

    def update(self, cols, tr, quad):
        """EFS update of the columns cols given tr(A^-1 P_j) and the quadratic forms
        B' P_j B of their coefficients (n_pen, len(cols)); returns for each of them
        whether its effective df changed by less than EDF_TOL (converged)."""
        new, removed = _efs_update(self.sp[:, cols], tr, quad, self.rank,
                                   self.lo[:, cols], self.hi[:, cols])
        prev = self.edf[:, cols]
        self.sp[:, cols] = new
        self.edf[:, cols] = self.ncol[:, None] - removed
        return np.max(np.abs(self.edf[:, cols] - prev), axis=0) < EDF_TOL


def fit_location_scale(Y, X, W, max_iter=2000, tol=1e-6, max_elements=1_000_000, init=None,
                       jobs=None, penalties=None, sp=None, sites=None):
    """ML fit of y_j ~ N(X beta_j, exp(W theta_j)^2) for every column j of Y.

    Port of _fit_location_scale() in combat_family.py (ComCat) for data of
    shape (n_subjects, n_features).  RS algorithm as in gamlss (family NO,
    identity link for mu, log link for sigma): alternate a weighted
    least-squares update of beta with a Fisher-scoring update of theta,
    halving the theta step if the deviance increases.  W[:, 0] must be the
    intercept.  Subjects with the same rows of X and W have the same mu and sigma;
    if they form few cells (_cells), the updates use the mean of y and the sum of
    squares around it in every cell instead of the subjects, which gives the same
    fit with less computation.  Features are processed in chunks of max_elements
    values, in parallel threads (jobs, see _jobs); the chunks do not depend on jobs,
    so the results do not either.  init = (beta, theta) starts from a previous
    solution instead of OLS.

    penalties = (pen_x, pen_w): quadratic penalties of columns of X and of W, lists of
    (cols, S) with the penalty matrix S of the coefficients cols (penalized splines,
    random effects).  Their smoothing parameters are estimated for every column of Y
    by the extended Fellner-Schall update (_efs_update, with the expected information)
    after every RS iteration, starting from sp (n_x + n_w, p) or from the information
    of the data; a column has converged when also the effective df of its penalized
    terms change by less than EDF_TOL.
    sites = dict(code=site column of every subject (-1: none), cols={0: site columns
    of X, 1: of W}): one-hot site columns, whose cross-products are then sums per site
    in the arrowhead layout (_Cross, _Arrow); for many sites.

    Returns beta (kx, p), theta (kw, p), converged (p,) and, with penalties, the
    smoothing parameters sp and the effective df of the penalized coefficients
    (n_x + n_w, p).
    """
    n, p = Y.shape
    kx, kw = X.shape[1], W.shape[1]
    cells = _cells(X, W)
    size = None                                    # subjects per row of X and W: one
    code = None if sites is None else np.asarray(sites['code'])
    if cells is not None:                          # one row per cell
        cell, first, counts = cells
        order = np.argsort(cell, kind='stable')
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        X, W, size = X[first], W[first], counts[:, None].astype(np.float64)
        code = None if code is None else code[first]
    XX = (X[:, :, None] * X[:, None, :]).reshape(len(X), kx * kx)
    if size is None:
        X_pinv, W_pinv = np.linalg.pinv(X), np.linalg.pinv(W)
    else:                                          # least squares over the subjects
        root = np.sqrt(size)
        X_pinv = np.linalg.pinv(root * X) * root.T
        W_pinv = np.linalg.pinv(root * W) / root.T

    beta = np.empty((kx, p))
    theta = np.empty((kw, p))
    converged = np.zeros(p, dtype=bool)
    pen_x, pen_w = penalties if penalties is not None else ((), ())
    npx, npw = len(pen_x), len(pen_w)
    scols = {} if sites is None else sites['cols']

    def layout(M, pens, b):
        """_Cross of the design M with its penalties and the site columns of block b of
        sites; None without either (plain least squares)."""
        if not pens and b not in scols:
            return None
        return _Cross([M], pens, dict(code=code, cols={0: scols[b]}) if b in scols else None)

    def system(c, w, spc):
        """M' diag(w) M plus the penalties with the smoothing parameters spc of the
        _Cross c of a design M."""
        return c.system(c.assemble({(0, 0): w}, w.shape[1]), spc)

    cx, cw = layout(X, pen_x, 0), layout(W, pen_w, 1)
    w2 = 2 * (np.ones((len(W), 1)) if size is None else size)   # information of theta
    if cw is not None:
        info_w = cw.assemble({(0, 0): w2}, 1)                      # the same for all columns
    if npx + npw:
        sp_out = np.full((npx + npw, p), np.nan)
        edf_out = np.full((npx + npw, p), np.nan)
        hw = (W ** 2).T @ w2[:, 0]
        trS = np.array([np.trace(S) for _, S in list(pen_x) + list(pen_w)])
        rank = np.concatenate([cx.rank if npx else [], cw.rank if npw else []])
        ncol = np.concatenate([cx.ncol if npx else [], cw.ncol if npw else []])

    step = max(1, max_elements // n)

    def squares(r, Q):
        """Sums of the squared residuals of the subjects of every row from the
        residuals r of the row means and the sums of squares Q within the cells."""
        return r ** 2 if Q is None else size * r ** 2 + Q

    def run(start):
        y_all = np.asarray(Y[:, start:start + step], dtype=np.float64)
        Q_all = None
        if size is not None:                       # mean and sum of squares of every cell
            y_all = y_all[order]
            mean = np.add.reduceat(y_all, starts, axis=0) / size
            y_all -= np.repeat(mean, counts, axis=0)
            Q_all = np.add.reduceat(y_all ** 2, starts, axis=0)
            y_all = mean

        if init is not None:
            b_all = np.array(init[0][:, start:start + step], dtype=np.float64)
            t_all = np.array(init[1][:, start:start + step], dtype=np.float64)
        else:                                      # start: OLS mean, constant sigma
            b_all = X_pinv @ y_all
            t_all = np.zeros((kw, y_all.shape[1]))
            t_all[0] = 0.5 * np.log(np.sum(squares(y_all - X @ b_all, Q_all), axis=0) / n)
        m_all = y_all.shape[1]
        sp_all = np.zeros((0, m_all))
        if npx + npw:
            # scale of the smoothing parameters: information of the penalized
            # coefficients per unit of penalty at the start
            sw0 = np.exp(-2 * (W @ t_all)) * (1 if size is None else size)
            hx = (X ** 2).T @ sw0
            scale = np.vstack([hx[cols].sum(axis=0) for cols, _ in pen_x]
                              + [np.full(m_all, hw[cols].sum()) for cols, _ in pen_w])
            smooth = _Smoothing(scale / trS[:, None], rank, ncol,
                                None if sp is None else sp[:, start:start + step])
            sp_all = smooth.sp                     # updated in place

        active = np.arange(m_all)
        for _ in range(max_iter):
            y, b, t = y_all[:, active], b_all[:, active], t_all[:, active]
            Q = None if Q_all is None else Q_all[:, active]
            eta = W @ t
            spx, spw = sp_all[:npx, active], sp_all[npx:, active]

            # mu step: weighted least squares with weights 1/sigma^2
            w = np.exp(-2 * eta)
            sw = w if size is None else size * w
            if cx is None:
                A = (XX.T @ sw).T.reshape(-1, kx, kx)
                rhs = (X.T @ (sw * y)).T[..., None]
                b_new = np.linalg.solve(A, rhs)[..., 0].T
            else:
                b_new = cx.solve(system(cx, sw, spx), X.T @ (sw * y))
            d_mu = np.max(np.abs(X @ (b_new - b)) * np.exp(-eta), axis=0)
            S = squares(y - X @ b_new, Q)

            # sigma step: Fisher scoring on log(sigma)
            dev_old = _deviance(S, eta, size)
            if cw is None:
                d_t = W_pinv @ (0.5 * (S * w - (1 if size is None else size)))
            else:                                  # with the penalty: 2 W'W + S_sp
                Aw = cw.system(info_w[np.zeros(t.shape[1], dtype=int)], spw)
                score = W.T @ (S * w - (1 if size is None else size))
                if npw:
                    pg, pv = _pen_terms(pen_w, t, spw)
                    score, dev_old = score - pg, dev_old + 2 * pv
                d_t = cw.solve(Aw, score)
            t_new = t + d_t
            eta_new = W @ t_new
            dev_new = _deviance(S, eta_new, size)
            if npw:
                dev_new = dev_new + 2 * _pen_terms(pen_w, t_new, spw)[1]
            for _ in range(20):                    # step halving (gamlss autostep)
                worse = dev_new > dev_old
                if not np.any(worse):
                    break
                d_t[:, worse] *= 0.5
                t_new[:, worse] = t[:, worse] + d_t[:, worse]
                eta_new[:, worse] = W @ t_new[:, worse]
                dev_new[worse] = _deviance(S[:, worse], eta_new[:, worse], size)
                if npw:
                    dev_new[worse] += 2 * _pen_terms(pen_w, t_new[:, worse], spw[:, worse])[1]
            d_theta = np.max(np.abs(t_new - t), axis=0)

            b_all[:, active] = b_new
            t_all[:, active] = t_new
            done = (d_mu < tol) & (d_theta < tol)
            if npx + npw:                          # smoothing parameters (EFS)
                tr, quad = [], []
                if npx:
                    sw = np.exp(-2 * eta_new) * (1 if size is None else size)
                    tr.append(cx.traces(system(cx, sw, spx)))
                    quad.append(_pen_quad(pen_x, b_new))
                if npw:
                    tr.append(cw.traces(Aw))
                    quad.append(_pen_quad(pen_w, t_new))
                done &= smooth.update(active, np.vstack(tr), np.vstack(quad))
            converged[start + active[done]] = True
            active = active[~done]
            if active.size == 0:
                break

        beta[:, start:start + step] = b_all
        theta[:, start:start + step] = t_all
        if npx + npw:
            sp_out[:, start:start + step] = smooth.sp
            edf_out[:, start:start + step] = smooth.edf

    _map(run, range(0, p, step), jobs)
    if npx + npw:
        return beta, theta, converged, sp_out, edf_out
    return beta, theta, converged


def _rank(M, rtol=1e-8):
    """Numerical rank of M relative to its largest singular value."""
    s = np.linalg.svd(M, compute_uv=False)
    return int(np.sum(s > rtol * s[0])) if s.size and s[0] > 0 else 0


# ---------------------------------------------------------------------------
# Normative model: distribution families (shash, gg) and their fit
# ---------------------------------------------------------------------------

def shash_terms(y, a, s, n, e, order=2):
    """SHASHo2 log-density per observation and its derivatives.

    Sinh-arcsinh distribution (Jones & Pewsey 2009) in the SHASHo2 parameterization
    of gamlss.dist: z = (y - mu) / (sigma tau) and sinh(tau asinh(z) - nu) ~ N(0, 1).
    a = mu, s = log sigma, n = nu and e = log tau are the linear predictors, which
    broadcast against y (e.g. rows (1, p) of constant shape).  Returns the
    log-density and, up to the given order, its first derivatives (a, s, n, e) and
    its exact second derivatives {(i, j): d2 l / d i d j} for i <= j (None if not
    requested).  nu = 0, tau = 1 is the normal distribution.
    """
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        return _shash_terms(y, a, s, n, e, order)


def _shash_terms(y, a, s, n, e, order):
    # the exponentials and logarithms dominate the time: one exponential each gives
    # 1/(sigma tau) and sinh, cosh of t, and log(cosh(t) q) is a single logarithm
    tau = np.exp(e)
    iS = np.exp(-(s + e))                        # 1 / (sigma tau)
    z = (y - a) * iS
    z2 = z * z
    rq = np.sqrt(1 + z2)                         # 1 / q
    u = np.copysign(np.log1p(np.abs(z) + z2 / (1 + rq)), z)     # asinh(z)
    tu = tau * u
    t = np.clip(tu - n, -300, 300)
    et = np.exp(t)
    iet = 1 / et
    r, c = 0.5 * (et - iet), 0.5 * (et + iet)    # sinh(t), cosh(t)
    q = 1 / rq
    ll = np.log(c * q) - s - 0.5 * r * r - 0.5 * LOG2PI
    if order < 1:
        return ll, None, None
    tq = tau * q
    zq2 = z * q * q
    ic = 1 / c
    g = r * (ic - c)                             # d l / d t = tanh(t) - sinh(t) cosh(t)
    Lz = g * tq - zq2                            # d l / d z
    zLz = z * Lz
    d1 = (-Lz * iS, -1 - zLz, -g, g * tu - zLz)
    if order < 2:
        return ll, d1, None
    gp = ic * ic - 2 * c * c + 1                 # d g / d t = sech(t)^2 - cosh(2 t)
    gptq = gp * tq
    Lzz = (gptq - g * zq2) * tq - q * q + 2 * zq2 * zq2       # d2 l / d z2
    h = gp * tu + g
    Lze = tq * h                                 # d (d l / d z) / d log tau
    w = u - z * q
    zLzz = z * Lzz
    zz = zLz + z * zLzz
    d01 = zLzz + Lz
    d13 = zz - z * Lze
    d2 = {(0, 0): Lzz * iS * iS, (0, 1): d01 * iS, (0, 2): gptq * iS,
          (0, 3): (d01 - Lze) * iS, (1, 1): zz, (1, 2): z * gptq,
          (1, 3): d13, (2, 2): gp, (2, 3): -gp * tau * w, (3, 3): tau * w * h + d13}
    return ll, d1, d2


def shash_score(y, a, s, n, e):
    """Normal score sinh(tau asinh(z) - nu) of SHASHo2 (see shash_terms)."""
    z = (y - a) / np.exp(s + e)
    return np.sinh(np.clip(np.exp(e) * np.arcsinh(z) - n, -300, 300))


def _stirling_rest(theta):
    """theta log theta - theta - lgamma(theta) - log(theta)/2 + log(2 pi)/2 (-> 0)."""
    from scipy.special import gammaln
    out = np.empty_like(theta)
    big = theta > 10
    tb, ts = theta[big], theta[~big]
    out[big] = -1 / (12 * tb) + 1 / (360 * tb ** 3) - 1 / (1260 * tb ** 5)
    out[~big] = ts * np.log(ts) - ts - gammaln(ts) - 0.5 * np.log(ts) + 0.5 * LOG2PI
    return out


def _expm1_rest(x):
    """(exp(x) - 1 - x) / x^2, stable near 0."""
    out = np.empty_like(x)
    small = np.abs(x) < 1e-3
    xs, xb = x[small], x[~small]
    out[small] = 0.5 + xs / 6 + xs ** 2 / 24 + xs ** 3 / 120
    out[~small] = (np.expm1(xb) - xb) / xb ** 2
    return out


def gg_logpdf(y, a, s, n):
    """Generalized gamma log-density (GG of gamlss.dist, Lopatatzidis & Green; as in
    Brain Charts) with a = log mu, s = log sigma, n = nu.  With theta = 1/(sigma nu)^2
    and z = (y/mu)^nu the density is |nu| theta^theta z^theta exp(-theta z) /
    (Gamma(theta) y); it is evaluated in a form that is smooth through the log-normal
    limit nu = 0."""
    with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
        L = np.log(y) - a
        sig2 = np.exp(2 * s)
        theta = 1 / (sig2 * n * n)
        fin = np.isfinite(theta)
        rest = np.where(fin, _stirling_rest(np.where(fin, theta, 1.0)), 0.0)
        return -s - 0.5 * LOG2PI - np.log(y) + rest - L * L / sig2 * _expm1_rest(n * L)


def gg_terms(y, a, s, n, order=2, h=1e-4):
    """gg_logpdf and, up to the given order, its first and second derivatives by
    central differences."""
    ll = gg_logpdf(y, a, s, n)
    if order < 1:
        return ll, None, None
    e = np.eye(3) * h

    def f(d):
        return gg_logpdf(y, a + d[0], s + d[1], n + d[2])
    fp, fm = [f(e[i]) for i in range(3)], [f(-e[i]) for i in range(3)]
    d1 = tuple((fp[i] - fm[i]) / (2 * h) for i in range(3))
    if order < 2:
        return ll, d1, None
    d2 = {}
    for i in range(3):
        d2[(i, i)] = (fp[i] - 2 * ll + fm[i]) / h ** 2
        for j in range(i + 1, 3):
            d2[(i, j)] = (f(e[i] + e[j]) - f(e[i] - e[j]) - f(e[j] - e[i])
                          + f(-e[i] - e[j])) / (4 * h * h)
    return ll, d1, d2


def gg_score(y, a, s, n):
    """Normal score of the generalized gamma: the gamma cdf of theta (y/mu)^nu (upper
    tail for nu < 0), Wilson-Hilferty for theta > 1e4 and log-normal at nu = 0."""
    from scipy.special import gammainc, gammaincc, ndtri
    L = np.log(y) - a
    sig = np.exp(s)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        nz = np.where(n == 0, 1.0, n)
        out = np.where(n == 0, L / sig, 3 / (sig * nz) * np.expm1(n * L / 3) + sig * nz / 3)
        theta = 1 / (sig * sig * n * n)
        ex = np.isfinite(theta) & (theta <= 1e4) & np.isfinite(L)
        if np.any(ex):
            th, tz = theta[ex], theta[ex] * np.exp(n[ex] * L[ex])
            P, Q = gammainc(th, tz), gammaincc(th, tz)
            pos = n[ex] > 0
            lo, up = np.where(pos, P, Q), np.where(pos, Q, P)
            out = np.array(out)
            out[ex] = np.where(lo < 0.5, ndtri(lo), -ndtri(up))
    return out


def fit_distribution(Y, designs, terms, init, shape_blocks=(), prior_sd=1.0, bound=None,
                     max_iter=500, tol=1e-9, max_elements=500_000, rho=100.0, rs_iter=0,
                     jobs=None, penalties=(), sp=None, sites=None):
    """Penalized maximum likelihood fit of a distribution for every column of Y.

    Every parameter block b has a linear predictor eta_b = designs[b] @ coef_b;
    terms(y, *etas, order) returns the log-density per observation and, up to the
    given order, its first and second derivatives with respect to the linear
    predictors.  Blocks whose design is the intercept alone (constant shape) pass
    their predictor as a row (1, p), which terms must broadcast.
    Columns are fitted at once by Newton steps: gradient and Hessian are assembled
    by matrix products over observations.  As in the mixed() algorithm of gamlss,
    the first rs_iter iterations can ignore the cross-derivatives between parameter
    blocks (RS: every parameter with its own curvature) before the full Hessian is
    used (CG); for SHASH this was slower without better fits, hence rs_iter=0 by
    default.  Where the Hessian is not negative definite, its eigenvalues are
    replaced by their absolute values (modified Newton), which gives an ascent
    direction with the curvature of the likelihood; the outer product of the scores
    (BHHH), used before, needed several times more steps in skewed voxels.  If the
    bounded predictor is the same for all observations (constant shape), a step that
    moves it across the bound is replaced by the Newton step of the model with the
    penalty, which the plain step overshoots by far; with age-dependent shape, this
    led to lower local maxima.  Steps are shortened until the penalized
    log-likelihood increases (the autostep of gamlss), to the maximum of the
    quadratic through the rejected value, within 0.1 to 0.5 of the last length;
    every trial step is evaluated with its derivatives, so that an accepted step is
    not evaluated again.  Columns stop when the Newton decrement falls below tol per
    observation.  Columns are processed in chunks of max_elements values, in
    parallel threads (jobs, see _jobs); the chunks do not depend on jobs, so the
    results do not either.

    shape_blocks : blocks whose coefficients get N(0, prior_sd^2) priors, which shrink
                   the shape parameters toward the normal distribution
    bound        : (block, lo, hi) soft bound of a linear predictor (quadratic penalty
                   rho outside [lo, hi], e.g. for log tau)
    init         : starting coefficients, one (k_b, p) array per block
    penalties    : quadratic penalties (block, cols, S) of the coefficients cols of a
                   block (penalized splines, random effects), whose smoothing parameters
                   are estimated per column by the extended Fellner-Schall update with
                   the Newton Hessian (_efs_update), starting from sp (n_pen, p) or
                   from the information of the data.  They are updated when the Newton
                   steps have converged for the current values (updates between the
                   steps oscillated); a column has converged when the effective df of
                   the penalized terms then change by less than EDF_TOL
    sites        : dict(code=site column of every observation (-1: none), cols={block:
                   its site columns}), one-hot site columns of some blocks (one column
                   per site in each); the Hessian is then assembled by sums per site and
                   solved in the arrowhead layout (_Arrow), for many sites (not with
                   rs_iter)
    Returns the coefficients (list of (k_b, p)), the log-likelihood (p,) and the
    convergence flags (p,), and with penalties also the smoothing parameters and the
    effective df of the penalized coefficients (n_pen, p).
    """
    n, p = Y.shape
    ks = [D.shape[1] for D in designs]
    off = np.concatenate([[0], np.cumsum(ks)]).astype(int)
    k, nb = int(off[-1]), len(designs)
    const = [D.shape[1] == 1 and bool(np.all(D == 1)) for D in designs]
    prior = np.zeros(k)
    for b in shape_blocks:
        prior[off[b]:off[b + 1]] = 1 / prior_sd ** 2
    coef = np.vstack([np.asarray(c, np.float64) for c in init])
    loglik, conv = np.full(p, np.nan), np.zeros(p, dtype=bool)
    pens = [(off[b] + np.asarray(cols), S) for b, cols, S in penalties]
    npen = len(pens)
    if npen:
        sp_out, edf_out = np.full((npen, p), np.nan), np.full((npen, p), np.nan)
        trS = np.array([np.trace(S) for _, S in pens])
    # Hessians, their systems, solves and traces; in the arrowhead layout with sites
    cr = _Cross(designs, pens, sites if rs_iter == 0 else None)

    def evaluate(B, y, order):
        """Penalized log-likelihood, log-likelihood and the derivatives up to order."""
        etas = [B[off[i]:off[i + 1]] if const[i] else designs[i] @ B[off[i]:off[i + 1]]
                for i in range(nb)]
        ll, d1, d2 = terms(y, *etas, order=order)
        lsum = ll.sum(axis=0)
        pen = 0.5 * np.sum(prior[:, None] * B ** 2, axis=0)
        if bound is not None:
            b, lo, hi = bound
            vh, vl = np.maximum(etas[b] - hi, 0), np.maximum(lo - etas[b], 0)
            pen = pen + 0.5 * rho * np.sum(vh ** 2 + vl ** 2, axis=0) * (n if const[b] else 1)
            if order >= 1:
                d1 = list(d1)
                d1[b] = d1[b] - rho * (vh - vl)
            if order >= 2:
                d2 = dict(d2)
                d2[(b, b)] = d2[(b, b)] - rho * ((vh > 0) | (vl > 0))
        f = lsum - pen
        return np.where(np.isfinite(f), f, -np.inf), lsum, d1, d2

    def gradient(B, d1):
        return np.vstack([designs[i].T @ d1[i] for i in range(nb)]) - prior[:, None] * B

    def system(H, spa, it):
        """Negative Hessians of the penalized log-likelihood with the smoothing parameters
        spa, made positive definite (modified Newton, _Cross.system)."""
        A = cr.negative(H, prior)
        if it < rs_iter:                          # RS: no cross-derivatives
            for i, j in cr.pairs:
                if i != j:
                    A[:, off[i]:off[i + 1], off[j]:off[j + 1]] = 0
                    A[:, off[j]:off[j + 1], off[i]:off[i + 1]] = 0
        return cr.system(A, spa, positive=True)

    # the bounded predictor is the same for all observations (constant shape), so that
    # its steps across the bound can be corrected (bound_step)
    shared = bound is not None and bool(np.all(designs[bound[0]] == designs[bound[0]][0]))

    def bound_step(B, A, g, delta):
        """Newton steps delta (k, m) at B, for the columns in which the shared bounded
        predictor crosses its bound: with the penalty beyond the bound."""
        b, lo, hi = bound
        sl, v = slice(off[b], off[b + 1]), designs[b][0]
        e0, e1 = v @ B[sl], v @ (B[sl] + delta[sl])
        up, down = (e0 <= hi) & (e1 > hi), (e0 >= lo) & (e1 < lo)
        cross = up | down
        if not np.any(cross):
            return delta
        gc = g[:, cross].copy()
        gc[sl] += rho * n * v[:, None] * (np.where(up, hi, lo) - e0)[cross]
        extra = np.broadcast_to(rho * n * np.outer(v, v), (int(cross.sum()), v.size, v.size))
        delta = delta.copy()
        delta[:, cross] = cr.solve(A[cross], gc, extra, b)
        return delta

    step = max(1, int(max_elements // n))

    def run(c0):
        y = np.asarray(Y[:, c0:c0 + step], np.float64)
        B = coef[:, c0:c0 + step].copy()
        pc = B.shape[1]
        f_all, l_all, d1, d2 = evaluate(B, y, 2)
        G, H = gradient(B, d1), cr.assemble(d2, pc)   # at B, for every column
        del d1, d2
        if npen:                # smoothing parameters, scaled to the information at the start
            info = np.abs(cr.diag(H))
            smooth = _Smoothing(
                np.vstack([info[cols].sum(axis=0) for cols, _ in pens]) / trS[:, None],
                cr.rank, cr.ncol, None if sp is None else sp[:, c0:c0 + step])
        active, done_ok = np.arange(pc), np.zeros(pc, dtype=bool)
        for it in range(max_iter):
            if not active.size:
                break
            Ba = B[:, active]
            spa = smooth.sp[:, active] if npen else None
            A = system(H[active], spa, it)
            Ga = G[:, active]
            if npen:
                pg, pv = _pen_terms(pens, Ba, spa)
                Ga = Ga - pg

            def newton(A, cols):
                """Newton steps and decrements of the columns cols (positions in active)
                with their systems A."""
                g = np.where(np.isfinite(Ga[:, cols]), Ga[:, cols], 0)
                d = cr.solve(A, g)
                if shared:
                    d = bound_step(Ba[:, cols], A, g, d)
                return d, np.sum(g * d, axis=0)
            delta, decr = newton(A, slice(None))                 # Newton decrement
            small = (0.5 * decr < tol * n) & (it >= rs_iter)
            if npen and np.any(small):
                # smoothing parameters at the optimum for the current ones (EFS); where
                # they still change, the iteration continues with the new values
                cols = np.flatnonzero(small)
                cols = cols[~smooth.update(active[cols], cr.traces(A[cols]),
                                           _pen_quad(pens, Ba[:, cols]))]
                if cols.size:
                    spa = smooth.sp[:, active]
                    Ac = system(H[active[cols]], spa[:, cols], it)
                    pgc, pv[cols] = _pen_terms(pens, Ba[:, cols], spa[:, cols])
                    Ga[:, cols] = G[:, active[cols]] - pgc
                    delta[:, cols], decr[cols] = newton(Ac, cols)
                    small[cols] = False
            f0, fnew, lnew = f_all[active], f_all[active].copy(), l_all[active].copy()
            if npen:                # penalized objective with the current smoothing parameters
                f0 = f0 - pv
            Bnew, todo, fac = Ba.copy(), np.flatnonzero(~small), np.ones(active.size)
            Gnew, Hnew = G[:, active], H[active]
            for _ in range(30):                 # backtracking, trial steps with derivatives
                if not todo.size:
                    break
                cand = Ba[:, todo] + fac[todo] * delta[:, todo]
                fc, lc, d1, d2 = evaluate(cand, y[:, active[todo]], 2)
                fp = fc - _pen_terms(pens, cand, spa[:, todo])[1] if npen else fc
                good = fp >= f0[todo] - 1e-12 * np.abs(f0[todo])
                if np.any(good):
                    acc = todo[good]
                    Bnew[:, acc], fnew[acc], lnew[acc] = cand[:, good], fc[good], lc[good]
                    Gnew[:, acc] = gradient(cand, d1)[:, good]
                    Hnew[acc] = cr.assemble(d2, todo.size)[good]
                del d1, d2
                fp, todo = fp[~good], todo[~good]
                a, s = fac[todo], decr[todo]
                with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
                    t = 0.5 * s * a * a / (f0[todo] + s * a - fp)   # maximum of the quadratic
                fac[todo] = np.clip(np.where(np.isfinite(t), t, 0.1 * a), 0.1 * a, 0.5 * a)
            B[:, active], f_all[active], l_all[active] = Bnew, fnew, lnew
            G[:, active] = Gnew
            H[active] = Hnew
            stop = small | np.isin(np.arange(active.size), todo)
            done_ok[active[small]] = True
            active = active[~stop]
        coef[:, c0:c0 + step] = B
        loglik[c0:c0 + step] = l_all
        conv[c0:c0 + step] = done_ok
        if npen:
            sp_out[:, c0:c0 + step], edf_out[:, c0:c0 + step] = smooth.sp, smooth.edf

    _map(run, range(0, p, step), jobs)
    coefs = [coef[off[i]:off[i + 1]] for i in range(nb)]
    if npen:
        return coefs, loglik, conv, sp_out, edf_out
    return coefs, loglik, conv


# ---------------------------------------------------------------------------
# Normative model of every feature (NormativeModel)
# ---------------------------------------------------------------------------

class NormativeModel:
    """Normative model (GAMLSS) for every feature.

    mu        = 1 + ns(age, df_mu) + male + site + covariates   (site: fixed effects)
    log sigma = 1 + ns(age, df_sigma) + male [+ site] + covariates   (site: site_sd)
    shape     = 1 [+ ns(age, shape_df)]                         (shash: nu, log tau; gg: nu)

    family 'normal' (the brain age models), 'shash' (SHASHo2) or 'gg' (generalized
    gamma with log links for mu and sigma; positive data only).  The normal model is
    fitted by the RS algorithm (fit_location_scale).  shash and gg start from it (gg
    from the normal model of log y, its log-normal limit) and are refined by
    fit_distribution.  Normal priors with SD shape_prior shrink the shape parameters
    toward the normal distribution (gg: log-normal), and tau is kept within
    [TAU_MIN, tau_max].  With shape_df > 0, age-dependent shape is used for a feature
    only where BIC prefers it over constant shape.

    Covariates (cov: columns of C) enter as natural splines with cov.df degrees
    of freedom (1 = linear), centred at their training median, so that the model
    without covariates (C=None) refers to median covariates.  Covariates that are
    constant or collinear with the rest of the design are not used.  Predictions
    condition on every subject's own covariates (missing values: median) and use
    the size-weighted mean of the training sites (as ComBat's stand_mean),
    optionally adapted to a new site by adapt() (location and scale of the z-scores).
    With site_sd, the sites also enter log sigma, and predictions use the
    size-weighted mean of these effects as well.

    penalized   : the age splines of mu and log sigma get a penalty on their
                  curvature (integrated squared second derivative), with smoothing
                  parameters estimated for every feature (REML by the extended
                  Fellner-Schall method); df_mu and df_sigma are then the basis sizes
    site_random : the sites are random effects (one column per site with a normal
                  prior whose variance is estimated for every feature, the same
                  method), in mu and, with site_sd, in log sigma; small sites are
                  shrunk toward the mean, and predictions for a new site use the
                  population mean (effects 0) instead of the size-weighted mean
    """

    def __init__(self, df_mu=5, df_sigma=3, cov=None, max_iter=2000, tol=1e-6,
                 family='normal', shape_df=0, tau_max=2.0, shape_prior=1.0, jobs=None,
                 site_sd=False, penalized=False, site_random=False):
        if family not in FAMILIES:
            raise ValueError(f"Unknown family {family!r}; use one of {', '.join(FAMILIES)}.")
        self.df_mu, self.df_sigma = df_mu, df_sigma
        self.site_sd = bool(site_sd)
        self.penalized, self.site_random = bool(penalized), bool(site_random)
        self.cov = cov or Covariates()
        self.max_iter, self.tol = max_iter, tol
        self.family, self.shape_df = family, int(shape_df)
        self.tau_max, self.shape_prior = float(tau_max), float(shape_prior)
        self.jobs = jobs                 # threads of the fits (_jobs)
        self.kappa = self.lam = None
        self.basis_shape = None
        self.sp = self.edf = None        # smoothing parameters and effective df (_penalties)
        self.sp_names = []

    def _cov_columns(self, C, n, names):
        """Spline bases (n, k) of the covariates names, centred at their median."""
        cols = []
        for nm in names:
            b, med = self.cov_basis[nm], self.cov_median[nm]
            if C is None:
                cols.append(np.zeros((n, b.df)))
                continue
            x = np.asarray(C[:, self.cov.names.index(nm)], dtype=np.float64)
            x = np.where(np.isfinite(x), x, med)
            cols.append(b(x) - b(np.array([med])))
        return np.hstack(cols) if cols else np.zeros((n, 0))

    def _design(self, age, male, site=None, C=None):
        n = len(age)
        one = np.ones((n, 1))
        X = [one, self.basis_mu(age)]
        W = [one, self.basis_sigma(age)]
        if self.use_male:
            X.append(np.asarray(male, dtype=np.float64)[:, None])
            W.append(np.asarray(male, dtype=np.float64)[:, None])
        if len(self.site_levels) > 1:
            if self.site_random:     # one column per site; a new site: effects 0
                S = (np.zeros((n, len(self.site_levels))) if site is None else
                     (np.asarray(site)[:, None] == self.site_levels[None, :]).astype(float))
            elif site is None:     # reference: size-weighted mean of the sites
                S = np.repeat(self.site_props[None, 1:], n, axis=0)
            else:
                codes = np.searchsorted(self.site_levels, site)
                S = (codes[:, None] == np.arange(1, len(self.site_levels))).astype(float)
            X.append(S)
            if self.site_sd:
                W.append(S)
        X.append(self._cov_columns(C, n, self.cov_mean))      # covariates are the last
        W.append(self._cov_columns(C, n, self.cov_sd))        # columns (cov_effects)
        return np.hstack(X), np.hstack(W)

    def _shape_design(self, age):
        one = np.ones((len(age), 1))
        return one if self.basis_shape is None else np.hstack([one, self.basis_shape(age)])

    def _sites(self, site):
        """Site columns of the designs (_design) for the arrowhead layout of the fits:
        dict(code=site column of every subject (-1: the reference site of fixed effects),
        cols={0: of X, 1: of W}), or None with fewer than SITE_ARROW site columns."""
        L = len(self.site_levels)
        n_cols = L if self.site_random else L - 1
        if L < 2 or n_cols < SITE_ARROW:
            return None
        code = np.searchsorted(self.site_levels, site) - (0 if self.site_random else 1)
        cols = {}
        for blk, basis, used in ((0, self.basis_mu, True), (1, self.basis_sigma, self.site_sd)):
            if used:
                first = 1 + basis.df + int(self.use_male)
                cols[blk] = np.arange(first, first + n_cols)
        return dict(code=code, cols=cols)

    def _penalties(self):
        """Penalties (cols, S) of the columns of the designs X and W (_design): the
        curvature of the age splines (penalized) and the site effects (site_random),
        and their names."""
        pen_x, pen_w, names = [], [], []
        L = len(self.site_levels) if len(self.site_levels) > 1 else 0
        for part, basis, pens, sites in (('mu', self.basis_mu, pen_x, True),
                                         ('sigma', self.basis_sigma, pen_w, self.site_sd)):
            if self.penalized and basis.df > 1:
                pens.append((np.arange(1, 1 + basis.df), basis.penalty()))
                names.append(f'{part} age')
            if self.site_random and L and sites:
                first = 1 + basis.df + int(self.use_male)
                pens.append((np.arange(first, first + L), np.eye(L)))
                names.append(f'{part} site')
        return (pen_x, pen_w), names

    def _setup(self, age, male, site, C=None):
        """Bases of age and covariates, sites and sex coding of the training data;
        drops constant and collinear covariates; returns site."""
        n = len(age)
        site = np.zeros(n, dtype=int) if site is None else np.asarray(site)
        self.site_levels, counts = np.unique(site, return_counts=True)
        self.site_props = counts / n
        self.use_male = np.unique(male).size > 1
        self.basis_mu = NaturalSpline(age, self.df_mu)
        self.basis_sigma = NaturalSpline(age, self.df_sigma)
        self.basis_shape = (NaturalSpline(age, self.shape_df)
                            if self.family != 'normal' and self.shape_df > 0 else None)
        self.cov_basis, self.cov_median = {}, {}
        self.cov_mean, self.cov_sd = [], []
        if not self.cov.names:
            return site
        if C is None or C.shape[1] != len(self.cov.names):
            raise ValueError(f"The normative model needs the covariates {', '.join(self.cov.names)}.")
        for j, nm in enumerate(self.cov.names):
            x = np.asarray(C[:, j], dtype=np.float64)
            if not np.all(np.isfinite(x)):
                raise ValueError(f"Covariate {nm} has missing values in the training data.")
            if x.max() > x.min():
                self.cov_basis[nm] = NaturalSpline(x, self.cov.df)
                self.cov_median[nm] = float(np.median(x))
            else:
                _note(f"Covariate {nm} is constant in the training data and not used.")
        X, W = self._design(age, male, site)
        for names, M, used, part in ((self.cov.mean, X, self.cov_mean, 'mean'),
                                     (self.cov.sd, W, self.cov_sd, 'log SD')):
            r = _rank(M)
            for nm in names:
                if nm not in self.cov_basis:
                    continue
                cols = self._cov_columns(C, n, [nm])
                Mn = np.hstack([M, cols])
                rn = _rank(Mn)
                if rn == r + cols.shape[1]:
                    M, r = Mn, rn
                    used.append(nm)
                else:
                    _note(f"Covariate {nm} is collinear with the design of the {part} "
                          "and not used there.")
        return site

    def fit(self, Y, age, male, site=None, verbose=False, C=None, mask=None):
        """Fit to the features of Y (n, n_features) that are finite, not constant
        and, if given, in mask (n_features,) (e.g. feature_mask)."""
        site = self._setup(age, male, site, C)

        ok = np.all(np.isfinite(Y), axis=0) & _varies(Y)
        if mask is not None:
            ok &= np.asarray(mask, dtype=bool)
        if self.family == 'gg':
            pos = np.zeros(Y.shape[1], dtype=bool)
            pos[ok] = np.min(Y[:, ok], axis=0) > 0
            if np.any(ok & ~pos):
                _note(f"gg: {int(np.sum(ok & ~pos))} feature(s) with values <= 0 are not modelled.")
            ok &= pos
        self.valid = np.flatnonzero(ok)
        self.n_features = Y.shape[1]

        X, W = self._design(age, male, site, C)
        pen, self.sp_names = self._penalties()
        t0 = time.time()
        Yv = Y[:, self.valid]
        if self.family == 'gg':
            Yv = np.log(np.asarray(Yv, np.float64))
        sites = self._sites(site)
        res = fit_location_scale(Yv, X, W, self.max_iter, self.tol, jobs=self.jobs,
                                 penalties=pen if self.sp_names else None, sites=sites)
        self.beta, self.theta, conv = res[:3]
        self.sp, self.edf = res[3:] if self.sp_names else (None, None)
        self.converged = conv
        if verbose:
            print(f"    normative model: {self.valid.size} features, "
                  f"{int(np.sum(~conv))} not converged ({time.time() - t0:.1f}s)"
                  + self._describe_penalties())
        self.offset = np.zeros(self.valid.size)
        self.scale = np.ones(self.valid.size)
        if self.family != 'normal':
            self._fit_shape(Y[:, self.valid], age, X, W, verbose, pen, sites)
        return self

    def _describe_penalties(self):
        """Median effective df of the penalized terms, for messages."""
        if not self.sp_names:
            return ''
        return '; median effective df: ' + ', '.join(
            f"{nm} {np.nanmedian(e):.1f}" for nm, e in zip(self.sp_names, self.edf))

    def _fit_shape(self, Y, age, X, W, verbose=False, pen=((), ()), sites=None):
        """shash or gg from the normal start by penalized ML (fit_distribution), with
        the penalties pen (_penalties) and the smoothing parameters of the normal fit
        as start, and the site columns sites (_sites)."""
        t0 = time.time()
        Y = np.asarray(Y, np.float64)
        n, p = Y.shape
        V = self._shape_design(age)
        shash = self.family == 'shash'
        nshape = 2 if shash else 1
        if shash:                       # standardized data, start at nu = 0, tau = 1
            c, s = Y.mean(axis=0), Y.std(axis=0)
            Ys = (Y - c) / s
            b0 = self.beta / s
            b0[0] -= c / s
            t0_ = self.theta.copy()
            t0_[0] -= np.log(s)
            terms, bound = shash_terms, (3, np.log(TAU_MIN), np.log(self.tau_max))
        else:                           # scaled data, start at the log-normal limit
            s = np.exp(np.mean(np.log(Y), axis=0))
            Ys = Y / s
            b0 = self.beta.copy()
            b0[0] -= np.log(s)
            t0_ = self.theta.copy()
            terms, bound = gg_terms, None
        blocks = list(range(2, 2 + nshape))
        penalties = [(0, cols, S) for cols, S in pen[0]] + [(1, cols, S) for cols, S in pen[1]]
        kw = dict(jobs=self.jobs, sites=sites)
        if penalties:                   # shash: mu in units of s, smoothing parameters * s^2
            mu_pen = (np.arange(len(penalties)) < len(pen[0]))[:, None]
            unit = np.where(mu_pen, s[None] ** 2 if shash else 1.0, 1.0)
            kw.update(penalties=penalties, sp=self.sp * unit)
        res = fit_distribution(Ys, [X, W] + [V[:, :1]] * nshape, terms,
                               [b0, t0_] + [np.zeros((1, p))] * nshape,
                               blocks, self.shape_prior, bound, **kw)
        coef, ll, conv = res[:3]
        pad = [np.vstack([c_, np.zeros((V.shape[1] - 1, p))]) for c_ in coef[2:]]
        self.shape_age = np.zeros(p, dtype=bool)
        if penalties:
            sp, edf = res[3:]
        if V.shape[1] > 1:              # age-dependent shape where BIC prefers it
            if penalties:
                kw['sp'] = sp
            res2 = fit_distribution(Ys, [X, W] + [V] * nshape, terms,
                                    coef[:2] + pad, blocks, self.shape_prior, bound, **kw)
            coef2, ll2, conv2 = res2[:3]
            use = 2 * (ll2 - ll) > nshape * (V.shape[1] - 1) * np.log(n)
            coef[:2] = [np.where(use, a2, a1) for a1, a2 in zip(coef[:2], coef2[:2])]
            pad = [np.where(use, a2, a1) for a1, a2 in zip(pad, coef2[2:])]
            conv = np.where(use, conv2, conv)
            if penalties:
                sp, edf = (np.where(use, a2, a1) for a1, a2 in zip((sp, edf), res2[3:]))
            self.shape_age = use
        if penalties:
            self.sp, self.edf = sp / unit, edf
        b, t = coef[0], coef[1]
        if shash:
            b = b * s
            b[0] += c
            t = t.copy()
            t[0] += np.log(s)
        else:
            b = b.copy()
            b[0] += np.log(s)
        self.beta, self.theta = b, t
        self.kappa = pad[0]
        self.lam = pad[1] if shash else None
        self.shape_converged = self.converged = conv
        if verbose:
            print(f"    {self.family}: {p} features, {int(np.sum(~conv))} not converged, "
                  f"{int(np.sum(self.shape_age))} with age-dependent shape ({time.time() - t0:.1f}s)"
                  + self._describe_penalties())

    def _normal_only(self):
        if self.family != 'normal':
            raise ValueError(f"Only defined for the normal family, not {self.family!r}.")

    def mu_sigma(self, age, male, site=None, cols=None, C=None):
        """mu and sigma (n, p_valid) at the given ages and covariates C; cols selects
        valid features (normal family)."""
        self._normal_only()
        cols = slice(None) if cols is None else cols
        X, W = self._design(np.atleast_1d(age), np.atleast_1d(male), site, C)
        sd = np.exp(W @ self.theta[:, cols])
        mu = X @ self.beta[:, cols] + self.offset[cols] * sd
        return mu, sd * self.scale[cols]

    def base_mu_sigma(self, age, male, cols=None):
        """Unadapted mu and sigma (n, p_valid) at the reference site and median
        covariates (male may be a scalar; normal family)."""
        self._normal_only()
        cols = slice(None) if cols is None else cols
        age = np.atleast_1d(age)
        X, W = self._design(age, np.broadcast_to(np.atleast_1d(male), age.shape))
        return X @ self.beta[:, cols], np.exp(W @ self.theta[:, cols])

    def cov_effects(self, C, cols=None):
        """Effects of the covariates C on mu and on log sigma (n, p_valid) relative
        to median covariates; None if the model has no such covariates."""
        self._normal_only()
        cols = slice(None) if cols is None else cols
        Xc = self._cov_columns(C, len(C), self.cov_mean)
        Wc = self._cov_columns(C, len(C), self.cov_sd)
        m = Xc @ self.beta[len(self.beta) - Xc.shape[1]:, cols] if Xc.shape[1] else None
        lw = Wc @ self.theta[len(self.theta) - Wc.shape[1]:, cols] if Wc.shape[1] else None
        return m, lw

    def zscores(self, Y, age, male, site=None, C=None):
        """Normative deviation maps (n, p_valid): z-scores (normal) or normal scores
        (shash, gg) at the given ages, adapted to a new site by adapt()."""
        if self.family == 'normal':
            mu, sd = self.mu_sigma(age, male, site, C=C)
            return (Y[:, self.valid] - mu) / sd
        age = np.atleast_1d(age)
        X, W = self._design(age, np.atleast_1d(male), site, C)
        V = self._shape_design(age)
        Yv = np.asarray(Y[:, self.valid], np.float64)
        a, s, nu = X @ self.beta, W @ self.theta, V @ self.kappa
        if self.family == 'shash':
            z = shash_score(Yv, a, s, nu, V @ self.lam)
        else:
            with np.errstate(invalid='ignore', divide='ignore'):
                z = gg_score(Yv, a, s, nu)
        return (z - self.offset) / self.scale

    def adapt(self, Y, age, male, C=None, shift=None):
        """Adapt to a new site using its control subjects.

        Removes the mean and scales the SD of the controls' z-scores to 0 and 1
        (the ComBat location/scale step without empirical Bayes).  shift (n, p_valid)
        is subtracted from their z-scores first (nuisance effects, VoxelModel.zmaps).
        """
        self.offset[:] = 0
        self.scale[:] = 1
        z = self.zscores(Y, age, male, C=C)
        if shift is not None:
            z = z - shift
        self.offset = np.nanmean(z, axis=0)
        self.scale = np.nanstd(z, axis=0, ddof=1)
        self.scale[~(self.scale > 0)] = 1
        self.offset[~np.isfinite(self.offset)] = 0

    def copy(self):
        """Copy that shares the fitted parameters but has its own site adaptation."""
        new = copy.copy(self)
        new.offset, new.scale = self.offset.copy(), self.scale.copy()
        return new

    def get_state(self):
        used = list(self.cov_basis)
        s = dict(
            df_mu=self.df_mu, df_sigma=self.df_sigma, cov=asdict(self.cov),
            use_male=bool(self.use_male), site_levels=np.asarray(self.site_levels),
            site_props=np.asarray(self.site_props, dtype=np.float64),
            basis_mu=self.basis_mu.get_state(), basis_sigma=self.basis_sigma.get_state(),
            cov_used=used, cov_basis=[self.cov_basis[nm].get_state() for nm in used],
            cov_median=[self.cov_median[nm] for nm in used],
            cov_mean=list(self.cov_mean), cov_sd=list(self.cov_sd),
            n_features=int(self.n_features), valid=self.valid, beta=self.beta,
            theta=self.theta, offset=self.offset, scale=self.scale,
            converged=np.asarray(self.converged, dtype=bool), family=self.family,
            shape_df=self.shape_df, tau_max=self.tau_max, shape_prior=self.shape_prior,
            site_sd=bool(self.site_sd), penalized=bool(self.penalized),
            site_random=bool(self.site_random), sp_names=list(self.sp_names))
        if self.sp_names:
            s.update(sp=self.sp, edf=self.edf)
        if self.family != 'normal':
            s.update(kappa=self.kappa, shape_age=self.shape_age,
                     basis_shape=None if self.basis_shape is None else self.basis_shape.get_state())
            if self.lam is not None:
                s['lam'] = self.lam
        return s

    @classmethod
    def from_state(cls, s):
        self = cls(s['df_mu'], s['df_sigma'], Covariates.from_state(s['cov']),
                   family=s.get('family', 'normal'), shape_df=s.get('shape_df', 0),
                   tau_max=s.get('tau_max', 2.0), shape_prior=s.get('shape_prior', 1.0),
                   site_sd=s.get('site_sd', False),     # older models: site in mu only,
                   penalized=s.get('penalized', False),  # fixed df and fixed site effects
                   site_random=s.get('site_random', False))
        self.sp_names = list(s.get('sp_names', []))
        if self.sp_names:
            self.sp = np.asarray(s['sp'], dtype=np.float64)
            self.edf = np.asarray(s['edf'], dtype=np.float64)
        self.use_male = bool(s['use_male'])
        self.site_levels = np.asarray(s['site_levels']).ravel()
        self.site_props = np.asarray(s['site_props'], dtype=np.float64).ravel()
        self.basis_mu = NaturalSpline.from_state(s['basis_mu'])
        self.basis_sigma = NaturalSpline.from_state(s['basis_sigma'])
        self.cov_basis = {nm: NaturalSpline.from_state(b)
                          for nm, b in zip(s['cov_used'], s['cov_basis'])}
        self.cov_median = {nm: float(v) for nm, v in zip(s['cov_used'], s['cov_median'])}
        self.cov_mean, self.cov_sd = list(s['cov_mean']), list(s['cov_sd'])
        self.n_features = int(s['n_features'])
        self.valid = np.asarray(s['valid']).astype(np.int64).ravel()
        self.beta, self.theta = np.asarray(s['beta']), np.asarray(s['theta'])
        self.offset = np.array(s['offset'], dtype=np.float64).ravel()
        self.scale = np.array(s['scale'], dtype=np.float64).ravel()
        conv = s.get('converged')                  # not in models of BA_ndm.py
        self.converged = (np.ones(self.valid.size, dtype=bool) if conv is None
                          else np.asarray(conv).astype(bool).ravel())
        if self.family != 'normal':
            self.shape_converged = self.converged
            self.kappa = np.asarray(s['kappa'], dtype=np.float64)
            self.lam = np.asarray(s['lam'], dtype=np.float64) if 'lam' in s else None
            self.shape_age = np.asarray(s['shape_age']).astype(bool).ravel()
            self.basis_shape = (None if s.get('basis_shape') is None
                                else NaturalSpline.from_state(s['basis_shape']))
        return self


# ---------------------------------------------------------------------------
# Several sites of test data: shrunk offsets and a common scale
# ---------------------------------------------------------------------------

def site_codes(site, names=()):
    """Codes 0..k-1 of the site labels of test subjects and the names of the k sites
    (names[label] of Data.site_names, else the label)."""
    levels, code = np.unique(np.asarray(site), return_inverse=True)
    names = tuple(str(names[lv]) if 0 <= lv < len(names) else str(lv)
                  for lv in levels.astype(np.int64))
    return code.astype(np.int64), names


def _site_sums(W, code, k):
    """Number, mean and within-site sum of squares (k, p) of the finite values of W
    (n, p) of every site code 0..k-1."""
    fin = np.isfinite(W)
    n, mean, ssw = (np.zeros((k, W.shape[1])) for _ in range(3))
    for s in range(k):
        rows = code == s
        f, w = fin[rows], np.where(fin[rows], W[rows], 0.0)
        n[s] = f.sum(axis=0)
        mean[s] = w.sum(axis=0) / np.maximum(n[s], 1)
        ssw[s] = np.where(f, (w - mean[s]) ** 2, 0.0).sum(axis=0)
    return n, mean, ssw


def _site_shrinkage(n, mean, ssw):
    """Shrunk site offsets o (k, ...), common scale (...) and shrinkage factors lam
    (k, ...) from the number n, mean and within-site sum of squares ssw (k, ...) of
    the values of the controls of k sites (site_adaptation)."""
    has = n > 0
    N, K = n.sum(axis=0), has.sum(axis=0)
    with np.errstate(invalid='ignore', divide='ignore'):
        m = np.where(has, n * mean, 0.0).sum(axis=0) / N
        dev = np.where(has, mean - m, 0.0)
        sig2 = np.where(N > K, ssw.sum(axis=0) / (N - K), np.nan)
        tau2 = (((n * dev ** 2).sum(axis=0) - (K - 1) * sig2)
                / (N - (n ** 2).sum(axis=0) / N))
        tau2 = np.where((K > 1) & np.isfinite(tau2), np.maximum(tau2, 0.0), 0.0)
        lam = tau2 / (tau2 + sig2 / n)
        lam = np.where(has & np.isfinite(lam), lam, 0.0)
        rss = ssw.sum(axis=0) + (n * (1 - lam) ** 2 * dev ** 2).sum(axis=0)
        edf = 1 + (lam * (1 - n / N)).sum(axis=0)     # trace of the fit of the offsets
        scale = np.sqrt(rss / (N - edf))
    return m + lam * dev, scale, lam


def site_adaptation(W, code, k):
    """Adaptation to k test sites from the values W (n_c, p) of their controls, such as
    their normal scores, at the site codes code (n_c,) in 0..k-1.

    Every feature gets random site intercepts: the mean m_s of the n_s controls of a
    site is shrunk toward the mean m of all controls,

        o_s = m + lam_s (m_s - m),   lam_s = tau^2 / (tau^2 + sigma^2 / n_s),

    with the within-site variance sigma^2 and the between-site variance tau^2 >= 0 of
    the one-way analysis of variance (method of moments).  Sites without controls
    get m.  The scale is common to all sites: the SD of the controls around the
    offsets of their sites, with n_c - edf degrees of freedom, where edf = 1 +
    sum_s lam_s (1 - n_s / n_c) is the trace of the fit of the offsets.  With one
    site, o and the scale are the mean and SD of the controls (NormativeModel.adapt).
    Returns o (k, p), the scale (p,) and lam (k, p).
    """
    o, scale, lam = _site_shrinkage(*_site_sums(np.asarray(W, dtype=np.float64), code, k))
    o[~np.isfinite(o)] = 0
    scale[~(np.isfinite(scale) & (scale > 0))] = 1
    return o, scale, lam


def _site_loo_scores(W, Z0, code, k, size=2_000_000):
    """Leave-one-out scores of the controls of k sites: z_i = (Z0_i - o_-i) / r_-i,
    where the offset of the site of control i and the common scale come from
    site_adaptation of the other controls' values W (n_c, p).  Removing control i
    changes the number, mean and within-site sum of squares of its site only, so all
    other sites keep theirs (exact, in closed form).  NaN where fewer than two other
    controls have a value.  Features are processed in chunks of about size values
    per (k, controls of a site) array."""
    W, Z0 = np.asarray(W, dtype=np.float64), np.asarray(Z0, dtype=np.float64)
    n, mean, ssw = _site_sums(W, code, k)
    out = np.full(W.shape, np.nan)
    for s in range(k):
        rows = np.flatnonzero(code == s)
        if not rows.size:
            continue
        step = max(1, size // (k * rows.size))
        for c0 in range(0, W.shape[1], step):
            c = slice(c0, c0 + step)
            f = np.isfinite(W[rows, c])
            w = np.where(f, W[rows, c], 0.0)
            n1 = n[s, c] - f
            with np.errstate(invalid='ignore', divide='ignore'):
                m1 = np.where(n1 > 0, (n[s, c] * mean[s, c] - w) / n1, 0.0)
                ss1 = np.where(n1 > 0, ssw[s, c] - f * (w - mean[s, c]) ** 2 * n[s, c] / n1,
                               0.0)
            shape = (k, rows.size, n1.shape[1])
            nn, mm, ss = (np.array(np.broadcast_to(a[:, None, c], shape))
                          for a in (n, mean, ssw))
            nn[s], mm[s], ss[s] = n1, m1, np.maximum(ss1, 0.0)
            o, scale, _ = _site_shrinkage(nn, mm, ss)
            o = np.where(np.isfinite(o[s]), o[s], 0.0)
            scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)
            ok = nn.sum(axis=0) >= 2
            out[rows, c] = np.where(ok, (Z0[rows, c] - o) / scale, np.nan)
    return out


def _shared_sites(test):
    """Test inputs of all models (Data) with the same sites: those of the inputs from
    several sites, which must split the subjects in the same way, e.g. gm.mat with
    A.mat+B.mat.  Unchanged if no input has several sites."""
    multi = [d for d in test if np.unique(d.site).size > 1]
    if not multi:
        return test
    ref = multi[0]
    for d in multi[1:]:
        pairs = set(zip(np.asarray(ref.site).tolist(), np.asarray(d.site).tolist()))
        if not len(pairs) == np.unique(ref.site).size == np.unique(d.site).size:
            raise ValueError(f"{d.name} and {ref.name} join different sites of the test "
                             "subjects; give the sites with --test-site.")
    return [replace(d, site=ref.site, site_names=ref.site_names) for d in test]


def _site_folds(code, k, rng):
    """Folds 0..k-1 of subjects with the site codes code, stratified by site: the
    subjects of every site are spread evenly over the folds."""
    order = np.concatenate([rng.permutation(np.flatnonzero(code == s))
                            for s in np.unique(code)])
    fold = np.empty(code.size, dtype=np.int64)
    fold[order] = np.arange(code.size) % k
    return fold


def read_sites(path, n):
    """Sites of n test subjects (--test-site): a text file with one label per line in
    the order of the mat-files, text or numbers, without header.  Returns the codes
    0..k-1 and the names of the sites, in numerical order if all labels are numbers."""
    with open(os.path.expanduser(path)) as f:
        labels = [ln.strip().strip('"\'') for ln in f
                  if ln.strip() and not ln.lstrip().startswith('#')]
    if len(labels) != n:
        raise ValueError(f"--test-site has {len(labels)} labels for {n} test subjects (one "
                         "per line, in the order of the mat-files, without header).")
    missing = sum(lab.lower() in ('', 'nan', 'na') for lab in labels)
    if missing:
        raise ValueError(f"--test-site contains {missing} missing label(s) (empty, NaN or NA).")
    try:
        keys = [float(lab) for lab in labels]
    except ValueError:
        keys = labels
    levels = sorted(set(keys))
    index = {key: j for j, key in enumerate(levels)}
    names = {}
    for lab, key in zip(labels, keys):
        names.setdefault(index[key], lab)
    return (np.array([index[key] for key in keys], dtype=np.int64),
            tuple(names[j] for j in range(len(levels))))


# ---------------------------------------------------------------------------
# NormBrainAGE: brain age from inverted normative models (NDMBrainAge)
# ---------------------------------------------------------------------------

def _affine_profile(w, mu, sd):
    """Maximum likelihood a, b (per column) of w ~ N(a + b mu, (b sd)^2)."""
    q = 1 / sd ** 2
    Q = q.sum(axis=0)
    wbar, mbar = (q * w).sum(axis=0) / Q, (q * mu).sum(axis=0) / Q
    dw = w - wbar
    Sww = (q * dw ** 2).sum(axis=0)
    Swm = (q * dw * (mu - mbar)).sum(axis=0)
    c = (Swm + np.sqrt(Swm ** 2 + 4 * w.shape[0] * Sww)) / (2 * Sww)   # c = 1 / b
    return (c * wbar - mbar) / c, 1 / c


def _warp_loglik(x, mu, sd, eps, delta, prior):
    """Log-likelihood per column of x warped by w = sinh(delta asinh(x) - eps):
    sum_i log N(w_i; mu_i, sd_i) + log dw/dx_i without the terms that are
    constant in the warp (-log sd, constants), plus the prior."""
    t = delta * np.arcsinh(x) - eps
    ll = -0.5 * ((np.sinh(t) - mu) / sd) ** 2 + np.log(np.cosh(t))
    return ll.sum(axis=0) + x.shape[0] * np.log(delta) - 0.5 * (eps ** 2 + np.log(delta) ** 2) / prior


def fit_warp(x, mu, sd, eps, delta, n_iter=20, prior=9.0, tol=1e-6):
    """Update the sinh-arcsinh warp w = sinh(delta asinh(x) - eps) of every column of x.

    x (n, p) standardized data; mu, sd (n, p) location and scale of the warped
    data.  Maximizes sum_i [log N(w_i; mu_i, sd_i) + log dw/dx_i] with a weak
    normal prior (variance prior) on eps and log(delta) centred on the identity
    warp.  Damped Newton steps in (eps, eta = log delta) with step halving, so the
    objective never decreases.  Returns eps, delta (p,).
    """
    n = x.shape[0]
    u = np.arcsinh(x)
    eps = np.array(eps, dtype=np.float64)
    eta = np.log(np.asarray(delta, dtype=np.float64))
    ll = _warp_loglik(x, mu, sd, eps, np.exp(eta), prior)
    active = np.arange(x.shape[1])
    for _ in range(n_iter):
        if not active.size:
            break
        ua, m, s2 = u[:, active], mu[:, active], sd[:, active] ** 2
        e, de = eps[active], np.exp(eta[active])
        t = de * ua - e
        c, w = np.cosh(t), np.sinh(t)
        th, sech2 = np.tanh(t), 1 / c ** 2
        r = (w - m) / s2
        c2s = c ** 2 / s2
        g_e = np.sum(r * c - th, axis=0) - e / prior
        g_d = np.sum(-r * ua * c + th * ua, axis=0) + n / de
        h_ee = np.sum(-c2s - r * w + sech2, axis=0) - 1 / prior
        h_ed = np.sum(ua * c2s + r * w * ua - ua * sech2, axis=0)
        h_dd = np.sum(ua ** 2 * (-c2s - r * w + sech2), axis=0) - n / de ** 2

        # derivatives with respect to (eps, eta = log delta)
        g_h = de * g_d - eta[active] / prior
        h_eh = de * h_ed
        h_hh = de ** 2 * h_dd + de * g_d - 1 / prior

        # make the Hessian negative definite (Levenberg damping), then Newton step
        lam_max = 0.5 * (h_ee + h_hh) + np.sqrt(0.25 * (h_ee - h_hh) ** 2 + h_eh ** 2)
        damp = np.maximum(0, lam_max + 1e-6 * n)
        h11, h12, h22 = h_ee - damp, h_eh, h_hh - damp
        det = h11 * h22 - h12 * h12
        step_e = -(h22 * g_e - h12 * g_h) / det
        step_h = -(-h12 * g_e + h11 * g_h) / det
        acc = np.zeros(active.size, dtype=bool)
        new_e, new_h = e.copy(), eta[active].copy()
        f = np.ones(active.size)
        for _ in range(15):                        # step halving
            todo = ~acc
            if not todo.any():
                break
            ce = np.clip(e[todo] + f[todo] * step_e[todo], -5, 5)
            ch = np.clip(eta[active][todo] + f[todo] * step_h[todo], np.log(0.1), np.log(10))
            cols = active[todo]
            lln = _warp_loglik(x[:, cols], mu[:, cols], sd[:, cols], ce, np.exp(ch), prior)
            better = lln >= ll[cols]
            idx = np.flatnonzero(todo)
            new_e[idx[better]], new_h[idx[better]] = ce[better], ch[better]
            ll[cols[better]] = lln[better]
            acc[idx[better]] = True
            f[idx[~better]] *= 0.5
        change = np.maximum(np.abs(new_e - e), np.abs(new_h - eta[active]))
        eps[active], eta[active] = new_e, new_h
        active = active[acc & (change > tol)]
    return eps, np.exp(eta)


class Warp:
    """Sinh-arcsinh warp of every feature, fitted jointly with the normative model.

    As in warped Bayesian linear regression, every feature is standardized and
    warped by w = sinh(delta asinh(x) - eps), and the warped data follow the
    location-scale model of NormativeModel.  The parameters are estimated by
    block-coordinate ascent on the joint likelihood, per feature until the
    log-likelihood gains less than tol per subject (at most max_outer rounds):

    1. Newton steps for (eps, delta) given location and scale (fit_warp)
    2. the location and scale are carried over to the new warp by the best
       affine rescaling a + b mu, b sd (closed form), then updated by a few
       warm-started RS iterations (fit_location_scale).

    Cheap rounds converge much faster than refitting the normative model to
    convergence each time, and the carry-over removes most of the coupling
    between the warp and the overall location and scale.  (Optimizing the warp
    over the affine rescaling within step 1 instead converges to poorer
    stationary points.)  The warp does not depend on age, so its Jacobian is
    constant in the brain age likelihood; the warped data simply replace the raw
    data in all models.
    """

    def __init__(self, df_mu=5, df_sigma=3, max_outer=40, tol=1e-5, prior=9.0,
                 warp_iter=2, rs_iter=3, chunk=4000, cov=None, site_sd=False,
                 penalized=False, site_random=False):
        self.df_mu, self.df_sigma = df_mu, df_sigma
        self.max_outer, self.tol, self.prior = max_outer, tol, prior
        self.warp_iter, self.rs_iter, self.chunk = warp_iter, rs_iter, chunk
        self.cov, self.site_sd = cov or Covariates(), bool(site_sd)
        self.penalized, self.site_random = bool(penalized), bool(site_random)

    def fit(self, Y, age, male, site=None, verbose=False, C=None, mask=None):
        finite = np.all(np.isfinite(Y), axis=0)
        sd = np.zeros(Y.shape[1])
        sd[finite] = np.std(Y[:, finite], axis=0)
        ok = finite & (sd > 0) & _varies(Y)
        if mask is not None:
            ok &= np.asarray(mask, dtype=bool)
        self.valid = np.flatnonzero(ok)
        self.center = np.mean(Y[:, self.valid], axis=0, dtype=np.float64)
        self.sd = sd[self.valid]
        self.eps = np.zeros(self.valid.size)
        self.delta = np.ones(self.valid.size)
        design = NormativeModel(self.df_mu, self.df_sigma, self.cov, site_sd=self.site_sd,
                                penalized=self.penalized, site_random=self.site_random)
        site = design._setup(age, male, site, C)
        X, W = design._design(age, male, site, C)
        pen, names = design._penalties()
        pen, sites = (pen if names else None), design._sites(site)
        n = len(age)
        ll_start, ll_end, rounds = 0.0, 0.0, 0
        t0 = time.time()
        for c0 in range(0, self.valid.size, self.chunk):
            cols = np.arange(c0, min(c0 + self.chunk, self.valid.size))
            x = self._standardize(Y, cols)
            res = fit_location_scale(x, X, W, penalties=pen, sites=sites)   # identity warp
            beta, theta = res[:2]
            sp = res[3] if pen else None
            e, d = self.eps[cols], self.delta[cols]
            ll = _warp_loglik(x, X @ beta, np.exp(W @ theta), e, d, self.prior) \
                - np.sum(W @ theta, axis=0)
            ll_start += ll.sum()
            active = np.arange(cols.size)
            for it in range(self.max_outer):
                xa, ba, ta = x[:, active], beta[:, active], theta[:, active]
                mu, s = X @ ba, np.exp(W @ ta)
                ea, da = fit_warp(xa, mu, s, e[active], d[active], self.warp_iter, self.prior)
                w = np.sinh(da * np.arcsinh(xa) - ea)
                shift, fac = _affine_profile(w, mu, s)
                ba = ba * fac                          # column 0 of both designs is the intercept
                ba[0] += shift
                ta = ta.copy()
                ta[0] += np.log(fac)
                res = fit_location_scale(w, X, W, max_iter=self.rs_iter, init=(ba, ta),
                                         penalties=pen, sp=None if pen is None else sp[:, active],
                                         sites=sites)
                ba, ta = res[:2]
                new = _warp_loglik(xa, X @ ba, np.exp(W @ ta), ea, da, self.prior) \
                    - np.sum(W @ ta, axis=0)
                keep = new >= ll[active]               # accept only improvements
                idx = active[keep]
                e[idx], d[idx] = ea[keep], da[keep]
                beta[:, idx], theta[:, idx] = ba[:, keep], ta[:, keep]
                if pen is not None:
                    sp[:, idx] = res[3][:, keep]
                gain = np.where(keep, new - ll[active], 0.0)
                ll[idx] = new[keep]
                active = active[gain > self.tol * n]
                if not active.size:
                    break
            rounds = max(rounds, it + 1)
            self.eps[cols], self.delta[cols] = e, d
            ll_end += ll.sum()
        self.loglik = (ll_start, ll_end)
        if verbose:
            print(f"    warp: {self.valid.size} features, log-likelihood {ll_start:.6g} -> "
                  f"{ll_end:.6g}, up to {rounds} rounds ({time.time() - t0:.0f}s)")
        return self

    def _standardize(self, Y, cols):
        v = self.valid[cols]
        return (np.asarray(Y[:, v], dtype=np.float64) - self.center[cols]) / self.sd[cols]

    def transform(self, Y):
        """Warped copy of Y (float32); features without a warp are left unchanged."""
        out = np.array(Y, dtype=np.float32)
        for c0 in range(0, self.valid.size, self.chunk):
            cols = slice(c0, c0 + self.chunk)
            x = self._standardize(Y, cols)
            out[:, self.valid[cols]] = np.sinh(self.delta[cols] * np.arcsinh(x) - self.eps[cols])
        return out

    def get_state(self):
        return dict(df_mu=self.df_mu, df_sigma=self.df_sigma, cov=asdict(self.cov),
                    site_sd=bool(self.site_sd), penalized=bool(self.penalized),
                    site_random=bool(self.site_random), chunk=int(self.chunk),
                    valid=self.valid, center=self.center, sd=self.sd, eps=self.eps,
                    delta=self.delta)

    @classmethod
    def from_state(cls, s):
        self = cls(s['df_mu'], s['df_sigma'], chunk=int(s['chunk']),
                   cov=Covariates.from_state(s['cov']), site_sd=s.get('site_sd', False),
                   penalized=s.get('penalized', False), site_random=s.get('site_random', False))
        self.valid = np.asarray(s['valid']).astype(np.int64).ravel()
        for key in ('center', 'sd', 'eps', 'delta'):
            setattr(self, key, np.asarray(s[key], dtype=np.float64).ravel())
        return self


class ResidualCorrelation:
    """Low-rank plus diagonal correlation R = V diag(lam) V' + diag(psi) of z-scores.

    V, lam: leading eigenvectors/values of the training z-score correlation;
    psi = max(1 - communality, psi_min).  zR^-1z is evaluated with the Woodbury
    identity as sum(D z^2) - ||z A||^2 with D = 1/psi and A (p, rank).
    rank = 0 treats the features as independent.
    """

    def __init__(self, rank=20, psi_min=0.05):
        self.rank, self.psi_min = rank, psi_min

    def fit(self, Z):
        n, p = Z.shape
        k = min(self.rank, n - 1, p)
        if k <= 0:
            self.D = np.ones(p)
            self.A = np.zeros((p, 0))
            return self
        if p <= n:                                 # eigenvectors of the p x p matrix Z'Z / n
            lam, V = np.linalg.eigh(Z.T @ Z / n)
            lam, V = lam[::-1][:k], np.ascontiguousarray(V[:, ::-1][:, :k])
        else:                                      # more features than subjects: n x n Gram matrix
            lam, U = np.linalg.eigh(Z @ Z.T / n)
            lam, U = lam[::-1][:k], np.ascontiguousarray(U[:, ::-1][:, :k])
            V = (Z.T @ U) / np.sqrt(n * lam)       # (p, k), orthonormal columns
        psi = np.maximum(1 - (V ** 2) @ lam, self.psi_min)
        self.D = 1 / psi
        M = np.diag(1 / lam) + V.T @ (self.D[:, None] * V)
        L = np.linalg.cholesky(np.linalg.inv(M))
        self.A = (self.D[:, None] * V) @ L
        return self

    def factor(self):
        """B (p, rank) with R = diag(1/D) + B B' (Woodbury identity of R^-1 = diag(D)
        - A A'), for simulating z ~ N(0, R)."""
        if not self.A.shape[1]:
            return np.zeros_like(self.A)
        P = self.A / self.D[:, None]
        return P @ np.linalg.cholesky(np.linalg.inv(np.eye(self.A.shape[1]) - self.A.T @ P))

    def get_state(self):
        return dict(rank=int(self.rank), psi_min=float(self.psi_min), D=self.D, A=self.A)

    @classmethod
    def from_state(cls, s):
        self = cls(int(s['rank']), float(s['psi_min']))
        self.D, self.A = np.asarray(s['D'], dtype=np.float64), np.asarray(s['A'], dtype=np.float64)
        return self


def _loglik_grid(model, corr, cols, Y, male_val, grid, C=None, max_bytes=2e8):
    """log p(y | a) (n, G) on the age grid for subjects of one sex.

    The z-scores are z(a) = u (y~ alpha(a) - beta(a)) - kappa, with the data y~
    without the covariate effects on mu, u = exp(-covariate effects on log sigma),
    alpha = 1/sigma(a) and beta = mu(a)/sigma(a) of the model at median covariates
    and kappa = offset/scale of a site adaptation.  sum_j D_j z_j^2 and the
    Woodbury term then expand into matrix products, so that all subjects and a
    chunk of grid ages are handled by a few GEMMs.  The covariate part of
    -sum_j log sigma_j is constant in a and omitted.
    """
    n, p = Y.shape
    k = corr.A.shape[1]
    Yt = np.asarray(Y, dtype=np.float64)
    U = None
    if C is not None:
        m, lw = model.cov_effects(C, cols)
        if m is not None:
            Yt = Yt - m
        if lw is not None:
            U = np.exp(-lw)
    r = model.scale[cols]
    kappa = model.offset[cols] / r
    mref = model.base_mu_sigma(np.median(grid), male_val, cols)[0][0]
    Yt = Yt - mref                                 # centring limits cancellation
    if U is None:
        Y2 = Yt ** 2
    else:
        U2 = U ** 2
        UY, U2Y = U * Yt, U2 * Yt
        U2Y2 = U2Y * Yt
    nb = 1 if U is None else 2                     # arrays of size (chunk, p, k)
    gc = int(max(1, min(len(grid), max_bytes // (8 * p * max(k, 1) * nb))))
    ll = np.empty((n, len(grid)))
    for g0 in range(0, len(grid), gc):
        ag = grid[g0:g0 + gc]
        mu0, s0 = model.base_mu_sigma(ag, male_val, cols)
        sd = r * s0
        alpha = 1 / sd
        beta = (mu0 - mref) * alpha
        Da = corr.D * alpha
        if U is None:
            beta = beta + kappa
            sumsq = (Y2 @ (Da * alpha).T - 2 * (Yt @ (Da * beta).T)
                     + np.sum(corr.D * beta ** 2, axis=1))
        else:
            sumsq = (U2Y2 @ (Da * alpha).T - 2 * (U2Y @ (Da * beta).T)
                     + U2 @ (corr.D * beta ** 2).T - 2 * (UY @ (Da * kappa).T)
                     + 2 * (U @ (corr.D * beta * kappa).T) + np.sum(corr.D * kappa ** 2))
        part = -0.5 * sumsq - np.sum(np.log(sd), axis=1)
        if k:
            B = alpha[:, :, None] * corr.A[None]      # (gc, p, k)
            Yb = Yt if U is None else UY
            P = (Yb @ B.transpose(1, 0, 2).reshape(p, -1)).reshape(n, len(ag), k)
            if U is None:
                P -= beta @ corr.A
            else:
                B = beta[:, :, None] * corr.A[None]
                P -= (U @ B.transpose(1, 0, 2).reshape(p, -1)).reshape(n, len(ag), k)
                P -= kappa @ corr.A
            part += 0.5 * np.sum(P ** 2, axis=2)
        ll[:, g0:g0 + gc] = part
    return ll


def _argmax_refine(ll, grid):
    """Grid argmax refined by a parabola; Laplace SD from its curvature, boundary flag
    and the maximum of the log-likelihood (that of the parabola)."""
    g = np.argmax(ll, axis=1)
    h = grid[1] - grid[0]
    age = grid[g].astype(np.float64)
    sd = np.full(len(g), np.nan)
    lmax = ll[np.arange(len(g)), g].copy()
    at_bound = (g == 0) | (g == len(grid) - 1)
    i = np.flatnonzero(~at_bound)
    lm, l0, lp = ll[i, g[i] - 1], ll[i, g[i]], ll[i, g[i] + 1]
    curv = lm - 2 * l0 + lp
    ok = curv < 0
    age[i[ok]] += 0.5 * (lm[ok] - lp[ok]) / curv[ok] * h
    sd[i[ok]] = h / np.sqrt(-curv[ok])
    lmax[i[ok]] -= (lm[ok] - lp[ok]) ** 2 / (8 * curv[ok])
    return age, sd, at_bound, lmax


def _lr_interval(ll, grid, age, sd, lmax, level=CI_LEVEL):
    """Likelihood-ratio interval of age from the log-likelihood ll (n, G) on the grid:
    the ages a with lmax - ll(a) <= chi2(level; 1 df) / 2, which is 1.92 for 95%.

    Unlike age +- 1.96 sd of the Laplace approximation, the interval follows the shape
    of the likelihood, so it is asymmetric for a skewed one.  Returns
    lower, upper : the smallest and the largest such age, interpolated linearly between
                   grid points; for a likelihood with several maxima this is the hull
                   of a set of several intervals
    open         : the interval reaches an end of the grid, where the likelihood has not
                   dropped enough, so that limit is the end of the grid, not a bound
    parts        : number of separate intervals of the set (> 1: several maxima)
    A maximum narrower than the grid step (no grid point within the set) gets the
    interval of the parabola, age +- sd * sqrt(chi2(level; 1 df)).
    """
    from scipy.stats import chi2
    c = chi2.ppf(level, 1) / 2
    drop = lmax[:, None] - ll
    inside = drop <= c
    n, G = ll.shape
    h = grid[1] - grid[0]
    first = np.argmax(inside, axis=1)
    last = G - 1 - np.argmax(inside[:, ::-1], axis=1)
    lower, upper = grid[first].astype(np.float64), grid[last].astype(np.float64)
    i = np.flatnonzero(first > 0)
    d_out, d_in = drop[i, first[i] - 1], drop[i, first[i]]
    lower[i] -= h * (c - d_in) / (d_out - d_in)
    i = np.flatnonzero(last < G - 1)
    d_out, d_in = drop[i, last[i] + 1], drop[i, last[i]]
    upper[i] += h * (c - d_in) / (d_out - d_in)
    open_ = (first == 0) | (last == G - 1)
    parts = inside[:, 0].astype(int) + np.sum(inside[:, 1:] & ~inside[:, :-1], axis=1)
    i = np.flatnonzero(~inside.any(axis=1))          # peak between two grid points
    half = sd[i] * np.sqrt(2 * c)
    lower[i], upper[i], open_[i], parts[i] = age[i] - half, age[i] + half, False, 1
    return lower, upper, open_, parts


def _mahalanobis(model, corr, cols, Y, age, male, C=None):
    """Squared Mahalanobis distance z' R^-1 z of the z-scores at the given ages (n,)."""
    mu, sd = model.mu_sigma(age, male, cols=cols, C=C)
    z = (np.asarray(Y, dtype=np.float64) - mu) / sd
    d2 = z ** 2 @ corr.D
    if corr.A.shape[1]:
        d2 -= np.sum((z @ corr.A) ** 2, axis=1)
    return d2


def deviation_z(d2, k):
    """Normal score of a chi-square(k) distributed distance (Wilson-Hilferty)."""
    return ((np.maximum(d2, 0) / k) ** (1 / 3) - (1 - 2 / (9 * k))) / np.sqrt(2 / (9 * k))


def _gram(A, B, chunk=8192):
    """A @ B.T in float64, accumulated over feature chunks of float32 inputs."""
    G = np.zeros((A.shape[0], B.shape[0]))
    for c in range(0, A.shape[1], chunk):
        G += np.asarray(A[:, c:c + chunk], np.float64) @ np.asarray(B[:, c:c + chunk], np.float64).T
    return G


def _pca(X, n_comp, chunk=8192):
    """Centre (p,) and leading principal axes (k, p) of X (n, p) via the Gram matrix."""
    center = X.mean(axis=0, dtype=np.float64)
    Xc = X - center.astype(X.dtype)
    lam, U = np.linalg.eigh(_gram(Xc, Xc))
    k = min(n_comp, len(lam) - 1)
    # contiguous copy: products with the reversed view do not use BLAS and are slow
    lam, U = lam[::-1][:k], np.ascontiguousarray(U[:, ::-1][:, :k])
    Vt = np.empty((k, X.shape[1]))
    for c in range(0, X.shape[1], chunk):
        Vt[:, c:c + chunk] = U.T @ np.asarray(Xc[:, c:c + chunk], np.float64)
    return center, Vt / np.sqrt(lam)[:, None]


class _Part:
    """Features of the whole brain or of one region with their normative model.

    cols  : data columns used
    mcols : columns of model.beta/theta that belong to this part
    Voxel-wise mode shares one model between all parts; PCA mode fits a model
    to the principal component scores of each part (center, Vt).
    """

    def __init__(self, name, cols, mcols, model, corr, center=None, Vt=None):
        self.name, self.cols, self.mcols = name, cols, mcols
        self.model, self.corr = model, corr
        self.center, self.Vt = center, Vt

    def model_input(self, Y):
        """Data in the form the normative model was fitted to."""
        if self.Vt is None:
            return Y
        return (np.asarray(Y[:, self.cols], np.float64) - self.center) @ self.Vt.T

    def features(self, Y):
        """Features aligned with mcols."""
        return self.model_input(Y)[:, self.model.valid[self.mcols]]

    def get_state(self, model_index):
        return dict(name=self.name, cols=np.asarray(self.cols, dtype=np.int64),
                    mcols=np.asarray(self.mcols, dtype=np.int64), model=int(model_index),
                    corr=self.corr.get_state(), center=self.center, Vt=self.Vt)

    @classmethod
    def from_state(cls, s, models):
        return cls(s['name'], np.asarray(s['cols']).astype(np.int64).ravel(),
                   np.asarray(s['mcols']).astype(np.int64).ravel(), models[s['model']],
                   ResidualCorrelation.from_state(s['corr']), s['center'], s['Vt'])


class NDMBrainAge:
    """Normative model + residual correlation -> likelihood-based brain age.

    pca > 0 : normative models for the leading pca principal component scores
              of the whole brain (and of each region) with a full residual
              correlation between the scores.  PCA is only used here, for the
              brain age and its deviation scores, never for the voxel/vertex-wise
              normative model of the z-maps (VoxelModel).
    pca = 0 : normative model for every voxel/vertex with a low-rank (rank)
              plus diagonal residual correlation.  Its correlation model misses
              most of the dependence between voxels, so the standard errors
              are much too small and the estimates less accurate.  This model
              can be shared with z-maps of the normal family (VoxelModel.from_ndm).
    warp    : warp every voxel/vertex with a sinh-arcsinh function fitted jointly
              with a voxel-wise normative model (Warp) before all other steps
    standardize : divide every voxel/vertex by its training SD before the PCA, so
              that all enter the components with unit variance (default); with
              False, voxels with a large variance dominate the components
    brainloss : also fit a normal normative model of the mean of every part (whole
              brain and regions, raw values) for BrainLOSS, the tissue loss beyond
              the brain age, and for the total loss at chronological age (predict);
              its df are chosen as for the z-map models
    cov     : covariates of all normative models (Covariates, columns of Data.C)
    site_sd : the training sites also enter log sigma of all normative models
    penalized, site_random : penalized age splines and random site effects of all
              normative models (NormativeModel)
    """

    def __init__(self, df_mu=5, df_sigma=3, pca=100, rank=20, psi_min=0.01,
                 grid_step=0.25, grid_margin=5.0, parcellation=False,
                 atlas_dir=ATLAS_DIR, warp=False, cov=None, verbose=False,
                 mask_threshold=None, standardize=True, brainloss=False, site_sd=False,
                 penalized=False, site_random=False):
        self.df_mu, self.df_sigma = df_mu, df_sigma
        self.pca, self.rank, self.psi_min = pca, rank, psi_min
        self.grid_step, self.grid_margin = grid_step, grid_margin
        self.parcellation, self.atlas_dir = parcellation, atlas_dir
        self.warp, self.cov, self.verbose = warp, cov or Covariates(), verbose
        self.mask_threshold, self.mask_info = mask_threshold, None
        self.standardize, self.brainloss = standardize, brainloss
        self.site_sd = bool(site_sd)
        self.penalized, self.site_random = bool(penalized), bool(site_random)
        self.loss_model = self.loss_record = None
        self.warper = None

    def _prep(self, d: Data):
        """Data with the training warp applied (unchanged without warp)."""
        return d if self.warper is None else replace(d, Y=self.warper.transform(d.Y))

    def _options(self):
        """Options of the normative models."""
        return dict(site_sd=self.site_sd, penalized=self.penalized, site_random=self.site_random)

    def _normative(self, Y, d, mask=None):
        return NormativeModel(self.df_mu, self.df_sigma, self.cov, **self._options()).fit(
            Y, d.age, d.male, d.site, self.verbose, C=d.C, mask=mask)

    def _fit_pca_part(self, d, name, cols):
        X = d.Y[:, cols]
        sd = np.std(X, axis=0, dtype=np.float64)
        keep = np.all(np.isfinite(X), axis=0) & (sd > 0) & _varies(X)
        cols, X, sd = cols[keep], X[:, keep], sd[keep]
        n_comp = min(self.pca, cols.size - 1)
        if self.standardize:             # PCA of the standardized voxels/vertices,
            center, Vt = _pca(X / sd.astype(X.dtype), n_comp)
            center, Vt = center * sd, Vt / sd        # applied to the raw data
        else:
            center, Vt = _pca(X, n_comp)
        part = _Part(name, cols, None, None, None, center, Vt)
        F = part.model_input(d.Y)
        part.model = self._normative(F, d)
        part.mcols = np.arange(part.model.valid.size)
        Z = part.model.zscores(F, d.age, d.male, d.site, C=d.C)
        part.corr = ResidualCorrelation(Z.shape[1], self.psi_min).fit(Z)
        return part

    def fit(self, d: Data):
        """Fit to the training data d, using the voxels/vertices of feature_mask."""
        mask, self.mask_info = feature_mask(d, self.mask_threshold)
        if mask.sum() < 2:
            raise ValueError(f"{d.name}: fewer than 2 voxels/vertices pass the mask.")
        raw = d                            # BrainLOSS uses the values before the warp
        if self.warp:
            self.warper = Warp(self.df_mu, self.df_sigma, cov=self.cov, **self._options()).fit(
                d.Y, d.age, d.male, d.site, self.verbose, C=d.C, mask=mask)
            d = self._prep(d)
        groups = [('global', None, np.flatnonzero(mask))]
        if self.parcellation:
            atlas, regions, names = lobe_atlas(d, self.atlas_dir)
            groups += [(nm, r, np.flatnonzero((atlas == r) & mask))
                       for r, nm in zip(regions, names)]

        self.parts, self.regions, self.region_names = [], [], []
        if not self.pca:
            model = self._normative(d.Y, d, mask)
            Z = model.zscores(d.Y, d.age, d.male, d.site, C=d.C)
        for nm, r, cols in groups:
            if self.pca:
                if cols.size < 2:
                    _note(f"Region {nm} has no voxels/vertices in the mask and is left out.")
                    continue
                part = self._fit_pca_part(d, nm, cols)
            else:
                sel = np.flatnonzero(np.isin(model.valid, cols))
                if not sel.size:
                    continue
                part = _Part(nm, model.valid[sel], sel, model,
                             ResidualCorrelation(self.rank, self.psi_min).fit(Z[:, sel]))
            self.parts.append(part)
            if r is not None:
                self.regions.append(r)
                self.region_names.append(nm)
        if self.brainloss:
            self._fit_loss(raw)

        lo = max(d.age.min() - self.grid_margin, 0.0)
        self.grid = np.arange(lo, d.age.max() + self.grid_margin + self.grid_step / 2,
                              self.grid_step)
        return self

    def _part_means(self, Y):
        """Mean of the voxels/vertices of every part (n, n_parts)."""
        return np.column_stack([np.mean(Y[:, part.cols], axis=1, dtype=np.float64)
                                for part in self.parts])

    def _fit_loss(self, d):
        """Normal normative model of the part means of the training data d for
        BrainLOSS, with df chosen by cross-validation as for the z-map models (penalized
        splines: DF_PENALIZED)."""
        M = self._part_means(d.Y)
        if self.penalized:
            dm, ds = DF_PENALIZED['mu'], DF_PENALIZED['sigma']
            self.loss_record = dict(df_mu=dm, df_sigma=ds, selected=False, method='penalized')
        else:
            dm, ds, self.loss_record = select_df_normative(
                replace(d, Y=M.astype(np.float32)), self.cov, mask_threshold=0,
                site_sd=self.site_sd, site_random=self.site_random)
        self.loss_model = NormativeModel(dm, ds, self.cov, **self._options()).fit(
            M, d.age, d.male, d.site, C=d.C)

    def _loss(self, d, age):
        """BrainLOSS of every part (n, n_parts): minus the normal score of the part
        mean at the given ages, the subjects' brain ages (BrainLOSS) or chronological
        ages (BrainLOSS_age); positive values mean less tissue than expected at that
        age."""
        L = np.full((d.n, len(self.parts)), np.nan)
        L[:, self.loss_model.valid] = -self.loss_model.zscores(self._part_means(d.Y), age,
                                                               d.male, C=d.C)
        return L

    def with_df(self, d, df_mu, df_sigma, inputs=None):
        """Copy with the normative models and residual correlations refitted to the
        training data d with other spline df, keeping the PCA (pca > 0).  inputs are
        the model inputs of d for every part (part.model_input), if already computed."""
        if not self.pca:
            raise ValueError("with_df needs principal component models (pca > 0).")
        new = copy.copy(self)
        new.df_mu, new.df_sigma = int(df_mu), int(df_sigma)
        d = self._prep(d)
        new.parts = []
        for i, part in enumerate(self.parts):
            q = copy.copy(part)
            F = part.model_input(d.Y) if inputs is None else inputs[i]
            q.model = new._normative(F, d)
            q.mcols = np.arange(q.model.valid.size)
            Z = q.model.zscores(F, d.age, d.male, d.site, C=d.C)
            q.corr = ResidualCorrelation(Z.shape[1], self.psi_min).fit(Z)
            new.parts.append(q)
        return new

    def _models(self):
        """One part per distinct normative model (voxel-wise mode shares one model)."""
        models = {}
        for part in self.parts:
            models.setdefault(id(part.model), part)
        return list(models.values())

    def copy(self):
        """Copy with its own site adaptation (the fitted parameters are shared)."""
        new = copy.copy(self)
        models, new.parts = {}, []
        for part in self.parts:
            q = copy.copy(part)
            q.model = models.setdefault(id(part.model), part.model.copy())
            new.parts.append(q)
        return new

    def adapt(self, d: Data):
        """Adapt the normative models to a new site using its controls d."""
        d = self._prep(d)
        for part in self._models():
            part.model.adapt(part.model_input(d.Y), d.age, d.male, C=d.C)
        return self

    def adapt_agefree(self, d: Data, n_iter=20, tol=0.01):
        """Adapt the normative models to a new site without the controls' ages.

        Alternates between estimating the brain ages of the controls d with the
        current adaptation and adapting location and scale of their z-scores at
        these estimated ages.  A site effect along the aging direction cannot be
        separated from a brain age offset without ages; it remains as an offset
        of the estimates, which correct_age(..., 'offset') removes.
        """
        d = self._prep(d)
        for part in self._models():
            F, X = part.model_input(d.Y), part.features(d.Y)
            prev = None
            for _ in range(n_iter):
                age = self._estimate(part, X, d.male, d.C)['age']
                part.model.adapt(F, age, d.male, C=d.C)
                if prev is not None and np.max(np.abs(age - prev)) < tol:
                    break
                prev = age
        return self

    def adapt_sites(self, d: Data, k, agefree=False, n_iter=20, tol=0.01):
        """Copies adapted to k test sites with the controls d, whose sites d.site are
        codes 0..k-1: for every normative model, the offsets of the sites are shrunk
        toward the mean of all controls and the scale is common (site_adaptation);
        sites without controls get the mean.  agefree adapts at the controls'
        estimated brain ages, alternating as adapt_agefree.  Returns a list of k
        copies (predict_sites)."""
        d = self._prep(d)
        code = np.asarray(d.site)
        ests = [self.copy() for _ in range(k)]
        Cs = (lambda idx: None) if d.C is None else (lambda idx: d.C[idx])
        for j, part in enumerate(self._models()):
            F = part.model_input(d.Y)
            X = part.features(d.Y) if agefree else None
            raw = part.model.copy()
            raw.offset[:], raw.scale[:] = 0, 1
            copies = [e._models()[j] for e in ests]
            age, prev = d.age, None
            for _ in range(n_iter if agefree else 1):
                if agefree:
                    age = np.full(d.n, np.nan)
                    for s, q in enumerate(copies):
                        rows = np.flatnonzero(code == s)
                        if rows.size:
                            age[rows] = ests[s]._estimate(q, X[rows], d.male[rows],
                                                          Cs(rows))['age']
                o, scale, _ = site_adaptation(raw.zscores(F, age, d.male, C=d.C), code, k)
                for s, q in enumerate(copies):
                    q.model.offset, q.model.scale = o[s], scale.copy()
                if prev is not None and np.max(np.abs(age - prev)) < tol:
                    break
                prev = age
        return ests

    def _estimate(self, part, X, male, C=None, chunk=256):
        """Maximum likelihood age of the features X of a part (C: covariates of the
        subjects): dict of (n,) arrays with 'age', its Laplace SD 'sd', the boundary flag
        'at_bound' and the likelihood-ratio interval 'ci_low', 'ci_high', 'ci_open',
        'ci_parts' (_lr_interval)."""
        n = len(X)
        out = {key: np.full(n, np.nan) for key in ('age', 'sd', 'ci_low', 'ci_high')}
        out.update(at_bound=np.zeros(n, dtype=bool), ci_open=np.zeros(n, dtype=bool),
                   ci_parts=np.zeros(n, dtype=int))
        for male_val in np.unique(male):
            idx = np.flatnonzero(male == male_val)
            for c0 in range(0, idx.size, chunk):
                sub = idx[c0:c0 + chunk]
                ll = _loglik_grid(part.model, part.corr, part.mcols, X[sub], male_val,
                                  self.grid, None if C is None else C[sub])
                age, sd, bound, lmax = _argmax_refine(ll, self.grid)
                out['age'][sub], out['sd'][sub], out['at_bound'][sub] = age, sd, bound
                (out['ci_low'][sub], out['ci_high'][sub], out['ci_open'][sub],
                 out['ci_parts'][sub]) = _lr_interval(ll, self.grid, age, sd, lmax)
        return out

    def bootstrap(self, ages, male_val=0.0, n_rep=200, seed=0, max_bytes=2e8):
        """Parametric bootstrap of the global brain age at the true ages (m,) of one sex.

        n_rep feature vectors are drawn from the model at every age, y = mu(a) +
        sigma(a) z with z ~ N(0, R), at the reference site and median covariates, and
        their brain ages are estimated as for a subject (_estimate), on the same grid.
        Unlike a first-order formula, this includes the effects of the ends of the grid
        and of ages with little information, where the estimate is not normal.  The
        draws are antithetic pairs (z, -z), in which the errors that are linear in z
        cancel, and the same for all ages, so that the curves are smooth in age.
        Returns a dict of (m,) arrays:
        'bias'     mean of the estimates minus the true age
        'bias_se'  Monte Carlo standard error of the bias
        'sd'       SD of the estimates, the actual standard error at this age
        'at_bound' share of the estimates at an end of the grid
        'cover'    share of the likelihood-ratio intervals that contain the true age
        """
        part = self.parts[0]
        ages = np.asarray(ages, dtype=np.float64)
        male = np.full(ages.shape, float(male_val))
        mu, sd = part.model.mu_sigma(ages, male, cols=part.mcols)
        corr, rng = part.corr, np.random.default_rng(seed)
        half = max(1, n_rep // 2)
        Z = rng.standard_normal((half, mu.shape[1])) / np.sqrt(corr.D)
        Z += rng.standard_normal((half, corr.A.shape[1])) @ corr.factor().T
        Z = np.concatenate([Z, -Z])
        out = {key: np.empty(ages.size) for key in ('bias', 'bias_se', 'sd', 'at_bound', 'cover')}
        step = int(max(1, max_bytes // (8 * Z.size)))
        for a0 in range(0, ages.size, step):
            sl = slice(a0, a0 + step)
            a = ages[sl]
            X = (mu[sl, None] + sd[sl, None] * Z).reshape(-1, Z.shape[1])
            est = self._estimate(part, X, np.full(len(X), float(male_val)))
            err = est['age'].reshape(a.size, -1) - a[:, None]
            out['bias'][sl] = err.mean(axis=1)
            pairs = (err[:, :half] + err[:, half:]) / 2
            out['bias_se'][sl] = (pairs.std(axis=1, ddof=1) / np.sqrt(half) if half > 1
                                  else np.nan)
            out['sd'][sl] = err.std(axis=1, ddof=1)
            out['at_bound'][sl] = est['at_bound'].reshape(a.size, -1).mean(axis=1)
            lo, hi = (est[key].reshape(a.size, -1) for key in ('ci_low', 'ci_high'))
            tol = 1e-6                       # a true age at an end of the grid is within
            out['cover'][sl] = np.mean((lo - tol <= a[:, None]) & (a[:, None] <= hi + tol),
                                       axis=1)
        return out

    def age_curves(self, ages=None, n_rep=200, seed=0):
        """Bias and precision of the global brain age as functions of the true age, by
        parametric bootstrap with n_rep replicates (bootstrap).

        ages : ages of the curves (default: the age grid in steps of CURVE_STEP)
        Returns a dict with 'age' (m,), 'male' (s,), the sexes of the columns (one
        column if the models do not use sex), and the (m, s) arrays 'bias', 'bias_se',
        'sd', 'at_bound' and 'cover' of bootstrap.
        """
        if ages is None:
            ages = np.arange(self.grid[0], self.grid[-1] + CURVE_STEP / 2, CURVE_STEP)
        ages = np.asarray(ages, dtype=np.float64)
        sexes = [0.0, 1.0] if self.parts[0].model.use_male else [0.0]
        boot = [self.bootstrap(ages, m, n_rep, seed) for m in sexes]
        return dict(age=ages, male=np.array(sexes),
                    **{key: np.column_stack([b[key] for b in boot]) for key in boot[0]})

    def predict(self, d: Data, chunk=256):
        """Brain age and non-aging deviation of every subject.

        Returns a dict with (n,) values for the whole brain and (n, n_regions)
        values with the prefix 'regional' ('regional' itself is the brain age):
        'age'           maximum likelihood (brain) age
        'sd'            its Laplace standard error
        'at_bound'      estimate at the boundary of the age grid
        'ci_low', 'ci_high'  likelihood-ratio interval of the brain age (CI_LEVEL),
                        'ci_open' if it reaches an end of the age grid and 'ci_parts',
                        the number of separate intervals it spans (_lr_interval)
        'deviation'     non-aging deviation: normal score of the Mahalanobis distance
                        of the subject's z-scores at its brain age, i.e. the
                        atypicality that an older or younger brain does not explain
        'deviation_age' the same at chronological age (total deviation)
        'brainloss'     with a BrainLOSS model: tissue loss beyond the brain age, minus
                        the normal score of the mean of every part at the global brain
                        age (positive: less tissue than expected at that age)
        'brainloss_age' the same at chronological age: the total loss, including the
                        part that the brain age explains (NaN without a valid age)
        """
        raw = d
        d = self._prep(d)
        n, n_parts = d.n, len(self.parts)
        res = {k: np.full((n, n_parts), np.nan)
               for k in ('age', 'sd', 'ci_low', 'ci_high', 'deviation', 'deviation_age')}
        res.update({k: np.zeros((n, n_parts), dtype=bool) for k in ('at_bound', 'ci_open')})
        res['ci_parts'] = np.zeros((n, n_parts), dtype=int)
        ok = np.flatnonzero(np.isfinite(d.age) & (d.age > 0))
        Cs = (lambda idx: None) if d.C is None else (lambda idx: d.C[idx])
        for q, part in enumerate(self.parts):
            X = part.features(d.Y)
            if not np.all(np.isfinite(X)):
                raise ValueError(f"{d.name}: non-finite values in test data.")
            est = self._estimate(part, X, d.male, d.C, chunk)
            for key, v in est.items():
                res[key][:, q] = v
            age = est['age']
            k = part.mcols.size
            for c0 in range(0, n, chunk):
                sub = np.arange(c0, min(c0 + chunk, n))
                res['deviation'][sub, q] = deviation_z(_mahalanobis(
                    part.model, part.corr, part.mcols, X[sub], age[sub], d.male[sub], Cs(sub)), k)
            for c0 in range(0, ok.size, chunk):
                sub = ok[c0:c0 + chunk]
                res['deviation_age'][sub, q] = deviation_z(_mahalanobis(
                    part.model, part.corr, part.mcols, X[sub], d.age[sub], d.male[sub], Cs(sub)), k)
        out = {key: v[:, 0] for key, v in res.items()}
        out['regional'] = res['age'][:, 1:]
        out.update({f'regional_{key}': res[key][:, 1:]
                    for key in ('sd', 'ci_low', 'ci_high', 'deviation', 'deviation_age')})
        if self.loss_model is not None:
            L = self._loss(raw, out['age'])
            out['brainloss'], out['regional_brainloss'] = L[:, 0], L[:, 1:]
            L = np.full_like(L, np.nan)
            if ok.size:
                L[ok] = self._loss(raw.subset(ok), raw.age[ok])
            out['brainloss_age'], out['regional_brainloss_age'] = L[:, 0], L[:, 1:]
        return out

    @staticmethod
    def predict_sites(ests, d: Data, chunk=256):
        """predict of the subjects d with the estimator of their site, ests[d.site]
        (adapt_sites)."""
        out = {}
        for s, est in enumerate(ests):
            rows = np.flatnonzero(np.asarray(d.site) == s)
            if not rows.size:
                continue
            for key, v in est.predict(d.subset(rows), chunk).items():
                if key not in out:
                    out[key] = (np.zeros((d.n,) + v.shape[1:], dtype=bool) if v.dtype == bool
                                else np.full((d.n,) + v.shape[1:], np.nan))
                out[key][rows] = v
        return out

    def get_state(self):
        parts = self._models()
        index = {id(p.model): i for i, p in enumerate(parts)}
        return dict(
            df_mu=self.df_mu, df_sigma=self.df_sigma, pca=self.pca, rank=self.rank,
            psi_min=self.psi_min, grid_step=self.grid_step, grid_margin=self.grid_margin,
            parcellation=bool(self.parcellation), warp=bool(self.warp), cov=asdict(self.cov),
            standardize=bool(self.standardize), brainloss=bool(self.brainloss),
            site_sd=bool(self.site_sd), penalized=bool(self.penalized),
            site_random=bool(self.site_random),
            loss_model=None if self.loss_model is None else self.loss_model.get_state(),
            mask_threshold=self.mask_threshold, mask_info=self.mask_info,
            grid=self.grid, regions=[int(r) for r in self.regions],
            region_names=list(self.region_names),
            warper=None if self.warper is None else self.warper.get_state(),
            normative=[p.model.get_state() for p in parts],
            parts=[p.get_state(index[id(p.model)]) for p in self.parts])

    @classmethod
    def from_state(cls, s, atlas_dir=ATLAS_DIR):
        self = cls(s['df_mu'], s['df_sigma'], s['pca'], s['rank'], s['psi_min'],
                   s['grid_step'], s['grid_margin'], s['parcellation'], atlas_dir, s['warp'],
                   Covariates.from_state(s['cov']))
        self.mask_threshold, self.mask_info = s.get('mask_threshold'), s.get('mask_info')
        self.standardize = bool(s.get('standardize', False))     # older models: raw values
        self.brainloss = bool(s.get('brainloss', False))
        self.site_sd = bool(s.get('site_sd', False))             # older models: site in mu only
        self.penalized = bool(s.get('penalized', False))         # fixed df
        self.site_random = bool(s.get('site_random', False))     # fixed site effects
        loss = s.get('loss_model')
        self.loss_model = None if loss is None else NormativeModel.from_state(loss)
        self.warper = None if s['warper'] is None else Warp.from_state(s['warper'])
        models = [NormativeModel.from_state(m) for m in s['normative']]
        self.parts = [_Part.from_state(p, models) for p in s['parts']]
        self.regions = [int(r) for r in s['regions']]
        self.region_names = list(s['region_names'])
        self.grid = np.asarray(s['grid'], dtype=np.float64).ravel()
        return self


# ---------------------------------------------------------------------------
# Voxel/vertex-wise normative models and z-maps (VoxelModel)
# ---------------------------------------------------------------------------

class VoxelModel:
    """Voxel/vertex-wise normative model: a GAMLSS for every voxel/vertex without PCA
    (family 'shash', 'normal' or 'gg', see NormativeModel), which gives z-maps.

    from_ndm() shares the normal model of an NDMBrainAge with pca=0 (and its warp),
    which is then fitted only once.
    """

    def __init__(self, df_mu=5, df_sigma=3, cov=None, family='shash', shape_df=0,
                 tau_max=2.0, shape_prior=1.0, verbose=False, mask_threshold=None,
                 site_sd=False, penalized=False, site_random=False):
        self.df_mu, self.df_sigma, self.cov = df_mu, df_sigma, cov or Covariates()
        self.site_sd = bool(site_sd)
        self.penalized, self.site_random = bool(penalized), bool(site_random)
        self.family, self.shape_df = family, shape_df
        self.tau_max, self.shape_prior, self.verbose = tau_max, shape_prior, verbose
        self.mask_threshold, self.mask_info = mask_threshold, None
        self.model = self.warper = None
        self.shared = False          # model and warp belong to an NDMBrainAge

    def fit(self, d: Data):
        """Fit to the training data d, using the voxels/vertices of feature_mask."""
        mask, self.mask_info = feature_mask(d, self.mask_threshold)
        self.model = NormativeModel(self.df_mu, self.df_sigma, self.cov, family=self.family,
                                    shape_df=self.shape_df, tau_max=self.tau_max,
                                    shape_prior=self.shape_prior, site_sd=self.site_sd,
                                    penalized=self.penalized,
                                    site_random=self.site_random).fit(
            d.Y, d.age, d.male, d.site, self.verbose, C=d.C, mask=mask)
        return self

    @classmethod
    def from_ndm(cls, est):
        """The voxel/vertex-wise normal model of an NDMBrainAge with pca=0."""
        if est.pca:
            raise ValueError("Only an NDMBrainAge with pca=0 has a voxel/vertex-wise model.")
        self = cls(est.df_mu, est.df_sigma, est.cov, family='normal', verbose=est.verbose,
                   mask_threshold=est.mask_threshold, **est._options())
        self.mask_info = est.mask_info
        self.model, self.warper, self.shared = est.parts[0].model, est.warper, True
        return self

    def zmaps(self, d: Data, ctrl=None, ctrl_age=None, parcellation=False,
              atlas_dir=ATLAS_DIR, chunk=256, nuisance=None, mask_nonconverged=False,
              loo_controls=True):
        """z-maps of the subjects d at chronological age.

        Given the indices ctrl of control subjects of d (and their ages ctrl_age,
        by default their chronological ages), a copy of the model is first
        adapted to the site of d.  If d comes from several sites (d.site), every
        site gets its own offset, shrunk toward the mean of all controls, and all
        sites share one scale (site_adaptation).  nuisance = dict(values (n, k), ctrl,
        model, names) removes the effects of nuisance variables such as image quality
        measures on the z-scores, estimated in the controls nuisance['ctrl'] as in
        remove_nuisance (nuisance_design, within the sites; model 'pspline', the
        default, or 'linear'), before the adaptation.  Unlike remove_nuisance for the
        brain age, which corrects the data, this regression is that of the controls'
        z-scores.
        Returns Z (n, n_features) as float32, with NaN for features without a model
        and for subjects without a valid age, the convergence of the fit per feature
        (1, 0 or NaN without a model) and, with parcellation, the lobe-wise mean z
        (n, n_regions), the region labels and their names; with nuisance also the
        median share of the variance of the controls' z-scores removed (with several
        sites: of their variance within the sites, as in remove_nuisance) and the
        effective df of the nuisance terms.  With several sites also the 1-based site
        of every subject and the site names and, if adapted with controls, the numbers
        of controls of the sites, the median over features of the shrinkage factor of
        their offsets and the RMS over features of their offsets from the mean of all
        controls.
        mask_nonconverged sets the z-scores of features whose fit did not converge
        to NaN, so that they also drop out of the lobe-wise means.  Off by default:
        non-convergence mostly marks heavy-tailed, strongly skewed features on the
        flat nu/tau ridge of the SHASH likelihood, where the z-scores hardly depend
        on the position along the ridge.
        loo_controls: the z-maps of the controls themselves are adapted leave-one-out,
        with the mean and SD of the other controls.  Adapted in-sample, every control
        would enter its own adaptation: their z-scores have mean 0 and SD 1 exactly,
        fewer extreme values than new subjects and are not comparable with those of
        patients (e.g. counts of |z| > 1.96).  The nuisance coefficients stay those of
        all controls.
        """
        Y = d.Y if self.warper is None else self.warper.transform(d.Y)
        Cs = (lambda idx: None) if d.C is None else (lambda idx: d.C[idx])
        model = self.model.copy()
        code, site_names = site_codes(d.site, d.site_names)
        sites = code if len(site_names) > 1 else None          # several test sites
        N = G = None
        if nuisance is not None:
            nc = np.asarray(nuisance['ctrl'])
            kind = nuisance.get('model', NUISANCE_DEFAULT)
            N, D, pen, _, _ = nuisance_design(nuisance['values'], d.age, d.male, nc, kind,
                                              nuisance.get('names'), sites)
            sc = _several_sites(sites, nc)      # sites of the controls, if several
            raw = self.model.copy()
            raw.offset[:], raw.scale[:] = 0, 1
            Zc = raw.zscores(Y[nc], d.age[nc], d.male[nc], C=Cs(nc))
            fin = np.all(np.isfinite(Zc), axis=0)
            Zf = Zc[:, fin]
            P, _, edf = nuisance_solve(D, pen, N.shape[1], [Zf])
            G = np.zeros((N.shape[1], Zc.shape[1]))
            G[:, fin] = P @ Zf
            folds = _nuisance_folds(nuisance['values'], d.age, d.male, nc, kind,
                                    nuisance.get('names'), site=sites,
                                    data=lambda rows: [Zf[rows]])
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                explained = float(np.nanmedian(
                    np.var(_within_sites(N[nc] @ G, sc), axis=0)[fin]
                    / np.var(_within_sites(Zc[:, fin], sc), axis=0)))
                explained_cv = (float(np.nanmedian(_crossfit_share(Zc[:, fin], folds, sc)))
                                if folds and fin.any() else np.nan)
        O = None                       # offsets of several sites (k, p_valid)
        if ctrl is not None and sites is not None:
            ctrl = np.asarray(ctrl)
            model.offset[:], model.scale[:] = 0, 1
            W = model.zscores(Y[ctrl], d.age[ctrl] if ctrl_age is None else ctrl_age,
                              d.male[ctrl], C=Cs(ctrl))
            if G is not None:
                W = W - N[ctrl] @ G
            O, r, lam = site_adaptation(W, code[ctrl], len(site_names))
        elif ctrl is not None:
            model.adapt(Y[ctrl], d.age[ctrl] if ctrl_age is None else ctrl_age,
                        d.male[ctrl], C=Cs(ctrl), shift=None if G is None else N[ctrl] @ G)
        Z = np.full(d.Y.shape, np.nan, dtype=np.float32)
        ok = np.flatnonzero(np.isfinite(d.age) & (d.age > 0))
        for c0 in range(0, ok.size, chunk):
            sub = ok[c0:c0 + chunk]
            z = model.zscores(Y[sub], d.age[sub], d.male[sub], C=Cs(sub))
            if O is not None:                  # (z - nuisance - offset of the site) / scale
                z = (z - (0 if G is None else N[sub] @ G) - O[code[sub]]) / r
            elif G is not None:                # (z - nuisance - offset) / scale
                z = z - (N[sub] @ G) / model.scale
            Z[np.ix_(sub, model.valid)] = z
        if ctrl is not None and loo_controls:
            self._loo_controls(Z, model, Y, d, np.asarray(ctrl), ctrl_age, Cs, N, G, sites)
        if mask_nonconverged:
            failed = model.valid[~np.asarray(model.converged, dtype=bool)]
            Z[:, failed] = np.nan
            if failed.size:
                _note(f"{failed.size} feature(s) whose fit did not converge are set to NaN "
                      "(--mask-nonconverged).")
        out = dict(Z=Z, converged=_full_map(model.converged[None].astype(float), model)[0])
        if G is not None:
            out['nuisance_explained'] = explained
            out['nuisance_explained_crossfit'] = explained_cv
            out['nuisance_edf'] = edf
        if sites is not None:
            out.update(site=code + 1, site_names=np.array(site_names, dtype=object))
        if O is not None:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                dev = O - np.nanmean(W, axis=0)
                out.update(site_controls=np.bincount(code[ctrl], minlength=len(site_names)),
                           site_shrinkage=np.median(lam, axis=1),
                           site_offset_rms=np.sqrt(np.nanmean(dev ** 2, axis=1)))
        if parcellation:
            atlas, regions, names = lobe_atlas(d, atlas_dir)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                out['regional_z'] = np.column_stack([np.nanmean(Z[:, atlas == r], axis=1)
                                                     for r in regions])
            out['regions'] = np.array(regions)
            out['region_names'] = np.array(names, dtype=object)
        return out

    def _loo_controls(self, Z, model, Y, d, ctrl, ctrl_age, Cs, N, G, sites=None):
        """Replace the z-scores of the controls ctrl in Z by leave-one-out adapted ones:
        z_i = (w_i - o_-i) / s_-i, with o_-i and s_-i the mean and SD (ddof=1) of the
        other controls' unadapted values w (minus the nuisance part), in closed form.
        With the site codes sites of several test sites, o_-i is the shrunk offset of
        the site of control i and s_-i the common scale, both without control i
        (_site_loo_scores)."""
        raw = self.model.copy()
        raw.offset[:], raw.scale[:] = 0, 1
        a = d.age[ctrl] if ctrl_age is None else np.asarray(ctrl_age)
        W = raw.zscores(Y[ctrl], a, d.male[ctrl], C=Cs(ctrl))           # adaptation values
        Z0 = raw.zscores(Y[ctrl], d.age[ctrl], d.male[ctrl], C=Cs(ctrl))  # at true age
        if G is not None:
            W, Z0 = W - N[ctrl] @ G, Z0 - N[ctrl] @ G
        rows = np.isfinite(d.age[ctrl]) & (d.age[ctrl] > 0)
        if sites is not None:
            new = _site_loo_scores(W, Z0, sites[ctrl], int(sites.max()) + 1)
            cur = Z[np.ix_(ctrl, model.valid)]
            new = np.where(np.isfinite(new), new, cur)   # too few others: keep in-sample
            Z[np.ix_(ctrl[rows], model.valid)] = new[rows]
            return
        fin = np.isfinite(W)
        m = fin.sum(axis=0)                            # controls per feature
        Wf = np.where(fin, W, 0.0)
        m_i = m - fin                                  # others per control and feature
        with np.errstate(invalid='ignore', divide='ignore'):
            o = (Wf.sum(axis=0) - Wf) / m_i
            ss = (Wf ** 2).sum(axis=0) - Wf ** 2 - m_i * o ** 2
            sd = np.sqrt(np.maximum(ss, 0) / (m_i - 1))
        sd[~(sd > 0)] = 1
        o[~np.isfinite(o)] = 0
        cur = Z[np.ix_(ctrl, model.valid)]
        new = np.where(m_i >= 2, (Z0 - o) / sd, cur)    # too few others: keep in-sample
        Z[np.ix_(ctrl[rows], model.valid)] = new[rows]

    def get_state(self):
        return dict(df_mu=self.df_mu, df_sigma=self.df_sigma, cov=asdict(self.cov),
                    site_sd=bool(self.site_sd), penalized=bool(self.penalized),
                    site_random=bool(self.site_random),
                    family=self.family, shape_df=self.shape_df, tau_max=self.tau_max,
                    shape_prior=self.shape_prior, shared=bool(self.shared),
                    mask_threshold=self.mask_threshold, mask_info=self.mask_info,
                    model=None if self.shared else self.model.get_state(),
                    warper=None if self.shared or self.warper is None else self.warper.get_state())

    @classmethod
    def from_state(cls, s, ndm=None):
        self = cls(s['df_mu'], s['df_sigma'], Covariates.from_state(s['cov']),
                   family=s.get('family', 'normal'), shape_df=s.get('shape_df', 0),
                   tau_max=s.get('tau_max', 2.0), shape_prior=s.get('shape_prior', 1.0),
                   mask_threshold=s.get('mask_threshold'), site_sd=s.get('site_sd', False),
                   penalized=s.get('penalized', False), site_random=s.get('site_random', False))
        self.mask_info = s.get('mask_info')
        if s['shared']:
            if ndm is None:
                raise ValueError("The voxel-wise model refers to a missing brain age model.")
            self.model, self.warper, self.shared = ndm.parts[0].model, ndm.warper, True
        else:
            self.model = NormativeModel.from_state(s['model'])
            self.warper = None if s.get('warper') is None else Warp.from_state(s['warper'])
        return self


# ---------------------------------------------------------------------------
# Choice of the spline df of age per training sample
# ---------------------------------------------------------------------------

def _df_folds(d, k, seed=0):
    """Folds stratified by site and age: the subjects of every site, sorted by age
    with ties at random, are dealt to the folds in turn."""
    rng = np.random.default_rng(seed)
    fold = np.empty(d.n, dtype=int)
    for s in np.unique(d.site):
        idx = np.flatnonzero(d.site == s)
        idx = idx[np.lexsort((rng.random(idx.size), d.age[idx]))]
        fold[idx] = (np.arange(idx.size) + rng.integers(k)) % k
    return fold


def _search_df(criteria, df_mu, df_sigma, grid):
    """Coordinate search of (df_mu, df_sigma): df_mu with df_sigma fixed (its given
    value or DF_START_SIGMA), then df_sigma given the chosen df_mu.  criteria(configs)
    returns one value per configuration (higher is better); ties go to the smaller
    df.  Given numbers are not searched.  Returns df_mu, df_sigma and the stages."""
    mus = grid['mu'] if df_mu == DF_AUTO else (int(df_mu),)
    sigmas = grid['sigma'] if df_sigma == DF_AUTO else (int(df_sigma),)
    best = (mus[0], DF_START_SIGMA if df_sigma == DF_AUTO else int(df_sigma))
    stages = []
    for stage in ('mu', 'sigma'):
        configs = ([(m, best[1]) for m in mus] if stage == 'mu'
                   else [(best[0], s) for s in sigmas])
        if len(configs) > 1:
            crit = [float(c) for c in criteria(configs)]
            best = configs[int(np.argmax(crit))]
            stages.append(dict(df_mu=[c[0] for c in configs], df_sigma=[c[1] for c in configs],
                               criterion=crit))
        else:
            best = configs[0]
    return int(best[0]), int(best[1]), stages


def select_df_normative(d, cov=None, df_mu=DF_AUTO, df_sigma=DF_AUTO, k=DF_FOLDS,
                        max_features=DF_MAX_FEATURES, seed=0, mask_threshold=None, jobs=None,
                        site_sd=False, site_random=False):
    """Spline df of age of mu and sigma of the voxel/vertex-wise normative models,
    the same for all features of the training data d, by k-fold cross-validation.

    Normal models are fitted to up to max_features random features (fast; for SHASH
    the same df were best in tests) in folds stratified by site and age.  A setting
    is scored by the median over features of its held-out log-likelihood per
    subject, relative to the mean of the settings compared: the median is robust to
    the few degenerate features, such as near-empty voxels, in which flexible curves
    fail out of sample.  The features are drawn from feature_mask(d, mask_threshold),
    and the folds and settings are fitted in parallel threads (jobs).  site_sd and
    site_random as for NormativeModel.  df_mu is searched first (_search_df).  Returns
    df_mu, df_sigma and a record of the search."""
    ok = np.flatnonzero(feature_mask(d, mask_threshold)[0])
    rng = np.random.default_rng(seed)
    cols = np.sort(rng.choice(ok, min(max_features, ok.size), replace=False))
    Y = np.asarray(d.Y[:, cols], np.float64)
    fold = _df_folds(d, k, seed)
    Cs = (lambda idx: None) if d.C is None else (lambda idx: d.C[idx])
    cache = {}

    def heldout(task):
        (dm, ds), f = task
        tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        m = NormativeModel(dm, ds, cov, jobs=1, site_sd=site_sd, site_random=site_random).fit(
            Y[tr], d.age[tr], d.male[tr], d.site[tr], C=Cs(tr))
        known = np.isin(d.site[te], m.site_levels)     # sites seen in training
        mu = np.empty((te.size, m.valid.size))
        sd = np.empty_like(mu)
        for sel, site in ((known, d.site[te]), (~known, None)):
            if np.any(sel):
                idx = te[sel]
                mu[sel], sd[sel] = m.mu_sigma(d.age[idx], d.male[idx],
                                              None if site is None else site[sel], C=Cs(idx))
        z = (Y[te][:, m.valid] - mu) / sd
        lf = np.full(cols.size, np.nan)
        lf[m.valid] = np.sum(-np.log(sd) - 0.5 * z ** 2, axis=0)
        return lf

    def criteria(configs):
        todo = [c for c in configs if c not in cache]
        res = _map(heldout, [(c, f) for c in todo for f in range(k)], jobs)
        for i, c in enumerate(todo):
            cache[c] = np.sum(res[i * k:(i + 1) * k], axis=0) / d.n
        L = np.stack([cache[c] for c in configs])
        return np.nanmedian(L - np.nanmean(L, axis=0), axis=1)

    dm, ds, stages = _search_df(criteria, df_mu, df_sigma, DF_GRID_VOXEL)
    return dm, ds, dict(
        df_mu=dm, df_sigma=ds, selected=bool(stages), method='cross-validation',
        criterion='median over features of the held-out log-likelihood per subject of '
                  'normal models, relative to the mean of the settings compared',
        folds=k, features=int(cols.size), stages=stages)


def age_bias(err, age):
    """Dependence of the BrainAGE values err on chronological age: the slope of their
    regression on age [years per year] and their mean in the youngest and in the oldest
    TAIL_SHARE of the subjects, after removing the median of all.  An estimate that is
    shrunk toward the middle of the age range has a negative slope, a positive mean in
    the youngest and a negative one in the oldest subjects."""
    err = err - np.median(err)
    order = np.argsort(age, kind='stable')
    m = max(1, int(round(TAIL_SHARE * len(age))))
    return dict(slope=float(np.polyfit(age, err, 1)[0]) if np.ptp(age) > 0 else np.nan,
                bias_young=float(np.mean(err[order[:m]])),
                bias_old=float(np.mean(err[order[-m:]])))


def select_df_brainage(d, kw, df_mu=DF_AUTO, df_sigma=DF_AUTO, k=DF_FOLDS, seed=0):
    """Spline df of age of the normative models of NDMBrainAge, the same for all
    principal component scores and regions, by k-fold cross-validation of the global
    brain age of the training data d (folds stratified by site and age).

    A setting is scored by the mean absolute error of the held-out brain age after
    removing its median; df_mu is searched first (_search_df).  An estimate that is
    shrunk toward the middle of the age range can have a smaller error than an unbiased
    one, so the record also keeps, for every setting tried, the dependence of the
    held-out BrainAGE on age (age_bias: 'slope', 'bias_young', 'bias_old'), which shows
    whether a setting buys its error with such a bias.  The PCA of every fold is
    computed once (with_df), and the warp is not used during the search.  With pca = 0
    the voxel-wise model is shared with the z-maps, and its df are chosen as for them
    (select_df_normative).  Returns df_mu, df_sigma and a record.
    """
    if not kw.get('pca', 100):
        return select_df_normative(d, kw.get('cov'), df_mu, df_sigma, k, seed=seed,
                                   mask_threshold=kw.get('mask_threshold'),
                                   site_sd=kw.get('site_sd', False),
                                   site_random=kw.get('site_random', False))
    if DF_AUTO not in (df_mu, df_sigma):
        return int(df_mu), int(df_sigma), dict(df_mu=int(df_mu), df_sigma=int(df_sigma),
                                                selected=False)
    base = {key: v for key, v in kw.items() if key not in ('df_mu', 'df_sigma', 'verbose')}
    base.update(parcellation=False, warp=False, brainloss=False)
    fold = _df_folds(d, k, seed)
    folds = []
    for f in range(k):
        tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        dtr = d.subset(tr)
        est = NDMBrainAge(**base).fit(dtr)
        meta = replace(dtr, Y=np.empty((tr.size, 0), np.float32))     # without the data
        folds.append((te, est, [part.model_input(dtr.Y) for part in est.parts], meta))
        del dtr
    cache = {}

    def score(dm, ds):
        if (dm, ds) not in cache:
            pred = np.full(d.n, np.nan)
            for te, est, inputs, meta in folds:
                pred[te] = est.with_df(meta, dm, ds, inputs).predict(d.subset(te))['age']
            err = pred - d.age
            cache[(dm, ds)] = dict(mae=float(np.mean(np.abs(err - np.median(err)))),
                                   **age_bias(err, d.age))
        return cache[(dm, ds)]

    dm, ds, stages = _search_df(lambda configs: [-score(*c)['mae'] for c in configs], df_mu,
                                df_sigma, DF_GRID_BRAINAGE)
    for st in stages:
        del st['criterion']
        for key in ('mae', 'slope', 'bias_young', 'bias_old'):
            st[key] = [cache[c][key] for c in zip(st['df_mu'], st['df_sigma'])]
    return dm, ds, dict(
        df_mu=dm, df_sigma=ds, selected=True, method='cross-validation',
        criterion='mean absolute error of the held-out global brain age after removing '
                  'its median', folds=k, stages=stages)


def _print_df_search(rec):
    """Table of the settings tried in the choice of the df of the brain age models."""
    print(f"    {'df mu/sigma':12s}{'MAE':>8s}{'slope':>8s}{'youngest':>10s}{'oldest':>8s}"
          f"   (slope of the held-out BrainAGE on age; its mean in the youngest and the "
          f"oldest {100 * TAIL_SHARE:.0f}%)")
    for st in rec.get('stages', []):
        for i, (m, s_) in enumerate(zip(st['df_mu'], st['df_sigma'])):
            mark = ' *' if (m, s_) == (rec['df_mu'], rec['df_sigma']) else ''
            print(f"    {f'{m}/{s_}':12s}{st['mae'][i]:8.3f}{st['slope'][i]:+8.3f}"
                  f"{st['bias_young'][i]:+10.2f}{st['bias_old'][i]:+8.2f}{mark}")


def _resolve_df(d, kw, which):
    """Numeric (df_mu, df_sigma) for the brain age ('brainage') or the voxel/vertex-
    wise models ('voxel') of the training data d, chosen by cross-validation where kw
    gives 'auto' (default without df: 5 and 3), and the record of the choice.  Penalized
    splines (kw['penalized']) need no choice: 'auto' gives the basis sizes DF_PENALIZED."""
    dm, ds = kw.get('df_mu', 5), kw.get('df_sigma', 3)
    if kw.get('penalized'):
        dm = DF_PENALIZED['mu'] if dm == DF_AUTO else int(dm)
        ds = DF_PENALIZED['sigma'] if ds == DF_AUTO else int(ds)
        return dm, ds, dict(df_mu=dm, df_sigma=ds, selected=False, method='penalized splines')
    if DF_AUTO not in (dm, ds):
        return int(dm), int(ds), dict(df_mu=int(dm), df_sigma=int(ds), selected=False)
    t0 = time.time()
    print(f"  {d.name}: choosing the spline df of the "
          f"{'brain age models' if which == 'brainage' else 'z-map models'} by "
          f"{DF_FOLDS}-fold cross-validation", flush=True)
    if which == 'brainage':
        dm, ds, rec = select_df_brainage(d, kw, dm, ds)
        if rec.get('stages') and 'slope' in rec['stages'][0]:
            _print_df_search(rec)
    else:
        dm, ds, rec = select_df_normative(d, kw.get('cov'), dm, ds,
                                          mask_threshold=kw.get('mask_threshold'),
                                          site_sd=kw.get('site_sd', False),
                                          site_random=kw.get('site_random', False))
    rec['seconds'] = round(time.time() - t0, 1)
    return dm, ds, rec


# ---------------------------------------------------------------------------
# Diagnostics: Q statistics and worm plots by age group
# ---------------------------------------------------------------------------

def _age_groups(age, n_groups):
    """Indices of n_groups age groups of (nearly) equal size."""
    order = np.argsort(age, kind='stable')
    return [g for g in np.array_split(order, n_groups) if g.size]


def q_statistics(Z, age, n_groups=10, n_coef=(0, 0, 0, 0)):
    """Q statistics (Royston & Wright 2000; Q.stats of gamlss) of z-scores Z (n, p).

    In age groups of equal size, the mean (Z1), variance (Z2, Wilson-Hilferty),
    skewness (Z3, D'Agostino) and kurtosis (Z4, Anscombe-Glynn) of the z-scores are
    standardized; Q_k is the sum of Z_k^2 over the groups, with chi-square p-values
    for n_groups - n_coef[k] degrees of freedom (at least 1).  n_coef[k] is the
    number of coefficients of the age curve (with intercept) of the parameter that
    controls moment k: mu, sigma, nu and tau; 0 if it is not fitted (e.g. the shape
    of the normal family).  Each entry is a number or a (p,) array per feature.
    Returns Z (4, groups, p), Q (4, p), p (4, p), df (4, p) and the age ranges of
    the groups.
    """
    from scipy.stats import chi2, kurtosistest, skewtest
    Z = np.asarray(Z, np.float64)
    groups = _age_groups(age, n_groups)
    Zs = np.full((4, len(groups), Z.shape[1]), np.nan)
    for g, idx in enumerate(groups):
        z = Z[idx]
        m = np.sum(np.isfinite(z), axis=0)
        with np.errstate(all='ignore'), warnings.catch_warnings():
            warnings.simplefilter('ignore')
            Zs[0, g] = np.sqrt(m) * np.nanmean(z, axis=0)
            v = np.nanvar(z, axis=0, ddof=1)
            Zs[1, g] = (np.cbrt(v) - (1 - 2 / (9 * (m - 1)))) / np.sqrt(2 / (9 * (m - 1)))
            Zs[2, g] = np.ma.filled(np.ma.asarray(skewtest(z, axis=0, nan_policy='omit')[0],
                                                  dtype=float), np.nan)
            Zs[3, g] = np.ma.filled(np.ma.asarray(kurtosistest(z, axis=0, nan_policy='omit')[0],
                                                  dtype=float), np.nan)
    Q = np.sum(Zs ** 2, axis=1)
    df = np.maximum(len(groups) - np.vstack([np.broadcast_to(np.asarray(c, float), Z.shape[1:])
                                             for c in n_coef]), 1)
    return dict(Z=Zs, Q=Q, p=chi2.sf(Q, df), df=df,
                groups=np.array([(age[g].min(), age[g].max()) for g in groups]))


def worm_plot(Z, age, path, n_groups=6, title=''):
    """Worm plots (van Buuren & Fredriks 2001) by age group, summarized over features:
    median and 5-95% range over features of the detrended normal QQ plot, with the
    pointwise 95% band of one well-calibrated feature."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.stats import norm
    Z = np.asarray(Z, np.float64)
    Z = Z[:, np.all(np.isfinite(Z), axis=0)]
    xg = np.linspace(-2.5, 2.5, 51)
    groups = _age_groups(age, n_groups)
    fig, axes = plt.subplots(1, len(groups), figsize=(2.3 * len(groups), 2.8), sharey=True)
    for ax, idx in zip(np.atleast_1d(axes), groups):
        m = idx.size
        x = norm.ppf((np.arange(1, m + 1) - 0.5) / m)
        dev = np.sort(Z[idx], axis=0) - x[:, None]
        pos = np.interp(xg, x, np.arange(m))             # same x for all features
        i0 = np.clip(np.floor(pos).astype(int), 0, m - 2)
        w = (pos - i0)[:, None]
        D = (1 - w) * dev[i0] + w * dev[i0 + 1]
        lo, med, hi = np.percentile(D, [5, 50, 95], axis=1)
        band = 1.96 * np.sqrt(norm.cdf(xg) * norm.sf(xg) / m) / norm.pdf(xg)
        ax.fill_between(xg, lo, hi, color='#2a78d6', alpha=0.2, lw=0)
        ax.plot(xg, med, color='#2a78d6', lw=1.5)
        ax.plot(xg, band, color='#898781', lw=0.8, ls=(0, (3, 2)))
        ax.plot(xg, -band, color='#898781', lw=0.8, ls=(0, (3, 2)))
        ax.axhline(0, color='#c3c2b7', lw=0.6)
        ax.set_title(f"age {age[idx].min():.0f}-{age[idx].max():.0f}", fontsize=8)
        ax.set_xlabel('unit normal quantile', fontsize=7)
        ax.tick_params(labelsize=7)
    np.atleast_1d(axes)[0].set_ylabel('deviation', fontsize=7)
    np.atleast_1d(axes)[0].set_ylim(-0.6, 0.6)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig.legend([Line2D([], [], color='#2a78d6', lw=1.5), Patch(color='#2a78d6', alpha=0.2, lw=0),
                Line2D([], [], color='#898781', lw=0.8, ls=(0, (3, 2)))],
               ['median over features', '5-95% of features',
                '95% band of one well-calibrated feature'],
               loc='lower center', ncol=3, frameon=False, fontsize=7)
    fig.suptitle(title, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _age_coefficients(m):
    """Numbers of coefficients of the age curves of mu and sigma of the model m, with
    their intercepts, for the df of the Q statistics: numbers, or for penalized splines
    the effective df of every feature (p_valid,) instead of the basis size."""
    out = []
    for part, basis in (('mu', m.basis_mu), ('sigma', m.basis_sigma)):
        df = basis.df
        if f'{part} age' in m.sp_names:
            edf = np.asarray(m.edf)[m.sp_names.index(f'{part} age')]
            df = np.where(np.isfinite(edf), edf, df)
        out.append(1 + df)
    return out


def run_diagnostics(sets, train, prefix, n_groups=10):
    """Q statistics and worm plots of the voxel/vertex-wise models on their training
    data (z-scores at the subjects' own sites): <prefix>_diagnostics.csv (summary),
    <prefix>_diagnostics_<model>.mat (Q statistics, p-values, degrees of freedom and
    convergence per feature, with ind and dim of the input for mat2image.py) and
    <prefix>_wormplot_<model>.png.  The df of the Q statistics count the coefficients of
    the age curves, with penalized splines their effective df (_age_coefficients)."""
    from scipy.io import savemat
    rows = []
    for s, d in zip(sets, train):
        if s.voxel is None:
            continue
        m = s.voxel.model
        Y = d.Y if s.voxel.warper is None else s.voxel.warper.transform(d.Y)
        Z = m.copy()
        Z.offset[:], Z.scale[:] = 0, 1
        Z = Z.zscores(Y, d.age, d.male, d.site, C=d.C)       # at the subjects' own sites
        n_coef = _age_coefficients(m) + [0, 0]                   # age curves with intercept
        if m.family != 'normal':
            shape = 1 + (0 if m.basis_shape is None else m.basis_shape.df * m.shape_age)
            n_coef[2] = shape                                     # nu
            n_coef[3] = shape if m.family == 'shash' else 0       # tau (gg has none)
        q = q_statistics(Z, d.age, n_groups, n_coef)
        name = os.path.splitext(d.name.split('+')[0])[0]
        savemat(f'{prefix}_diagnostics_{name}.mat', {'NDMdiag': dict(
            Q=_full_map(q['Q'], m), p_Q=_full_map(q['p'], m), df_Q=_full_map(q['df'], m),
            age_groups=q['groups'], converged=_full_map(m.converged[None].astype(float), m)[0],
            family=m.family, model=d.name, df_mu=m.basis_mu.df, df_sigma=m.basis_sigma.df,
            mask_threshold=(s.voxel.mask_info or {}).get('threshold', np.nan),
            ind=np.zeros(0) if d.ind is None else d.ind,
            dim=np.zeros(0) if d.dim is None else d.dim)},
            do_compression=True)
        try:
            worm_plot(Z, d.age, f'{prefix}_wormplot_{name}.png',
                      title=f'{_model_key(d.name)}: {m.family}, {d.n} training subjects')
        except ImportError:
            _note("matplotlib is not installed: no worm plots.")
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            from scipy.stats import kurtosis, skew
            sk, ku = np.abs(skew(Z, axis=0)), np.abs(kurtosis(Z, axis=0))
        rows.append((d.name, m.family, *[100 * np.mean(q['p'][k] < 0.05) for k in range(4)],
                     np.nanmedian(sk), np.nanmedian(ku),
                     100 * np.mean(m.shape_age) if m.family != 'normal' else 0.0,
                     100 * np.mean(~m.converged), m.basis_mu.df, m.basis_sigma.df))
    if not rows:
        return
    head = ['model', 'family', 'Q1_mean_pct_p05', 'Q2_variance_pct_p05', 'Q3_skewness_pct_p05',
            'Q4_kurtosis_pct_p05', 'median_abs_skew', 'median_abs_excess_kurtosis',
            'pct_age_dependent_shape', 'pct_not_converged', 'df_mu', 'df_sigma']
    with open(prefix + '_diagnostics.csv', 'w') as f:
        f.write(','.join(head) + '\n')
        for r in rows:
            f.write(','.join([r[0], r[1]] + [f'{v:.4f}' for v in r[2:-2]]
                             + [str(int(v)) for v in r[-2:]]) + '\n')
    print(f"\nDiagnostics on the training data ({n_groups} age groups); share of features "
          "with p < 0.05 (5% expected):")
    print(f"  {'model':40s} {'family':7s} {'Q1 mean':>8s} {'Q2 var':>7s} {'Q3 skew':>8s} "
          f"{'Q4 kurt':>8s} {'|skew|':>7s} {'|kurt|':>7s}")
    for r in rows:
        print(f"  {r[0][:40]:40s} {r[1]:7s} {r[2]:7.1f}% {r[3]:6.1f}% {r[4]:7.1f}% {r[5]:7.1f}% "
              f"{r[6]:7.3f} {r[7]:7.3f}")
    print(f"Saved {prefix}_diagnostics.csv, {prefix}_diagnostics_*.mat and {prefix}_wormplot_*.png")


def _full_map(values, m):
    """(k, p_valid) values of a model as (k, n_features) with NaN for invalid features."""
    full = np.full((values.shape[0], m.n_features), np.nan)
    full[:, m.valid] = values
    return full


# ---------------------------------------------------------------------------
# Saving and loading models
# ---------------------------------------------------------------------------

@dataclass
class ModelSet:
    """Models fitted to one input (segmentation/resolution/smoothing/surface
    measure); info describes its feature space and is checked against new data."""
    info: dict
    brainage: NDMBrainAge | None = None
    voxel: VoxelModel | None = None


def _model_key(name):
    """Model part of a file name, e.g. 's4rp1_4mm' of 's4rp1_4mm_IXI547_CAT12.9.mat'."""
    base = os.path.basename(name.split('+')[0])
    m = re.match(r'(.*?_\d+mm)_', base)
    return m.group(1) if m else base.split('_')[0]


def _ind_hash(ind):
    if ind is None:
        return None
    return hashlib.sha1(np.asarray(ind, dtype=np.int64).ravel().tobytes()).hexdigest()


def data_info(d: Data):
    """Feature space of the data d, checked against new data by check_compatible()."""
    return dict(name=d.name, key=_model_key(d.name), n_features=int(d.Y.shape[1]),
                is_surf=bool(d.is_surf), res=d.res,
                dim=None if d.dim is None else [int(x) for x in d.dim],
                n_vertices=None if d.ind is None else int(np.size(d.ind)),
                ind_sha1=_ind_hash(d.ind))


def check_compatible(info, d: Data):
    """Raise an error if the data d do not match the feature space info of a model."""
    err = []
    if d.Y.shape[1] != info['n_features']:
        err.append(f"{d.Y.shape[1]} features instead of {info['n_features']}")
    if bool(d.is_surf) != info['is_surf']:
        err.append("surface data" if d.is_surf else "volume data")
    if info['res'] and d.res and d.res != info['res']:
        err.append(f"resolution {d.res} mm instead of {info['res']} mm")
    if info['dim'] and d.dim is not None and [int(x) for x in d.dim] != info['dim']:
        err.append(f"dimensions {[int(x) for x in d.dim]} instead of {info['dim']}")
    # older volume files of cat_io_data2mat.m store no voxel indices: compare stored ones
    if info['ind_sha1'] and d.ind is not None and _ind_hash(d.ind) != info['ind_sha1']:
        err.append("other vertex or voxel indices (ind)")
    if err:
        raise ValueError(f"{d.name} does not match the model of {info['name']}: "
                         + '; '.join(err) + '.')
    if _model_key(d.name) != info['key']:
        _note(f"Note: {d.name} is applied to the model of {info['name']}.")


def _uses_sex(s: ModelSet):
    """True if the models of s use sex."""
    m = s.brainage.parts[0].model if s.brainage is not None else s.voxel.model
    return bool(m.use_male)


def _used_covariates(sets):
    """Covariates used by the normative models of sets: (mean, log SD) name lists."""
    mean, sd = {}, {}
    for s in sets:
        models = [p.model for p in s.brainage._models()] if s.brainage is not None else []
        models += [s.voxel.model] if s.voxel is not None else []
        for m in models:
            mean.update(dict.fromkeys(m.cov_mean))
            sd.update(dict.fromkeys(m.cov_sd))
    return list(mean), list(sd)


def _git_version():
    """Short git commit of neurogamlss.py, if available."""
    try:
        import subprocess
        out = subprocess.run(['git', '-C', HERE, 'rev-parse', '--short', 'HEAD'],
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None
    except Exception:
        return None


def model_description(train, kw, contents, vkw=None, age_range=(0, np.inf),
                      sets=None):
    """Description of the models sets fitted to train (list of Data with the
    training subjects used): settings, training sample and covariates (requested
    and, with sets, used)."""
    d0 = train[0]
    cov = kw.get('cov') or Covariates()
    sites = d0.name.split('+')
    settings = {k: v for k, v in kw.items() if k not in ('cov', 'atlas_dir', 'verbose')}
    settings.update(voxel_model={**VOXEL_DEFAULTS, **(vkw or {})},
                    age_range=[float(x) if np.isfinite(x) else None for x in age_range],
                    spline_boundary=list(SPLINE_BOUNDARY))
    desc = dict(format=MODEL_FORMAT, version=MODEL_VERSION,
                created=time.strftime('%Y-%m-%d %H:%M:%S'), neurogamlss=_git_version(),
                contents=contents, settings=settings,
                training=dict(files=[d.name for d in train], n=int(d0.n),
                              age_min=float(np.min(d0.age)), age_max=float(np.max(d0.age)),
                              sites=sites,
                              n_per_site=[int(np.sum(d0.site == s)) for s in range(len(sites))],
                              both_sexes=bool(np.unique(d0.male).size > 1)),
                covariates=None)
    if cov.names:
        desc['covariates'] = dict(asdict(cov), min=[float(x) for x in np.min(d0.C, axis=0)],
                                  max=[float(x) for x in np.max(d0.C, axis=0)])
        if sets is not None:
            desc['covariates']['used_mean'], desc['covariates']['used_sd'] = _used_covariates(sets)
    return desc


def _to_tree(obj, path, arrays):
    """JSON tree of a nested state; arrays are replaced by references and collected."""
    if isinstance(obj, np.ndarray):
        key = '/'.join(map(str, path))
        arrays[key] = obj
        return {'__array__': key, 'shape': list(obj.shape), 'dtype': obj.dtype.str}
    if isinstance(obj, dict):
        return {str(k): _to_tree(v, path + [k], arrays) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_tree(v, path + [i], arrays) for i, v in enumerate(obj)]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def _from_tree(tree, get):
    """Nested state of a JSON tree; get(key) returns the array of a reference."""
    if isinstance(tree, dict):
        if '__array__' in tree:
            a = np.asarray(get(tree['__array__']))
            # row-major as when fitted: arrays of mat-files are column-major, and
            # matrix products of those differ in the last bits
            return np.ascontiguousarray(
                a.astype(np.dtype(tree['dtype']), copy=False).reshape(tree['shape']))
        return {k: _from_tree(v, get) for k, v in tree.items()}
    if isinstance(tree, list):
        return [_from_tree(v, get) for v in tree]
    return tree


def _to_mat(obj):
    """Nested state for savemat: dicts -> structs, lists -> cell arrays or numeric
    vectors, None -> []."""
    if isinstance(obj, dict):
        return {k: _to_mat(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        if obj and all(isinstance(v, (int, float, np.number)) and not isinstance(v, bool)
                       for v in obj):
            return np.asarray(obj, dtype=np.float64)
        cell = np.empty(len(obj), dtype=object)
        for i, v in enumerate(obj):
            cell[i] = _to_mat(v)
        return cell
    return np.zeros((0, 0)) if obj is None else obj


def _mat_get(x, key):
    """Array at the path key ('a/0/b') of a struct read with struct_as_record=False."""
    for p in key.split('/'):
        if p.isdigit():                            # element of a cell array
            if isinstance(x, np.ndarray):
                x = x.ravel()[int(p)]
        else:
            while isinstance(x, np.ndarray) and x.dtype == object:
                x = x.ravel()[0]
            x = getattr(x, p)
    return x


def save_models(path, sets, description):
    """Save fitted models (list of ModelSet) with their description.

    <name>.mat : MATLAB struct NDMmodel (the description and, for every input,
                 info, brainage and voxel) and the JSON string meta_json
    <name>.npz : NumPy archive with the arrays and the JSON string __meta__
    The description and the feature space of every input are also written to
    <name>.json; load_models() uses the copy in the model file.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext not in ('.mat', '.npz'):
        raise ValueError(f"{path}: the model file needs the extension .mat or .npz.")
    state = dict(description, models=[dict(
        info=s.info, brainage=None if s.brainage is None else s.brainage.get_state(),
        voxel=None if s.voxel is None else s.voxel.get_state()) for s in sets])
    arrays = {}
    meta = json.dumps(_to_tree(state, [], arrays))
    if ext == '.npz':
        np.savez_compressed(path, __meta__=np.array(meta), **arrays)
    else:
        from scipy.io import savemat
        savemat(path, {'NDMmodel': _to_mat(state), 'meta_json': meta},
                do_compression=True, long_field_names=True)
    info = dict(description, models=[dict(s.info, brainage=s.brainage is not None,
                                          voxel=s.voxel is not None) for s in sets])
    json_path = os.path.splitext(path)[0] + '.json'
    with open(json_path, 'w') as f:
        json.dump(_to_tree(info, [], {}), f, indent=2)
    print(f"Saved models to {path} and their description to {json_path}")


def load_models(path, atlas_dir=ATLAS_DIR):
    """Models saved by save_models(): (list of ModelSet, description)."""
    ext = os.path.splitext(path)[1].lower()
    if ext == '.npz':
        with np.load(path, allow_pickle=False) as f:
            if '__meta__' not in f.files:
                raise ValueError(f"{path} is not a NeuroGAMLSS model file.")
            state = _from_tree(json.loads(str(f['__meta__'])), lambda key: f[key])
    elif ext == '.mat':
        from scipy.io import loadmat
        m = loadmat(path, squeeze_me=False, struct_as_record=False)
        if 'meta_json' not in m or 'NDMmodel' not in m:
            raise ValueError(f"{path} is not a NeuroGAMLSS model file.")
        tree = json.loads(str(np.asarray(m['meta_json']).ravel()[0]))
        state = _from_tree(tree, lambda key: _mat_get(m['NDMmodel'], key))
    else:
        raise ValueError(f"{path}: the model file needs the extension .mat or .npz.")
    if state.get('format') not in (MODEL_FORMAT,) + LEGACY_FORMATS:
        raise ValueError(f"{path} is not a NeuroGAMLSS model file.")
    if state.get('version', 0) > MODEL_VERSION:
        raise ValueError(f"{path} was saved by a newer version of neurogamlss.py.")
    sets = []
    for s in state.pop('models'):
        est = None if s['brainage'] is None else NDMBrainAge.from_state(s['brainage'], atlas_dir)
        vm = None if s['voxel'] is None else VoxelModel.from_state(s['voxel'], est)
        sets.append(ModelSet(s['info'], est, vm))
    return sets, state


def _describe(desc, path):
    """One-line summary of a model description."""
    tr = desc['training']
    s = (f"{path}: {desc['contents']}, fitted {desc['created']} to {tr['n']} subjects "
         f"aged {tr['age_min']:.1f}-{tr['age_max']:.1f} ({', '.join(tr['sites'])})")
    cov = desc.get('covariates')
    if cov:
        s += (f"; covariates in the mean: {', '.join(cov.get('used_mean', cov['mean'])) or '-'}, "
              f"in the log SD: {', '.join(cov.get('used_sd', cov['sd'])) or '-'}")
    return s


# ---------------------------------------------------------------------------
# GPR BrainAGE replica (BA_gpr.m / BA_gpr_core.m) and trend correction
# ---------------------------------------------------------------------------

def gpr_baseline(Y_train, age_train, Y_test, mean_hyp=100.0, lik_hyp=-1.0):
    """Predicted age of the GPR BrainAGE (linear kernel, PCA, no dropout).

    Scaling to 0..1, PCA with n-1 components, rescaling of the scores to 0..1
    and a GP with linear covariance and constant prior mean as in BA_gpr.m.
    PCA signs differ from MATLAB's svd, which changes the rescaled scores
    slightly, so results are close to but not identical with BA_gpr_ui.m.
    """
    mn, mx = float(Y_train.min()), float(Y_train.max())
    center = Y_train.mean(axis=0, dtype=np.float64).astype(np.float32)
    Xtr = (Y_train - center) / np.float32(mx - mn)
    Xte = (Y_test - center) / np.float32(mx - mn)
    lam, U = np.linalg.eigh(_gram(Xtr, Xtr))
    k = min(Xtr.shape) - 1
    lam, U = lam[::-1][:k], np.ascontiguousarray(U[:, ::-1][:, :k])
    Mtr = U * np.sqrt(lam)                         # training scores (U S)
    Mte = _gram(Xte, Xtr) @ U / np.sqrt(lam)
    lo, hi = Mtr.min(), Mtr.max()
    Mtr, Mte = (Mtr - lo) / (hi - lo), (Mte - lo) / (hi - lo)
    K = Mtr @ Mtr.T
    alpha = np.linalg.solve(K + np.exp(2 * lik_hyp) * np.eye(len(K)),
                            np.asarray(age_train, float) - mean_hyp)
    return mean_hyp + Mte @ Mtr.T @ alpha


def correct_age(pred, age, ctrl, method, site=None):
    """Predicted age (n,) or (n, k) corrected with the control subjects ctrl (indices).

    'offset' subtracts the median BrainAGE of the controls (the offset-only
    correction of BA_gpr_ui.m), 'trend' subtracts a linear trend of BrainAGE on
    age estimated on the controls (trend_method = 1, trend_degree = 1),
    'none' returns the estimate unchanged.  Columns are corrected separately.
    With the sites site (n,) of several test sites, every site subtracts the median
    of its own controls ('offset'), and the trend has a common slope and an intercept
    per site ('trend'); the slope comes from the age differences within the sites, or
    across them if no site has controls of different ages.  Sites without controls
    use all controls.
    """
    P = np.array(pred, dtype=np.float64).reshape(len(age), -1)
    ba = P - age[:, None]
    ctrl = np.asarray(ctrl)
    levels, code = (None, None) if site is None else np.unique(site, return_inverse=True)
    if levels is not None and levels.size < 2:
        code = None
    if method == 'offset' and code is None:
        P -= np.nanmedian(ba[ctrl], axis=0)
    elif method == 'offset':
        pooled = np.nanmedian(ba[ctrl], axis=0)
        for s in range(levels.size):
            c = ctrl[code[ctrl] == s]
            P[code == s] -= np.nanmedian(ba[c], axis=0) if c.size else pooled
    elif method == 'trend' and code is None:
        for j in range(P.shape[1]):
            P[:, j] -= np.polyval(np.polyfit(age[ctrl], ba[ctrl, j], 1), age)
    elif method == 'trend':
        cc = code[ctrl]
        have = np.unique(cc)
        D = np.column_stack([age[ctrl], cc[:, None] == have[None, :]])
        if np.linalg.matrix_rank(D) == D.shape[1]:      # common slope within the sites
            slope = np.linalg.lstsq(D, ba[ctrl], rcond=None)[0][0]
        else:                                          # no age variation within any site
            slope = np.polyfit(age[ctrl], ba[ctrl], 1)[0]
        res = ba[ctrl] - age[ctrl, None] * slope
        icpt = np.tile(res.mean(axis=0), (levels.size, 1))     # sites without controls
        for s in have:
            icpt[s] = res[cc == s].mean(axis=0)
        P -= age[:, None] * slope + icpt[code]
    elif method != 'none':
        raise ValueError(f"Unknown correction {method!r}.")
    return P.reshape(np.shape(pred))


def trend_correct(pred, age, ctrl):
    """BrainAGE with linear trend correction estimated on the controls ctrl."""
    return correct_age(pred, age, ctrl, 'trend') - age


# ---------------------------------------------------------------------------
# Ensemble and evaluation
# ---------------------------------------------------------------------------

def ensemble_weights(pred, age, method='gls'):
    """Weights summing to one that combine the age estimates of several models.

    pred : (n, m) estimates for control subjects
    'mean' equal weights, 'mae' 1/MAE^2 (BA_gpr_ui.m D.ensemble = 5),
    'gls'  minimum mean squared error under the sum-to-one constraint,
           w ~ C^-1 1 with C = E[e e'] of the errors e = pred - age.
    """
    m = pred.shape[1]
    E = pred - age[:, None]
    if m == 1 or method == 'mean' or len(pred) == 0:    # no subjects of known age: equal
        w = np.ones(m)
    elif method == 'mae':
        w = 1 / np.mean(np.abs(E), axis=0) ** 2
    elif method == 'gls':
        w = np.linalg.solve(E.T @ E / len(E), np.ones(m))
    else:
        raise ValueError(f"Unknown ensemble method {method!r}.")
    return w / w.sum()


def metrics(ba, age, ci=None):
    """Summary of BrainAGE values (predicted - chronological age) of controls.  slope is
    that of the regression of BrainAGE on age [years per year]; with the limits ci =
    (lower, upper) of the likelihood-ratio intervals of the predicted age, cover95 is
    the share of subjects whose chronological age lies within them."""
    fin = np.isfinite(ba) & np.isfinite(age)
    slope = (np.polyfit(age[fin], ba[fin], 1)[0] if fin.sum() > 1 and np.ptp(age[fin]) > 0
             else np.nan)
    out = dict(MAE=np.mean(np.abs(ba)), RMSE=np.sqrt(np.mean(ba ** 2)),
               r_pred_age=np.corrcoef(ba + age, age)[0, 1],
               r_BA_age=np.corrcoef(ba, age)[0, 1], slope=slope, mean_BA=np.mean(ba))
    if ci is not None:
        ok = np.isfinite(ci[0]) & np.isfinite(ci[1])
        out['cover95'] = (np.mean((ci[0][ok] <= age[ok]) & (age[ok] <= ci[1][ok]))
                          if ok.any() else np.nan)
    return out


def _print_table(rows):
    cols = ['MAE', 'RMSE', 'r_pred_age', 'r_BA_age', 'slope', 'mean_BA', 'cover95']
    w = max(len(r[0]) for r in rows) + 2
    print(f"{'':{w}s}" + ''.join(f"{c:>11s}" for c in cols))
    for name, m in rows:
        print(f"{name:{w}s}" + ''.join(
            f"{m[c]:11.3f}" if c in m and np.isfinite(m[c]) else f"{'':11s}" for c in cols))


def _average_curves(curves):
    """Mean of age curves (NDMBrainAge.age_curves) at the same ages, such as those of
    the folds of a cross-validation or of the estimators of several test sites; curves
    is a list of (curves, weight).  Curves of models without sex count for both sexes."""
    cols = max(c['bias'].shape[1] for c, _ in curves)
    first = next(c for c, _ in curves if c['bias'].shape[1] == cols)
    w = np.array([wt for _, wt in curves], dtype=np.float64)
    out = dict(age=first['age'], male=first['male'])
    for key in first:
        if key not in out:
            A = np.stack([np.broadcast_to(c[key], (len(out['age']), cols)) for c, _ in curves])
            out[key] = np.tensordot(w / w.sum(), A, axes=1)
    return out


def _subject_curves(used, brain_age, age, male, n_rep, ages=None, seed=0):
    """Bootstrap curves of the estimators used for the subjects of one model, and the
    bias that they give for every subject.

    used : list of (NDMBrainAge, rows of its subjects): one estimator, or one per test
           site that was adapted on its own
    brain_age, age, male : brain ages before any correction, chronological ages (NaN:
           unknown) and sex of all subjects (n,)
    Returns the curves (age_curves with n_rep replicates), averaged over the estimators
    with their numbers of subjects as weights, and two (n,) arrays: the bias curve of
    the estimator and sex of every subject
    - at its chronological age: the BrainAGE that the fitted models let expect for a
      subject whose brain is typical of its age.  Like the trend of a trend correction
      it is a function of the chronological age, so it adds no noise to BrainAGE, but a
      predicted age corrected with it is no longer a function of the image alone; NaN
      without age
    - at its brain age: a function of the image alone, which aims at the true age of
      every brain but carries the error of the brain age into the correction.
    """
    n = len(brain_age)
    curves, at_age, at_brain_age = [], np.full(n, np.nan), np.full(n, np.nan)
    for est, rows in used:
        if not rows.size:
            continue
        cur = est.age_curves(ages, n_rep, seed)
        curves.append((cur, rows.size))
        col = ((male[rows] > 0.5).astype(int) if cur['male'].size > 1
               else np.zeros(rows.size, int))
        for c in np.unique(col):
            sub = rows[col == c]
            at_age[sub] = np.interp(age[sub], cur['age'], cur['bias'][:, c])
            at_brain_age[sub] = np.interp(brain_age[sub], cur['age'], cur['bias'][:, c])
    return _average_curves(curves), at_age, at_brain_age


def _print_bootstrap(names, curves, n_cols=10):
    """Table of the bootstrap curves of the models (means of the sexes) at up to n_cols
    ages."""
    if any(not np.array_equal(c['age'], curves[0]['age']) for c in curves[1:]):
        for name, cur in zip(names, curves):
            _print_bootstrap([name], [cur], n_cols)
        return
    age = curves[0]['age']
    idx = np.unique(np.round(np.linspace(0, age.size - 1, min(n_cols, age.size))).astype(int))
    print("\nParametric bootstrap of the brain age at the true age a (data drawn from the "
          "fitted models): bias [years], SD, share of estimates at the ends of the age grid "
          f"and coverage of the {100 * CI_LEVEL:.0f}% likelihood-ratio intervals")
    w = max(len(nm) for nm in names) + 2
    print(f"{'age':{w + 10}s}" + ''.join(f"{a:7.0f}" for a in age[idx]))
    rows = (('bias', 'bias', '+7.2f'), ('SD', 'sd', '7.2f'), ('at ends', 'at_bound', '7.2f'),
            ('coverage', 'cover', '7.2f'))
    for nm, cur in zip(names, curves):
        for label, key, fmt in rows:
            vals = np.mean(cur[key], axis=1)[idx]
            print(f"{nm if key == 'bias' else '':{w}s}{label:10s}"
                  + ''.join(format(v, fmt) if np.isfinite(v) else f"{'':7s}" for v in vals))


def _parse_index(spec, n):
    """MATLAB-style 1-based index list '1:108,150,160:170' -> 0-based array."""
    idx = []
    for part in spec.split(','):
        a, _, b = part.partition(':')
        idx.extend(range(int(a) - 1, int(b) if b else int(a)))
    idx = np.array(idx)
    if idx.min() < 0 or idx.max() >= n:
        raise ValueError(f"Index {spec} out of range 1..{n}.")
    return idx


# ---------------------------------------------------------------------------
# Drivers
# ---------------------------------------------------------------------------

def _valid_train(d: Data, age_range):
    """Subjects usable for training: valid age within age_range, no missing covariates."""
    ok = np.isfinite(d.age) & (d.age > 0) & (d.age >= age_range[0]) & (d.age <= age_range[1])
    if d.C is not None:
        ok &= np.all(np.isfinite(d.C), axis=1)
    return ok


def _subjects_mismatch(datas, specs, option):
    """Error message if the inputs of a command-line option do not contain the same
    subjects (one input per model), else None.  Inputs of one model from different
    sites are probably meant to be joined with '+'."""
    d0 = datas[0]
    for d in datas[1:]:
        if d.n == d0.n and np.allclose(d.age, d0.age, equal_nan=True):
            continue
        diff = (f"{d.name} has {d.n} subjects and {d0.name} has {d0.n}" if d.n != d0.n else
                f"{d.name} and {d0.name} contain subjects of different ages")
        msg = (f"{option} takes one file per model with the same subjects, such as gray and "
               f"white matter of one sample, but {diff}.")
        if len({_model_key(x.name) for x in datas}) == 1:
            msg += (" These files look like samples of one model from different sites. Join "
                    f"them with '+' to use them as the sites of one sample:\n  {option} "
                    + '+'.join(specs))
        return msg
    return None


def _check_same_subjects(datas):
    for d in datas[1:]:
        if d.n != datas[0].n or not np.allclose(d.age, datas[0].age, equal_nan=True):
            raise ValueError(f"{d.name} and {datas[0].name} do not contain the same subjects.")


def _combine(res, ages, ctrl, method):
    """Ensemble of the global and regional estimates of all models."""
    pred = np.column_stack([r['age'] for r in res])
    w = ensemble_weights(pred[ctrl], ages[ctrl], method)
    out = dict(weights=w, age=pred @ w)
    regions = sorted({r_ for r in res for r_ in r['regions']})
    reg = np.full((len(ages), len(regions)), np.nan)
    for j, r_ in enumerate(regions):
        cols = [r['regional'][:, r['regions'].index(r_)] for r in res if r_ in r['regions']]
        P = np.column_stack(cols)
        reg[:, j] = P @ ensemble_weights(P[ctrl], ages[ctrl], method)
    out['regional'], out['regions'] = reg, regions
    return out


def _combine_crossfit(res, ages, ctrl, method, fold):
    """_combine for cross-validation: the ensemble of the subjects of every fold uses
    weights estimated on the subjects ctrl of the other folds.  'weights' are those of
    all subjects (for display and for new data)."""
    out = _combine(res, ages, ctrl, method)
    pred = np.column_stack([r['age'] for r in res])
    reg_cols = [[r['regional'][:, r['regions'].index(r_)] for r in res if r_ in r['regions']]
                for r_ in out['regions']]
    out['age'] = np.full(len(ages), np.nan)
    out['regional'] = np.full((len(ages), len(out['regions'])), np.nan)
    for f in np.unique(fold[fold >= 0]):
        te = np.flatnonzero(fold == f)
        tr = ctrl[fold[ctrl] != f]
        out['age'][te] = pred[te] @ ensemble_weights(pred[tr], ages[tr], method)
        for j, cols in enumerate(reg_cols):
            P = np.column_stack(cols)
            out['regional'][te, j] = P[te] @ ensemble_weights(P[tr], ages[tr], method)
    return out


def _crossfit_gpr_ensemble(P, ages, ctrl, method, fold):
    """Cross-fitted ensemble of the GPR estimates P (n, m), as _combine_crossfit."""
    out = np.full(len(ages), np.nan)
    for f in np.unique(fold[fold >= 0]):
        te = np.flatnonzero(fold == f)
        tr = ctrl[fold[ctrl] != f]
        out[te] = P[te] @ ensemble_weights(P[tr], ages[tr], method)
    return out


def cross_validate(datas, kfold=10, seed=0, age_range=(0, np.inf), gpr=True,
                   ensemble='gls', bias_replicates=0, correction='none', **kw):
    """k-fold cross-validation of the NDM brain age (and GPR baseline).  With
    bias_replicates, the bootstrap curves of the outputs are the means of the models of
    the folds.  correction 'bias' subtracts the bootstrap bias of the model of every fold
    at the chronological age of its test subjects (as apply_models, without controls);
    the estimates without it are kept for comparison."""
    if correction == 'bias' and not bias_replicates:
        raise ValueError("The correction 'bias' needs bootstrap replicates (bias_replicates).")
    _check_same_subjects(datas)
    d0 = datas[0]
    ok = _valid_train(d0, age_range)
    if np.sum(~ok):
        print(f"{int(np.sum(~ok))} subject(s) excluded (invalid age, outside age range or "
              "missing covariates).")

    # age-stratified folds with random tie-breaking
    rng = np.random.default_rng(seed)
    idx = np.flatnonzero(ok)
    order = idx[np.lexsort((rng.random(idx.size), d0.age[idx]))]
    fold = np.full(d0.n, -1)
    fold[order] = np.arange(order.size) % kfold

    n = d0.n
    res, kws = [], []
    for d in datas:
        # df chosen once on all subjects (slightly optimistic for the CV estimates)
        dm, ds, rec = _resolve_df(d.subset(np.flatnonzero(ok)), kw, 'brainage')
        kws.append(dict(kw, df_mu=dm, df_sigma=ds))
        if rec.get('selected'):
            print(f"{d.name}: df of mu {dm}, of sigma {ds} chosen by cross-validation on all "
                  f"subjects ({rec['seconds']:.0f}s)", flush=True)
        res.append(dict(name=d.name, age=np.full(n, np.nan), sd=np.full(n, np.nan),
                        ci_low=np.full(n, np.nan), ci_high=np.full(n, np.nan),
                        ci_open=np.zeros(n, bool), ci_parts=np.zeros(n, int),
                        deviation=np.full(n, np.nan), deviation_age=np.full(n, np.nan),
                        at_bound=np.zeros(n, bool), regional=None, regions=[],
                        region_names=[], gpr=np.full(n, np.nan), df_mu=dm, df_sigma=ds,
                        curves=[], bias=np.full(n, np.nan), bias_age=np.full(n, np.nan),
                        thresholds=[]))
    # ages of the bootstrap curves: the grid of a model of all subjects
    margin = kw.get('grid_margin', 5.0)
    curve_ages = np.arange(max(d0.age[ok].min() - margin, 0.0),
                           d0.age[ok].max() + margin + CURVE_STEP / 2, CURVE_STEP)
    for f in range(kfold):
        tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        tr = tr[ok[tr]]
        print(f"fold {f + 1}/{kfold}: {tr.size} training, {te.size} test subjects", flush=True)
        for d, r, kd in zip(datas, res, kws):
            t0 = time.time()
            est = NDMBrainAge(**kd).fit(d.subset(tr))
            r['thresholds'].append((est.mask_info or {}).get('threshold', np.nan))
            out = est.predict(d.subset(te))
            for key in ('age', 'sd', 'at_bound', 'ci_low', 'ci_high', 'ci_open', 'ci_parts',
                        'deviation', 'deviation_age', 'brainloss', 'brainloss_age'):
                if key in out:
                    r.setdefault(key, np.full(n, np.nan))[te] = out[key]
            if bias_replicates:
                cur, r['bias_age'][te], r['bias'][te] = _subject_curves(
                    [(est, np.arange(te.size))], out['age'], d.age[te], d.male[te],
                    bias_replicates, curve_ages)
                r['curves'].append((cur, te.size))
            if correction == 'bias':
                r.setdefault('age_nobias', np.full(n, np.nan))[te] = out['age']
                for key in ('age', 'ci_low', 'ci_high'):
                    r[key][te] -= r['bias_age'][te]
            for key in ('regional', 'regional_deviation', 'regional_deviation_age',
                        'regional_brainloss', 'regional_brainloss_age'):
                if key in out:
                    if r.get(key) is None:
                        r[key] = np.full((n, len(est.regions)), np.nan)
                    r[key][te] = out[key]
            r['regions'], r['region_names'] = est.regions, est.region_names
            if gpr:
                r['gpr'][te] = gpr_baseline(d.Y[tr], d.age[tr], d.Y[te])
            print(f"  {d.name}: {time.time() - t0:.1f}s", flush=True)

    if gpr:
        # trend of every test fold from the out-of-fold estimates of the other folds
        # (a trend fitted on all subjects and evaluated on them was optimistic and made
        # r(BrainAGE, age) of the GPR baseline zero by construction)
        for r in res:
            r['gpr_ba'] = np.full(n, np.nan)
            for f in range(kfold):
                te = np.flatnonzero(fold == f)
                tr = np.flatnonzero((fold != f) & ok & np.isfinite(r['gpr']))
                r['gpr_ba'][te] = trend_correct(r['gpr'], d0.age, tr)[te]
    for r in res:
        r['curves'] = _average_curves(r['curves']) if bias_replicates else None
        r['mask_threshold'] = float(np.median(r.pop('thresholds')))  # of the folds
    out = _summarize(datas, res, d0.age, ok, ensemble, gpr, fold=fold)
    if correction == 'bias':
        out['correction'] = correction
    return out


def fit_models(train, kw, brainage=True, voxel=False, vkw=None):
    """Fit models to every training input (list of Data with the subjects to use).

    brainage : NDMBrainAge(**kw) for the brain age
    voxel    : VoxelModel for the z-maps with vkw (family, shape_df, tau_max,
               shape_prior; VOXEL_DEFAULTS); with pca=0 and the normal family, the
               voxel-wise model of the brain age is shared (fitted once)
    Spline df given as 'auto' in kw are chosen per input by cross-validation
    (select_df_brainage, select_df_normative); the choice and its record are kept
    in ModelSet.info ('df_brain_age', 'df_voxel') and saved with the models.
    Returns a list of ModelSet.
    """
    vkw = {**VOXEL_DEFAULTS, **(vkw or {})}
    sets = []
    for d in train:
        t0 = time.time()
        info, est, vm, msg, dfs = data_info(d), None, None, '', []
        if brainage:
            dm, ds, info['df_brain_age'] = _resolve_df(d, kw, 'brainage')
            est = NDMBrainAge(**dict(kw, df_mu=dm, df_sigma=ds)).fit(d)
            dfs.append(f"brain age {dm}/{ds}")
            if est.loss_model is not None:
                info['df_brainloss'] = est.loss_record
                dfs.append(f"BrainLOSS {est.loss_model.df_mu}/{est.loss_model.df_sigma}")
        if voxel:
            if est is not None and not est.pca and vkw['family'] == 'normal':
                vm = VoxelModel.from_ndm(est)
                info['df_voxel'] = info['df_brain_age']
            else:
                dm, ds, info['df_voxel'] = _resolve_df(
                    d, dict(kw, mask_threshold=vkw['mask_threshold']), 'voxel')
                vm = VoxelModel(dm, ds, kw.get('cov'), site_sd=kw.get('site_sd', False),
                                penalized=kw.get('penalized', False),
                                site_random=kw.get('site_random', False), **vkw).fit(d)
                dfs.append(f"z-maps {dm}/{ds}")
            m = vm.model
            if m.family != 'normal':
                msg = (f"; {m.family}: {int(np.sum(~m.shape_converged))} of {m.valid.size} "
                       "not converged")
                if m.basis_shape is not None:
                    msg += f", age-dependent shape in {int(np.sum(m.shape_age))}"
        info['mask'] = (vm if vm is not None else est).mask_info
        if vm is not None and vm.model.sp_names:
            msg += vm.model._describe_penalties().replace('; median', '; z-maps: median')
        chosen = any(r.get('selected') for key, r in info.items() if key.startswith('df_'))
        mk = info['mask']
        print(f"  {d.name}: fitted in {time.time() - t0:.1f}s; df mu/sigma {', '.join(dfs)}"
              f"{' (chosen by cross-validation)' if chosen else ''}"
              f"{' (basis of penalized splines)' if kw.get('penalized') else ''}; {mk['n_used']} of "
              f"{mk['n_features']} voxels/vertices used (mean >= {mk['threshold']:.3g}){msg}",
              flush=True)
        sets.append(ModelSet(info, est, vm))
    return sets


def _site_columns(site, ctrl):
    """Indicator columns (n_controls, k - 1) of the k sites of the controls ctrl (none
    for one site or site None), which the nuisance regression keeps like age and sex."""
    if site is None:
        return np.zeros((len(ctrl), 0))
    sc = np.asarray(site)[ctrl]
    levels = np.unique(sc)
    return (sc[:, None] == levels[None, 1:]).astype(np.float64)


def _several_sites(site, ctrl):
    """Codes 0..k-1 of the sites of the controls ctrl if they come from several of the
    sites site (n,), else None (one site, or site None)."""
    if site is None:
        return None
    levels, code = np.unique(np.asarray(site)[ctrl], return_inverse=True)
    return code if levels.size > 1 else None


def _within_sites(X, code):
    """X (n, p) minus the mean of every site code (n,): the variation within the sites.
    X itself for one site (code None)."""
    if code is None:
        return X
    X = np.array(X, dtype=np.float64)
    for s in np.unique(code):
        X[code == s] -= X[code == s].mean(axis=0)
    return X


class PSpline:
    """Penalized spline basis of a nuisance variable (P-spline, Eilers & Marx, 1996), as
    in ComCat: a linear column, which is not penalized, and the nonlinear part of a
    cubic B-spline basis with size functions on equally spaced knots over the range of
    the training values.  The nonlinear part is the basis minus its least-squares fit
    by intercept and slope in the training values, in coordinates in which the
    second-order difference penalty of the B-spline coefficients is the sum of squares
    of the size - 2 coefficients (a ridge penalty).  Values outside the training range
    get the nonlinear part of the nearest boundary, so that the curve continues there
    with the slope of the linear column.  A variable with fewer than size + 2 distinct
    training values stays linear."""

    penalized = np.zeros(1, dtype=bool)         # columns with the penalty (linear: none)

    def __init__(self, x, size=NUISANCE_BASIS, degree=3):
        x = np.asarray(x, dtype=np.float64)
        sd = float(x.std())
        self.mean, self.sd = float(x.mean()), sd if sd > 0 else 1.0
        self.lo, self.hi, self.degree, self.knots = float(x.min()), float(x.max()), degree, None
        if size - degree < 1 or np.unique(x).size < size + 2:
            return
        inner = np.linspace(self.lo, self.hi, size - degree + 1)
        step = inner[1] - inner[0]
        self.knots = np.concatenate([self.lo - step * np.arange(degree, 0, -1), inner,
                                     self.hi + step * np.arange(1, degree + 1)])
        self.line = np.linalg.lstsq(np.column_stack([np.ones_like(x), x]), self._basis(x),
                                    rcond=None)[0]
        D = np.diff(np.eye(size), n=2, axis=0)
        ev, V = np.linalg.eigh(D.T @ D)
        pos = ev > ev.max() * 1e-10
        self.T = V[:, pos] / np.sqrt(ev[pos])
        self.penalized = np.r_[False, np.ones(self.T.shape[1], dtype=bool)]

    def _basis(self, x):
        from scipy.interpolate import BSpline
        return BSpline(self.knots, np.eye(len(self.knots) - self.degree - 1), self.degree)(x)

    def __call__(self, x):
        x = np.asarray(x, dtype=np.float64)
        lin = ((x - self.mean) / self.sd)[:, None]
        if self.knots is None:
            return lin
        c = np.clip(x, self.lo, self.hi)
        rest = self._basis(c) - np.column_stack([np.ones_like(c), c]) @ self.line
        return np.hstack([lin, rest @ self.T])


def _reml_penalty(D, pen, data):
    """Common ridge penalty of the penalized columns pen (q,) of the design D (n, q),
    estimated by REML from all features of the data, an iterable of arrays (n,
    features) without missing values, each feature standardized.

    Per feature, y = U a + B b + e with b ~ N(0, s^2 / lam) and e ~ N(0, s^2): U are
    the unpenalized columns, B the penalized ones, and the variance s^2 is profiled
    out.  The restricted log-likelihood is summed over the features and maximized over
    NUISANCE_GRID values of lam, 14 decades around the median squared singular value of
    B after projecting out U.  Returns lam and the effective df of the penalized
    columns; (inf, 0) if these columns add nothing to U or there are no features."""
    n = D.shape[0]
    eps = np.finfo(np.float64).eps
    U, B = D[:, ~pen], D[:, pen]
    Uu, su, _ = np.linalg.svd(U, full_matrices=False)
    Qu = Uu[:, :int(np.sum(su > su[0] * max(U.shape) * eps))] if su.size else Uu[:, :0]
    W, s, _ = np.linalg.svd(B - Qu @ (Qu.T @ B), full_matrices=False)
    ok = s > (s[0] if s.size else 0) * max(B.shape) * eps
    W, s2 = W[:, ok], s[ok] ** 2
    rss, C2 = [], []
    for Y in data:
        sd = Y.std(axis=0)
        y = (Y - Y.mean(axis=0)) / np.where(sd > 0, sd, 1.0)
        c2 = (W.T @ y) ** 2
        rss.append(np.sum(y ** 2, axis=0) - np.sum((Qu.T @ y) ** 2, axis=0) - c2.sum(axis=0))
        C2.append(c2)
    if not s2.size or not sum(r.size for r in rss):
        return np.inf, 0.0
    rss, C2 = np.maximum(np.concatenate(rss), 0.0), np.hstack(C2)
    n_eff = n - Qu.shape[1]
    grid = np.median(s2) * 10.0 ** np.linspace(-6, 8, NUISANCE_GRID)
    score = np.empty(grid.size)
    for i, lam in enumerate(grid):
        sig2 = (rss + (lam / (s2 + lam)) @ C2) / n_eff     # residual variance per feature
        score[i] = (n_eff * np.sum(np.log(np.maximum(sig2, 1e-300)))
                    + rss.size * np.sum(np.log1p(s2 / lam)))
    lam = float(grid[int(np.argmin(score))])
    return lam, float(np.sum(s2 / (s2 + lam)))


def nuisance_solve(D, pen, k, data=None):
    """Rows P (k, n_controls) that give the coefficients of the k nuisance columns, the
    last ones of the controls' design D of nuisance_design, for any data of the
    controls; the penalty; and the effective df of the nuisance columns.

    Without penalized columns pen (linear model), P comes from the pseudo-inverse of D
    (penalty None, k df).  With them (P-splines), they share one ridge penalty,
    estimated by REML from the controls' data (_reml_penalty): data is an iterable of
    arrays (n_controls, features) without missing values.  An infinite penalty leaves
    the linear terms only."""
    if not pen.any():
        return np.linalg.pinv(D)[-k:], None, float(k)
    if data is None:
        raise ValueError("The penalty of the P-splines needs the data of the controls.")
    lam, edf = _reml_penalty(D, pen, data)
    P = np.zeros((D.shape[1], D.shape[0]))
    if np.isfinite(lam):
        A = np.vstack([D, np.diag(np.sqrt(np.where(pen, lam, 0.0)))])
        P = np.linalg.pinv(A)[:, :D.shape[0]]
    else:
        P[~pen] = np.linalg.pinv(D[:, ~pen])
    return P[-k:], lam, edf + float(np.sum(~pen[-k:]))


def nuisance_design(Q, age, male, ctrl, model=NUISANCE_DEFAULT, names=None, site=None):
    """Regression of the nuisance correction (remove_nuisance, VoxelModel.zmaps).

    Returns the nuisance bases N (n, k) of all subjects, centred at their mean in the
    controls ctrl, the design D (n_controls, q) of the controls, whose last k columns
    are these bases, its penalized columns pen (q,), the names of the variables used
    and the df of age.  nuisance_solve gives the nuisance coefficients of any data of
    the controls from D and pen.  model 'pspline' (the default) has the columns of a
    P-spline per variable (PSpline), whose nonlinear ones are penalized; 'linear' has
    one column per variable and no penalty.  Missing values get the mean of the
    controls and bases of 0, i.e. no correction.  With the sites site (n,) of several
    test sites, the design also has an indicator of every site of the controls but
    one, so that the nuisance effects are estimated within the sites; the site effects
    are left to the adaptation with the controls.
    """
    if model not in NUISANCE_MODELS:
        raise ValueError(f"Unknown nuisance model {model!r}: use one of {NUISANCE_MODELS}.")
    Q = np.asarray(Q, dtype=np.float64).reshape(len(age), -1)
    names = [str(j + 1) for j in range(Q.shape[1])] if names is None else list(names)
    ctrl = np.asarray(ctrl)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        mean = np.nanmean(Q[ctrl], axis=0)
    missing = ~np.isfinite(Q)
    Q = np.where(missing, mean, Q)
    sc = None if site is None else np.asarray(site)[ctrl]
    groups = [] if sc is None or np.unique(sc).size < 2 else [sc == s for s in np.unique(sc)]
    bases, used, pen = [], [], []
    for j, nm in enumerate(names):
        x = Q[ctrl, j]
        if not (np.isfinite(mean[j]) and np.ptp(x) > 0):
            _note(f"Nuisance variable {nm} does not vary in the controls and is not used.")
        elif groups and not any(np.ptp(x[g]) > 0 for g in groups):
            _note(f"Nuisance variable {nm} does not vary within the sites of the controls and "
                  "is not used: the sites are adapted separately.")
        else:
            b = NaturalSpline(x, 1) if model == 'linear' else PSpline(x)
            bases.append(b(Q[:, j]) - b(x).mean(axis=0))
            if model != 'linear':       # a curve at the mean is not its mean: no correction
                bases[-1][missing[:, j]] = 0
            pen.append(np.zeros(1, dtype=bool) if model == 'linear' else b.penalized)
            used.append(nm)
    if not used:
        raise ValueError("No nuisance variable varies in the control subjects.")
    N = np.hstack(bases)
    a = np.asarray(age, dtype=np.float64)[ctrl]
    age_df = 0 if np.ptp(a) < 5 else min(3, max(1, ctrl.size // 20))
    cols = [np.ones((ctrl.size, 1))]
    if age_df:
        cols.append(NaturalSpline(a, age_df)(a))
    if np.unique(male[ctrl]).size > 1:
        cols.append(np.asarray(male[ctrl], dtype=np.float64)[:, None])
    D = np.hstack(cols + [_site_columns(site, ctrl), N[ctrl]])
    pen = np.r_[np.zeros(D.shape[1] - N.shape[1], dtype=bool), np.concatenate(pen)]
    if ctrl.size <= np.sum(~pen):
        raise ValueError(f"{ctrl.size} controls are too few for {int(np.sum(~pen))} "
                         f"{'unpenalized ' if pen.any() else ''}regression terms of the "
                         "nuisance correction.")
    return N, D, pen, used, age_df


def _nuisance_folds(Q, age, male, ctrl, model=NUISANCE_DEFAULT, names=None, k=5, seed=0,
                    site=None, data=None):
    """Designs of a k-fold cross-fit of the nuisance correction over the controls:
    list of (held-out, training) positions in ctrl with the bases N of all controls
    and the rows P fitted on the training controls (nuisance_design,
    nuisance_solve).  With several sites, the folds are stratified by site.  For
    P-splines, data(rows) gives the data of the controls at the positions rows (as for
    nuisance_solve), from which every fold estimates its own penalty.  Empty if the
    training folds are too small for the regression."""
    ctrl = np.asarray(ctrl)
    k = min(k, ctrl.size)
    if k < 2:
        return []
    rng = np.random.default_rng(seed)
    sc = None if site is None else np.asarray(site)[ctrl]
    if sc is None or np.unique(sc).size < 2:
        f = rng.permutation(np.arange(ctrl.size) % k)
    else:
        f = _site_folds(sc, k, rng)
    folds = []
    for j in range(k):
        te, tr = np.flatnonzero(f == j), np.flatnonzero(f != j)
        try:
            N, D, pen, _, _ = nuisance_design(Q, age, male, ctrl[tr], model, names, site)
        except ValueError:
            return []
        P = nuisance_solve(D, pen, N.shape[1], data(tr) if pen.any() else None)[0]
        folds.append((te, tr, N[ctrl], P))
    return folds


def _crossfit_share(Yc, folds, site=None, chunk=20000):
    """Held-out reduction of the controls' variance by the nuisance correction per
    feature, 1 - var(Yc - R) / var(Yc), where R of every control comes from the
    coefficients of the other folds.  Negative values mean that removing the fitted
    nuisance part adds variance to new subjects, i.e. the correction does not help.

    With the site codes site (n_controls,) of several sites, the share refers to the
    variance that the adaptation leaves: with and without the correction, every
    held-out control loses the shrunk offset of its site (site_adaptation), estimated
    in the training controls of its fold from their values, corrected with the
    coefficients of that fold.  Differences between the sites, which the adaptation
    removes anyway, then count for neither."""
    if site is None:
        R = np.full(Yc.shape, np.nan)
        for te, tr, Nc, P in folds:
            R[te] = Nc[te] @ (P @ Yc[tr])
        v0, v1 = np.var(Yc, axis=0), np.var(Yc - R, axis=0)
    else:
        k = int(site.max()) + 1
        v0, v1 = np.empty(Yc.shape[1]), np.empty(Yc.shape[1])
        for c0 in range(0, Yc.shape[1], chunk):
            Y = Yc[:, c0:c0 + chunk]
            E0, E1 = np.full(Y.shape, np.nan), np.full(Y.shape, np.nan)
            for te, tr, Nc, P in folds:
                W = Y - Nc @ (P @ Y[tr])            # corrected with this fold's coefficients
                E0[te] = Y[te] - site_adaptation(Y[tr], site[tr], k)[0][site[te]]
                E1[te] = W[te] - site_adaptation(W[tr], site[tr], k)[0][site[te]]
            v0[c0:c0 + chunk], v1[c0:c0 + chunk] = np.var(E0, axis=0), np.var(E1, axis=0)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(v0 > 0, 1 - v1 / v0, np.nan)


def nuisance_terms(Q, age, male, ctrl, model=NUISANCE_DEFAULT, names=None, site=None):
    """Number of unpenalized regression terms of the nuisance correction (as
    nuisance_design): all terms of the linear model, and all but the penalized
    nonlinear ones of the P-splines."""
    pen = nuisance_design(Q, age, male, ctrl, model, names, site)[2]
    return int(np.sum(~pen))


def remove_nuisance(d: Data, Q, ctrl, model=NUISANCE_DEFAULT, names=None, chunk=20000):
    """Test data d without the effects of nuisance variables Q (n, k), such as image
    quality measures, estimated in the control subjects ctrl of the test sample.

    Every voxel/vertex of the controls is regressed on an intercept, a natural spline
    of age (up to 3 df by the number of controls; none if their ages span less than 5
    years, as for repeated scans of one subject), sex, the sites of the controls if
    there are several (d.site), and the nuisance variables: penalized splines (model
    'pspline', the default: PSpline, with one penalty for all variables and
    voxels/vertices, estimated by REML) or linear terms (model 'linear').  The
    nuisance part, relative to its mean in the controls, is removed from all test
    subjects, whose data then enter models fitted without these variables.  Effects
    of age and sex are kept, and so are effects of a disease, which the controls do
    not have; site effects are left to the adaptation.  Values outside the range of
    the controls are extrapolated linearly, and missing values get no correction.
    Returns the corrected data and a record with the share of the controls' variance
    removed (median over voxels/vertices; in-sample, optimistic), its 5-fold
    cross-fitted counterpart explained_crossfit (_crossfit_share) and the effective df
    of the nuisance terms (edf; with P-splines also their penalty).  With controls
    from several sites, both shares refer to the variance within the sites, which is
    what the adaptation leaves: in-sample around the means of the sites, cross-fitted
    around the site offsets of the other folds.
    """
    ctrl = np.asarray(ctrl)
    N, D, pen, used, age_df = nuisance_design(Q, d.age, d.male, ctrl, model, names, d.site)
    sc = _several_sites(d.site, ctrl)
    Y = np.array(d.Y, dtype=np.float32)
    share = np.full(Y.shape[1], np.nan)
    share_cv = np.full(Y.shape[1], np.nan)
    idx = np.flatnonzero(np.all(np.isfinite(Y[ctrl]), axis=0))

    def data(rows):                 # the controls at the positions rows, in chunks
        return (np.asarray(Y[np.ix_(ctrl[rows], idx[c0:c0 + chunk])], dtype=np.float64)
                for c0 in range(0, idx.size, chunk))
    # the penalties (of all controls and of every fold) come from the uncorrected data
    P, lam, edf = nuisance_solve(D, pen, N.shape[1], data(np.arange(ctrl.size)))
    folds = _nuisance_folds(Q, d.age, d.male, ctrl, model, names, site=d.site, data=data)
    for c0 in range(0, idx.size, chunk):
        f = idx[c0:c0 + chunk]
        Yc = np.asarray(Y[np.ix_(ctrl, f)], dtype=np.float64)
        R = N @ (P @ Yc)                            # nuisance part of all subjects
        Y[:, f] = Y[:, f] - R
        vy = np.var(_within_sites(Yc, sc), axis=0)
        vr = np.var(_within_sites(R[ctrl], sc), axis=0)
        share[f] = np.where(vy > 0, vr / np.where(vy > 0, vy, 1), np.nan)
        if folds:
            share_cv[f] = _crossfit_share(Yc, folds, sc)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        rec = dict(names=used, n_controls=int(ctrl.size), model=model, age_df=int(age_df),
                   edf=float(edf), penalty=lam,
                   explained=float(np.nanmedian(share)) if idx.size else np.nan,
                   explained_crossfit=float(np.nanmedian(share_cv)) if idx.size else np.nan)
    return replace(d, Y=Y), rec


def _print_sites(names, code, ctrl, offsets=None, zmaps=None):
    """Table of several test sites: subjects, controls, the median BrainAGE of their
    controls before the correction (offsets (k, n_models)) and, for the z-maps of
    every model, the median shrinkage factor of the site offsets and their RMS."""
    k = len(names)

    def cells(values, fmt):
        return ['/'.join(format(v, fmt) if np.isfinite(v) else '-' for v in np.atleast_1d(row))
                for row in values]
    cols = [('subjects', [str(v) for v in np.bincount(code, minlength=k)]),
            ('controls', [str(v) for v in np.bincount(code[ctrl], minlength=k)])]
    if offsets is not None:
        cols.append(('BrainAGE offset', cells(offsets, '+.1f')))
    if zmaps:
        cols.append(('z shrinkage', cells(np.column_stack([z['site_shrinkage'] for z in zmaps]),
                                          '.2f')))
        cols.append(('z offset', cells(np.column_stack([z['site_offset_rms'] for z in zmaps]),
                                       '.2f')))
    legend = []
    if offsets is not None:
        legend.append("BrainAGE offset: median BrainAGE of the controls of the site before "
                      "the correction (per model)")
    if zmaps:
        legend.append("z-maps: site offsets between the mean of all controls (shrinkage 0) "
                      "and that of the site's controls (1), with a common scale; z offset: "
                      "their RMS over voxels/vertices")
    print("Test sites. " + '; '.join(legend))
    wn = max(len('site'), *(len(nm) for nm in names))
    widths = [max(len(t), *(len(c) for c in cs)) for t, cs in cols]
    print('  ' + 'site'.ljust(wn) + ''.join(f"  {t:>{wd}s}" for (t, _), wd in zip(cols, widths)))
    for j, nm in enumerate(names):
        print('  ' + nm.ljust(wn)
              + ''.join(f"  {cs[j]:>{wd}s}" for (_, cs), wd in zip(cols, widths)))


def apply_models(sets, test, adjust=None, correction='offset', ensemble='gls',
                 zmaps_out=False, normative_only=False, parcellation=False,
                 train=None, gpr=True, nuisance=None, mask_nonconverged=False,
                 crossfit_folds=5, controls_in_sample=False, bias_replicates=0):
    """Apply fitted models (list of ModelSet) to the test inputs in the same order.

    adjust         : indices of the control subjects of the test sample
    correction     : use of the controls for the test site.  Brain age: 'offset'
                     subtracts their median BrainAGE, 'adapt' adapts the normative
                     models (location and scale of the z-scores), 'agefree' adapts
                     them without the controls' ages (at their estimated brain ages)
                     and then subtracts their median BrainAGE, 'trend' removes a
                     linear trend of BrainAGE on age, 'none' only estimates the
                     ensemble weights.  'bias' subtracts the bias of the estimate at the
                     chronological age of every subject, by parametric bootstrap from
                     the models (bias_replicates), and then the median BrainAGE of the
                     controls; it also works without controls, then without the median.
                     The GPR baseline is corrected in the same way ('offset' for
                     'adapt', 'agefree' and 'bias').  The z-maps are adapted
                     with the controls unless 'none' (at their estimated brain ages
                     for 'agefree').
    zmaps_out      : also return voxel/vertex-wise z-maps at chronological age
    normative_only : only the z-maps of the voxel/vertex-wise models
    parcellation   : lobe-wise mean z of the z-maps (also if the brain age models
                     were fitted with parcellation)
    train          : training data of the models, needed for the GPR baseline
    nuisance       : dict(names, values (n, k), model) of nuisance variables of the test
                     subjects, such as image quality measures, whose effects are
                     estimated in the controls (adjust) and removed from the test data
                     before the models are applied (remove_nuisance); model 'pspline'
                     (penalized splines, the default) or 'linear'
    crossfit_folds : with adjust, the accuracy in the controls is also estimated by
                     k-fold cross-fitting over the controls (correction, nuisance
                     correction and ensemble weights from the other folds), because the
                     in-sample table evaluates the controls that estimated them; 0 skips
    controls_in_sample : adapt the controls' own z-maps with all controls (former
                     behaviour) instead of leave-one-out
    bias_replicates : replicates of the parametric bootstrap of the bias of the brain
                     age along age (NDMBrainAge.bootstrap; 0 = none)

    Test data from several sites (Data.site, e.g. '+'-joined files or --test-site) are
    adapted per site: the z-maps, the brain age models ('adapt', 'agefree') and
    BrainLOSS get offsets per site, shrunk toward the mean of all controls, and a
    common scale (site_adaptation), BrainAGE is corrected with the median of the
    controls of every site ('offset') or a trend with an intercept per site ('trend'),
    and the nuisance effects are estimated within the sites.  Sites without controls
    are adapted with all controls.
    """
    _check_same_subjects(test)
    if len(sets) != len(test):
        raise ValueError(f"{len(test)} test input(s) for {len(sets)} model(s).")
    for s, d in zip(sets, test):
        check_compatible(s.info, d)
        if (normative_only or zmaps_out) and s.voxel is None:
            raise ValueError(f"No voxel/vertex-wise normative model for {d.name}.")
        if not normative_only and s.brainage is None:
            raise ValueError(f"No brain age model for {d.name}.")
    test = _shared_sites(test)
    n = test[0].n
    age = test[0].age
    ok = np.isfinite(age) & (age > 0)
    if adjust is None:             # without controls only the bias correction remains
        correction = correction if correction == 'bias' else 'none'
        ctrl = np.flatnonzero(ok)
    else:
        ctrl = np.intersect1d(adjust, np.flatnonzero(ok))
        if not ctrl.size:
            raise ValueError("None of the control subjects has a valid age (0 or NaN).")
    code, site_names = site_codes(test[0].site, test[0].site_names)
    k = len(site_names)
    sites = code if k > 1 else None            # several test sites
    if sites is not None:
        test = [replace(d, site=code, site_names=site_names) for d in test]
        n_ctrl = np.bincount(code[ctrl], minlength=k) if adjust is not None else None
        if adjust is None:
            print(f"The test data come from {k} sites, which are not adapted without "
                  "controls (--adjust).")
        elif not n_ctrl.all():
            _note(f"Site(s) {', '.join(nm for nm, c in zip(site_names, n_ctrl) if not c)} "
                  "have no controls: their subjects are adapted with the controls of all "
                  "sites.")
    zc = None if correction == 'none' or adjust is None else ctrl
    cov_names = test[0].cov_names
    nuis = nz = None
    test_ba = test                 # data of the brain age models
    if nuisance is not None:
        if adjust is None:
            raise ValueError("The nuisance correction needs the control subjects (adjust).")
        nz = dict(nuisance, ctrl=ctrl)
        kind = nuisance.get('model', NUISANCE_DEFAULT)
        splines = kind == 'pspline'
        within = '' if _several_sites(sites, ctrl) is None else ' within the sites'
        names = nuisance_design(nuisance['values'], age, test[0].male, ctrl, kind,
                                nuisance['names'], sites)[3]
        nuis = dict(names=names, model=kind, explained=[], explained_crossfit=[], edf=[])
        n_terms = nuisance_terms(nuisance['values'], age, test[0].male, ctrl, kind,
                                 nuisance['names'], sites)
        if not normative_only:
            res = [remove_nuisance(d, nuisance['values'], ctrl, kind, nuisance['names'])
                   for d in test]
            test_ba = [r[0] for r in res]
            nuis['explained'] = [r[1]['explained'] for r in res]
            nuis['explained_crossfit'] = [r[1]['explained_crossfit'] for r in res]
            nuis['edf'] = [r[1]['edf'] for r in res]
        print(f"Nuisance variables {', '.join(names)} "
              f"({'penalized splines' if splines else 'linear terms'}): effects estimated in "
              f"{ctrl.size} controls{'' if sites is None else f' within {k} sites'} and removed "
              "from the test data (brain age) and z-scores (z-maps)", flush=True)
        if ctrl.size < 10 * n_terms:
            _note(f"The nuisance correction has {n_terms} "
                  f"{'unpenalized ' if splines else ''}regression terms for {ctrl.size} "
                  f"controls (fewer than 10 per term): its coefficients are noisy, and the "
                  f"correction can add more variance to new subjects than it removes.")
        for d, sh, cv, edf in zip(test, nuis['explained'], nuis['explained_crossfit'],
                                  nuis['edf']):
            print(f"  {d.name}: share of the controls' variance{within} removed {sh:.3f} "
                  f"(in-sample), held-out reduction {cv:+.3f} (5-fold cross-fitted)"
                  + (f"; {edf:.1f} effective df of the nuisance terms" if splines else ''))
            if np.isfinite(cv) and cv <= 0:
                _note(f"{d.name}: removing the nuisance effects does not reduce the variance "
                      f"of held-out controls{within}; the correction probably does not help.")

    if normative_only:
        if correction in ('agefree', 'bias'):
            raise ValueError(f"The correction {correction!r} needs brain age models.")
        zm = []
        for s, d in zip(sets, test):
            t0 = time.time()
            z = s.voxel.zmaps(d, zc, parcellation=parcellation, nuisance=nz,
                              mask_nonconverged=mask_nonconverged,
                              loo_controls=not controls_in_sample)
            zm.append(dict(z, model=d.name, family=s.voxel.model.family, ind=d.ind, dim=d.dim,
                           age=age, male=d.male, df_mu=s.voxel.model.df_mu,
                           df_sigma=s.voxel.model.df_sigma,
                           mask_threshold=(s.voxel.mask_info or {}).get('threshold', np.nan)))
            print(f"  {d.name}: {time.time() - t0:.1f}s", flush=True)
            if nuis is not None:
                cv = z['nuisance_explained_crossfit']
                print(f"    z-scores: share of the controls' variance{within} removed "
                      f"{z['nuisance_explained']:.3f} (in-sample), held-out reduction {cv:+.3f} "
                      "(5-fold cross-fitted)"
                      + (f"; {z['nuisance_edf']:.1f} effective df of the nuisance terms"
                         if splines else ''), flush=True)
                if np.isfinite(cv) and cv <= 0:
                    _note(f"{d.name}: removing the nuisance effects does not reduce the "
                          f"variance of the z-scores of held-out controls{within}; the "
                          "correction probably does not help.")
        if zc is None:
            print("No adaptation to the test site: z-maps at the reference site of the "
                  "training data.")
        elif sites is None:
            print(f"z-maps adapted to the test site with {zc.size} controls.")
        else:
            _print_sites(site_names, code, ctrl, zmaps=zm)
        out = dict(age=age, male=test[0].male, models=np.array([d.name for d in test], dtype=object),
                   correction=correction, ind_control=ctrl + 1, normative_only=True, zmaps=zm)
        if cov_names:
            out['covariates'] = np.array(cov_names, dtype=object)
        if sites is not None:
            out.update(site=code + 1, site_names=np.array(site_names, dtype=object))
            if adjust is not None:
                out['site_controls'] = np.bincount(code[ctrl], minlength=k)
        _add_nuisance(out, nuis)
        return out

    post = correction if correction in ('offset', 'trend') else 'none'
    if correction == 'agefree' or (correction == 'bias' and adjust is not None):
        post = 'offset'
    if correction == 'bias' and not bias_replicates:
        raise ValueError("The correction 'bias' needs bootstrap replicates (bias_replicates).")
    gpr_post = 'offset' if correction in ('adapt', 'agefree') else post
    gpr = gpr and train is not None
    res = []
    for i, (s, dte, draw) in enumerate(zip(sets, test_ba, test)):
        t0 = time.time()
        est = s.brainage.copy()
        if sites is not None and correction in ('adapt', 'agefree'):
            ests = est.adapt_sites(dte.subset(ctrl), k, agefree=correction == 'agefree')
            out = est.predict_sites(ests, dte)
            used = [(e, np.flatnonzero(code == j)) for j, e in enumerate(ests)]
        else:
            if correction == 'adapt':
                est.adapt(dte.subset(ctrl))
            elif correction == 'agefree':
                est.adapt_agefree(dte.subset(ctrl))
            out = est.predict(dte)
            used = [(est, np.arange(n))]
        curves, bias_age, bias = (
            _subject_curves(used, out['age'], np.where(ok, age, np.nan), dte.male,
                            bias_replicates)
            if bias_replicates else (None, np.full(n, np.nan), np.full(n, np.nan)))
        # brain age before the correction with the controls: with 'bias' minus the bias
        # at the chronological age (subjects of unknown age keep their estimate)
        raw = out['age']
        if correction == 'bias':
            raw = raw - np.where(np.isfinite(bias_age), bias_age, 0.0)
        corrected = correct_age(raw, age, ctrl, post, sites)
        shift = corrected - out['age']         # the intervals move with the estimates
        r = dict(name=dte.name, age_raw=raw, age=corrected,
                 sd=out['sd'], at_bound=out['at_bound'], ci_low=out['ci_low'] + shift,
                 ci_high=out['ci_high'] + shift, ci_open=out['ci_open'],
                 ci_parts=out['ci_parts'], curves=curves, bias=bias, bias_age=bias_age,
                 df_mu=est.df_mu, df_sigma=est.df_sigma,
                 mask_threshold=(est.mask_info or {}).get('threshold', np.nan),
                 regional=correct_age(out['regional'], age, ctrl, post, sites),
                 regions=est.regions, region_names=est.region_names, gpr=np.full(n, np.nan),
                 offset=np.nanmedian(raw[ctrl] - age[ctrl]) if ctrl.size else np.nan)
        if correction == 'bias':               # the same without the bias correction
            r['age_nobias'] = correct_age(out['age'], age, ctrl, post, sites)
        if sites is not None and adjust is not None:   # median BrainAGE of site controls
            r['site_offset'] = np.array([
                np.nanmedian(raw[c] - age[c]) if c.size else np.nan
                for c in (ctrl[code[ctrl] == j] for j in range(k))])
        for key in ('deviation', 'deviation_age', 'regional_deviation', 'regional_deviation_age'):
            r[key] = out[key]
        for key in ('brainloss', 'brainloss_age'):
            if key in out:
                L = np.column_stack([out[key], out['regional_' + key]])
                if zc is not None and sites is None:   # standardized with the controls
                    L = (L - np.nanmean(L[zc], axis=0)) / np.nanstd(L[zc], axis=0, ddof=1)
                elif zc is not None:                   # offsets per site, common scale
                    o, scale, _ = site_adaptation(L[zc], code[zc], k)
                    L = (L - o[code]) / scale
                r[key], r['regional_' + key] = L[:, 0], L[:, 1:]
        if gpr:
            r['gpr'] = gpr_baseline(train[i].Y, train[i].age, dte.Y)
            r['gpr_ba'] = correct_age(r['gpr'], age, ctrl, gpr_post, sites) - age
        if zmaps_out:
            r['zmaps'] = s.voxel.zmaps(
                draw, zc, out['age'][zc] if correction == 'agefree' else None,
                parcellation or est.parcellation, est.atlas_dir, nuisance=nz,
                mask_nonconverged=mask_nonconverged, loo_controls=not controls_in_sample)
        res.append(r)
        print(f"  {dte.name}: {time.time() - t0:.1f}s", flush=True)
    if correction == 'bias' and not np.all(ok):
        print(f"{int(np.sum(~ok))} subject(s) of unknown age keep their brain age without the "
              "bias correction, which needs the chronological age.")
    if adjust is None:
        print("No --adjust given: no correction for the test site and equal ensemble weights."
              + (" The bias of the estimate at chronological age is subtracted (bias)."
                 if correction == 'bias' else ''))
    elif sites is None:
        print(f"Correction for the test site: {correction} ({ctrl.size} controls)")
    else:
        print(f"Correction for {k} test sites: {correction} ({ctrl.size} controls)")
        if correction != 'none':
            _print_sites(site_names, code, ctrl, np.column_stack([r['site_offset'] for r in res]),
                         [r['zmaps'] for r in res] if zmaps_out else None)
    gpr_label = {'offset': 'offset corr.', 'trend': 'trend corr.', 'none': 'uncorrected'}[gpr_post]
    title = ("Accuracy in all test subjects (their status is unknown; no --adjust)"
             if adjust is None else
             f"In-sample accuracy in the {ctrl.size} controls: the correction and the ensemble "
             f"weights were estimated in these controls (optimistic"
             f"{'; mean_BA and r_BA_age are fixed by construction' if post != 'none' else ''})")
    out = _summarize(test, res, age, ok, ensemble, gpr, ctrl=ctrl, gpr_label=gpr_label,
                     weights_from_data=adjust is not None, table_title=title)
    if adjust is not None and crossfit_folds:
        try:
            cv = _crossfit_accuracy(sets, test, ctrl, age, correction, ensemble, gpr, train,
                                    nuisance, res, k=crossfit_folds, sites=sites)
        except (ValueError, np.linalg.LinAlgError) as err:   # e.g. too few controls per fold
            _note(f"No cross-fitted accuracy: {err}")
            cv = None
        if cv is not None:
            out.update(cv)
    out['correction'] = correction
    out['offset'] = np.array([r['offset'] for r in res])  # median BrainAGE of controls before correction
    if sites is not None:
        out.update(site=code + 1, site_names=np.array(site_names, dtype=object))
        if adjust is not None:
            out.update(site_controls=np.bincount(code[ctrl], minlength=k),
                       site_offset=np.column_stack([r['site_offset'] for r in res]))
    if cov_names:
        out['covariates'] = np.array(cov_names, dtype=object)
    if zmaps_out:
        out['zmaps'] = [dict(r['zmaps'], model=r['name'], family=s.voxel.model.family,
                             ind=d.ind, dim=d.dim, age=age, male=d.male,
                             df_mu=s.voxel.model.df_mu, df_sigma=s.voxel.model.df_sigma,
                             mask_threshold=(s.voxel.mask_info or {}).get('threshold', np.nan))
                        for r, d, s in zip(res, test, sets)]
    _add_nuisance(out, nuis)
    return out


def _crossfit_accuracy(sets, test, ctrl, age, correction, ensemble, gpr, train, nuisance, res,
                       k=5, seed=0, sites=None):
    """Accuracy of the brain age in the controls ctrl by k-fold cross-fitting over them.

    For every fold, the site correction (offset, trend, adapt, agefree, and the offset
    after the bias correction, which is not estimated in the controls), the nuisance
    correction and the ensemble weights are estimated in the controls of the other
    folds and applied to the held-out controls, so that no control is evaluated with
    an estimate it entered.  With the site codes sites (n,) of several test sites, the
    folds are stratified by site and the corrections are those of apply_models per
    site.  Prints the table and returns the cross-fitted BrainAGE of the controls (NaN
    for the other subjects).
    """
    n, nc, M = len(age), ctrl.size, len(res)
    k = min(k, nc // 5)
    if k < 2:
        _note(f"{nc} controls are too few for a cross-fitted accuracy (at least 10).")
        return None
    post = {'offset': 'offset', 'trend': 'trend', 'agefree': 'offset',
            'bias': 'offset'}.get(correction, 'none')
    gpr_post = 'offset' if correction in ('adapt', 'agefree') else post
    refit = correction in ('adapt', 'agefree') or nuisance is not None
    ac = age[ctrl]
    sc = None if sites is None else sites[ctrl]
    rng = np.random.default_rng(seed)
    f = rng.permutation(np.arange(nc) % k) if sc is None else _site_folds(sc, k, rng)
    B = np.full((nc, M), np.nan)
    Bg = np.full((nc, M), np.nan)
    e, eg = np.full(nc, np.nan), np.full(nc, np.nan)
    for j in range(k):
        tr, te = np.flatnonzero(f != j), np.flatnonzero(f == j)
        P, Pg = np.full((nc, M), np.nan), np.full((nc, M), np.nan)
        for i, (s, d, r) in enumerate(zip(sets, test, res)):
            if refit:
                dc = d.subset(ctrl)
                if nuisance is not None:
                    dc = remove_nuisance(dc, nuisance['values'][ctrl], tr,
                                         nuisance.get('model', NUISANCE_DEFAULT),
                                         nuisance['names'])[0]
                est = s.brainage.copy()
                if sc is not None and correction in ('adapt', 'agefree'):
                    pa = est.predict_sites(est.adapt_sites(
                        dc.subset(tr), int(sites.max()) + 1, agefree=correction == 'agefree'),
                        dc)['age']
                else:
                    if correction == 'adapt':
                        est.adapt(dc.subset(tr))
                    elif correction == 'agefree':
                        est.adapt_agefree(dc.subset(tr))
                    pa = est.predict(dc)['age']
                if correction == 'bias':
                    pa = pa - r['bias_age'][ctrl]
                pg = (gpr_baseline(train[i].Y, train[i].age, dc.Y)
                      if gpr and nuisance is not None else (r['gpr'][ctrl] if gpr else None))
            else:
                pa, pg = r['age_raw'][ctrl], (r['gpr'][ctrl] if gpr else None)
            P[:, i] = correct_age(pa, ac, tr, post, sc)
            if gpr:
                Pg[:, i] = correct_age(pg, ac, tr, gpr_post, sc)
        B[te] = P[te] - ac[te, None]
        e[te] = P[te] @ ensemble_weights(P[tr], ac[tr], ensemble) - ac[te]
        if gpr:
            Bg[te] = Pg[te] - ac[te, None]
            eg[te] = Pg[te] @ ensemble_weights(Pg[tr], ac[tr], ensemble) - ac[te]
    rows = [(f"NDM {r['name']}", metrics(B[:, i], ac)) for i, r in enumerate(res)]
    rows.append((f"NDM ensemble ({ensemble})", metrics(e, ac)))
    if gpr:
        rows += [(f"GPR {r['name']}", metrics(Bg[:, i], ac)) for i, r in enumerate(res)]
        rows.append((f"GPR ensemble ({ensemble})", metrics(eg, ac)))
    print(f"\nAccuracy in held-out controls ({k}-fold cross-fitted over the {nc} controls: "
          f"correction, nuisance correction and ensemble weights from the other folds)")
    _print_table(rows)

    def full(x):
        out = np.full((n,) + x.shape[1:], np.nan)
        out[ctrl] = x
        return out
    cv = dict(BrainAGE_crossfit=full(B), BrainAGE_ensemble_crossfit=full(e),
              crossfit_folds=k)
    if gpr:
        cv.update(BrainAGE_GPR_crossfit=full(Bg), BrainAGE_GPR_ensemble_crossfit=full(eg))
    return cv


def _add_nuisance(out, nuis):
    """Record of the nuisance correction in the results and z-maps: the names, the
    model of the terms, the median share of the controls' variance removed and the
    effective df of the nuisance terms (brain age data per model; the z-maps keep
    their own share and df, of the z-scores)."""
    if nuis is None:
        return
    out['nuisance'] = np.array(nuis['names'], dtype=object)
    out['nuisance_model'] = nuis['model']
    if nuis['explained']:
        out['nuisance_explained'] = np.array(nuis['explained'], dtype=np.float64)
        out['nuisance_explained_crossfit'] = np.array(nuis['explained_crossfit'],
                                                      dtype=np.float64)
        out['nuisance_edf'] = np.array(nuis['edf'], dtype=np.float64)
    for z in out.get('zmaps') or []:
        z['nuisance'], z['nuisance_model'] = out['nuisance'], nuis['model']


def train_test(train, test, adjust=None, correction='offset', age_range=(0, np.inf),
               gpr=True, ensemble='gls', zmaps_out=False, vkw=None, nuisance=None,
               bias_replicates=0, **kw):
    """Train on one sample and predict another (fit_models and apply_models).

    Arguments as for apply_models; kw are passed to NDMBrainAge and vkw to
    VoxelModel (family, shape_df, tau_max, shape_prior).  Without sex in
    the test data, sex is dropped from all models.
    """
    if not all(d.has_male for d in test):
        print("Test data contain no sex: sex is not used in the normative models.")
        train = [replace(d, male=np.zeros_like(d.male)) for d in train]
        test = [replace(d, male=np.zeros_like(d.male)) for d in test]
    sel = np.flatnonzero(_valid_train(train[0], age_range))
    train = [d.subset(sel) for d in train]
    sets = fit_models(train, kw, True, zmaps_out, vkw)
    return apply_models(sets, test, adjust, correction, ensemble, zmaps_out, train=train, gpr=gpr,
                        nuisance=nuisance, bias_replicates=bias_replicates)


def _check_covariates(C, desc, used):
    """Notes on missing test covariates and on values outside the training range
    (used: names of the covariates used by the models)."""
    cov = desc['covariates']
    j_used = [j for j, nm in enumerate(cov['names']) if nm in used]
    n_miss = int(np.sum(~np.all(np.isfinite(C[:, j_used]), axis=1)))
    if n_miss:
        print(f"{n_miss} test subject(s) with missing covariates: the training median is used.")
    for j in j_used:
        nm, lo, hi = cov['names'][j], cov['min'][j], cov['max'][j]
        n_out = int(np.sum((C[:, j] < lo) | (C[:, j] > hi)))
        if n_out:
            print(f"Covariate {nm}: {n_out} test subject(s) outside the training range "
                  f"{lo:.4g} to {hi:.4g} (extrapolated).")


def _check_ages(age, desc):
    """Note on test subjects outside the training age range."""
    lo, hi = desc['training']['age_min'], desc['training']['age_max']
    n_out = int(np.sum((age < lo) | (age > hi)))
    if n_out:
        print(f"{n_out} test subject(s) outside the training age range {lo:.1f} to {hi:.1f}: "
              "the normative models extrapolate linearly.")


def _summarize(datas, res, age, ok, ensemble, gpr, fold=None, ctrl=None, gpr_label='trend corr.',
               weights_from_data=True, table_title=None):
    """Accuracy table and outputs.  weights_from_data=False (test data without --adjust):
    the status of the test subjects is unknown, so the ensembles in the outputs use equal
    weights; gls/mae weights fitted to all test subjects would include patients and
    down-weight the models that carry the disease effect."""
    ctrl = np.flatnonzero(ok) if ctrl is None else np.intersect1d(ctrl, np.flatnonzero(ok))
    known = ctrl.size > 0              # subjects of known age for the evaluation
    use = ensemble if weights_from_data else 'mean'     # ensemble written to the outputs
    who = 'controls' if weights_from_data else 'all test subjects'
    rows = []
    nobias = all(r.get('age_nobias') is not None for r in res)   # correction 'bias'
    for r in res:
        if known and nobias:
            rows.append((f"NDM {r['name']} (no bias corr.)",
                         metrics(r['age_nobias'][ctrl] - age[ctrl], age[ctrl])))
        if known:
            rows.append((f"NDM {r['name']}", metrics(r['age'][ctrl] - age[ctrl], age[ctrl],
                                                     (r['ci_low'][ctrl], r['ci_high'][ctrl]))))
        nb = int(np.sum(r['at_bound'][ctrl]))
        if nb:
            print(f"{r['name']}: {nb} estimate(s) at the boundary of the age grid")
    if fold is not None:        # cross-validation: weights of every fold from the other folds
        ens = {m: _combine_crossfit(res, age, ctrl, m, fold) for m in ('mean', 'mae', 'gls')}
    else:
        ens = {m: _combine(res, age, ctrl, m) for m in ('mean', 'mae', 'gls')}
    for m in ('mean', 'mae', 'gls') if known else ():
        rows.append((f"NDM ensemble ({m}) w={np.round(ens[m]['weights'], 2)}",
                     metrics(ens[m]['age'][ctrl] - age[ctrl], age[ctrl])))
    if gpr:
        for r in res if known else ():
            rows.append((f"GPR {r['name']} ({gpr_label})",
                         metrics(r['gpr_ba'][ctrl], age[ctrl])))

        # ensemble of the trend-corrected GPR predictions (as BA_gpr_ui.m)
        P = np.column_stack([r['gpr_ba'] + age for r in res])
        def gpr_combined(m):
            if fold is not None:
                return _crossfit_gpr_ensemble(P, age, ctrl, m, fold)
            return P @ ensemble_weights(P[ctrl], age[ctrl], m)
        for m in ('mae', 'gls') if known else ():
            w = ensemble_weights(P[ctrl], age[ctrl], m)
            rows.append((f"GPR ensemble ({m}) w={np.round(w, 2)}",
                         metrics(gpr_combined(m)[ctrl] - age[ctrl], age[ctrl])))
        gpr_ens = gpr_combined(use) - age
    if known:
        print()
        if table_title is None and fold is not None:
            table_title = ("Out-of-fold accuracy (cross-validation; GPR trend and ensemble "
                           "weights of every fold from the other folds)")
        if table_title:
            print(table_title)
        _print_table(rows)
        if nobias:
            print("\nBias correction: the BrainAGE that the models let expect at the "
                  "chronological age of every subject (BrainAGE_bias, by parametric bootstrap) "
                  "is subtracted. It adjusts BrainAGE for age and uses the chronological age "
                  "to do so: MAE and r_pred_age after it are not those of a prediction from "
                  "the image alone, which the rows 'no bias corr.' show.")
        if use != ensemble:
            print(f"\nNo --adjust: the test subjects are not known to be controls, so the "
                  f"ensembles in the outputs use equal weights instead of {ensemble!r}. The "
                  f"gls/mae rows above are fitted to all test subjects and shown for "
                  f"information only; give --adjust to estimate the weights in controls.")
    else:
        print("\nNo subject has a valid age: the brain age is estimated, but BrainAGE, its "
              "accuracy and ensemble weights from the data are not available (equal weights).")
    if gpr and known:
        ba_ndm = ens[use]['age'] - age
        print(f"\ncorr(NDM ensemble BrainAGE, GPR ensemble BrainAGE) in {who}: "
              f"{np.corrcoef(ba_ndm[ctrl], gpr_ens[ctrl])[0, 1]:.3f}")

    e = ens[use]
    reg_names = _region_names(ATLAS_DIR)
    if e['regions'] and known:
        print(f"\nRegional NDM BrainAGE (ensemble), {who}: mean / MAE / r(BA, age)")
        for j, rid in enumerate(e['regions']):
            ba = e['regional'][ctrl, j] - age[ctrl]
            print(f"  {reg_names.get(rid, str(rid)):28s} {np.mean(ba):7.2f} "
                  f"{np.mean(np.abs(ba)):7.2f} {np.corrcoef(ba, age[ctrl])[0, 1]:+7.2f}")

    out = dict(
        age=age, male=datas[0].male,
        models=np.array([r['name'] for r in res], dtype=object),
        PredictedAge=np.column_stack([r['age'] for r in res]),
        PredictedAge_sd=np.column_stack([r['sd'] for r in res]),
        PredictedAge_lower=np.column_stack([r['ci_low'] for r in res]),
        PredictedAge_upper=np.column_stack([r['ci_high'] for r in res]),
        ci_open=np.column_stack([r['ci_open'] for r in res]).astype(bool),
        ci_parts=np.column_stack([r['ci_parts'] for r in res]).astype(int), ci_level=CI_LEVEL,
        at_bound=np.column_stack([r['at_bound'] for r in res]),
        PredictedAge_ensemble=e['age'], BrainAGE_ensemble=e['age'] - age,
        weights=e['weights'], ensemble_method=use,
        regions=np.array(e['regions']),
        region_names=np.array([reg_names.get(r_, str(r_)) for r_ in e['regions']], dtype=object),
        BrainAGE_regional_ensemble=(e['regional'] - age[:, None] if e['regions']
                                    else np.zeros((len(age), 0))),
        ind_control=ctrl + 1,
        df_mu=np.array([r.get('df_mu', np.nan) for r in res], dtype=np.float64),
        df_sigma=np.array([r.get('df_sigma', np.nan) for r in res], dtype=np.float64),
        mask_threshold=np.array([r.get('mask_threshold', np.nan) for r in res], dtype=np.float64))
    out['BrainAGE'] = out['PredictedAge'] - age[:, None]
    # parametric bootstrap of every model: bias and precision along age, and the bias
    # of every subject at its chronological age and at its brain age.  Only the
    # correction 'bias' subtracts the first
    curves = [r['curves'] for r in res if r.get('curves') is not None]
    if curves and len(curves) == len(res):
        _print_bootstrap([r['name'] for r in res], curves)
        if all(c['bias'].shape == curves[0]['bias'].shape
               and np.array_equal(c['age'], curves[0]['age'])
               and np.array_equal(c['male'], curves[0]['male']) for c in curves):
            out['bootstrap'] = dict(
                age=curves[0]['age'], male=curves[0]['male'],
                **{key: np.stack([c[key] for c in curves], axis=-1)
                   for key in curves[0] if key not in ('age', 'male')})
        else:               # models with different age grids: one struct per model
            out['bootstrap'] = np.array(curves, dtype=object)
        out['BrainAGE_bias'] = np.column_stack([r['bias_age'] for r in res])
        if nobias:              # the estimates without the bias correction
            out['PredictedAge_nobias'] = np.column_stack([r['age_nobias'] for r in res])
        out['PredictedAge_bias'] = np.column_stack([r['bias'] for r in res])
    if known:
        n_open, n_parts = int(np.sum(out['ci_open'][ctrl])), int(np.sum(out['ci_parts'][ctrl] > 1))
        if n_open or n_parts:
            print(f"Likelihood-ratio intervals of {who}: {n_open} reach an end of the age grid "
                  f"(open), {n_parts} span several maxima of the likelihood")

    # non-aging deviation (at brain age) and total deviation (at chronological age),
    # normal scores; the ensemble is the mean over models
    for key, name in (('deviation', 'Deviation'), ('deviation_age', 'Deviation_age')):
        out[name] = np.column_stack([r[key] for r in res])
        out[name + '_ensemble'] = np.mean(out[name], axis=1)
    dev = out['Deviation_ensemble']
    if known:
        print(f"\nNon-aging deviation (normal score, ensemble) in {who}: "
              f"mean {np.mean(dev[ctrl]):+.2f}, SD {np.std(dev[ctrl]):.2f}")
    # tissue loss beyond the brain age and, at chronological age, in total (normal scores);
    # the ensemble is the mean over models
    loss = all('brainloss' in r for r in res)
    losses = (('brainloss', 'BrainLOSS'), ('brainloss_age', 'BrainLOSS_age')) if loss else ()
    for key, name in losses:
        out[name] = np.column_stack([r[key] for r in res])
        out[name + '_ensemble'] = np.mean(out[name], axis=1)
    if e['regions']:
        n_reg, n_mod = len(e['regions']), len(res)
        R = np.full((len(age), n_reg, n_mod), np.nan)
        Dr = {key: np.full((len(age), n_reg, n_mod), np.nan)
              for key in ('regional_deviation', 'regional_deviation_age')
              + tuple('regional_' + key for key, _ in losses)}
        for m, r in enumerate(res):
            for j, rid in enumerate(e['regions']):
                if rid in r['regions']:
                    col = r['regions'].index(rid)
                    R[:, j, m] = r['regional'][:, col] - age
                    for key in Dr:
                        Dr[key][:, j, m] = r[key][:, col]
        out['BrainAGE_regional'] = R
        out['Deviation_regional'] = Dr['regional_deviation']
        out['Deviation_age_regional'] = Dr['regional_deviation_age']
        with np.errstate(all='ignore'), warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)     # subjects without age
            out['Deviation_regional_ensemble'] = np.nanmean(Dr['regional_deviation'], axis=2)
            for key, name in losses:
                out[name + '_regional'] = Dr['regional_' + key]
                out[name + '_regional_ensemble'] = np.nanmean(Dr['regional_' + key], axis=2)
    if gpr:
        out['PredictedAge_GPR'] = np.column_stack([r['gpr'] for r in res])
        out['BrainAGE_GPR'] = np.column_stack([r['gpr_ba'] for r in res])
        out['BrainAGE_GPR_ensemble'] = gpr_ens
    if fold is not None:
        out['fold'] = fold + 1
    return out


def save_results(out, prefix):
    """Save the results.

    Brain age: <prefix>.mat (struct NDM) and <prefix>.csv.  z-maps, if computed:
    one <prefix>_zmaps_<model>.mat per model (struct NDMzmap: Z (n, n_features) in
    the feature order of the input Y, converged (n_features,), regional_z, regions,
    region_names, age, male, model, family, and ind and dim of the input, which
    mat2image.py uses to write images).  With --normative-only, only the z-maps are
    saved and, with regional z, their lobe-wise means as <prefix>.csv.
    """
    from scipy.io import savemat
    out = dict(out)
    zm = out.pop('zmaps', None)
    names = [os.path.splitext(m)[0] for m in out['models']]
    for z, nm in zip(zm or [], names):
        z = {k: (np.zeros(0) if v is None else v) for k, v in z.items()}
        savemat(f'{prefix}_zmaps_{nm}.mat', {'NDMzmap': z}, do_compression=True)
    zfiles = f"{len(zm)} z-map file(s) {prefix}_zmaps_*.mat" if zm else ''
    # the site of every subject as a column after age and sex, with several test sites
    site = ([] if 'site_names' not in out else
            [str(out['site_names'][j - 1]).replace(',', ' ') for j in out['site']])
    head = ['subject', 'age', 'male'] + (['site'] if site else [])

    def row(i, vals):
        cells = [f'{v:.4f}' for v in vals]
        return ','.join([str(i + 1)] + cells[:2] + site[i:i + 1] + cells[2:]) + '\n'
    if out.get('normative_only'):
        saved = [zfiles]
        if zm and 'regional_z' in zm[0]:
            cols = [f"z_{nm}_{str(r).replace(' ', '_')}"
                    for nm, z in zip(names, zm) for r in z['region_names']]
            with open(prefix + '.csv', 'w') as f:
                f.write(','.join(head + cols) + '\n')
                for i in range(len(out['age'])):
                    vals = [out['age'][i], out['male'][i]] + [v for z in zm for v in z['regional_z'][i]]
                    f.write(row(i, vals))
            saved.insert(0, prefix + '.csv')
        print("\nSaved " + ' and '.join(saved))
        return
    savemat(prefix + '.mat', {'NDM': out}, do_compression=True)
    cols = ['age', 'male', 'BrainAGE_ensemble', 'Deviation_ensemble', 'Deviation_age_ensemble']
    losses = [name for name in ('BrainLOSS', 'BrainLOSS_age') if name in out]
    cols += [name + '_ensemble' for name in losses]
    if 'BrainAGE_GPR_ensemble' in out:
        cols.append('BrainAGE_GPR_ensemble')
    with open(prefix + '.csv', 'w') as f:
        f.write(','.join(head + cols[2:] + [f'BrainAGE_{m}' for m in names]
                         + [f'SD_{m}' for m in names] + [f'BrainAGE_lower_{m}' for m in names]
                         + [f'BrainAGE_upper_{m}' for m in names]
                         + [f'Deviation_{m}' for m in names]
                         + [f'{name}_{m}' for name in losses for m in names]) + '\n')
        for i in range(len(out['age'])):
            vals = ([out[c][i] for c in cols] + list(out['BrainAGE'][i])
                    + list(out['PredictedAge_sd'][i])
                    + list(out['PredictedAge_lower'][i] - out['age'][i])
                    + list(out['PredictedAge_upper'][i] - out['age'][i])
                    + list(out['Deviation'][i])
                    + [v for name in losses for v in out[name][i]])
            f.write(row(i, vals))
    print(f"\nSaved {prefix}.mat and {prefix}.csv" + (f" and {zfiles}" if zm else ''))


def _mask_arg(value):
    """Mask threshold of the command line (parse_mask_threshold)."""
    try:
        return parse_mask_threshold(value)
    except ValueError as err:
        raise argparse.ArgumentTypeError(str(err))


def _df_arg(value):
    """Spline df of the command line: 'auto' or a positive integer."""
    if value == DF_AUTO:
        return value
    try:
        df = int(value)
    except ValueError:
        df = 0
    if df < 1:
        raise argparse.ArgumentTypeError(f"invalid df {value!r}: use 'auto' or a positive integer")
    return df


def _parser():
    """Parser of the command-line options of main."""
    p = argparse.ArgumentParser(
        description="NeuroGAMLSS: vectorized GAMLSS normative models for brain MRI "
                    "and NormBrainAGE.",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument('--train', nargs='+',
                   help="training mat-files, one per model with the same subjects (e.g. gray "
                        "and white matter); join the files of several sites with '+' "
                        "(A.mat+B.mat)")
    p.add_argument('--model', help="saved models (--save-model) to apply to --test instead "
                                   "of fitting models to --train")
    p.add_argument('--save-model', help="save the fitted models to <name>.mat (MATLAB struct "
                                        "NDMmodel) or <name>.npz (NumPy), with a JSON "
                                        "description in <name>.json")
    p.add_argument('--test', nargs='+',
                   help="test mat-files, one per model with the same subjects, in the order of "
                        "--train or of the saved models")
    p.add_argument('--adjust', help="1-based indices of test controls, e.g. 1:108")
    p.add_argument('--correction',
                   choices=['offset', 'adapt', 'agefree', 'trend', 'bias', 'none'],
                   default='offset',
                   help="use of the --adjust controls: offset = subtract their median "
                        "BrainAGE (default), adapt = adapt the normative models to the "
                        "test site, agefree = adapt them without the controls' ages, then "
                        "offset, trend = linear trend of BrainAGE on age, none.  bias = "
                        "subtract the bias of the estimate at the chronological age of "
                        "every subject, by parametric bootstrap from the models "
                        "(--bias-replicates), then offset; it needs no controls and also "
                        "applies in the cross-validation and without --adjust (then without "
                        "offset).  z-maps are adapted to the test site unless none")
    p.add_argument('--test-male', help="text file with the sex of the test subjects "
                                       "(1 = male), if the mat-files contain none")
    p.add_argument('--test-site',
                   help="text file with the site of every test subject, one label per line "
                        "in the order of the mat-files (text or numbers, e.g. the scanner or "
                        "site ID); every site is adapted with its own --adjust controls, "
                        "shrunk toward all controls.  Replaces the sites of '+'-joined test "
                        "files, which are used by default")
    p.add_argument('--normative-only', action='store_true',
                   help="only the voxel/vertex-wise normative models (no PCA, no brain age, "
                        "no GPR): save them (--save-model) and/or z-maps of --test")
    p.add_argument('--zmaps', action='store_true',
                   help="also fit the voxel/vertex-wise normative models and save z-maps of "
                        "the test subjects (per voxel/vertex, independent of --pca)")
    p.add_argument('--crossfit-folds', type=int, default=5,
                   help="with --adjust, folds of the cross-fitted accuracy in the controls "
                        "(correction, nuisance correction and ensemble weights from the "
                        "other folds; default 5, 0 = off)")
    p.add_argument('--controls-in-sample', action='store_true',
                   help="adapt the z-maps of the --adjust controls with all controls "
                        "(former behaviour) instead of leave-one-out")
    p.add_argument('--mask-nonconverged', action='store_true',
                   help="set the z-scores of voxels/vertices whose normative fit did not "
                        "converge to NaN (also excludes them from the lobe-wise means); "
                        "by default they are kept and flagged in 'converged'")
    p.add_argument('--warp', action='store_true',
                   help="warp every voxel/vertex for the brain age models (sinh-arcsinh, "
                        "fitted jointly with a voxel-wise normative model)")
    p.add_argument('--no-standardize', action='store_true',
                   help="NDM brain age: PCA of the raw voxel/vertex values instead of "
                        "values standardized to unit variance (the former default)")
    p.add_argument('--brainloss', action='store_true',
                   help="NDM brain age: also estimate BrainLOSS (Loss Of Substance beyond "
                        "Senescence), the tissue loss that the brain age does not explain: "
                        "minus the normal score of the mean of the whole brain (and, with "
                        "--parcellation, of each lobe) at the subject's brain age, "
                        "standardized with the --adjust controls (positive: less tissue "
                        "than expected), and BrainLOSS_age, the same at chronological age "
                        "(the total loss, including the part that the brain age explains)")
    p.add_argument('--family', choices=FAMILIES, default='shash',
                   help="distribution of the voxel/vertex-wise normative models: shash "
                        "(sinh-arcsinh with skewness and tail weight; default), normal "
                        "(fast; near-Gaussian data) or gg (generalized gamma as in Brain "
                        "Charts; positive data only)")
    p.add_argument('--shape-df', type=int, default=0,
                   help="spline df of age for the shape parameters of shash/gg, used per "
                        "voxel/vertex only where BIC prefers it (default 0 = constant shape)")
    p.add_argument('--tau-max', type=float, default=2.0,
                   help="upper bound of the shash tail parameter tau (> 1: lighter tails "
                        "than normal; bounds the z-scores of values far outside the "
                        "training range; default 2)")
    p.add_argument('--shape-prior', type=float, default=1.0,
                   help="SD of the normal priors that shrink the shape parameters toward "
                        "the normal distribution (default 1)")
    p.add_argument('--mask-threshold', type=_mask_arg, default=None,
                   help="voxels/vertices that are modelled: their mean over the training "
                        "subjects must reach this value (a number, e.g. 0.05) or this "
                        "percentage of the median of all means (e.g. 5%%); 0 = all.  "
                        "Default: 0.05 for volume data (tissue densities), 5%% for surface "
                        "data.  Used for z-maps and brain age")
    p.add_argument('--diagnostics', action='store_true',
                   help="Q statistics and worm plots by age group of the voxel/vertex-wise "
                        "models on the training data (with --test or --save-model, which "
                        "fit these models to all training subjects)")
    p.add_argument('--train-cov', help="covariate table of the training subjects (e.g. IQMs): "
                                       "one row per subject in the order of the mat-files, "
                                       "used for all models; header with column names "
                                       "optional; '+' joins the tables of '+'-joined samples")
    p.add_argument('--test-cov', help="covariate table of the test subjects (same columns)")
    p.add_argument('--cov-mean', help="covariates in the mean: comma-separated column names "
                                      "or 1-based numbers (default: all numeric columns; "
                                      "none = none)")
    p.add_argument('--cov-sd', help="covariates in the log SD (as --cov-mean; default: none)")
    p.add_argument('--cov-df', type=int, default=1,
                   help="spline df of the covariates (default 1 = linear)")
    p.add_argument('--site-sd', action='store_true',
                   help="the training sites ('+'-joined files) also enter the log SD of all "
                        "normative models, not only the mean")
    p.add_argument('--site-random', action='store_true',
                   help="the training sites enter all normative models as random effects "
                        "with a variance estimated per voxel/vertex (and per principal "
                        "component score), which shrinks the effects of small sites; "
                        "a new site starts from the population mean.  Default: fixed effects")
    p.add_argument('--penalized', action='store_true',
                   help="penalized splines of age for mu and sigma, with the smoothness "
                        "estimated per voxel/vertex (and per principal component score) by "
                        "REML instead of one df per sample chosen by cross-validation; "
                        "--df-mu/--df-sigma then set the basis size (default "
                        f"{DF_PENALIZED['mu']} and {DF_PENALIZED['sigma']})")
    p.add_argument('--test-nuisance',
                   help="table of nuisance variables of the test subjects, e.g. image "
                        "quality measures, one row per subject (as --test-cov); their "
                        "effects are estimated in the --adjust controls and removed from "
                        "the test data before the brain age models are applied, and from "
                        "the z-scores of the z-maps")
    p.add_argument('--nuisance-cols',
                   help="columns of --test-nuisance: comma-separated names or 1-based "
                        "numbers (default: all numeric columns)")
    p.add_argument('--nuisance-model', choices=NUISANCE_MODELS, default=None,
                   help=f"terms of the nuisance variables: pspline (default), penalized "
                        f"splines ({NUISANCE_BASIS} cubic B-spline functions per variable) "
                        "with one smoothing parameter for all variables and voxels/vertices, "
                        "estimated by REML in the controls, which gives nearly linear curves "
                        "with few controls; or linear")
    p.add_argument('--nuisance-df', type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument('--kfold', type=int,
                   help="folds of the cross-validation of the brain age if no --test "
                        "(default 10; with --save-model 0 = no cross-validation)")
    p.add_argument('--parcellation', action='store_true',
                   help="lobe-wise brain age and lobe-wise mean z of the z-maps")
    p.add_argument('--pca', type=int, default=100,
                   help="NDM brain age only: normative models for this many PCA scores per "
                        "model/region (default 100); 0 = every voxel/vertex.  The voxel/"
                        "vertex-wise normative model of the z-maps never uses PCA")
    p.add_argument('--rank', type=int, default=20,
                   help="NDM brain age with --pca 0: rank of the residual correlation "
                        "(default 20)")
    p.add_argument('--psi-min', type=float, default=0.01,
                   help="NDM brain age: floor of the unique variance of the residual "
                        "correlation (default 0.01)")
    p.add_argument('--df-mu', type=_df_arg, default=DF_AUTO,
                   help="spline df of age for mu: auto (default) chooses one value per "
                        "training sample and model by cross-validation (brain age: error "
                        "of the brain age; z-maps: held-out likelihood), or a number; "
                        "with --penalized the basis size")
    p.add_argument('--df-sigma', type=_df_arg, default=DF_AUTO,
                   help="spline df of age for sigma: auto (default) or a number, as --df-mu")
    p.add_argument('--bias-replicates', type=int, default=0,
                   help="NDM brain age: replicates of a parametric bootstrap of the brain age "
                        f"along age (data drawn from the fitted models every {CURVE_STEP:g} "
                        "years of age and estimated again), which gives the bias of the "
                        "estimate, its actual "
                        "standard error, the coverage of the likelihood-ratio intervals and, "
                        "for every subject, the bias at its chronological age "
                        "(BrainAGE_bias) and at its brain age (PredictedAge_bias); only "
                        "--correction bias subtracts the first.  E.g. 200, for publication "
                        f"1000 (default 0 = off; {BIAS_REPLICATES} with --correction bias)")
    p.add_argument('--grid-step', type=float, default=0.25,
                   help="NDM brain age: step of the age grid on which the likelihood is "
                        "evaluated [years] (default 0.25)")
    p.add_argument('--grid-margin', type=float, default=5.0,
                   help="NDM brain age: the age grid extends this far beyond the ages "
                        "of the training subjects [years], but not below 0 (default 5); "
                        "brain ages lie within the grid")
    p.add_argument('--age-range', nargs=2, type=float, default=[0, np.inf],
                   metavar=('MIN', 'MAX'),
                   help="use only training subjects of these ages [years] (default: all)")
    p.add_argument('--ensemble', choices=['gls', 'mae', 'mean'], default='gls',
                   help="weights of the brain age ensemble, estimated in the --adjust controls "
                        "(in cross-validation for every fold in the other folds); without "
                        "--adjust, test data use equal weights (default gls)")
    p.add_argument('--no-gpr', action='store_true', help="skip the GPR baseline")
    p.add_argument('--seed', type=int, default=0,
                   help="seed of the folds of the cross-validation (--kfold; default 0)")
    p.add_argument('--jobs', type=int, default=None,
                   help="threads for fitting the voxel/vertex-wise models (default: half "
                        f"the CPU count, here {_jobs()}); the results do not depend on it")
    p.add_argument('--out', default='neurogamlss_results', help="output prefix")
    return p


def _check_args(p, a):
    """Stop with an error of the parser p if the options a do not fit together; return
    the folds of the cross-validation and whether brain age and voxel/vertex-wise
    models are used."""
    if bool(a.train) == bool(a.model):
        p.error("give either --train or --model.")
    if a.model and not a.test:
        p.error("--model needs --test.")
    if a.model and (a.save_model or a.train_cov or a.cov_mean or a.cov_sd or a.site_sd
                    or a.site_random or a.penalized):
        p.error("--save-model, --train-cov, --cov-mean, --cov-sd, --site-sd, --site-random "
                "and --penalized need --train (saved models only need --test-cov).")
    if a.bias_replicates < 0 or a.bias_replicates == 1:
        p.error("--bias-replicates needs 0 or at least 2 replicates.")
    if a.bias_replicates and a.normative_only:
        p.error("--bias-replicates needs brain age models (not with --normative-only).")
    if a.correction == 'bias' and not a.bias_replicates:
        a.bias_replicates = BIAS_REPLICATES
    if (a.cov_mean or a.cov_sd) and not a.train_cov:
        p.error("--cov-mean and --cov-sd need --train-cov.")
    if a.test_nuisance and not (a.test and a.adjust):
        p.error("--test-nuisance needs --test and the controls of the test sample (--adjust).")
    if a.test_site and not a.test:
        p.error("--test-site needs --test.")
    if a.nuisance_cols and not a.test_nuisance:
        p.error("--nuisance-cols needs --test-nuisance.")
    if a.nuisance_model and not a.test_nuisance:
        p.error("--nuisance-model needs --test-nuisance.")
    a.nuisance_model = a.nuisance_model or NUISANCE_DEFAULT
    if a.nuisance_df is not None:
        p.error("--nuisance-df was removed: unpenalized splines of the nuisance variables "
                "added variance to new subjects.  Use --nuisance-model linear for linear "
                "terms (the former default) or pspline for penalized splines (the default).")
    if a.save_model and os.path.splitext(a.save_model)[1].lower() not in ('.mat', '.npz'):
        p.error("--save-model needs the extension .mat or .npz.")
    kfold = a.kfold if a.kfold is not None else (0 if a.save_model else 10)
    brainage, voxel = not a.normative_only, a.normative_only or a.zmaps
    if a.normative_only:
        if not (a.test or a.save_model):
            p.error("--normative-only needs --test and/or --save-model.")
        if a.correction in ('agefree', 'bias'):
            p.error(f"--correction {a.correction} needs brain age models (not with "
                    "--normative-only).")
        if a.brainloss:
            p.error("--brainloss needs brain age models (not with --normative-only).")
    elif not (a.test or a.save_model or kfold):
        p.error("nothing to do: --kfold 0 without --test or --save-model.")
    if a.diagnostics and not (a.train and voxel):
        p.error("--diagnostics needs --train and voxel/vertex-wise models "
                "(--normative-only or --zmaps).")
    if a.diagnostics and not (a.test or a.save_model):
        p.error("--diagnostics needs --test or --save-model: only then the voxel/vertex-"
                "wise models are fitted to all training subjects.")
    return kfold, brainage, voxel


def main(argv=None):
    p = _parser()
    a = p.parse_args(argv)
    global JOBS
    if a.jobs is not None and a.jobs < 1:
        p.error("--jobs needs a positive number.")
    JOBS = a.jobs
    kfold, brainage, voxel = _check_args(p, a)
    vkw = dict(family=a.family, shape_df=a.shape_df, tau_max=a.tau_max,
               shape_prior=a.shape_prior, mask_threshold=a.mask_threshold)
    t0 = time.time()

    test = None
    if a.test:
        test = [load_data(s) for s in a.test]
        msg = _subjects_mismatch(test, a.test, '--test')
        if msg:
            p.error(msg)
        if a.test_male:
            male = np.loadtxt(a.test_male, dtype=np.float64).ravel()
            if male.size != test[0].n:
                p.error(f"--test-male has {male.size} values for {test[0].n} test subjects.")
            test = [replace(d, male=male, has_male=True) for d in test]
        if a.test_site:
            try:
                site, names = read_sites(a.test_site, test[0].n)
            except ValueError as err:
                p.error(str(err))
            if any('+' in spec for spec in a.test):
                print("--test-site replaces the sites of the '+'-joined test files.")
            test = [replace(d, site=site, site_names=names) for d in test]
        else:
            try:
                test = _shared_sites(test)
            except ValueError as err:
                p.error(str(err))
        k = np.unique(test[0].site).size
        if k > 1:
            print(f"Test data from {k} sites ({'--test-site' if a.test_site else '+'}): they "
                  "are adapted per site with their controls (--adjust).")

    if a.train:
        if test is not None and len(test) != len(a.train):
            p.error("--test needs one file per --train file.")
        train = [load_data(s) for s in a.train]
        for d in train:
            print(f"{d.name}: {d.n} subjects, {d.Y.shape[1]} features"
                  f"{' (surface)' if d.is_surf else ''}")
        msg = _subjects_mismatch(train, a.train, '--train')
        if msg:
            p.error(msg)
        if test is not None and not all(d.has_male for d in test):
            print("Test data contain no sex: sex is not used in the normative models.")
            train = [replace(d, male=np.zeros_like(d.male)) for d in train]
            test = [replace(d, male=np.zeros_like(d.male)) for d in test]
        cov = None
        if a.train_cov:
            _check_same_subjects(train)
            names, values, numeric = read_table(a.train_cov)
            cov = covariates_from_table(names, values, numeric, a.cov_mean, a.cov_sd, a.cov_df)
            C = covariate_matrix(names, values, cov, train[0].n, a.train_cov)
            train = [replace(d, C=C, cov_names=cov.names) for d in train]
            print(f"Covariates ({'linear' if cov.df == 1 else f'natural splines, df {cov.df}'}"
                  f") in the mean: {', '.join(cov.mean) or '-'}; in the log SD: "
                  f"{', '.join(cov.sd) or '-'}")
        for flag, used in (('--site-sd', a.site_sd), ('--site-random', a.site_random)):
            if used and np.unique(train[0].site).size < 2:
                print(f"{flag} has no effect: the training data come from one site.")
        kw = dict(df_mu=a.df_mu, df_sigma=a.df_sigma, mask_threshold=a.mask_threshold,
                  pca=a.pca, rank=a.rank,
                  psi_min=a.psi_min, grid_step=a.grid_step, grid_margin=a.grid_margin,
                  parcellation=a.parcellation, warp=a.warp, standardize=not a.no_standardize,
                  brainloss=a.brainloss, cov=cov, site_sd=a.site_sd, site_random=a.site_random,
                  penalized=a.penalized)
        ok = _valid_train(train[0], a.age_range)
        if ok.sum() < 10:
            p.error(f"Only {int(ok.sum())} training subject(s) have a valid age (not 0 or NaN) "
                    "within --age-range and all covariates; at least 10 are needed.")
        if test is not None or a.save_model:
            if not np.all(ok):
                print(f"{int(np.sum(~ok))} training subject(s) excluded (invalid age, outside "
                      "age range or missing covariates).")
            fit_train = [d.subset(np.flatnonzero(ok)) for d in train]
            contents = (f'voxel/vertex-wise normative models ({a.family})' if not brainage else
                        f'brain age and voxel/vertex-wise normative models ({a.family})'
                        if voxel else 'brain age models')
            print(f"Fitting {contents} to {fit_train[0].n} subjects", flush=True)
            sets = fit_models(fit_train, kw, brainage, voxel, vkw)
            desc = model_description(fit_train, kw, contents, vkw, a.age_range, sets)
            if a.save_model:
                save_models(a.save_model, sets, desc)
            if a.diagnostics:
                run_diagnostics(sets, fit_train, a.out)
        if test is None:
            if brainage and kfold:
                if a.zmaps:
                    print("z-maps are only computed for --test.")
                out = cross_validate(train, kfold, a.seed, a.age_range, not a.no_gpr,
                                     a.ensemble, a.bias_replicates,
                                     'bias' if a.correction == 'bias' else 'none', **kw)
                save_results(out, a.out)
            print(f"Total time {time.time() - t0:.0f}s")
            return
    else:
        sets, desc = load_models(a.model)
        print(_describe(desc, a.model))
        for s in sets:
            dfs = [f"{label} {m.df_mu}/{m.df_sigma}" for label, m in
                   (('brain age', s.brainage), ('z-maps', None if s.voxel is None else s.voxel.model))
                   if m is not None]
            mk = s.info.get('mask')
            print(f"  {s.info['name']}: df mu/sigma {', '.join(dfs)}"
                  + (f"; {mk['n_used']} of {mk['n_features']} voxels/vertices modelled "
                     f"(mean >= {mk['threshold']:.3g})" if mk else ''))
        cov = Covariates.from_state(desc['covariates']) if desc.get('covariates') else None
        if len(sets) != len(test):
            p.error(f"--test needs one file per saved model ({len(sets)}).")
        if brainage and any(s.brainage is None for s in sets):
            p.error(f"{a.model} contains no brain age models; use --normative-only.")
        if a.brainloss and any(s.brainage.loss_model is None for s in sets):
            p.error(f"{a.model} contains no BrainLOSS models: fit them with --brainloss.")
        if voxel and any(s.voxel is None for s in sets):
            p.error(f"{a.model} contains no voxel/vertex-wise normative models (they are "
                    "saved with --zmaps or --normative-only).")
        if not all(d.has_male for d in test) and any(_uses_sex(s) for s in sets):
            p.error("The saved models use sex, but the test data contain none: give --test-male.")
        if brainage and not a.no_gpr:
            print("GPR baseline skipped: it needs the training data.")
        fit_train = None

    used = set().union(*_used_covariates(sets)) if cov is not None else set()
    if used:
        if not a.test_cov:
            p.error(f"The models use the covariates {', '.join(sorted(used))}: give --test-cov.")
        names, values, _ = read_table(a.test_cov)
        C = covariate_matrix(names, values, cov, test[0].n, a.test_cov,
                             [nm for nm in cov.names if nm in used])
        _check_covariates(C, desc, used)
        test = [replace(d, C=C, cov_names=cov.names) for d in test]
    elif a.test_cov:
        print("--test-cov is ignored: the models use no covariates.")
    _check_ages(test[0].age, desc)
    adjust = _parse_index(a.adjust, test[0].n) if a.adjust else None
    if adjust is not None:
        known = np.isfinite(test[0].age[adjust])
        if not known.any():
            p.error("None of the --adjust controls has a valid age (not 0 or NaN).")
        if not known.all():
            print(f"{int(np.sum(~known))} of the --adjust controls have no valid age and are "
                  "not used.")
    nuisance = None
    if a.test_nuisance:
        names, values, numeric = read_table(a.test_nuisance)
        if len(values) != test[0].n:
            p.error(f"--test-nuisance has {len(values)} rows for {test[0].n} test subjects.")
        try:
            cols = (_parse_columns(a.nuisance_cols, names, numeric) if a.nuisance_cols else
                    [nm for j, nm in enumerate(names)
                     if numeric[j] and np.any(np.isfinite(values[:, j]))])
        except ValueError as err:
            p.error(str(err))
        if not cols:
            p.error("--test-nuisance contains no numeric column.")
        # a covariate of the models cannot also be a nuisance: the same name, unless one
        # of the tables has no header (its columns are then named by number, as those of
        # any table without header, e.g. a CAT12 IQM table and a TIV table), or the same
        # values
        numbered = names == [str(j + 1) for j in range(len(names))]
        by_name = not numbered and (cov is None or list(cov.names)
                                    != [str(j + 1) for j in range(len(cov.names))])
        both = [(c, nm) for c in cols for nm in sorted(used)
                if (c == nm and by_name)
                or _same_variable(values[:, names.index(c)], test[0].C[:, cov.names.index(nm)])]
        if both:
            p.error("Covariates of the models cannot also be removed as nuisance: "
                    + ', '.join(nm if c == nm and by_name else
                                f"{nm} (values of {'column ' if numbered else ''}{c} of "
                                "--test-nuisance)" for c, nm in both) + ".")
        nuisance = dict(names=cols, values=values[:, [names.index(nm) for nm in cols]],
                        model=a.nuisance_model)
    out = apply_models(sets, test, adjust, a.correction, a.ensemble, a.zmaps,
                       a.normative_only, a.parcellation, fit_train, not a.no_gpr, nuisance,
                       mask_nonconverged=a.mask_nonconverged, crossfit_folds=a.crossfit_folds,
                       controls_in_sample=a.controls_in_sample,
                       bias_replicates=a.bias_replicates)
    save_results(out, a.out)
    print(f"Total time {time.time() - t0:.0f}s")


if __name__ == '__main__':
    main()
