# Statistical models

This page describes the models, the fitting algorithms and the diagnostics of NeuroGAMLSS as implemented in [neurogamlss.py](../neurogamlss.py). The [README](../README.md) explains how to run them, and [NDM_methods.md](../NDM_methods.md) describes NormBrainAGE.

## Model

Every voxel or vertex gets its own GAMLSS (Rigby and Stasinopoulos, 2005). For subject $`i`$ with age $`a_i`$, sex $`s_i`$, site $`c_i`$ and covariates $`\mathbf{x}_i`$,

```math
y_i \sim \mathcal{D}(\mu_i, \sigma_i, \nu_i, \tau_i),
```

```math
\begin{aligned}
g(\mu_i) &= \beta_0 + \mathbf{b}_\mu(a_i)^\top \boldsymbol\beta + \beta_s s_i + \gamma_{c_i} + \mathbf{h}(\mathbf{x}_i)^\top \boldsymbol\beta_x,
\\ \log\, \sigma_i &= \theta_0 + \mathbf{b}_\sigma(a_i)^\top \boldsymbol\theta + \theta_s s_i \;[+\, \delta_{c_i}] + \mathbf{h}(\mathbf{x}_i)^\top \boldsymbol\theta_x,
\\ \nu_i &= \kappa_0 \;[+\, \mathbf{b}_\nu(a_i)^\top \boldsymbol\kappa],
\\ \log\, \tau_i &= \lambda_0 \;[+\, \mathbf{b}_\nu(a_i)^\top \boldsymbol\lambda].
\end{aligned}
```

- **Link of the location.** $`g`$ is the identity for the normal and SHASH families and the logarithm for GG.
- **Age.** $`\mathbf{b}_\mu`$, $`\mathbf{b}_\sigma`$ and $`\mathbf{b}_\nu`$ are natural cubic spline bases without intercept (Hastie et al., 2009). The degrees of freedom of $`\mathbf{b}_\mu`$ and $`\mathbf{b}_\sigma`$ are chosen for every training sample, see [Flexibility of the age curves](#flexibility-of-the-age-curves), and those of $`\mathbf{b}_\nu`$ are given by `--shape-df`. Their boundary knots lie at the 5th and 95th percentiles of the training ages and their inner knots at equally spaced quantiles between them, see [Boundary knots](#boundary-knots). The splines are linear below and above the boundary knots, so the models extrapolate linearly. With `--penalized`, $`\mathbf{b}_\mu`$ and $`\mathbf{b}_\sigma`$ have 10 and 6 df, and a penalty on their curvature sets the flexibility for every voxel, see [Penalized splines](#penalized-splines).
- **Sex** enters location and log scale as a main effect. It is left out when the training sample has only one sex or the test data contain no sex.
- **Site** enters the location as a fixed effect, with $`\gamma_1 = 0`$. With `--site-sd`, it also enters the log scale, with $`\delta_1 = 0`$ (term in square brackets). Predictions for new data use the size-weighted mean of the site effects, as the standardized mean of ComBat, for the log scale as well. With `--site-random`, the effects of all sites are random, $`\gamma_c \sim \mathcal{N}(0, \omega_\gamma^2)`$ and $`\delta_c \sim \mathcal{N}(0, \omega_\delta^2)`$, with variances estimated for every voxel, and new data are predicted at the population mean, $`\gamma = \delta = 0`$, see [Random site effects](#random-site-effects).
- **Covariates** $`\mathbf{h}(\mathbf{x})`$ are natural splines with `--cov-df` degrees of freedom and knots placed as for age, linear by default, centred at their training median. A covariate is dropped from a predictor when it is constant or collinear with the other columns of that predictor.
- **Shape.** The shape parameters $`\nu`$ and $`\tau`$ are constant by default. The terms in square brackets are added with `--shape-df` where BIC prefers them, see [Age-dependent shape](#age-dependent-shape).

## Voxels and vertices that are modelled

A voxel or vertex $`j`$ is modelled if its training values are finite and not constant and if their mean reaches a threshold,

```math
\bar y_j = \frac{1}{n} \sum_i y_{ij} \ge t .
```

`--mask-threshold` gives $`t`$ as a number, an absolute value, or as a percentage of the median of $`\bar y_j`$ over all voxels or vertices with finite, varying values. The defaults are $`t = 0.05`$ for volume data, a tissue density, and 5% of the median for surface data, whose measures have different units. A threshold of 0 keeps all voxels and vertices with finite, varying values. If the median is not positive, as for signed measures, a percentage is not used.

- **Why.** In near-empty voxels most subjects have values close to zero, a point mass that no continuous distribution describes. Their z-scores mean little, because a tiny absolute difference becomes a large z, and flexible curves fail there out of sample.
- **Why the mean.** A rule on the minimum, like the absolute threshold masking of SPM, would drop border voxels in which older subjects lose tissue, which is the effect of interest. On surfaces, it would also drop half of the sulc vertices, which are zero or negative on gyral crowns.
- **Use.** The mask is computed from the training data when the models are fitted, also within the folds of cross-validation and of the choice of the df of the brain age models; the choice of the df of the z-map models draws its voxels from the mask of all training subjects. It is stored with the models, and the JSON description records the threshold and the number of voxels or vertices used. Z-maps and brain age use the same mask. Masked features are NaN in the z-maps and left out of the principal component analysis. Test subjects are not masked individually, because their low values are data.

In 8 mm data of the 2,241 lifespan subjects, the voxels below 0.05 contained nearly all voxels with problems, although they are few:

| Voxels with a mean below 0.05 | Gray matter | White matter |
|---|---|---|
| Share of all voxels | 5% | 14% |
| Share of the SHASH fits that did not converge | 96% | 94% |
| Share of the voxels whose flexible SD curves failed out of sample | 97% | 67% |

On the surface data of NKI-Rockland, the default of 5% removed no vertex of thickness, area, depth, fractal dimension, gyrification and toroGI, and 7.5% of the sulc vertices. The mask changed the mean absolute error of the default brain age by at most 0.05 years. It made the voxel-wise variant more accurate, because there every voxel enters the likelihood.

## Families

### Normal

$`y \sim \mathcal{N}(\mu, \sigma^2)`$, and the z-score is $`z = (y - \mu)/\sigma`$.

### SHASH

The sinh-arcsinh distribution of Jones and Pewsey (2009) in the SHASHo2 parameterization of gamlss.dist (Rigby et al., 2019). With

```math
z = \frac{y - \mu}{\sigma \tau}, \qquad t = \tau\, \mathrm{asinh}(z) - \nu, \qquad r = \sinh(t),
```

$`r`$ follows a standard normal distribution, and the log-density is

```math
\log\, f(y) = \log\, \cosh\, t - \log\, \sigma - \tfrac{1}{2}\log(1 + z^2) - \tfrac{1}{2} r^2 - \tfrac{1}{2}\log\, 2\pi .
```

- **Special case.** $`\nu = 0`$ and $`\tau = 1`$ give the normal distribution with mean $`\mu`$ and standard deviation $`\sigma`$.
- **Skewness.** $`\nu \gt 0`$ skews the distribution to the right and $`\nu \lt 0`$ to the left.
- **Tails.** $`\tau \lt 1`$ gives heavier tails and $`\tau \gt 1`$ lighter tails than the normal distribution.
- **Scale.** Near the centre, $`y - \mu \approx \sigma r`$ for every $`\tau`$ when $`\nu = 0`$. $`\sigma`$ therefore keeps the meaning of a scale while $`\tau`$ changes the tails. $`\mu`$ and $`\sigma`$ are still not the mean and standard deviation unless $`\nu = 0`$ and $`\tau = 1`$.
- **Normal score.** The z-score is $`r`$ itself, the standard normal quantile of the fitted cumulative distribution function.

### Generalized gamma

The GG family of gamlss.dist, which Brain Charts used (Bethlehem et al., 2022), for $`y \gt 0`$. With $`\theta = 1/(\sigma\nu)^2`$ and $`w = (y/\mu)^\nu`$, $`\theta w`$ follows a gamma distribution with shape $`\theta`$ and scale 1, and

```math
f(y) = \frac{|\nu|\, \theta^\theta\, w^\theta\, e^{-\theta w}}{\Gamma(\theta)\, y}.
```

As $`\nu \to 0`$, GG becomes the log-normal distribution with $`\log\, y \sim \mathcal{N}(\log\, \mu, \sigma^2)`$. The density is evaluated in a form that is smooth through this limit. With $`L = \log\, y - \log\, \mu`$,

```math
\log\, f(y) = -\log\, \sigma - \tfrac{1}{2}\log\, 2\pi - \log\, y + S(\theta) - \frac{L^2}{\sigma^2} E(\nu L),
```

where $`S(\theta) = \theta\log\, \theta - \theta - \log\, \Gamma(\theta) - \tfrac{1}{2}\log\, \theta + \tfrac{1}{2}\log\, 2\pi`$ is the remainder of Stirling's formula, which tends to 0, and $`E(x) = (e^x - 1 - x)/x^2`$, which tends to $`\tfrac{1}{2}`$. Both are computed with series expansions where the direct formulas lose precision.

The normal score is $`\Phi^{-1}`$ of the regularized incomplete gamma function $`P(\theta, \theta w)`$ for $`\nu \gt 0`$, and of $`1 - P(\theta, \theta w)`$ for $`\nu \lt 0`$. The tail with the smaller probability is used to avoid cancellation. For $`\theta \gt 10^4`$ the Wilson–Hilferty approximation is used, and at $`\nu = 0`$ the log-normal score $`L/\sigma`$.

## Estimation

### Normal family: RS algorithm

The normal model is fitted by the RS algorithm of GAMLSS, ported from ComBatLS (Gardner et al., 2024). Starting from ordinary least squares and a constant standard deviation, it alternates two updates:

1. a weighted least-squares update of the location coefficients with weights $`\sigma^{-2}`$;
2. a Fisher scoring step for the coefficients of $`\log\, \sigma`$, the least-squares regression of $`(z^2 - 1)/2`$ on the design of $`\log\, \sigma`$. The step is halved, up to 20 times, while the deviance increases.

Iterations stop when the location changes by less than $`10^{-6}\sigma`$ and the coefficients of $`\log\, \sigma`$ by less than $`10^{-6}`$, or after 2,000 iterations. All voxels are updated together with batched linear algebra, in chunks of voxels that run in parallel threads.

Subjects with the same rows of both designs, such as the same age, sex and site without continuous covariates, have the same $`\mu`$ and $`\sigma`$. If there are at most 0.7 of these cells per subject (`CELL_SHARE`), both updates use the mean of $`y`$ and the sum of squares around it in every cell instead of the single subjects. The sum of squared residuals of a cell of $`m`$ subjects is then $`\sum_i (y_i - \bar y)^2 + m (\bar y - \mu)^2`$, which avoids the cancellation of $`\sum_i y_i^2 - 2 \mu \sum_i y_i + m \mu^2`$ for data far from 0. The fit is the same up to the convergence tolerance.

### SHASH and GG: penalized Newton steps

The models with shape parameters maximize, for every voxel, the penalized log-likelihood

```math
\ell_p = \sum_i \log\, f(y_i) - \frac{1}{2 s^2} \lVert \boldsymbol\kappa_{\mathrm{all}} \rVert^2 - \frac{1}{2 s^2} \lVert \boldsymbol\lambda_{\mathrm{all}} \rVert^2 - \frac{\rho}{2} \sum_i [ (\log\, \tau_i - \log\, \tau_{\max})_+^2 + (\log\, \tau_{\min} - \log\, \tau_i)_+^2 ].
```

- **Priors.** $`\boldsymbol\kappa_{\mathrm{all}}`$ and $`\boldsymbol\lambda_{\mathrm{all}}`$ are all coefficients of $`\nu`$ and $`\log\, \tau`$. Their normal priors with standard deviation $`s`$ (`--shape-prior`, default 1) shrink the shape toward the normal distribution, or toward the log-normal distribution for GG.
- **Bound of τ.** A quadratic penalty with $`\rho = 100`$ keeps $`\tau`$ between $`\tau_{\min} = 0.2`$ and $`\tau_{\max}`$ (`--tau-max`, default 2). SHASH with $`\tau \gt 1`$ has lighter tails than the normal distribution, and its normal scores grow like $`z^\tau`$ far from the centre. Without the bound, values outside the training range, which are common in patients, can get extreme z-scores.
- **Start.** SHASH starts from the fitted normal model with $`\nu = 0`$ and $`\tau = 1`$, which is the same distribution. GG starts from the normal model of $`\log\, y`$, its log-normal limit. The data of each voxel are standardized for SHASH and divided by their geometric mean for GG, and the coefficients are transformed back after the fit.

The coefficients are updated by Newton steps for all voxels at once:

- **Derivatives.** The first and second derivatives of $`\log\, f`$ with respect to the linear predictors are exact for SHASH. For GG, they are central differences with step $`10^{-4}`$. The gradient and the Hessian of every voxel are assembled from these derivatives with one matrix product per pair of predictors.
- **Indefinite Hessian.** Where the negative Hessian plus the prior is not positive definite, its eigenvalues are replaced by their absolute values, at least $`10^{-8}`$ times its largest diagonal element (a modified Newton step; Nocedal and Wright, 2006, section 3.4). This gives an ascent direction that keeps the curvature of the likelihood. The outer product of the scores (the BHHH approximation, the squared-score approximation that gamlss.dist uses for the expected second derivatives of SHASH) also gives an ascent direction, but it needed several times more steps in strongly skewed voxels (see below).
- **Steps across the bound of τ.** The penalty of the bound is steep, with curvature $`\rho n`$ for constant $`\tau`$, and the Newton step at a point inside the bound does not see it. For constant $`\tau`$, a step that moves $`\log\, \tau`$ across a bound is therefore replaced by the Newton step of the quadratic model that includes the penalty. This model is exact beyond the bound, and its step ends between the bound and the plain step. Age-dependent $`\tau`$ keeps the plain step (see below).
- **Backtracking.** A step is shortened, up to 30 times, until the penalized log-likelihood does not decrease, as in the autostep of gamlss. Instead of halving, the new length is the maximum of the quadratic through the current penalized log-likelihood, its slope along the step and the rejected value, kept within 0.1 to 0.5 of the last length. Every trial step is evaluated with its derivatives, so that the gradient and the Hessian of an accepted step are ready for the next iteration without a second evaluation.
- **Convergence.** A voxel stops when half its Newton decrement falls below $`10^{-9}`$ per subject. Voxels that reach 500 iterations, or whose step cannot be improved by halving, keep their best fit and are flagged as not converged.
- **Parallel chunks.** The voxels are processed in chunks of about 500,000 values, which run in parallel threads (`--jobs`, by default half the CPU count). NumPy releases Python's global lock in its array operations, so the threads use several cores. The chunks do not depend on the number of threads, so neither do the results.
- **Arithmetic.** One exponential of $`t`$ gives $`\sinh\, t`$, $`\cosh\, t`$, $`\tanh\, t`$ and $`\cosh\, 2t`$, and $`\mathrm{asinh}\, z`$ is computed as $`\mathrm{log1p}(|z| + z^2/(1 + \sqrt{1 + z^2}))`$ with the sign of $`z`$, which is accurate also for small $`|z|`$. Exponentials and logarithms take most of the time, so the log-density uses only two more: the exponential for $`1/(\sigma\tau)`$ and one logarithm of $`\cosh(t)/\sqrt{1 + z^2}`$. Constant $`\nu`$ and $`\tau`$ enter as one value per voxel rather than one per subject.
- **Mixed algorithm.** The optimizer can start with iterations that ignore the cross-derivatives between predictors, as the RS phase of the mixed algorithm of gamlss (`rs_iter` of `fit_distribution`). This was slower without better fits for SHASH and is off by default.

In 8 mm gray and white matter of 2,241 subjects without a mask, with the df chosen by cross-validation (2 and 2), 0.3% and 0.4% of the voxels did not converge. These voxels contain almost no tissue, with a median density of 0.001, and only a few subjects have nonzero values. Their raw skewness is about 10, and most of them have $`\tau`$ between 0.2 and 0.4. With the default mask, all 3,546 gray matter voxels and all 3,242 white matter voxels converged.

The modified Newton step and the steps across the bound replaced the BHHH approximation and plain step halving. In gray matter at 4 mm of the lifespan sample (df 5 and 3), 14% of the voxels had an indefinite Hessian at some iteration. These are strongly skewed voxels, with a median $`|\nu|`$ of 1.3. With BHHH, each needed on average 19.5 iterations and 34 halvings. Another 9% of the voxels end at $`\tau_{\max}`$, and each needed 10 iterations and 20 halvings. Every trial step costs a full evaluation of the derivatives, so these 23% of the voxels caused 72% of the work. The comparison used the same models, the same voxels and four threads on an Apple M2, alternating the two versions:

| SHASH fit, lifespan sample, df chosen by cross-validation | BHHH, halving | Modified Newton | Faster |
|---|---|---|---|
| Gray matter 8 mm, 3,546 voxels | 7.9 s, 1 not converged | 3.0 s, 0 | 2.6× |
| White matter 8 mm, 3,242 voxels | 12.6 s, 1 not converged | 3.6 s, 0 | 3.5× |
| Gray matter 4 mm, 28,222 voxels | 58 s, 5 not converged | 22 s, 0 | 2.7× |
| White matter 4 mm, 25,918 voxels | 89 s, 7 not converged | 26 s, 0 | 3.4× |
| Thickness of NKI-Rockland, 59,380 vertices, df 5 and 2 | 16 s, 0 not converged | 16 s, 0 | 1.0× |

Evaluations of the derivatives per voxel fell from 15 to 7 in gray matter at 4 mm (df 5 and 3) and from 27 to 9 in white matter (df 3 and 2). Where both versions converged, the penalized log-likelihood agreed within $`2.2 \cdot 10^{-6}`$, the convergence tolerance, and the normal scores within 0.001. The voxels that had not converged before reached a higher penalized log-likelihood, by 0.5 to 88, and their normal scores changed by up to 0.6. Cortical thickness has few strongly skewed vertices and gained nothing. Without the mask, both versions stop at the iteration limit in the same near-empty voxels, and their parameters there are arbitrary. With age-dependent shape (`--shape-df 2`), the fit of 8 mm gray matter took 6 s instead of 16 to 19 s, the BIC chose the same voxels, and no voxel reached a lower maximum. The steps across the bound are used only for constant shape. With age-dependent $`\tau`$, whose penalty per subject is weaker, they kept $`\tau`$ inside the bound on the way and led 54 of these 3,546 voxels to lower local maxima, by up to 30.

### Many sites: arrowhead layout

Two site columns are never nonzero in the same row. With at least 8 site columns (`SITE_ARROW`), fixed or random, both fits therefore order the coefficients as the dense ones (intercepts, age splines, sex, covariates and shape) followed by the effects of every site, one for the location and one for the log scale with `--site-sd`. The Hessian then has an arrowhead form: a dense block, its coupling with the sites, and one block of size 1 or 2 per site.

- **Assembly.** The Hessian is built from products of the dense columns and from sums per site, instead of products of all pairs of columns, whose number grows with the square of the number of sites.
- **Linear algebra.** Solves, the modified Newton step (absolute eigenvalues of every site block and then of the Schur complement of the dense block) and the traces for the smoothing parameters go through the site blocks and the Schur complement. The full matrix is never formed.
- **Results.** The fits agree with those of dense matrices within the convergence tolerance, with normal scores within 0.001.

SHASH fits of 1,000 gray matter voxels of the 3,916 subjects of the [random-effects comparison](#random-site-effects), with its 20 sites and with the larger sites split into 57 and 104 groups, on four threads of an Apple M2:

| Sites | Fixed effects, dense | Fixed effects, arrowhead | Random location, dense | Random location, arrowhead | Random location and scale, dense | Random location and scale, arrowhead |
|---|---|---|---|---|---|---|
| 1 | 1.7 s | | | | | |
| 20 | 3.4 s | 2.3 s | 5.1 s | 4.7 s | 8.9 s | 8.2 s |
| 57 | 6.7 s | 2.9 s | 29.3 s | 9.0 s | 70.6 s | 19.0 s |
| 104 | 10.0 s | 3.5 s | 150.7 s | 13.5 s | 820 s | 32.5 s |

Below 8 site columns the matrices are small, and the dense layout is kept.

### Age-dependent shape

With `--shape-df k`, every voxel is first fitted with constant shape and then with $`\nu`$ and $`\log\, \tau`$ as natural splines of age with $`k`$ degrees of freedom, starting from the constant fit. A voxel keeps the age-dependent shape if the Bayesian information criterion prefers it,

```math
2(\ell_2 - \ell_1) \gt m k \log\, n,
```

where $`\ell_1`$ and $`\ell_2`$ are the unpenalized log-likelihoods of the two fits, $`m`$ is the number of shape parameters (2 for SHASH, 1 for GG) and $`n`$ is the number of subjects. In gray and white matter at 8 mm with $`k = 3`$, BIC chose age-dependent shape for 8% of the voxels.

## Flexibility of the age curves

By default, the degrees of freedom (df) of the age splines of $`\mu`$ and $`\sigma`$ are chosen for every training sample and model by 5-fold cross-validation. The folds are stratified by site and age: the subjects of every site are sorted by age and dealt to the folds in turn. The same df apply to all voxels and to all component scores.

- **Voxel-wise models.** Normal models of 1,000 random voxels are fitted to the training folds, and every setting is scored by the median over voxels of its held-out log-likelihood per subject, relative to the mean of the settings compared. The df of $`\mu`$ are searched first, from 2 to 12 with 3 for $`\sigma`$, and then those of $`\sigma`$, from 1 to 5. The normal model keeps the search fast, and for SHASH the same df were best in tests.
- **NormBrainAGE.** Every setting is scored by the mean absolute error of the held-out global brain age after removing its median. An estimate that is shrunk toward the middle of the age range can have a smaller error than an unbiased one. For every setting tried, the record therefore also keeps the slope of the held-out BrainAGE on age and its mean in the youngest and the oldest 10% of the subjects, and the search prints them, so that a setting that gains its accuracy by such a bias is visible. A choice by the held-out log-likelihood of the component scores, a proper scoring rule, was tried and gave no advantage in simulations, see [Uncertainty and age bias of NormBrainAGE](#uncertainty-and-age-bias-of-normbrainage). The df of $`\mu`$ are searched from 1 to 8 with 3 for $`\sigma`$, then those of $`\sigma`$ from 1 to 4. The principal components of every fold are computed once and reused for all settings, and the warp is left out during the search. With `--pca 0`, the voxel-wise model is shared with the z-maps, and its df are chosen as for them.

Given numbers in `--df-mu` or `--df-sigma` are not searched. The choice, its criterion and the scores of all settings tried are stored with the models (`df_voxel` and `df_brain_age` in the JSON description). With `--kfold`, the df are chosen once on all subjects before the folds, which makes the cross-validated errors slightly optimistic.

### Evidence

Three comparisons on 8 mm gray and white matter of the 2,241 lifespan subjects motivated this design. The first used 5-fold cross-validation within the sample with SHASH models. Gains are the held-out log-likelihood per subject and voxel relative to the former fixed 5 and 3 df, in thousandths of a nat:

| SHASH, choice of the df | Gray matter | White matter |
|---|---|---|
| 3 and 2 df for all voxels | 1.12 | 0.85 |
| Per voxel by the Akaike information criterion | 0.92 | 0.65 |
| Per voxel by the Bayesian information criterion | 1.07 | 0.84 |
| Per voxel by cross-validation | 1.00 | 0.73 |
| Best df of every voxel, an upper bound | 1.90 | 1.59 |

A choice voxel by voxel, which penalized splines with automatic smoothing such as `pb()` in gamlss would make, was no better than one setting for all voxels. The z-scores changed by about 0.05 standard deviations between these settings, which is small compared with the change between the normal model and SHASH. For the normal model, very flexible standard-deviation curves failed badly out of sample in a few near-empty voxels. This dominated the mean log-likelihood, so the criterion uses the median over voxels.

Brain age depends more on the flexibility, because flexible curves fit noise in the age effects of weak component scores, which looks like age information. The second comparison trained on the lifespan sample and tested on 258 NKI adults, with 258 other NKI adults as controls. The error ratio is the standard deviation of the brain-age error divided by its standard error, which is 1 when the standard errors are calibrated:

| df of $`\mu`$ for all component scores | Gray matter error | White matter error | Gray matter error ratio | White matter error ratio |
|---|---|---|---|---|
| 1 | 5.65 | 6.73 | 1.05 | 1.15 |
| 2 | 5.07 | 5.78 | 1.15 | 1.14 |
| 5, the former default | 5.25 | 6.03 | 1.45 | 1.49 |
| 8 | 5.35 | 6.02 | 1.86 | 1.98 |
| Per component, Akaike criterion | 5.35 | 5.92 | 1.58 | 1.51 |
| Per component, Bayesian criterion | 5.19 | 5.98 | 1.18 | 1.17 |

Choosing the df per component did not beat one setting for all components. The third comparison used the automatic choice on the same data. It picked 3 df for $`\mu`$ and 1 or 2 for $`\sigma`$ for brain age, and 2 or 3 for $`\mu`$ and 2 for $`\sigma`$ for the z-maps:

| Brain age on NKI adults | Gray matter | White matter |
|---|---|---|
| Mean absolute error, former 5 and 3 df | 5.25 | 6.03 |
| Mean absolute error, chosen df | 5.11 | 5.98 |
| Error ratio, former 5 and 3 df | 1.45 | 1.49 |
| Error ratio, chosen df | 1.23 | 1.23 |

### Penalized splines

`--penalized` replaces the choice of one df per sample by penalized splines whose smoothness is estimated for every voxel and every component score. The natural spline bases of age get 10 df for $`\mu`$ and 6 for $`\sigma`$ (`--df-mu`, `--df-sigma` set other sizes), and the penalized log-likelihood is

```math
\ell_p = \ell - \frac{\lambda_\mu}{2} \boldsymbol\beta^\top \mathbf{S}_\mu \boldsymbol\beta - \frac{\lambda_\sigma}{2} \boldsymbol\theta^\top \mathbf{S}_\sigma \boldsymbol\theta,
```

where $`\boldsymbol\beta^\top \mathbf{S} \boldsymbol\beta`$ is the integrated squared second derivative of the curve. It is computed exactly: the curves are linear outside the boundary knots, and their second derivatives are piecewise linear between the knots. The linear term is not penalized, so $`\lambda \to \infty`$ gives a straight line.

- **Smoothing parameters.** They are estimated by the extended Fellner–Schall method (Wood and Fasiolo, 2017), a fixed-point update that increases the Laplace approximation of the restricted likelihood (REML), as `method = "REML"` in mgcv:

  ```math
  \lambda_j \leftarrow \frac{\operatorname{rank}(\mathbf{S}_j) - \lambda_j \operatorname{tr}(\mathbf{H}_p^{-1} \mathbf{S}_j)}{\boldsymbol\beta^\top \mathbf{S}_j \boldsymbol\beta},
  ```

  with the negative Hessian $`\mathbf{H}_p`$ of $`\ell_p`$: the expected information in the normal fits and the Newton Hessian in SHASH and GG. The normal fits update $`\lambda`$ after every RS iteration. SHASH and GG start from the values of the normal fit and update them only when the Newton steps have converged for the current values; updates after every Newton step oscillated between nearly linear and very flexible curves. A voxel has converged when the effective df of its curves change by less than 0.01. $`\lambda`$ stays within $`10^{\pm 6}`$ times the information per unit of penalty, where the curves are practically free or straight; a wider range made the joint Hessian of SHASH ill-conditioned.
- **Effective df.** Every fit stores $`\lambda`$ (`sp`) and the effective df of every penalized term (`edf`), the number of its coefficients minus $`\lambda_j \operatorname{tr}(\mathbf{H}_p^{-1} \mathbf{S}_j)`$.
- **Use.** No df search is needed, for the z-maps, the component scores of NormBrainAGE and BrainLOSS alike.

The comparison used 5-fold cross-validation of 1,000 random voxels or vertices, with the df of the default chosen again within every training fold, as on new data. Differences in held-out log-likelihood per subject, penalized minus chosen df, in thousandths of a nat:

| Data | Chosen df | Effective df of SHASH, $`\mu`$ and $`\sigma`$ | Normal, mean | Normal, median over voxels | SHASH, mean | SHASH, median over voxels |
|---|---|---|---|---|---|---|
| Lifespan gray matter 8 mm | 2 and 2 | 2.2, 1.8 | +0.14 | −0.01 | +0.19 | −0.04 |
| Lifespan white matter 8 mm | 2 and 1 | 2.7, 1.6 | −0.31 | −0.11 | +1.34 | +0.10 |
| NKI-Rockland gray matter 8 mm, 6–85 years | 3 and 1 or 2 | 4.0, 1.8 | +0.76 | +0.18 | +0.84 | +0.19 |
| NKI-Rockland thickness | 3 or 4 and 2 | 4.5, 1.9 | +0.22 | −0.12 | +0.18 | −0.22 |

- **Fit.** The differences are small. About half of the voxels gained, and the median over voxels was near 0. The penalized curves were better at the ends of the age range of white matter (+3.8 and +6.6 for the youngest and oldest 5% with SHASH) and in the children of NKI-Rockland (+1.3 to +1.9), and worse for the oldest 5% of the thickness data (−5.4).
- **Time.** Over the five folds, the penalized fits took 6 to 22 s, the choice of the df and the fits 23 to 54 s.
- **Brain age.** In 10-fold cross-validation of NormBrainAGE, penalized splines were less accurate than the df chosen for the error of the brain age, by 0.07 to 0.17 years: a mean absolute error of 5.17 instead of 5.09 years in gray matter and 5.91 instead of 5.74 in white matter of the lifespan sample, and 4.03 instead of 3.96 in gray matter of NKI-Rockland. REML fits every component score as well as possible, while the choice of the df optimizes the brain age itself.
- **Default.** It stays the choice of one df per sample, which was as good for the z-maps in the median voxel (the mean over voxels favoured the penalized splines in seven of the eight comparisons, by up to 1.3), better for brain age and simpler to report. `--penalized` is an option for z-maps of samples whose voxels need different flexibility.

### Boundary knots

The boundary knots of all splines lie at the 5th and 95th percentiles of the training values, and the inner knots at equally spaced quantiles between them. For 3 to 5 df, these are the default knots of restricted cubic splines (Harrell, 2015). The splines are linear below and above the boundary knots. Earlier versions placed the boundary knots at the youngest and the oldest age. Such knots depend on single subjects, and the curves are least certain near them. In the lifespan sample, whose oldest subject is 97 years old, the standard error of $`\mu`$ at the oldest age was 3.9, 5.9 and 6.3 times that at the median age with 2, 3 and 12 df. Boundary knots at the percentiles reduced it by 11%, 19% and 41%.

A smaller standard error alone does not show a better fit, because a stiffer curve can be biased. The held-out log-likelihood was therefore compared by age group with 5-fold cross-validation, as in the choice of the df: normal models of 1,000 random voxels of gray matter at 8 mm, 2 df for $`\sigma`$, and the median over voxels. Both knot placements had the best overall likelihood with the same df of $`\mu`$. The differences to boundary knots at the youngest and the oldest age, in thousandths of a nat per subject, were:

| Training sample | df of $`\mu`$ | All | Youngest 5% | Oldest 5% |
|---|---|---|---|---|
| Lifespan, 2,241 subjects aged 18–97 | 2 | 0.01 | 0.03 | 0.49 |
| Lifespan, white matter | 2 | 0.04 | 0.04 | 0.75 |
| UK Biobank, 14,735 subjects aged 46–82 | 2 | 0.00 | 0.05 | 0.06 |
| NKI-Rockland, 1,238 subjects aged 6–85 | 3 | −0.09 | −0.21 | 1.27 |
| NIH (879 subjects aged 5–22) and lifespan | 4 | 0.01 | 0.15 | 0.77 |

- **Oldest subjects.** The fit of the oldest 5% improved in every sample, least in UK Biobank, whose ages end at 82 years. With 8 df, the loss of the oldest 5% relative to the best setting fell from 4.15 to 2.26 thousandths of a nat in gray matter of the lifespan sample and from 4.90 to 2.18 in NKI-Rockland.
- **Children.** In NKI-Rockland, the youngest 5% are children aged 6 to 9 years, whose brains change fast. There, the linear segment cost a little: −0.21 for the youngest 5% and −0.16 for all 257 subjects younger than 18.
- **Size.** At equal df, 2 or 3 for $`\mu`$, the SHASH z-scores of the lifespan sample changed by a median of 0.002 to 0.003. In the oldest 5%, they changed by 0.004 to 0.005, and for the 6 subjects older than 90 years by 0.02 to 0.03.
- **Brain age.** NormBrainAGE, with the PCA of the raw values used at the time, chose the same df with both knot placements. In 10-fold cross-validation, the mean absolute error rose by 0.01 to 0.03 years: from 5.18 to 5.19 years in gray matter and from 5.91 to 5.93 in white matter of the lifespan sample, and from 4.25 to 4.28 in NKI-Rockland. In the youngest and the oldest 5%, the bias decreased in four of six comparisons, by up to 0.43 years, but the mean absolute error rose by 0.10 to 0.27 years. The coverage of the 95% intervals changed by at most one percentage point.

The z-maps and brain age use the same knots, so that both rest on the same age curves. The comparisons in [Evidence](#evidence), the analysis of the [mask](#voxels-and-vertices-that-are-modelled) and the test of the tails in the [diagnostics example](#example) were made with boundary knots at the youngest and the oldest age.

## Normal scores and new sites

The z-map of a test subject is its normal score $`\Phi^{-1}(F(y))`$ under the model at its chronological age, sex and covariates, at the reference site. For the normal family, this is the usual z-score.

For a new site, the normal scores of its control subjects are standardized for every voxel. If $`o`$ and $`r`$ are their mean and standard deviation, every test subject's normal score becomes $`(z - o)/r`$. For the normal family, this equals the location and scale adaptation of ComBat without empirical Bayes shrinkage (Johnson et al., 2007; Fortin et al., 2018).

A test sample from several sites, given as `+`-joined test files or with `--test-site`, gets an offset $`o_s`$ for every site $`s`$ and one scale $`r`$ for all sites, and a subject of site $`s`$ gets $`(z - o_s)/r`$. For every voxel, the controls' normal scores follow a one-way random-effects model: the mean $`m_s`$ of the $`n_s`$ controls of site $`s`$ is shrunk toward the mean $`m`$ of all $`n`$ controls,

```math
o_s = m + \lambda_s\, (m_s - m), \qquad \lambda_s = \frac{\tau^2}{\tau^2 + \sigma^2 / n_s},
```

where $`\sigma^2`$ is the variance within the sites and $`\tau^2`$ the variance between them. Both are estimated by the method of moments of the analysis of variance, with $`K`$ sites with controls:

```math
\sigma^2 = \frac{\sum_s \sum_{i \in s} (w_i - m_s)^2}{n - K}, \qquad
\tau^2 = \max\left(0,\ \frac{\sum_s n_s (m_s - m)^2 - (K - 1)\, \sigma^2}{n - \sum_s n_s^2 / n}\right),
```

with $`w_i`$ the normal scores of the controls. Sites without controls get $`m`$. The scale is the standard deviation of the controls around the offsets of their sites,

```math
r^2 = \frac{\sum_i (w_i - o_{s_i})^2}{n - \mathrm{edf}}, \qquad \mathrm{edf} = 1 + \sum_s \lambda_s \left(1 - \frac{n_s}{n}\right),
```

where $`\mathrm{edf}`$, the trace of the fit of the offsets, lies between 1 for $`\lambda_s = 0`$ and $`K`$ for $`\lambda_s = 1`$. For one site, $`o_s`$ and $`r`$ are the mean and standard deviation of the controls. The controls' own z-maps are adapted leave-one-out in closed form: leaving out a control changes only the number, mean and sum of squares of its own site. BrainLOSS and the normative models of the component scores (`--correction adapt` and `agefree`) are adapted in the same way. BrainAGE is corrected with the median BrainAGE of the controls of every site (`offset`), or with a linear trend in age with a common slope and an intercept per site (`trend`), without shrinkage. The slope of the trend comes from the age differences within the sites, or from those across the sites if no site has controls of different ages. The sites of a test sample are those of `--test-site`, or else of the test files joined with `+`; with several models, all inputs share the sites of those joined with `+`, which must split the subjects in the same way.

## Sites and image quality

The comparisons in this section used models of the 2,241 lifespan subjects (CamCAN, IXI, OASIS-3 and SALD), data smoothed with 6 mm unless stated otherwise, and [scripts/iqm_comparison.py](../scripts/iqm_comparison.py).

### Site effects on the scale

`--site-sd` adds the training sites to the log scale, $`\delta_{c_i}`$ in the model above. ComBat models site differences in the variance in the same way, and Brain Charts with random effects of study. The option was compared with 5-fold cross-validation, as in the choice of the df: models of 1,000 random voxels at 8 mm, evaluated at the subjects' own sites, with the median over voxels. White matter was included here. Gains in held-out log-likelihood per subject over site effects on the location only, in thousandths of a nat:

| Sites | Gray matter, normal | Gray matter, SHASH | White matter, normal | White matter, SHASH |
|---|---|---|---|---|
| 4 samples, 494 to 651 subjects | 0.44 | 0.76 | 0.23 | 0.74 |
| 8 scanners, 67 to 651 subjects | −0.30 | 0.11 | −0.52 | 0.34 |

- **Size.** The sites differ in their standard deviation by only a few percent. The error of an estimated site effect costs about $`1/(2 n_c)`$ nats per subject of a site with $`n_c`$ training subjects, so the effects pay off only for large sites. With the scanners of IXI and OASIS-3 as sites, the small groups lost more than they gained.
- **New samples.** In the four samples below, the option changed the mean absolute error of brain age by at most 0.12 years and left the z-maps unchanged.
- **Default.** It is off. It may help with a few large sites that differ in noise, and with image quality measures in the log scale, see below.

### Random site effects

`--site-random` makes the site effects of the location, and with `--site-sd` of the log scale, random: every site gets its own effect, and a normal prior with a variance estimated for every voxel, by the same Fellner–Schall update as for [penalized splines](#penalized-splines), shrinks the effects of small sites toward the mean. This is the random intercept of Brain Charts and of hierarchical normative models. New data are predicted at the population mean, with the site effects at 0, instead of the size-weighted mean of the fixed effects; the adaptation to a new site with its controls is unchanged.

The comparison used gray matter at 8 mm, 1,000 random voxels and 5-fold cross-validation stratified by site, so every site was in the training and the test folds. The df were chosen once with fixed site effects and used for all variants. Two samples had sites of very different sizes: the 437 subjects of ABIDE (10–18 years) from 13 sites of 11 to 88 subjects, and 3,916 subjects (6–97 years) from 20 sites of 11 to 1,238 subjects (CamCAN, IXI split into its three scanners, OASIS-3, SALD, the 13 ABIDE sites and NKI-Rockland). Differences in held-out log-likelihood per subject relative to fixed site effects on the location, in thousandths of a nat:

| Sample and family | Random location | Sites of at most 30 subjects | Larger sites | Fixed effects also on the log scale (`--site-sd`) | Random effects on both |
|---|---|---|---|---|---|
| ABIDE, normal | +7.9 | +14.6 | +4.4 | −35.6 | +3.1 |
| ABIDE, SHASH | +29.8 | +68.2 | +10.1 | −72.2 | +24.5 |
| 20 sites, normal | +0.7 | +12.8 | +0.2 | −0.4 | +3.9 |
| 20 sites, SHASH | +65.3 | +1,603 | +4.9 | −131.1 | +69.0 |

- **Small sites.** Random effects helped mostly the small sites, in 93% to 96% of the voxels. With fixed effects, the SHASH fits of the smallest sites failed badly for held-out subjects of these sites, by 1.6 nats per subject in the 20-site sample.
- **Scale.** Fixed site effects on the log scale hurt small sites a lot. As random effects, they never did worse than fixed location effects alone; they added to random location effects in the 20-site sample (+3.9 instead of +0.7 with the normal family) but not in ABIDE (+3.1 instead of +7.9).
- **New sites.** Leaving every site out in turn and predicting it without adaptation, random effects did better for 70% to 77% of the sites. On average they gained +4.9 (normal) and +6.5 (SHASH) in ABIDE and lost −2.9 and −5.3 in the 20-site sample, where the population mean is further from some large sites than the size-weighted mean. New sites should be adapted with their controls in any case.
- **Time.** The variances need more iterations: the fits took 2.4 to 5.6 times as long as with fixed effects, and up to 14 times with random effects on both parameters. With many sites, the arrowhead layout keeps this manageable, see [Many sites](#many-sites-arrowhead-layout).
- **Default.** Fixed effects stay the default for samples of a few large sites, where random effects change little. Use `--site-random` for training samples with small sites.

### Image quality measures

CAT12 rates every scan by quality measures (IQMs): noise (NCR), inhomogeneity (ICR), resolution (res_RMS), edge sharpness (res_ECR) and tissue contrast (contrastr), combined into the ratings IQR and SIQR. They can be used in two ways:

- **In the normative models.** As covariates (`--train-cov`, `--cov-mean`, `--cov-sd`), their effects are learned in the training sample, and every test subject is scored at its own quality.
- **In the test sample.** Their effects are estimated in the test sample itself and removed from its data, with `--test-nuisance` or by harmonizing only the test data with ComCat.

`--test-nuisance` estimates the effects in the controls $`i \in C`$ of the test sample (`--adjust`). For every voxel, their values are regressed on an intercept, a natural spline $`f_j`$ of age, sex and the nuisance variables $`\mathbf{q}`$:

```math
y_{ij} = \alpha_j + f_j(a_i) + \beta_j s_i + \mathbf{h}(\mathbf{q}_i)^\top \boldsymbol\gamma_j + e_{ij}, \qquad i \in C .
```

- **Terms.** $`\mathbf{h}`$ is a penalized spline by default, or linear with `--nuisance-model linear` (below). Age has up to 3 df, one per 20 controls, and is left out if the controls' ages span less than 5 years. Sex is left out if the controls have only one. With several test sites, the regression also has an indicator of every site but one, so that $`\boldsymbol\gamma_j`$ comes from the variation within the sites. The site effects are not removed here but left to the adaptation, and nuisance variables that do not vary within any site are dropped.
- **Brain age.** It uses the data $`y_{ij} - (\mathbf{h}(\mathbf{q}_i) - \bar{\mathbf{h}})^\top \hat{\boldsymbol\gamma}_j`$ of all test subjects, where $`\bar{\mathbf{h}}`$ is the mean over the controls.
- **z-maps.** They are corrected on their own scale: the controls' normal scores are regressed on the same terms, and the nuisance part is subtracted from all normal scores before the adaptation with the controls. For the normal family, both corrections are nearly the same. For SHASH, a shift of the data is not a constant shift of the skewed normal score.
- **Shares of the variance.** The output gives the share of the controls' variance that the nuisance part takes in-sample, and the reduction of the variance of held-out controls in 5 folds. With several test sites, both refer to the variance within the sites, which is what the adaptation leaves: in-sample around the means of the sites, and held out around the shrunk offsets of the sites, estimated in the other folds from values corrected with the coefficients of these folds. Relative to all variance, the shares would also count the differences between the sites that the correction shifts and the adaptation removes.
- **Disease.** Effects of a disease are kept, because the controls have none. Estimated in all subjects instead, the IQM effects would absorb the part of a disease effect that goes along with worse image quality.

Within the training sample, IQMs improved the fit. Held-out log-likelihood as above, with the four samples as sites:

| IQMs in the normative models | Gray matter, normal | Gray matter, SHASH | White matter, normal | White matter, SHASH |
|---|---|---|---|---|
| IQR, mean and log scale | −0.22 | −0.10 | −0.39 | −0.29 |
| ICR, NCR, res_ECR, contrastr, mean | 3.47 | 3.18 | 1.87 | 1.11 |
| the same, mean and log scale | 3.64 | 4.16 | 1.43 | 1.36 |
| the same, with `--site-sd` | 5.05 | 5.76 | 2.40 | 3.36 |
| all seven, mean | 3.12 | 2.72 | 1.14 | 0.25 |
| all seven, mean and log scale | 0.29 | 0.05 | −2.49 | −2.41 |

The IQR hardly varies in the training sample, and SIQR duplicates res_ECR (correlation 0.99). The composite ratings therefore add nothing, and all seven IQMs in the log scale overfit.

Four independent samples tested the IQMs out of sample. In these samples the biology is fixed and the image quality varies:

- **ON-Harmony:** 10 subjects, 80 scans on 6 scanners.
- **Tohoku:** one subject, 121 acquisitions with different sequences.
- **Buchert:** one subject, 531 scans on 116 scanners.
- **MR-ART:** 148 subjects scanned without and with two levels of head motion.

The models of the lifespan sample were applied without adaptation. Brain age used four models (6 and 12 mm smoothing at 4 and 8 mm) with equal weights, and the z-maps SHASH models at 8 mm. The test samples contain no sex, which was therefore left out. Reproducibility is the within-subject standard deviation over a subject's scans, of BrainAGE in years and of z, the median over voxels. The motion effect is the paired difference between strong and no motion in MR-ART.

The test-sample corrections were estimated in two ways:

- **In-sample.** All scans of a test sample served as controls, and the same scans were scored, as when a whole sample is harmonized.
- **Held-out half.** The effects were estimated on one half of the subjects (the scans, for Tohoku and Buchert) and removed from the other half, which shows how they carry over to new subjects.

`--test-nuisance` used the four ratings ICR, NCR, res_ECR and contrastr as linear terms (`--nuisance-model linear`, the default at that time). ComCat harmonized every test sample as one site, with all seven IQMs as B-splines (5 to 10 df per IQM, as ComCat chooses them) and age preserved where the subjects differ. These are the IQM-only conditions of the ComCat evaluation; scanners as sites were not used. This was the ComCat of 2026-10, with a variance step also for one site; the current ComCat (four IQMs, P-splines with REML, location only with one site, cross-fitted) is applied by `scripts/comcat_data.py` and compared held out by `scripts/harmonization_comparison.py`. Brain age:

| IQMs | BrainAGE SD, Tohoku | BrainAGE SD, Buchert | BrainAGE SD, ON-Harmony | BrainAGE SD, MR-ART | Motion effect |
|---|---|---|---|---|---|
| none | 7.21 | 4.47 | 1.52 | 4.24 | 4.33 |
| models: ICR, NCR, res_ECR, contrastr, mean and log scale | 6.32 | 4.09 | 1.63 | 3.74 | 2.97 |
| the same, with `--site-sd` | 5.36 | 3.81 | 1.49 | 3.72 | 2.29 |
| `--test-nuisance`, in-sample | 5.43 | 3.70 | 2.00 | 3.05 | 0.25 |
| `--test-nuisance`, held-out half | 5.74 | 3.78 | 2.18 | 3.09 | 0.50 |
| ComCat, in-sample | 1.46 | 1.54 | 2.17 | 2.94 | −0.21 |
| ComCat with `residual_delta`, in-sample | 2.91 | 2.35 | 3.18 | 3.35 | −0.16 |
| ComCat, held-out half | 2.94 | 3.27 | 14.38 | 4.14 | 0.77 |

z-maps, with the share of $`|z| \gt 2.58`$ in the MR-ART scans without motion, which would be 1% for calibrated scores:

| IQMs | z SD, Tohoku | z SD, Buchert | z SD, ON-Harmony | z SD, MR-ART | Mean \|Δz\| of motion | \|z\| > 2.58 without motion |
|---|---|---|---|---|---|---|
| none | 0.388 | 0.301 | 0.191 | 0.380 | 0.203 | 1.07% |
| models: ICR, NCR, res_ECR, contrastr, mean and log scale, `--site-sd` | 0.457 | 0.382 | 0.228 | 0.384 | 0.204 | 1.14% |
| `--test-nuisance`, in-sample | 0.312 | 0.285 | 0.312 | 0.365 | 0.068 | 1.11% |
| `--test-nuisance`, held-out half | 0.343 | 0.289 | 0.380 | 0.377 | 0.069 | 1.30% |
| ComCat, in-sample | 0.098 | 0.140 | 0.295 | 0.422 | 0.085 | 0.71% |
| ComCat with `residual_delta`, in-sample | 0.195 | 0.208 | 0.455 | 0.478 | 0.105 | 1.31% |
| ComCat, held-out half | 0.253 | 0.539 | 6.27 | 0.769 | 0.427 | 2.25% |

- **IQMs in the normative models.** They improved brain age in three of the four samples and reduced the motion effect by a third, and by half with `--site-sd`. They made the z-maps of ON-Harmony, Tohoku and Buchert less reproducible, with more extreme z, and did not improve those of MR-ART. With all seven IQMs in the mean and log scale, the z-scores of the strong-motion scans of MR-ART, whose IQMs lie beyond the training range, were on average 9 lower than without motion.
- **Why.** Image quality in the training sample varies mainly between subjects and scanners. In MR-ART, the IQM effects on the mean learned in the training sample predicted the spatial pattern of the motion effect on z only partly, with a correlation of 0.38 over voxels, and not its mean, +0.01 instead of −0.17.
- **`--test-nuisance`.** It removed most of the motion effect from brain age and z-maps, also for held-out subjects, and made both more reproducible in Tohoku and Buchert. In ON-Harmony, five subjects per half confounded anatomy with quality, and the correction made both worse. The in-sample results were only a little better than the held-out ones.
- **z scale.** Removing the IQM effects from the voxel values instead of the normal scores left more of the motion effect in the SHASH z-maps: 0.115 instead of 0.069 for held-out subjects.
- **ComCat.** Evaluated on the harmonized scans themselves, it gave the most reproducible brain age and z-maps of the two single subjects and the most reproducible brain age in MR-ART. The z-maps of MR-ART and ON-Harmony became less reproducible than without correction. Two things contribute besides the IQMs. The scaling by the site variance shrinks all deviations around the fitted values: the share of extreme z in the scans without motion fell to 0.7%. And 35 to 70 spline terms adapt to the sample. With site variances from the residuals (`residual_delta`), the gains shrank. For held-out subjects, the z-maps of Buchert and MR-ART became less reproducible than without correction, and ON-Harmony failed. For the brain age of the two single subjects, ComCat remained better than `--test-nuisance` also for held-out scans.

For z-maps, IQMs are best used on the test data with `--test-nuisance`. This needs enough controls with a spread of image quality: it worked with 74 subjects per half in MR-ART, but not with 5 in ON-Harmony. The controls should cover the image quality of the patients, whose values are otherwise extrapolated linearly. Few non-redundant ratings are safer than all seven. IQMs in the normative models should be a few ratings without the composites, and should stay out of the log scale if the test data may leave their training range.

**Curved effects of the nuisance variables.** By default (`--nuisance-model pspline`), every nuisance variable enters as a P-spline (Eilers & Marx, 1996), as in ComCat: a linear term plus the nonlinear part of a cubic B-spline basis with 10 functions on equally spaced knots over the range of the controls, with a second-order difference penalty. All variables and voxels share one smoothing parameter, estimated by REML from the controls' data (the normal scores for the z-maps, the voxel values for brain age), with a variance per voxel. Outside the range of the controls the curves continue linearly. A large penalty gives the linear model, so that the number of fitted parameters adapts to the sample.

[scripts/nuisance_model_comparison.py](../scripts/nuisance_model_comparison.py) estimated the effects of ICR, NCR, res_ECR and contrastr on the normal scores (SHASH, 4 mm, 6 mm smoothing, TIV in the mean, no adaptation) in a random part of the scans and removed them from the others. The table gives the SD of z over the held-out scans relative to no correction, for MR-ART the within-subject SD of held-out subjects, as the mean of 20 random parts. Values above 1 mean that the correction added variance. Natural splines are unpenalized, with 3 df per variable, as the former `--nuisance-df 3`:

| Estimated in | Linear | Natural spline, 3 df | P-spline | Effective df of the P-splines (of 36) |
|---|---|---|---|---|
| Tohoku, 20 scans | 0.953 | 1.765 | 0.960 | 7.3 |
| Tohoku, 40 scans | 0.902 | 1.079 | 0.911 | 9.0 |
| Tohoku, 80 scans | 0.819 | 0.827 | 0.756 | 11.1 |
| Buchert, 20 scans | 1.175 | 2.285 | 1.168 | 4.8 |
| Buchert, 80 scans | 0.994 | 1.047 | 0.980 | 7.1 |
| Buchert, 350 scans | 0.958 | 0.932 | 0.912 | 14.5 |
| MR-ART, 10 subjects | 1.127 | 1.867 | 1.153 | 5.7 |
| MR-ART, 40 subjects | 0.948 | 1.078 | 0.957 | 6.6 |
| MR-ART, 118 subjects | 0.914 | 0.950 | 0.915 | 7.3 |

- **P-splines.** They were never more than 0.03 worse than linear terms and better where the effects are curved and the scans suffice (Tohoku with 80 scans, Buchert with 160 or more). In MR-ART they gained nothing.
- **Unpenalized splines.** They were worse than linear terms at every size in MR-ART, and worse than no correction with 40 scans of Tohoku, 80 scans of Buchert and 40 subjects of MR-ART. `--nuisance-df` was therefore removed.
- **Few scans.** With 20 scans of Buchert, or 10 to 20 subjects of MR-ART, even linear terms added variance. The form of the terms matters less than the size of the sample.
- **Several sites.** With the effects estimated within the scanners and the scanner offsets of the other folds removed, the SD of z over the held-out scans of Buchert (116 scanners, 3 folds) was 0.308 with the offsets alone, 0.297 with linear terms and 0.292 with P-splines. For the held-out controls of ABIDE (229 controls, 14 scanners, 5 folds) it was 1.045, 1.054 and 1.053: there the IQMs added variance in either form. The shares that `--test-nuisance` reports agree: within the scanners of Buchert, the held-out reduction of the variance was +0.05 for linear terms and +0.07 for P-splines, and within those of ABIDE −0.02 for both. Relative to all variance, as reported before, they were −0.24 and −0.46 in Buchert, although both models helped once the offsets were removed.

P-splines are therefore the default: they were never clearly worse than linear terms, the penalty returns them to linear terms where the data show no curvature (ADNI with 231 controls: 4.0 effective df for four variables, the z-maps of linear terms), and they removed more where the effects are curved. `--nuisance-model linear` gives the linear terms.

### Several test sites

The test samples above were adapted as one site each. ABIDE (ABIDE437, 10 to 18 years) comes from 14 scanners, the `SITE_ID` of ABIDE with UM_1 and UM_2 apart, with 5 to 52 typically developing controls each. Models of NIH879 and NKIe2213 aged 5 to 30 years, of gray matter at 8 mm with 6 mm smoothing, were applied to it: SHASH z-maps and NormBrainAGE with the defaults. Every adaptation was estimated in some controls and evaluated in the others, in 5 folds stratified by scanner and 5 repetitions, with [scripts/test_sites_comparison.py](../scripts/test_sites_comparison.py). The table gives the held-out log density of the normal scores relative to one site for the whole sample, in thousandths of a nat per subject and voxel, and the share beyond ±2.58, which would be 1% for calibrated scores:

| Adaptation | Log density | Beyond ±2.58 |
|---|---|---|
| One site for the whole sample | 0 | 1.04% |
| Separate runs per scanner: mean and SD of its controls | −71.8 | 3.05% |
| Fixed offsets per scanner, common SD | +16.8 | 1.43% |
| Shrunk offsets, common scale with $`n - 1`$ degrees of freedom | +32.2 | 1.40% |
| Shrunk offsets, common scale with $`n - \mathrm{edf}`$ degrees of freedom (default) | +33.8 | 1.25% |
| One site, IQMs with `--test-nuisance` (linear terms, also below) | +7.6 | 1.23% |
| Shrunk offsets, IQMs within the scanners (`--test-nuisance` with test sites) | +22.0 | 1.51% |
| Shrunk offsets, IQMs across the scanners | +25.2 | 1.37% |

With fewer controls per scanner, the others held out (30 draws), relative to one site from the same controls, with the share beyond ±2.58 in parentheses:

| Controls per scanner | Separate runs | Fixed offsets | Shrunk, $`n - 1`$ | Shrunk, $`n - \mathrm{edf}`$ (default) | One site |
|---|---|---|---|---|---|
| 3 | −10,004 (15.5%) | −118.6 (3.50%) | −35.6 (3.21%) | −9.8 (2.41%) | 0 (1.52%) |
| 5 | −595.2 (7.92%) | −47.3 (2.42%) | +2.3 (2.26%) | +12.5 (1.83%) | 0 (1.32%) |
| 8 | −252.4 (4.86%) | −10.0 (1.94%) | +18.6 (1.89%) | +24.0 (1.60%) | 0 (1.24%) |
| 12 | −208.6 (3.53%) | +9.2 (1.74%) | +28.0 (1.73%) | +31.5 (1.51%) | 0 (1.23%) |

- **One site.** Adapted as one site, the z-maps of held-out controls looked calibrated, but every scanner kept an offset of 0.22 to 0.55 standard deviations (RMS over voxels, after subtracting the sampling noise), which all its subjects share.
- **Separate runs.** A mean and SD per scanner were the worst choice, because the SD from a few controls is too noisy: 3% of the held-out z-scores lay beyond ±2.58 with all controls, and 15% with 3 controls per scanner.
- **Shrinkage.** Shrunk offsets did best with all controls and from 5 controls per scanner on, and lost little with 3. Fixed offsets needed about 10 controls per scanner to break even. The shrinkage factor $`\lambda_s`$ rose with the number of controls, from a median over voxels of 0.29 with 5 controls to 0.81 with 52.
- **Scale.** With $`n - 1`$ degrees of freedom, the scale ignored the fit of the offsets and came out too small: 1.40% instead of 1.25% of the held-out z-scores lay beyond ±2.58, and 3.21% instead of 2.41% with 3 controls per scanner.
- **Image quality.** Between 30% (NCR) and 69% (res_ECR) of the variance of the IQMs lay between the scanners. Without adaptation per scanner, the IQMs therefore partly stood in for the scanners (+7.6). With the scanners adapted, they cost 8 to 12 thousandths of a nat, whether their effects were estimated within or across the scanners. `--test-nuisance` estimates them within the sites, so that the differences between the scanners do not enter their effects, although across the scanners did slightly better here.
- **BrainAGE.** The median BrainAGE of the controls ranged from −2.5 to +8.5 years between the scanners. Cross-fitted mean absolute errors of the controls in years, as `apply_models` reports them:

| Correction | One site | Scanners as sites |
|---|---|---|
| `offset` | 3.71 | 3.32 |
| `adapt` | 2.38 | 1.77 |
| `trend` | 3.73 | 3.15 |

Medians per scanner helped already with 3 controls per scanner, with a mean absolute error of 3.67 instead of 3.80 years, and more with 12, with 3.04 instead of 3.72 years. BrainAGE offsets shrunk like those of the z-maps did worse than the medians, with 3.76 and 3.26 years, probably because a few scanners have much larger offsets than the others. BrainAGE offsets are therefore not shrunk.

A site is best defined as the scanner and protocol of a scan, not the study or the institution. Groups with the same scanner and protocol are best merged, and every site needs controls. Samples with many small sites of a few controls each were not tested. There, coarser sites such as scanner models may do better than sites whose offsets stay close to the mean of all controls.

## Diagnostics

`--diagnostics` evaluates the fit on the training data. The normal scores are computed at the subjects' own sites, without adaptation, in $`G = 10`$ age groups of equal size. In each group $`g`$ with $`m`$ subjects, four statistics are approximately standard normal for a correct model (Royston and Wright, 2000):

- $`Z_{1g} = \sqrt{m}\, \bar z`$ for the mean;
- $`Z_{2g} = [v^{1/3} - (1 - 2/(9(m-1)))] / \sqrt{2/(9(m-1))}`$ for the variance $`v`$, the Wilson–Hilferty transform;
- $`Z_{3g}`$, D'Agostino's test of the skewness;
- $`Z_{4g}`$, the Anscombe–Glynn test of the kurtosis.

$`Q_k = \sum_g Z_{kg}^2`$ is compared with a $`\chi^2`$ distribution with $`G - c_k`$ degrees of freedom. $`c_k`$ is the number of coefficients, including the intercept, of the age curve of the parameter that controls moment $`k`$:

| Moment | Parameter | $`c_k`$ |
|---|---|---|
| mean | $`\mu`$ | 1 + df of $`\mu`$ |
| variance | $`\sigma`$ | 1 + df of $`\sigma`$ |
| skewness | $`\nu`$ | 1 for constant shape, 1 + `--shape-df` where the shape depends on age, 0 for the normal family |
| kurtosis | $`\tau`$ | as for $`\nu`$ for SHASH, 0 for the normal family and GG |

The degrees of freedom are set for every voxel, because BIC chooses age-dependent shape voxel by voxel. With `--penalized`, the df of $`\mu`$ and $`\sigma`$ are the effective df of the age curves of the voxel, not the basis sizes. $`G - c_k`$ is at least 1, which applies to unpenalized curves of $`\mu`$ with 9 or more df in the ten age groups; the test is then conservative.

Worm plots (van Buuren and Fredriks, 2001) show, for six age groups, the difference between the sorted normal scores and the expected normal quantiles. The line is the median over voxels and the band covers 5% to 95% of the voxels. The dashed lines are the pointwise 95% band of a single well-calibrated voxel. The shape of a worm points to the kind of misfit:

- **Level.** A worm above or below zero means that the mean of the normal scores is not 0.
- **Slope.** A worm with a slope means that their variance is not 1.
- **U shape.** A U-shaped worm means right-skewed normal scores, and an inverted U left-skewed ones.
- **S shape.** An S shape rising to the right means heavier tails than normal, and an S falling to the right lighter tails.

### Example

Gray and white matter at 8 mm from 2,241 subjects of CamCAN, IXI, OASIS-3 and SALD gave the following shares of voxels with $`p \lt 0.05`$, which would be 5% for a perfect model. The models used the default mask and the df chosen by cross-validation, 2 for $`\mu`$ and 2 for $`\sigma`$ in both tissues:

| Tissue | Family | Mean | Variance | Skewness | Kurtosis | Median \|skewness\| |
|---|---|---|---|---|---|---|
| GM | normal | 16% | 25% | 87% | 84% | 0.51 |
| GM | shash | 23% | 13% | 38% | 34% | 0.02 |
| GM | shash, `--shape-df 3` | 21% | 12% | 32% | 33% | 0.02 |
| WM | normal | 17% | 29% | 88% | 86% | 0.65 |
| WM | shash | 24% | 16% | 31% | 32% | 0.02 |
| WM | shash, `--shape-df 3` | 22% | 14% | 28% | 30% | 0.02 |

SHASH removed most of the skewness and kurtosis misfit of the normal model. Age-dependent shape improved the fit only slightly. The mean is flagged more often with SHASH than with the normal model. Two effects probably contribute: least squares keeps the residual mean of the normal model close to zero in every age range by construction, while the location of SHASH also absorbs part of any change of shape with age. With 3 instead of 2 df for $`\mu`$, which cross-validation rated almost equally, the mean was flagged for 11% (normal) and 19% (SHASH) of the gray matter voxels. With 224 subjects per age group, the tests detect small misfit, so the worm plots and the median skewness are better guides to its size.

An independent sample tested the tails. The adults of NKI-Rockland were split into two halves of 258 subjects. One half adapted the models to the site, and the other half was scored. In 500 gray matter voxels with positive values, the shares of normal scores beyond two thresholds were:

| Family | Beyond ±2.58 | Beyond ±3.29 | Median \|skewness\| |
|---|---|---|---|
| expected | 1% | 0.1% | 0 |
| normal | 1.6% | 0.51% | 0.56 |
| shash | 1.1% | 0.15% | 0.13 |
| gg | 1.1% | 0.20% | 0.15 |

SHASH and GG came close to the expected tails, while the normal model gave five times too many extreme scores. GG also left more skewness in the training data, with a median absolute skewness of 0.07 against 0.02 for SHASH.

## Choice of the defaults

- **Normal for PCA scores and regional measures.** Principal component scores and averages over many voxels are close to Gaussian. The normal model is fast, and its $`\mu`$ and $`\sigma`$ are the mean and standard deviation. NormBrainAGE always uses it.
- **SHASH for voxel and vertex maps.** Single voxels are often skewed or heavy-tailed, especially near tissue borders. SHASH contains the normal model, starts from it and is shrunk toward it, so voxels without evidence of non-normality stay close to the normal fit. The bound on $`\tau`$ protects the extrapolated tails.
- **GG for Brain Charts compatibility.** GG suits positive measures such as global volumes and matches the distribution of Brain Charts. Brain Charts also used fractional polynomials of age and random effects of study (Bethlehem et al., 2022), which NeuroGAMLSS replaces by natural splines and fixed site effects.
- **Constant shape unless the diagnostics call for more.** Age-dependent shape adds parameters that are hard to estimate in sparse age ranges. Use `--shape-df` when Q statistics for skewness or kurtosis remain high, or when worm plots change shape across age groups.

## Principal components for NormBrainAGE

NormBrainAGE models the scores of the leading principal components of every model and region, 100 by default, instead of single voxels or vertices. Before the principal component analysis, every voxel or vertex is centered and divided by its standard deviation in the training sample, so that all of them enter with unit variance. Test data are standardized with the training means and standard deviations. `--no-standardize` uses the raw values, as earlier versions did.

- **Why.** The likelihood of brain age already weights the component scores by their uncertainty, through $`\sigma_j(a)`$ and the residual correlation $`\mathbf{R}`$. The voxels themselves, however, enter the analysis with their raw variance. Without standardization, the components follow the voxels with the largest variance, for example at tissue borders, whether or not this variance relates to age. Standardization changes which information the components keep, not how the likelihood weights it.
- **Scale.** With standardization, brain age does not depend on the scale of single voxels or vertices.
- **Mask.** Standardization gives near-empty voxels the same weight as all others, so it relies on the [mask](#voxels-and-vertices-that-are-modelled).

Brain age was compared with 10-fold cross-validation, with folds stratified by age, and on an independent sample: models trained on the lifespan sample were tested on 258 adults of NKI-Rockland, with 258 other adults as controls for the offset. The df were chosen for every setting by cross-validation. Mean absolute errors in years:

| Data | Test | Raw values | Standardized |
|---|---|---|---|
| GM 8 mm | lifespan, cross-validation | 5.19 | 5.07 |
| WM 8 mm | lifespan, cross-validation | 5.93 | 5.76 |
| GM 8 mm | NKI-Rockland, cross-validation | 4.28 | 3.96 |
| WM 8 mm | NKI-Rockland, cross-validation | 4.95 | 4.53 |
| GM 8 mm | NKI adults, independent | 5.17 | 5.00 |
| WM 8 mm | NKI adults, independent | 5.98 | 5.49 |
| GM 4 mm | lifespan, cross-validation | 5.10 | 5.03 |
| WM 4 mm | lifespan, cross-validation | 5.77 | 5.64 |
| GM 4 mm | NKI-Rockland, cross-validation | 4.16 | 3.92 |
| WM 4 mm | NKI-Rockland, cross-validation | 4.88 | 4.46 |
| GM 4 mm | NKI adults, independent | 5.10 | 4.82 |
| WM 4 mm | NKI adults, independent | 5.87 | 5.22 |

- **Volumes.** Standardization lowered the error in all 12 comparisons, by 0.07 to 0.65 years, most in white matter and in the data of NKI-Rockland. The coverage of the 95% intervals changed by at most one percentage point in cross-validation. On the independent sample, the error ratio, the standard deviation of the error divided by its standard error, changed from 1.17 to 1.23 in gray matter and from 1.23 to 1.18 in white matter at 8 mm. The correlation of BrainAGE with age changed by −0.10 to +0.06.
- **Surfaces.** In 10-fold cross-validation of NKI-Rockland, the results were mixed: standardization helped for sulc (8.67 to 7.81 years), fractal dimension (9.70 to 9.15) and area (11.04 to 10.92), hardly changed depth (10.71 to 10.68) and made thickness (5.49 to 5.68) and gyrification (9.08 to 9.23) worse.
- **Number of components.** In gray matter at 8 mm, 100 components were best or nearly best in cross-validation with both kinds of values. On the independent sample, 200 components were more accurate than 100, with raw values (4.86 instead of 5.17 years) and with standardization (4.79 instead of 5.00). The default stays at 100.

| Components | Lifespan, raw | Lifespan, standardized | NKI-Rockland, raw | NKI-Rockland, standardized | NKI adults, raw | NKI adults, standardized |
|---|---|---|---|---|---|---|
| 50 | 5.38 | 5.33 | 4.52 | 4.29 | 5.39 | 5.31 |
| 100 | 5.19 | 5.07 | 4.28 | 3.96 | 5.17 | 5.00 |
| 150 | 5.22 | 5.02 | 4.39 | 4.16 | 4.97 | 5.01 |
| 200 | 5.25 | 5.10 | 4.42 | 4.25 | 4.86 | 4.79 |

Other weights of the voxels were less useful in gray and white matter at 8 mm. Dividing by the residual standard deviation after removing age, sex and site gave errors similar to standardization. Weighting voxels by the strength of their age effect made brain age less accurate, for example 5.39 instead of 5.19 years in gray matter of the lifespan sample. In simulated data, in which the features with the largest variance carry the age signal, the raw values were better, so the advantage of standardization is a property of the image data. The other comparisons of brain age on this page, in [Evidence](#evidence) and [Boundary knots](#boundary-knots), used the raw values.

## Uncertainty and age bias of NormBrainAGE

The brain age is the maximum of the log-likelihood $`\ell(a)`$ of a subject's component scores on the age grid. An interval and a parametric bootstrap describe how far it can be trusted.

- **Likelihood-ratio interval.** The 95% interval holds the ages with $`\ell(\hat a) - \ell(a) \le \chi^2_{1;\,0.95} / 2 = 1.92`$, with the limits interpolated between grid points (`_lr_interval`). It follows the shape of the likelihood, so it is asymmetric where the age curves flatten on one side of the estimate, which a standard error cannot show. For a likelihood with several maxima, it spans the smallest to the largest age of the set (`ci_parts` counts its intervals), and `ci_open` marks intervals that reach an end of the grid, where the limit is not a bound. The accuracy tables report the share of subjects whose chronological age lies within the interval (`cover95`). The Laplace standard error $`(-\ell''(\hat a))^{-1/2}`$ is still written to the outputs.
- **Parametric bootstrap.** `--bias-replicates` asks what the estimate would do if the fitted models were exactly true. For every age $`a`$ of the grid, in steps of 2 years and for both sexes, it draws component scores of hypothetical subjects of that age from the fitted model, $`\mathbf{y}^* = \boldsymbol\mu(a) + \boldsymbol\sigma(a) \circ \mathbf{z}^*`$ with $`\mathbf{z}^* \sim \mathcal{N}(\mathbf{0}, \mathbf{R})`$ and the element-wise product $`\circ`$, and estimates their brain ages $`\hat a^*`$ as for a subject, on the same grid (`NDMBrainAge.bootstrap`). No real data enter. The mean of $`\hat a^* - a`$ is the bias $`b(a)`$ of the estimate at the true age $`a`$, the SD of $`\hat a^*`$ its actual standard error there, and the share of the intervals that contain $`a`$ their coverage (`NDM.bootstrap`). The draws are antithetic pairs $`(\mathbf{z}^*, -\mathbf{z}^*)`$, in which the errors that are linear in $`\mathbf{z}^*`$ cancel, so that 200 replicates give the bias with a Monte Carlo error of a few hundredths of a year where the data are informative; the SD and the coverage need about 1,000.
- **Bias at the chronological age.** $`b(a)`$ is a function of the true age of the brain, which is unknown for a real subject. For a subject whose brain is typical of its chronological age $`a_c`$, it is $`b(a_c)`$: the BrainAGE that the fitted models let expect for a healthy subject of that age and sex. It plays the role of the fitted trend of a trend correction, which is also a function of the chronological age, but it comes from the model instead of the BrainAGE of controls. Evaluating $`b`$ at the brain age $`\hat a`$ instead aims at the true age of every single brain, but $`\hat a`$ is noisy, and in simulations this raised the error (see below). `--bias-replicates` writes both for every subject, $`b(a_c)`$ as `BrainAGE_bias` (NaN without age) and $`b(\hat a)`$ as `PredictedAge_bias`.
- **Leakage.** $`b`$ is computed from the fitted training models alone, so no data and no age of a test subject enter its estimation, unlike a trend that is fitted to the subjects it corrects. Subtracting $`b(a_c)`$ does use the chronological age of the subject, as every trend correction and every adjustment for age does. For BrainAGE in a comparison of groups this is the intended adjustment. For the accuracy of the predicted age it is not: a predicted age corrected with the chronological age is no longer a function of the image alone, and its error and its correlation with age must not be reported as those of the prediction. $`b(\hat a)`$ uses the image alone and is the only one for subjects of unknown age.
- **Correction.** `--correction bias` subtracts $`b(a_c)`$ from the brain age of every subject of known age and then, with `--adjust`, the median of the remaining BrainAGE of the controls, per test site with several. It needs no controls, so it also applies without `--adjust` and in the cross-validation, where every fold uses the bias of its own models. It is off by default: it is not tested on real data and follows from the fitted models, so it is wrong where they are. The accuracy tables then show every model with and without it (`no bias corr.`), and `PredictedAge_nobias` holds the estimates without it. The regional brain ages are not corrected, because the bootstrap covers the whole-brain model only, and subjects of unknown age keep their estimate. `offset` and `site_offset` of the outputs are then the medians of the controls after the bias has been subtracted. $`b(\hat a)`$ is never subtracted.
- **Not the Fisher information.** The expected information about age $`I(a)`$ gives an asymptotic standard error $`I(a)^{-1/2}`$ along age at no cost, and an earlier version printed it. It is a local measure: with an age curve that is not monotone, the likelihood has a second maximum at the mirror age, and $`I(a)^{-1/2}`$ was 3.8 years in simulations with that version where the estimates had an SD of 6.7 years. The SD of the bootstrap replaces it. A first-order formula for the bias such as that of Cox and Snell (1968) fails in the same places.

The bootstrap treats the fitted models as the truth. It therefore shows the bias that comes from little age information, from the ends of the grid and from the linear curves beyond the boundary knots, but not the bias that comes from the estimation error of the models and from the principal component analysis.

### Age bias in simulated data

Whether BrainAGE depends on age for reasons of the method cannot be read from real data, in which the true brain age is unknown. [scripts/simulate_brainage.py](../scripts/simulate_brainage.py) therefore draws data at known ages, so that the true BrainAGE of every subject is 0, and runs them through the whole pipeline: mask, standardization, 100 principal components, choice of the df, normative models, residual correlation and maximum likelihood.

- **Data.** 3,000 voxels whose means follow three spatial patterns with different age trajectories. Subjects differ by 600 latent spatial factors with a power-law spectrum, whose size grows with age by 15%, by a sex effect and by white noise. The data are normal, as the method assumes, but the trajectories are not splines. In the "GM" world, the trajectories change at every age. In the "WM" world, the main trajectory is an inverted U with its maximum at 46 years, so that mid-adulthood carries little age information. The sizes of the effects give errors of 5 to 6 years with 1,000 training subjects, as in the real data.
- **Design.** Training samples of 300, 1,000 and 3,000 subjects aged 18 to 88 years with five age distributions: uniform, mostly young, mostly old, bimodal (young and old adults) and middle (55 ± 10 years). Every training sample was evaluated on an independent sample of 4,000 subjects with uniform ages, out of fold (10 folds) and in-sample, with five training samples per condition at 1,000 subjects and three at 300 and 3,000.
- **Comparison.** The replica of the GPR BrainAGE, uncorrected and with the linear trend correction, which was estimated in one half of the test sample and applied to the other. NormBrainAGE was evaluated without any correction, with the same trend correction, and with corrections that need no controls of the test sample.

**Slope.** Slope of BrainAGE on age in the independent test sample, in years per year, with 1,000 training subjects and uncorrected estimates. The standard errors over the training samples are 0.004 to 0.026:

| Training ages | GM, NormBrainAGE | GM, GPR | WM, NormBrainAGE | WM, GPR |
|---|---|---|---|---|
| uniform | −0.072 | −0.241 | −0.085 | −0.388 |
| young | −0.160 | −0.439 | −0.102 | −0.723 |
| old | −0.093 | −0.445 | −0.345 | −0.627 |
| bimodal | −0.048 | −0.190 | −0.063 | −0.315 |
| middle | −0.180 | −0.549 | −0.302 | −0.665 |

- **Not zero.** The slope of NormBrainAGE was negative in every condition: the brain ages of new subjects are shrunk toward the ages that the training sample covers well. It was 21% to 37% of the slope of the uncorrected GPR in GM and 14% to 55% in WM, so much smaller than that of a regression of age on the image, but not zero.
- **Training age distribution.** The slope depended on it. It was largest where the test ages reach beyond the ages that the training sample covers well (young, old, middle): there the age curves are linear beyond the boundary knots and estimated from few subjects. With young training subjects, the mean BrainAGE of the oldest decile of the test sample was −9.6 years in GM; with old training subjects, that of the youngest decile was +27 years in WM.

![Mean BrainAGE by age in the simulated test sample](figures/brainage_age_bias.png)

**In-sample, out of fold and new subjects.** Slope of the uncorrected NormBrainAGE with 1,000 training subjects:

| Training ages | GM, in-sample | GM, out of fold | GM, test | WM, in-sample | WM, out of fold | WM, test |
|---|---|---|---|---|---|---|
| uniform | −0.012 | −0.070 | −0.072 | −0.034 | −0.081 | −0.085 |
| young | −0.006 | −0.109 | −0.160 | −0.064 | −0.207 | −0.102 |
| old | −0.017 | −0.099 | −0.093 | +0.016 | −0.058 | −0.345 |
| bimodal | −0.011 | −0.054 | −0.048 | −0.028 | −0.060 | −0.063 |
| middle | −0.021 | −0.203 | −0.180 | −0.075 | −0.250 | −0.302 |

- **In-sample.** The training subjects themselves show almost no slope, and their error is 13% to 24% smaller than out of fold: 4.53 instead of 5.40 years in GM with uniform ages. The age bias is therefore invisible in the training fit and must be judged out of fold or in new subjects.
- **Out of fold.** The out-of-fold slope equals that of new subjects only if they have the age distribution of the training sample. For test ages outside it, the bias can be much larger than the out-of-fold slope suggests (WM, old: −0.058 out of fold, −0.345 in the test sample).

**Training size.** Slope in the test sample, uncorrected:

| Training ages | Subjects | GM, NormBrainAGE | GM, GPR | WM, NormBrainAGE | WM, GPR |
|---|---|---|---|---|---|
| uniform | 300 | −0.118 | −0.342 | −0.123 | −0.486 |
| uniform | 1,000 | −0.072 | −0.241 | −0.085 | −0.388 |
| uniform | 3,000 | −0.030 | −0.173 | −0.063 | −0.319 |
| young | 300 | −0.307 | −0.514 | −0.281 | −0.809 |
| young | 1,000 | −0.160 | −0.439 | −0.102 | −0.723 |
| young | 3,000 | −0.095 | −0.389 | −0.026 | −0.674 |

The slope of NormBrainAGE shrinks with the training size, in GM by about half for three times as many subjects, but not to zero: a part of it does not depend on the training size (see the sources below). A slope near 0 does not mean no age bias where the bias is not linear: in WM with 3,000 young training subjects, the slope was −0.026, but the mean BrainAGE of the age deciles ranged from −5.9 to +3.2 years.

**Sources of the bias: PCA, normative models and the estimate itself.** The principal axes, the normative models and the residual correlation are all estimated from the training sample. `--sources` evaluates every training sample on the test sample in variants that replace one of these estimates at a time, with the df of the pipeline in all of them and uniform training ages (five training samples with 300 and 1,000 subjects, three with 3,000; the large sample has 12,000 subjects). Slope in the test sample:

| Variant | Principal axes | Normative models and $`\mathbf{R}`$ | GM, 300 | GM, 1,000 | GM, 3,000 | WM, 300 | WM, 1,000 | WM, 3,000 |
|---|---|---|---|---|---|---|---|---|
| pipeline | training sample | its own scores, which took part in the PCA | −0.115 | −0.072 | −0.030 | −0.115 | −0.085 | −0.063 |
| new scores | training sample | as many new subjects | −0.125 | −0.049 | −0.022 | −0.288 | −0.111 | −0.068 |
| large axes | large sample | training sample | −0.120 | −0.054 | −0.023 | −0.286 | −0.119 | −0.075 |
| large models | training sample | large sample | −0.023 | −0.028 | −0.021 | −0.060 | −0.063 | −0.057 |
| both large | large sample | large sample | −0.024 | −0.031 | −0.022 | −0.057 | −0.064 | −0.057 |
| both large, 8 and 3 df | large sample | large sample | −0.028 | −0.036 | −0.029 | −0.059 | −0.065 | −0.058 |

The standard errors over the training samples are 0.001 to 0.019. The slope of the pipeline with 300 subjects differs slightly from the table above, which has three training samples instead of five.

- **The estimate itself.** With axes and models of 12,000 subjects, a slope of −0.02 to −0.04 remained in GM and of −0.06 in WM. Curves with 8 and 3 df did not reduce it, so stiff age curves are not its cause. It is the bias of the maximum likelihood estimate with limited age information and a bounded age grid: for such a model of GM, the parametric bootstrap gave a slope of −0.023 where the test sample showed −0.033 (a single check with one large sample and 1,000 replicates, not part of the script). This part does not shrink with the training size and is most of the slope with 3,000 training subjects.
- **Normative models.** Their estimation error (large axes against both large) added −0.10 in GM and −0.23 in WM with 300 subjects, −0.02 and −0.06 with 1,000, and 0.00 and −0.02 with 3,000. It is the largest source with small training samples.
- **Principal axes.** Their estimation error had no clear effect: axes of the training sample or of the large sample gave slopes within 0.01 of each other, and within 0.003 with the models of the large sample.
- **Scores that took part in the PCA.** The axes follow the noise of the training subjects, so the training scores are more dispersed than those of new subjects, whose z-scores had a variance of 0.75, 0.90 and 0.96 with 300, 1,000 and 3,000 training subjects instead of 1. Compared with models of scores of new subjects (new scores), the scores of the pipeline made the slope more negative by 0.02 in GM with 1,000 subjects and by 0.01 with 3,000, and less negative by 0.17 and 0.03 in WM with 300 and 1,000; in GM with 300 and in WM with 3,000 subjects they changed it by 0.01 or less. They are therefore a source of the bias in some settings and hide another one in others.

The scores of the PCA and the estimated residual correlation err in opposite directions, and the pipeline lives on their partial cancellation. With 300 and 1,000 training subjects:

| | Pipeline, 300 | New scores, 300 | Pipeline, 1,000 | New scores, 1,000 |
|---|---|---|---|---|
| Variance of the z-scores of new subjects | 0.75 | 1.05 | 0.90 | 1.01 |
| Mean total deviation | −1.8 | +3.3 | −0.8 | +0.8 |
| Mean BrainAGE, GM | −1.8 | +2.2 | −1.2 | +0.5 |
| Mean BrainAGE, WM | −2.2 | +3.8 | −1.2 | +1.0 |
| Coverage of the intervals, GM | 0.78 | 0.71 | 0.92 | 0.92 |
| Mean absolute error, GM | 6.13 | 7.13 | 5.37 | 5.44 |
| Mean absolute error, WM | 6.97 | 8.60 | 5.83 | 5.90 |

- **Offset.** New subjects look younger than they are, by 1.2 to 2.2 years, because their scores are less dispersed than the models expect and the standard deviations grow with age. This is a constant, which the controls of a test sample remove (`--correction offset`); a cross-validation shows it as the mean BrainAGE.
- **Residual correlation.** The inverse of a correlation matrix of 100 scores that is estimated from few subjects makes new subjects look too atypical (mean deviation +3.3 with 300 subjects), and the likelihood too narrow. The less dispersed scores of the pipeline offset this in part.
- **No remedy by cross-fitting.** Models of scores that did not take part in the PCA are therefore not better: with 300 training subjects, they raised the error by 1.0 to 1.6 years and lowered the coverage. A prototype that fitted the models to cross-fitted scores of the training sample itself behaved in the same way and is not part of the code.

**Number of components.** The pipeline with other numbers of components and without PCA (`--pca 0`: a normative model of every voxel with a low-rank residual correlation), with the df chosen for each, 1,000 training subjects:

| Components | GM slope | GM error | GM coverage | Variance of z | WM slope | WM error | WM coverage |
|---|---|---|---|---|---|---|---|
| 25 | −0.051 | 5.83 | 0.941 | 0.99 | −0.098 | 6.44 | 0.931 |
| 50 | −0.056 | 5.63 | 0.931 | 0.95 | −0.091 | 6.02 | 0.920 |
| 100 | −0.072 | 5.37 | 0.917 | 0.90 | −0.085 | 5.83 | 0.901 |
| 200 | −0.086 | 5.17 | 0.877 | 0.83 | −0.076 | 5.63 | 0.863 |
| no PCA | −0.082 | 6.57 | 0.217 | 1.03 | −0.140 | 6.89 | 0.208 |

- **Trade-off.** More components lowered the error and the coverage in both worlds. In GM they raised the age bias, from −0.051 to −0.086. In WM they lowered it, because more age information reduces the bias of the estimate itself, which dominates there.
- **Small samples.** With 300 training subjects, 200 components lowered the coverage to 0.60 to 0.64, from 0.75 to 0.78 with 100, and made the slope more negative (−0.14 instead of −0.12), although the error was slightly smaller.
- **Without PCA.** The voxel-wise variant had an age bias as large as that of 100 components with 300 training subjects in GM and a larger one in all other settings (GM: −0.118, −0.082 and −0.045; WM: −0.233, −0.140 and −0.111), a larger error and intervals that covered only about 20%. PCA is therefore not the origin of the age bias; it reduces it.
- **Real data.** On the independent real sample, 200 components were more accurate than 100 ([Principal components for NormBrainAGE](#principal-components-for-normbrainage)). The simulation suggests comparing the slope and the coverage as well before choosing more components.

**After a trend correction.** With the same linear trend correction for both methods, the slope is 0 by construction, and what remains is the bias that is not linear in age. Root mean square over the age deciles of the mean BrainAGE, and the mean absolute error, in years, with 1,000 training subjects:

| Training ages | GM bias, NormBrainAGE | GM bias, GPR | GM error, NormBrainAGE | GM error, GPR | WM bias, NormBrainAGE | WM bias, GPR | WM error, NormBrainAGE | WM error, GPR |
|---|---|---|---|---|---|---|---|---|
| uniform | 0.71 | 1.76 | 5.21 | 5.20 | 2.13 | 3.49 | 6.00 | 6.31 |
| young | 0.99 | 2.67 | 5.25 | 4.48 | 2.45 | 2.46 | 7.09 | 4.68 |
| old | 0.62 | 0.55 | 5.33 | 3.94 | 5.54 | 5.65 | 7.96 | 5.77 |
| bimodal | 0.40 | 1.80 | 5.33 | 5.52 | 2.16 | 4.88 | 6.02 | 7.30 |
| middle | 0.52 | 1.31 | 5.21 | 3.21 | 3.96 | 4.07 | 7.23 | 4.50 |

After the correction, the remaining age bias of NormBrainAGE was smaller than that of the GPR or about equal to it. Its error was similar with uniform and bimodal training ages and larger with the other three. The simulated data were not built to compare the accuracy of the two methods, which depends on how the age effects are spread over the components, so only the bias should be read from this table.

**Bias that the fitted model shows.** Mean BrainAGE by age decile of the test sample and the bias from the parametric bootstrap (200 replicates), with uniform training ages and 1,000 subjects:

| Age | 18–25 | 25–32 | 32–39 | 39–46 | 46–53 | 53–60 | 60–67 | 67–74 | 74–81 | 81–88 |
|---|---|---|---|---|---|---|---|---|---|---|
| GM, test sample | +0.0 | +1.2 | +0.7 | +0.2 | −0.6 | −1.4 | −2.8 | −3.2 | −3.4 | −2.3 |
| GM, bootstrap | −0.0 | +0.0 | +0.1 | +0.3 | +0.4 | +0.1 | −0.3 | −0.5 | −0.3 | −0.4 |
| GM, SD in the bootstrap | 4.0 | 4.2 | 4.7 | 5.6 | 6.6 | 7.0 | 7.1 | 6.9 | 6.3 | 5.6 |
| WM, test sample | +1.2 | +2.2 | +2.6 | +0.8 | −2.4 | −4.8 | −5.4 | −3.6 | −2.2 | −0.6 |
| WM, bootstrap | +0.5 | +1.5 | +2.4 | +1.2 | −1.2 | −3.0 | −2.8 | −1.0 | −0.3 | −0.0 |
| WM, SD in the bootstrap | 6.2 | 8.1 | 8.6 | 7.7 | 7.7 | 8.7 | 9.5 | 6.8 | 4.4 | 2.5 |

Where the trajectories are flat, the estimate itself is biased, and the bootstrap shows it: in WM it gives more than half of the bias around the maximum of the trajectory, and it follows its shape. In GM, where every age is informative, it gives only a small part of the observed bias with 1,000 training subjects.

**Corrections without controls.** A trend correction needs healthy controls of the test sample. Two functions of the chronological age $`a_c`$ are available without them, and neither adds noise to the single estimate, so they change its error only through the bias that they remove or add:

- **Bootstrap bias, $`b(a_c)`$.** The BrainAGE that the fitted models let expect for a subject typical of its age (see above). It holds only what the fitted model implies: the bias of the estimate itself.
- **Trend of the training sample.** The regression of the out-of-fold BrainAGE of the training subjects on age. It holds all sources of the bias, but only its linear part and only for the ages of the training sample.
- **Both.** The bootstrap bias and the linear trend that it leaves in the out-of-fold BrainAGE of the training sample.

Root mean square over the age deciles of the mean BrainAGE of the test sample after removing its mean, which the controls of a test sample would remove, and in parentheses the mean absolute error, in years, with 1,000 training subjects:

| World, training ages | Uncorrected | Bootstrap bias at $`a_c`$ | Trend of the training sample | Both | Bootstrap bias at $`\hat a`$ | Trend from test controls |
|---|---|---|---|---|---|---|
| GM, uniform | 1.60 (5.37) | 1.38 (5.34) | 0.71 (5.21) | 0.65 (5.22) | 1.39 (5.45) | 0.71 (5.21) |
| GM, young | 3.37 (6.20) | 2.85 (6.00) | 1.43 (5.31) | 1.02 (5.25) | 3.08 (6.22) | 0.99 (5.25) |
| GM, old | 1.96 (5.46) | 1.60 (5.40) | 0.63 (5.35) | 0.77 (5.41) | 1.60 (5.57) | 0.62 (5.33) |
| GM, bimodal | 1.04 (5.43) | 0.95 (5.44) | 0.42 (5.34) | 0.64 (5.39) | 0.89 (5.52) | 0.40 (5.33) |
| GM, middle | 3.66 (5.97) | 3.30 (5.85) | 0.70 (5.27) | 0.76 (5.30) | 3.37 (6.02) | 0.52 (5.21) |
| WM, uniform | 2.73 (5.83) | 1.20 (5.82) | 2.13 (6.04) | 0.83 (5.96) | 1.74 (6.35) | 2.13 (6.00) |
| WM, young | 3.18 (6.83) | 2.00 (6.78) | 3.25 (7.98) | 2.35 (7.68) | 2.42 (7.37) | 2.45 (7.09) |
| WM, old | 8.81 (8.47) | 8.03 (8.23) | 7.93 (8.11) | 7.10 (7.80) | 8.61 (8.60) | 5.54 (7.96) |
| WM, bimodal | 2.49 (5.82) | 1.25 (5.92) | 2.15 (5.92) | 1.18 (5.96) | 1.77 (6.42) | 2.16 (6.02) |
| WM, middle | 7.23 (7.71) | 6.59 (7.46) | 4.09 (7.59) | 4.26 (7.22) | 6.83 (7.85) | 3.96 (7.23) |

- **Bootstrap bias at the chronological age.** It reduced the age bias in every condition, by 9% to 18% in GM and by 37% to 56% in WM with uniform, young and bimodal training ages, where a large part of the bias is that of the estimate itself and is not linear in age: there it did better than a linear trend from controls of the test sample. The error changed by −0.25 to +0.10 years. With 3,000 training subjects of uniform ages, it left 0.45 of 0.71 years in GM and 0.45 of 2.29 years in WM.
- **At the brain age.** Reading the bootstrap bias at the brain age $`\hat a`$ instead left less of the bias in only one of ten conditions (GM, bimodal), left more of it in WM (1.74 instead of 1.20 years) and raised the error in every condition, by up to 0.6 years, because $`\hat a`$ is noisy and its error enters the correction.
- **Trend of the training sample.** It removed the age bias as well as a trend from test controls in GM with uniform, old and bimodal training ages. It failed where it must be extrapolated: with young training subjects in WM, it made the bias and the error larger.
- **Both.** Together they left the least of the three in five of ten conditions and were within 0.35 years of the best in the others. Compared with a trend from test controls, they left less in WM with uniform and bimodal training ages (0.83 instead of 2.13 years) and more with old and middle training ages.
- **Small samples.** With 300 training subjects, the estimation error of the models dominates, and the bootstrap bias removed almost nothing in GM (2.35 of 2.39 years), while the trend of the training sample left 0.40.

**True differences.** A correction must not remove a true difference in brain age. A second test sample was drawn 8 years above its chronological ages. Share of these 8 years that appears as a difference of the mean BrainAGE from test subjects of the same chronological ages, with 1,000 training subjects:

| Training ages | GM, NormBrainAGE | GM, GPR | WM, NormBrainAGE | WM, GPR |
|---|---|---|---|---|
| uniform | 0.95 | 0.78 | 0.97 | 0.62 |
| young | 0.82 | 0.55 | 0.93 | 0.26 |
| old | 0.92 | 0.57 | 0.56 | 0.36 |
| bimodal | 0.95 | 0.82 | 0.98 | 0.69 |
| middle | 0.84 | 0.47 | 0.69 | 0.34 |

- **Attenuation.** A method whose BrainAGE falls with age also shows true differences too small, by about the same factor: NormBrainAGE recovered 82% to 98% of a true difference, and 56% and 69% in WM with old and middle training ages; the GPR recovered 26% to 82%. This is the main practical difference between the two methods.
- **Additive corrections do not help.** All corrections above, and the trend correction, subtract a function of the chronological age. In a comparison of groups of the same ages, such a function cancels, so the recovered share is that of the uncorrected estimate, for the GPR as well. Reading the bootstrap bias at the brain age raised it by 0.00 to 0.04.

**Coverage of the 95% intervals** in the test sample, with 1,000 training subjects:

| Training ages | GM, likelihood ratio | GM, Laplace | WM, likelihood ratio | WM, Laplace |
|---|---|---|---|---|
| uniform | 0.917 | 0.902 | 0.901 | 0.830 |
| young | 0.862 | 0.853 | 0.874 | 0.751 |
| old | 0.893 | 0.866 | 0.830 | 0.819 |
| bimodal | 0.899 | 0.865 | 0.894 | 0.823 |
| middle | 0.871 | 0.852 | 0.805 | 0.728 |

The likelihood-ratio intervals covered the true age more often than $`\hat a \pm 1.96\,\mathrm{SE}`$ in every condition, most in WM. Both stay below 95%, because neither includes the estimation error of the models and the bias that follows from it: in the bootstrap from the fitted model, the likelihood-ratio intervals covered 91% to 97% away from the ends of the grid. With uniform training ages, the coverage rose from 0.82 (GM) and 0.77 (WM) with 300 training subjects to 0.94 and 0.93 with 3,000.

**Criterion of the df.** An earlier version could choose the df by the held-out log-likelihood of the component scores at chronological age, a proper scoring rule, instead of the error of the brain age, which in principle rewards shrinkage. In this simulation with that version, the two criteria chose settings with the same slope in eight of ten conditions with 1,000 training subjects; the log-likelihood gave a smaller age bias only with training ages in the middle (−0.151 instead of −0.180 in GM) and a larger error with 300 subjects (6.54 instead of 5.88 years). Stiff curves are also not a source of the age bias (sources above). The option was removed; the search still lists the slope of the held-out BrainAGE for every setting.

**Consequences.**

- **Claim.** NormBrainAGE has a much smaller age bias than a regression of age on the image without correction, and it attenuates true differences much less. It is not unbiased: a part of the slope remained with models of 12,000 subjects, and with training samples of realistic size the bias is larger and depends on the training age distribution.
- **Report.** The accuracy tables print the slope of BrainAGE on age next to its correlation with age. Judge it out of fold or in controls, never in the training fit.
- **Age range.** Use the estimates only for ages that the training sample covers well. `ci_open` and the note on test subjects outside the training age range mark the others.
- **Correction.** `--correction trend` removes the linear part with the controls. What then remains was smaller than or about equal to that of the GPR. Of the corrections without controls above, `--correction bias` applies the bootstrap bias at the chronological age (`ndm_model` of the simulation, followed by the offset of the controls). It is off by default until it is tested on real data: compare the slope and the decile means of the out-of-fold BrainAGE with and without it. The trend of the training sample is not part of `neurogamlss.py`.
- **Limits.** The simulated data are normal, come from one site and have an assumed spectrum of the variation between subjects, on which the size of the bias depends. The bootstrap bias follows from the fitted model and is wrong where the model is. Its size in real data must be read from out-of-fold estimates of real data.

The commands of the tables:

```bash
python scripts/simulate_brainage.py --sizes 1000 --reps 5 --out sim_n1000
python scripts/simulate_brainage.py --sizes 300 3000 --distributions uniform young --reps 3 --out sim_sizes
python scripts/simulate_brainage.py --sources --distributions uniform --sizes 300 1000 --reps 5 --out src
python scripts/simulate_brainage.py --sources --distributions uniform --sizes 3000 --reps 3 --components 100 --out src3000
```

## Warp for NormBrainAGE

NormBrainAGE models principal component scores with normal distributions. `--warp` can first transform every voxel $`x`$, standardized by its training mean and standard deviation, with a sinh-arcsinh warp (Jones and Pewsey, 2009),

```math
w = \sinh(\delta\, \mathrm{asinh}(x) - \varepsilon).
```

As in warped Bayesian linear regression (Fraza et al., 2021), $`\varepsilon`$ and $`\delta`$ are estimated jointly with a normal location-scale model of $`w`$, by maximizing the likelihood of $`x`$ including the Jacobian of the warp. Unlike SHASH, the warp does not depend on age. The same transformation therefore applies to all subjects before PCA, which SHASH cannot provide. The warped values are standardized like raw values before the PCA. In 10-fold cross-validation of gray matter at 8 mm, the warp made brain age less accurate than standardization alone: 5.17 instead of 5.07 years in the lifespan sample and 4.22 instead of 3.96 years in NKI-Rockland. It is therefore off by default. The z-maps use the warp only in one case: with `--pca 0 --family normal`, the voxel-wise normal model of brain age, including the warp, is shared with the z-maps.

## BrainLOSS

BrainLOSS, for Loss Of Substance beyond Senescence, is the tissue loss that the brain age does not explain (`--brainloss`). For every part $`p`$ of NormBrainAGE, the whole brain and, with `--parcellation`, each lobe, the mean $`\bar y_p`$ of its voxels or vertices, in the units of the data, follows a normal normative model as in [Model](#model),

```math
\bar y_p \sim \mathcal{N}(\mu_p(a, s, c, \mathbf{x}),\ \sigma_p^2(a, s, \mathbf{x})).
```

Its df are chosen by cross-validation of the held-out likelihood, as for the z-maps. BrainLOSS is minus the normal score at the subject's brain age $`\hat a`$ of the whole brain, at the reference site,

```math
\mathrm{BrainLOSS}_p = -\frac{\bar y_p - \mu_p(\hat a)}{\sigma_p(\hat a)} .
```

`BrainLOSS_age` is the same normal score at the chronological age $`a`$. It is the total tissue loss for the subject's age and is not defined for subjects without a valid age:

```math
\mathrm{BrainLOSS}^{\mathrm{age}}_p = -\frac{\bar y_p - \mu_p(a)}{\sigma_p(a)} .
```

With controls (`--adjust`), both are standardized to mean 0 and standard deviation 1 in the controls, unless `--correction none`. Positive values mean less tissue than expected at the brain age or at the chronological age.

- **Why at the brain age.** The two scores differ by the part of the deficit that the brain age explains. Before the standardization, and exactly for a linear $`\mu_p`$ with constant $`\sigma_p`$,

  ```math
  \mathrm{BrainLOSS}^{\mathrm{age}}_p = \mathrm{BrainLOSS}_p + b_p\,(\hat a - a), \qquad b_p = -\frac{\mu_p'}{\sigma_p} ,
  ```

  where $`b_p`$ is the normative decline of the mean per year in standard deviations. At chronological age, a tissue deficit therefore mixes an older-looking brain with loss of other kinds, and BrainLOSS_age overlaps with BrainAGE. At the brain age, the part that the aging pattern explains is removed, so BrainLOSS is nearly uncorrelated with BrainAGE. In a model that also contains BrainAGE, the two scores carry nearly the same information. On their own, BrainLOSS shows whether there is less tissue than expected for the brain age, and BrainLOSS_age whether there is less tissue than in people of the same age.
- **Why signed.** The non-aging deviation of NormBrainAGE is a Mahalanobis distance over all components. It counts atypicality in every direction, including more tissue than expected, so a loss that is specific to a disease is diluted. BrainLOSS measures one direction, less tissue.
- **Weights of the voxels.** The mean weights all voxels equally in the units of the data. In a voxel-wise version of the measure, the mean of the residuals separated pMCI from sMCI in gray matter (see below) at least as well as the mean of the z-scores (AUC 0.63 against 0.62) and better than a mean weighted by the inverse variance (0.60).

The evidence comes from ADNI, with CAT12 r1840 data of 835 subjects and models trained on the lifespan sample processed with the same version. 130 patients with mild cognitive impairment who converted to Alzheimer's disease within 36 months (pMCI) were compared with 128 who stayed stable (sMCI), and 128 patients with Alzheimer's disease with 112 stable controls, who also served as the controls of the test site. The groups follow the diagnoses at baseline and after 12, 24 and 36 months. Areas under the ROC curve at 8 mm, with 95% bootstrap intervals and the default correction:

| Measure | pMCI vs sMCI, GM | pMCI vs sMCI, WM | AD vs controls, GM | AD vs controls, WM |
|---|---|---|---|---|
| BrainAGE | 0.72 [0.66, 0.78] | 0.66 [0.59, 0.72] | 0.83 [0.78, 0.88] | 0.74 [0.68, 0.80] |
| Non-aging deviation | 0.50 [0.42, 0.57] | 0.49 [0.42, 0.57] | 0.58 [0.51, 0.66] | 0.61 [0.54, 0.68] |
| BrainLOSS, whole brain | 0.60 [0.53, 0.67] | 0.48 [0.41, 0.55] | 0.70 [0.63, 0.76] | 0.55 [0.48, 0.62] |
| BrainLOSS, temporal lobes | 0.66 [0.59, 0.72] | 0.52 [0.45, 0.59] | 0.81 [0.75, 0.86] | 0.64 [0.57, 0.71] |

- **Gray matter.** BrainLOSS separated the groups, most in the temporal lobes (the mean of the left and right lobe). In the patients with MCI, it was almost uncorrelated with BrainAGE: the Spearman correlation was −0.01 for the whole brain and 0.14 for the temporal lobes.
- **White matter.** BrainLOSS carried no information about conversion.
- **Added to BrainAGE.** In cross-validated logistic regression, BrainAGE of gray matter reached 0.716. With BrainLOSS of the whole brain, it reached 0.729, and with that of the temporal lobes 0.742. The bootstrap intervals of the gains, −0.018 to +0.044 and −0.012 to +0.064, include zero, so a larger sample has to confirm them.
- **Flexibility.** Cross-validation chose 3 df for $`\mu_p`$ in gray matter. With 2 df, which it rated almost equally, BrainLOSS of the whole brain reached 0.63.
- **Non-aging deviation.** It hardly separated pMCI from sMCI, also with the models adapted to the site (`--correction adapt`, 0.53), with raw or noise-weighted values before the PCA, or with fewer components.
- **BrainLOSS_age** was added after this comparison and has not been evaluated in these data.

## Relation to the gamlss R package

NeuroGAMLSS takes from gamlss and gamlss.dist the SHASHo2 and GG families, the RS algorithm, the autostep and the Q statistics and worm plots. It differs in four ways:

- **Vectorized fitting.** All voxels are fitted at once by batched linear algebra rather than one model at a time.
- **Smoothness.** By default, age enters through natural splines with degrees of freedom chosen per sample and boundary knots at the 5th and 95th percentiles. `--penalized` uses penalized splines with REML smoothing per voxel instead, similar to `pb()` in gamlss.
- **Newton steps.** The shape models use Newton steps on all coefficients with exact SHASH derivatives, rather than the RS or CG algorithms of gamlss.
- **Fewer features.** Random intercepts of the sites are available (`--site-random`). Other random effects, other families such as BCT or BCPE, and model selection by generalized AIC beyond the BIC choice of age-dependent shape are not implemented.

PCNtoolkit offers warped Bayesian linear regression (Fraza et al., 2021) and hierarchical Bayesian regression with a SHASH likelihood (de Boer et al., 2024). The latter found SHASH equal to or slightly better than warped regression for most measures.

## References

- Bethlehem, R.A.I., Seidlitz, J., White, S.R., et al., 2022. Brain charts for the human lifespan. Nature 604, 525–533.
- Cox, D.R., Snell, E.J., 1968. A general definition of residuals. Journal of the Royal Statistical Society, Series B 30, 248–275.
- de Boer, A.A.A., Bayer, J.M.M., Kia, S.M., et al., 2024. Non-Gaussian normative modelling with hierarchical Bayesian regression. Imaging Neuroscience 2, 1–36.
- Eilers, P.H.C., Marx, B.D., 1996. Flexible smoothing with B-splines and penalties. Statistical Science 11, 89–121.
- Fortin, J.-P., Cullen, N., Sheline, Y.I., et al., 2018. Harmonization of cortical thickness measurements across scanners and sites. NeuroImage 167, 104–120.
- Fraza, C.J., Dinga, R., Beckmann, C.F., Marquand, A.F., 2021. Warped Bayesian linear regression for normative modelling of big data. NeuroImage 245, 118715.
- Gardner, M., Shinohara, R.T., Bethlehem, R.A.I., et al., 2024. ComBatLS: a location- and scale-preserving method for multi-site image harmonization. bioRxiv.
- Harrell, F.E., 2015. Regression Modeling Strategies, 2nd ed. Springer, Cham.
- Hastie, T., Tibshirani, R., Friedman, J., 2009. The Elements of Statistical Learning, 2nd ed. Springer, New York.
- Johnson, W.E., Li, C., Rabinovic, A., 2007. Adjusting batch effects in microarray expression data using empirical Bayes methods. Biostatistics 8, 118–127.
- Jones, M.C., Pewsey, A., 2009. Sinh-arcsinh distributions. Biometrika 96, 761–780.
- Nocedal, J., Wright, S.J., 2006. Numerical Optimization, 2nd ed. Springer, New York.
- Rigby, R.A., Stasinopoulos, D.M., 2005. Generalized additive models for location, scale and shape. Journal of the Royal Statistical Society, Series C 54, 507–554.
- Rigby, R.A., Stasinopoulos, D.M., Heller, G.Z., De Bastiani, F., 2019. Distributions for Modeling Location, Scale, and Shape: Using GAMLSS in R. Chapman and Hall/CRC, Boca Raton.
- Royston, P., Wright, E.M., 2000. Goodness-of-fit statistics for age-specific reference intervals. Statistics in Medicine 19, 2943–2962.
- van Buuren, S., Fredriks, M., 2001. Worm plot: a simple diagnostic device for modelling growth reference curves. Statistics in Medicine 20, 1259–1277.
- Wood, S.N., Fasiolo, M., 2017. A generalized Fellner-Schall method for smoothing parameter optimization with application to Tweedie location, scale and shape models. Biometrics 73, 1071–1081.
