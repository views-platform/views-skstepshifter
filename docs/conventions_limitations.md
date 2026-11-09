# Conventions and Limitations

The behaviour this package commits to, and the known limits it accepts, in one place. Each
entry states the current rule, why it holds, and what follows from it. This is not a decision
log: entries are edited in place when the package changes, and there is no history, status
or alternatives section. Git has the history.

---

## Conventions

### Outputs are integer counts

Every forecast — point values, the point hurdle's product, and distributional draws — passes one
output check: non-finite values raise an error, negatives are clipped to zero, and values are
rounded to the nearest integer (`np.rint`, so halves round to even).

- **Why:** the targets are fatality counts, and a fractional count has no meaning. Forecasts are
  also not accurate enough for a difference like 0.3 to carry information.
- **Consequence:** point predictions are integers, not expected values. A point forecast of 0
  can stand for an underlying estimate anywhere below 0.5.

### Hurdles split at zero

Hurdle models split the target at zero, and the split is fixed. The classifier is fit on
`y > 0` and estimates `p = P(y > 0)`. The regressor is fit on the positive rows only and models
the level given that the target is positive.

- **The classifier owns the zeros.** The regression stage's output is held to positive integers:
  rounded, then raised to at least 1, for every regressor. A zero from the regressor would count
  zeros twice.
- **Point hurdle:** the forecast is `rint(p · max(rint(ŷ), 1))`. The regression stage is rounded
  before the product, and the product is rounded again by the output check.
- **Distributional hurdle:** `hurdle_strategy` decides how `p` is applied to the regression draws.
  `"probabilistic"` keeps each draw with probability `p`. `"shares"` keeps exactly
  `round(p · n_draws)` draws, chosen at random, and fills the rest with zeros.

### One seed, one channel

The config's `rng_seed` reaches every estimator through its `random_state` parameter, and nowhere
else. Estimators that sample at prediction time (NGBoost, DRF, the distributional dummy) create a
fresh generator from their own `random_state` on each call. The model keeps one generator of its
own, used only for the distributional hurdle combination.

- **Why:** the same seed reproduces the same forecast, and `predict` does not depend on what ran
  before it. There is no seed argument on `predict` and no second seeding path.
- **Consequence:** every step and target model gets the same seed, so their prediction-time
  random numbers are the same. See the next entry.

### Draws are per-cell samples, not scenarios

The `pred_samples` draws for a unit-month form a sample from that cell's predictive distribution.
The position of a draw in the sample array has no meaning across cells. Draw `j` for one month
is not linked to draw `j` for another month, target or unit in any way you can rely on:

- **Quantile-grid backends** (`RandomForestQuantileRegressor`, `TabICLQuantileRegressor`) return
  quantiles at the midpoints of `pred_samples` equal-probability bins, in ascending order. Draw
  `j` is the same quantile in every cell.
- **Sampling backends** (NGBoost, DRF, the distributional dummy) reuse the same random numbers
  across step and target models, because they share a seed. With NGBoost, draw `j` sits at nearly
  the same percentile of its distribution at every step and for every target. DRF and the dummy
  have a weaker positional link of the same kind.
- **The `"shares"` hurdle strategy** puts its zeros first in the array.

- **Why this is accepted:** forecasts are evaluated and pooled per cell, where these links have
  no effect. Each cell's marginal distribution is correct.
- **Consequence:** do not combine draws by index across cells. Summing draw `j` over months, for
  example, gives a total whose spread is far too wide. Aggregates across months, targets or units
  need their own treatment.

### The config gate is the single source of truth

Configs are validated by the package's pydantic schemas before anything runs. Unknown estimator
names, mismatched hurdle stages, missing seeds and wrongly shaped `parameters` fail immediately.
Keys the schemas do not define are ignored, not rejected.

### Data preparation

- Only units present in the last month of the panel are modelled. Months where such a unit is
  missing are filled with zeros.
- Missing feature values are median-imputed over the whole panel passed to `fit`, which includes
  the months after the training window.
- The step-`s` model pairs the target at month `t` with the features at month `t - s`. No other
  lags are built.
- Targets are not transformed: the models see raw counts and return raw counts.

### Output format

Models return per-target xarray arrays, and the manager converts them to views-frames
PredictionFrames. DataFrame output is not supported. Evaluation supports only the `"standard"`
evaluation type.

---

## Limitations

- **Python 3.11 only.** views-pipeline-core 3.x requires viewser, which pins pandas below 2, and
  pandas 1.5.3 ships wheels only up to Python 3.11.
- **Single-stage NGBoost and zeros.** The default `dist="LogNormal"` cannot fit a target that
  contains zeros, which is most conflict targets. Use NGBoost as the regression stage of a
  distributional hurdle, where it only sees positive rows, or choose a distribution that allows
  zeros.
- **DRF requires R** with the `drf` package, called through `rpy2`. In-process R can crash the
  Python interpreter. Its fit has been seen to fail on very small panels, so the DRF tests are
  opt-in (`pytest -m drf`).
- **TabICL downloads its checkpoint** from Hugging Face on first use and caches it. The
  checkpoint is chosen by the installed tabicl version, so a tabicl upgrade can change forecasts
  under the same seed. TabICL also brings in PyTorch.
