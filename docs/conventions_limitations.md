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

### Target transforms are declared, model-internal, and always inverted

`target_transform` selects a label transform from a closed catalogue, owned by the base
model: `"identity"` (labels used as they arrive) or `"log1p"` (labels compressed with
`log1p` for training). The key is required — there is no default, so a config cannot
silently train in a transformed space.

- **Labels only.** The transform applies to the training labels and to nothing else. Features,
  including the lagged targets, stay in raw space.
- **Always inverted.** The inverse (`expm1` for `log1p`) is applied to every prediction before
  the output check, so forecasts are raw counts (ADR-055: raw target space in and out). A
  log-space prediction below zero maps into `(-1, 0)` and is clipped to zero by the output
  check like any other negative.
- **The hurdle classifier is unaffected.** `log1p` is monotone and zero-preserving, so
  `P(y > 0)` and the positive-row selection are identical in either space, and the hurdle
  combination always operates on raw-space draws.
- **Negative labels fail the fit** under `log1p`, rather than producing silent NaNs.
- **The transform is baked into the artifact.** The transform pair is resolved when the model
  is constructed, so a loaded model applies its training transform without re-reading any
  config.

### One seed, one channel

The config's `rng_seed` reaches every estimator through its `random_state` parameter, and nowhere
else. Estimators that sample at prediction time (NGBoost, DRF, the distributional dummy) create a
fresh generator from their own `random_state` on each call. The model keeps one generator of its
own, used only for the distributional hurdle combination.

- **Why:** the same seed reproduces the same forecast, and `predict` does not depend on what ran
  before it. There is no seed argument on `predict` and no second seeding path.
- **Consequence:** every step and target model gets the same seed, so their prediction-time
  random numbers are the same. See the next entry.

### Draw order is declared, and per-cell marginals are all that is guaranteed

`draw_order` sets the position convention of the `pred_samples` draws, required on the
distributional variants: `"sorted"` emits each cell's draws ascending — zeros first, then the
non-zero draws — identically on every backend; `"randomized"` permutes each cell's draws
independently. Both are permutations within a cell: the per-cell distribution, and every per-cell
metric, are the same either way. `"randomized"` uses a generator derived from `rng_seed`, the
target, the origin and the step, separate from the modelling pseudorandomness: the same seed
reproduces the same order, no two cells, steps, origins or targets share a permutation, and the
declared order never changes which draws the hurdle combination keeps.

- **With `"sorted"`**, draw `j` is the `j`-th smallest draw in every cell, step, target and
  model — positional links are real and intended, and combining draws by index across models
  is quantile-matched.
- **With `"randomized"`**, draw `j` is an independent draw in every cell; pooling by index
  across cells or models samples the joint instead of aligning quantiles.
- **Why:** forecasts are evaluated and pooled per cell, where the ordering cannot change a
  result. The declared order exists for the consumers of the draws, not for the metrics.
- **Consequence:** neither mode makes draw `j` of one cell a forecast of draw `j` of another.
  Aggregate totals across months, targets or units need their own treatment in both modes.

### The config gate is the single source of truth

Configs are validated by the package's pydantic schemas before anything runs. Unknown estimator
names, mismatched hurdle stages, missing seeds and wrongly shaped `parameters` fail immediately.
Keys the schemas do not define are ignored, not rejected.

### Input data

Input arrives either as a viewser DataFrame or as a views-frames FeatureFrame from the
datafactory (a queryset descriptor with `data_format: "feature_frame"`). The manager turns both
into one FeatureFrame and then into a (month, unit, feature) DataArray, which is all the models
see.

- **DataFrame input is completed to the full grid.** Only units present in the last month of the
  panel are modelled, and unit-months absent from the input, such as those before a country
  existed, are added as missing values. FeatureFrame input already is a complete grid.
- **Feature gaps are filled with training-period medians, for both input formats.** Each
  feature's median over the training period only fills its missing values, so months after the
  training window never shape the fill. A feature with gaps but no observed value in the training
  period raises an error: the data selection needs adjusting.
- **Targets are never imputed.** A missing target stays missing and never becomes a label.
  Because targets also enter as lagged features, rows built on a unit-month without a target,
  such as those before a country existed, still drop out of training, although their other
  features are filled.
- **Memory:** a memory-mapped FeatureFrame stays mapped only if no feature has gaps; filling
  makes an in-memory copy.
- Targets reach the models as raw counts; the only transform ever applied is the declared
  `target_transform` (see the Conventions entry above), and it is inverted before output.

### Training data

- `fit` receives only the months up to the end of the training window.
- The step-`s` model pairs the target at month `t` with all features at month `t - s`, the targets
  among them, so each target also enters as its own lagged value. No other lags are built.
- Rows with a missing label or incomplete features are dropped (logged).
- **Fit guardrails:** every step must leave at least 10,000 complete training rows, and in the
  hurdles at least 1,000 positive rows. Otherwise the fit fails. The thresholds are set in the
  code, not in the config.

### Prediction input

- **The manager chooses the forecast origins; the model predicts from one origin at a time.**
  Step `s` from origin `o` lands at month `o + s`. Evaluation runs predict from one origin per
  rolling-origin sequence, starting at the end of the training window. Forecasting runs predict
  from the end of the training window only.
- **Features must match the training features,** in names and order. The estimators see plain
  arrays, so a mismatch would score the wrong columns. `predict` refuses it.
- **Every unit must have complete features at each forecast origin.** Feature gaps are filled
  before the models see the data, so a missing value there is a missing target, e.g. a unit that
  does not exist yet at the origin. `predict` fails and names the units, rather than dropping
  them or passing NaN to the estimator, which some estimators would silently predict from.

### Output format

Models return per-target xarray arrays, and the manager converts them to views-frames
PredictionFrames. DataFrame output is not supported. The number of evaluation sequences comes
from views-pipeline-core for the run's evaluation type, so the package supports the evaluation
types core implements: currently `"standard"` and `"live"`, both with 13 sequences.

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
- **Artifacts carry no input data.** Evaluating or forecasting with a saved model reads the
  current data cache. If the cache has been refreshed since training, the same artifact gives
  different predictions; if its features have changed, `predict` refuses it.
- **Datafactory gaps differ by source.** Some datafactory features fill gaps with zeros, which
  cannot be told apart from observed zeros, so the models treat them as observed. V-Dem features
  instead arrive with missing values, which the median imputation fills. They cover grid cells
  through a fixed, present-day crosswalk from country to cell. Cells without a V-Dem country
  (e.g. Western Sahara) are missing in every month, and cells of countries that V-Dem codes only
  later (e.g. South Sudan from 2011) are missing before then, although they belonged to another
  country.
