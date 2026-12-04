# Package Conventions

This page documents the main choices behind the views-skstepshifter modelling approach and implementation and the implications and limitations that come with them. How to configure and run models is described in the [README](../README.md); the estimators themselves are summarised in the [estimator overview](estimators.md).


## Modelling Strategy

### Realistic Predictions: Non-Negative Fatality Counts

- The package's predictions follow the constraints of the quantity they forecast: fatalities are counts, so they can be neither negative nor fractional. Every model therefore clips its predictions at zero and rounds them to whole numbers before returning them.
- Predictions are always raw counts. If a model transforms its target during training, for example with a logarithm, that transform is undone before returning the predictions (implements core ADR-055).

**Implications:**

- Rounding can cost some accuracy, because the values an estimator produces are not passed on exactly.
- Clipping only matters for estimators that can predict negative values even though they were trained on non-negative data. For those, all negative predictions become zero, which adds probability to zero that the estimator itself did not assign.

### Distributional Modelling

- Distributional models predict a full probability distribution for each case, not a single value.
- The package only includes estimators that estimate these distributions themselves, separately for every prediction. It does not fit generic distributions around point predictions in distributional models. The shape of the predicted distributions, and how they are estimated, differs between estimators.
- Every regressor returns its distribution as the same kind of sample: a fixed number of quantiles. How each estimator computes its quantiles still depends on the estimator.
- The quantile levels are the midpoints of equally sized probability slices, so e.g. with 500 draws they cover 0.1%, 0.3%, ..., 99.7%, 99.9%.

**Implications:**

- Because quantiles are computed differently, the estimators may represent their underlying distributions in slightly different ways. Since those distributions are estimates in the first place, this should rarely matter in practice.
- The midpoint levels leave out the outermost extremes of each distribution: the most extreme draw is the quantile closest to, but not at, either end.
- The draws of different predictions are constructed independently. Anyone who combines draws, for instance by adding them up across units or forecast steps, has to take into account how they were constructed and which model settings produced them.

### Hurdle Approach

- Hurdle models always use zero to split the data.
  - A classifier, trained on all data, estimates the probability that there are any fatalities at all.
  - A regressor, trained only on cases with fatalities, estimates how many there are, given that there are some. Its output is clipped to values of at least one.
- Point hurdle models multiply the classifier's probability by the regressor's prediction.
- Distributional hurdle models interpret the classifier's probability as the share of draws that are non-zero: a corresponding number of draws come from the regressor's distribution, and the remaining draws are set to zero.

**Implications:**

- The approach rests on the usual hurdle assumption that whether fatalities occur and how many occur can be modelled separately.
- Because the regressor never returns values below one, predictions of exactly one fatality may be overrepresented.
- The calibration of zeros depends entirely on the classifier, and the calibration of non-zero counts on the regressor, which also makes errors easier to attribute to one stage.
- The share of non-zero draws can only change in steps of one draw, so very low probabilities (at or below ${1}\div{2N_{draws}}$) are not reflected in the output at all.

### "Stepshifter" Approach

- Each monthly forecast step is predicted by its own model, i.e. an instance of the chosen estimator. The models for different steps are trained and used independently, and their predictions are concatenated afterwards, so a prediction for one step never feeds into the next.
  - Each step's model learns from features at one month and targets a fixed number of months later.
  - The same is done for each target separately.
- All steps and targets share the same hyperparameters.
- Models are fitted once, on the training period, and are not refitted on more recent data when they predict.

**Implications:**

- Because steps are independent, predictions can move more erratically from one month to the next, but a wrong trend in one step does not carry over into the following steps.
- Time dependencies have to come from the features, since the models themselves cannot account for them architecturally.
- A model for a given step can only learn from observations up to that many months before the end of the training data, so longer steps learn from less recent representations of the world.
- In calibration and validation runs, all forecast origins are predicted with the same fitted models, so later origins use models that were trained further in the past. Forecasting runs train on all available data, as long as the run includes training.

## Implementation / Pipeline

### Explicit Configurations

- Every setting a model uses has to be declared in its configuration; there are no package defaults to fall back on.
  - This does not apply to conditional configurations like `history_duration`, which is only required and used when `extended_conflict_features == True`.
- Configurations are checked before anything runs. The check covers which keys are present and, to some extent, their values: types, allowed options and combinations of settings that do not fit together (implements core ADR-009).
- Keys that the package does not define are ignored rather than rejected, because model configurations also contain settings for the rest of the platform.

**Implications:**

- Model behaviour cannot change silently because a default changed.
- Any package change that adds a required setting or changes it in an incompatible manner breaks all existing model configurations until they are updated.

### Randomness and Reproducibility

- Each model receives a single random seed from its configuration, which is shared across all its random components.
- Runs aim to be as reproducible as possible: the same model with the same settings, run on the same machine, should give the same results.

**Implications:**

- Repeated predictions from one and the same fitted model instance will differ if a model's random generator is used (currently only the case for `hurdle_strategy == "shares"`). Predictions from two separately fitted model instances, as is current practice for runs through views-models, will be the same.
- Runs on different machines or environments may not match exactly, for example when estimators run on GPUs.

### Data Preprocessing

- Input data is processed once, centrally, before the models are fitted.
- For DataFrame input (viewser), the set of units is fixed to those present in the last month of the training data (implements core ADR-064). FeatureFrame input is guaranteed to contain stable unit sets (datafactory ADR-024 for the grid, ADR-025 for country identity).
- The target at the forecast origin is always also used as a feature in line with the autoregressive characteristics of conflict.
- Features may not contain missing values: gaps are filled with the feature's median over the training period. This simple approach was chosen because the package has limited control over its input; e.g. most data from the datafactory arrives already filled and does not distinguish missing values from zeros (datafactory ADR-052).
- Training rows with a missing target are left out, and a missing target at a forecast origin raises an error and aborts the run.

**Implications:**

- The package does not check or correct errors in how the data was aggregated or processed upstream.
- Missingness is not modelled as such: once filled in, a missing value looks like any other.
- The package is not robust to countries vanishing from the dataset during the test period and will break if that ever happens.

### Model Artifacts

- Fitted models are saved as pickled objects. The saved artifacts do not contain the input data of the run; the names of the targets and the features the models were trained on are the only information on the data content stored in a model object.
- Model config is stored together with the pickled models and checked upon re-use to ensure the config matches the artifact in evaluation-only or forecasting-only runs.
- Final prediction sequences are sequentially stored using core's `origin_sink` rather than returned combined to reduce memory requirements. Predictions during pgm-level sweeps are temporarily stored on disk until evaluation for the same reason.

**Implications:**

- The only data-specific fit check is matching feature names. When an existing artifact is loaded (runs without `--train`), the package relies on the platform's own integrity checks of the queryset to ensure a match between input data and artifact. Nothing protects against updates to the database the queryset draws from, so earlier results cannot be reproduced once that data has changed.
- The config mismatch check only covers package-related config. Changes to views-platform settings such as steps, partitions or level may remain unnoticed.
- Updates to package dependencies may make stored artifacts unloadable.
- The workflow at the boundary to core depends on core's tooling.

## AI Disclaimer

- The package was developed together with AI coding agents.
- All decisions were made and all code reviewed by the package creator, and responsibility for the package remains with them.
  - Exception: the test suite is entirely AI-generated and has not been reviewed in depth by a person.
