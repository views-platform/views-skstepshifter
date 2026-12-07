![GitHub License](https://img.shields.io/github/license/views-platform/views-skstepshifter)
![GitHub branch check runs](https://img.shields.io/github/check-runs/views-platform/views-skstepshifter/main)
![GitHub Issues or Pull Requests](https://img.shields.io/github/issues/views-platform/views-skstepshifter)
![GitHub Release](https://img.shields.io/github/v/release/views-platform/views-skstepshifter)

<div style="width: 100%; max-width: 1500px; height: 400px; overflow: hidden; position: relative;">
  <img src="https://github.com/user-attachments/assets/1ec9e217-508d-4b10-a41a-08dface269c7" alt="VIEWS Twitter Header" style="position: absolute; top: -50px; width: 100%; height: auto;">
</div>


# **SK-Stepshifter**: Sk-Style Stepwise Forecasting — Point and Distributional, with or without a Hurdle 🔮

> **Part of the [VIEWS Platform](https://github.com/views-platform) ecosystem for large-scale conflict forecasting.**

---

## 📚 Table of Contents

1. [Overview](#overview)
2. [Role in the VIEWS Pipeline](#role-in-the-views-pipeline)
3. [Features](#features)
4. [Installation](#installation)
5. [Usage](#usage)
6. [Architecture](#architecture)
7. [Project Structure](#project-structure)
8. [Contributing](#contributing)
9. [License](#license)
10. [Acknowledgements](#acknowledgements)

---

## 🧠 Overview

SK-Stepshifter provides modelling for **stepwise forecasting** of regression problems, designed for algorithms with scikit-learn-style APIs. In a stepwise setup, you do not train one model for the whole forecast horizon — you train a separate model for each step ahead. The model for step `s` learns to predict a month from the situation as it was `s` months earlier.

Forecasts come in two kinds. **Point predictions** return a single expected value per location and month. **Distributional predictions** return a sample drawn from a predictive distribution, estimated using natively distributional models, representing a forecast with built-in uncertainty.

### References

views-skstepshifter builds partially on [views-stepshifter](https://github.com/views-platform/views-stepshifter). 

The modelling approach builds on:

Mittermaier, D., Bohne, T., Hofer, M. & Racek, D. (2025). Forests of UncertainT(r)ees: Using Tree-based Ensembles to Estimate Probability Distributions of Future Conflict. https://arxiv.org/abs/2512.06210.


---

## 🌍 Role in the VIEWS Pipeline

SK-Stepshifter provides **individual candidate models** for the VIEWS ensembles. It depends on [views-pipeline-core](https://github.com/views-platform/views-pipeline-core) for the pipeline plumbing — data fetching and caching, partitions, and the manager machinery it builds on. Models are specified as ordinary model directories in [views-models](https://github.com/views-platform/views-models) and run through its CLI. SK-Stepshifter models work both with viewser querysets or views-datafractory input as dataframe or [views-frames](https://github.com/views-platform) FeatureFrames, and emit their forecasts as views-frames PredictionFrames.

---

## ✨ Features

SK-Stepshifter models are structured around two independent choices — **with or without a hurdle**, and **with or without uncertainty**:

- **Hurdle models** split the forecast into two stages: a classifier estimates the probability that the target is above zero, and a regressor estimates the level given that it is. This suits the zero-inflated count targets in conflict forecasting.
- **Distributional models** emit `n_posterior_samples` draws per unit-month instead of a point value, representing a predictive distribution. The package only uses natively distributional models, which estimate row-wise distributions tailored to each individual prediction.

For details on how to configure a model and which options are available, see the [Usage](#usage) section below.

### Estimators

The underlying estimators in this package are interchangeable, depending on the task, with the following currently supported:

- **Point regression algorithms:** `SkXGBRegressor`, `SkLGBMRegressor`, `SkRandomForestRegressor`, `TabICLRegressor`, `TabPFNRegressor`
- **Distributional regression algorithms:** `NGBoostRegressor`, `RandomForestQuantileRegressor`, `DistributionalRandomForestRegressor` (requires R with the `drf` package), `TabICLQuantileRegressor` (TabICL's regressor, sampled through its quantile output), `TabPFNQuantileRegressor` (TabPFN's regressor, sampled the same way)
- **Classifiers (only used in hurdle models):** `SkXGBClassifier`, `SkLGBMClassifier`, `SkRandomForestClassifier`, `TabICLClassifier`, `TabPFNClassifier`

For a brief overview of each estimator, links to the respective API docs, and references, see the [estimator overview](docs/estimators.md).

The package also includes a **dummy version** for each algorithm category — feature-blind estimators that create simple predictions from the training data alone (the historical base rate, the historical distribution of values): `DummyRegressor`, `DummyDistributionalRegressor`, `DummyClassifier`. Their main purpose is fast end-to-end runs for debugging and development.

### Spatio-Temporal Relationships

Conflict patterns exhibit strong autocorrelation across space and time. Since the stepshifter logic does not natively account for distance in space and time across spatio-temporal units, accounting for these effects requires targeted feature engineering. While the package does not address this issue extensively, it includes utility functions and an option to create a basic set of features derived from fatality counts aimed at representing these relationships.

---

## ⚙️ Installation

- **Python 3.11 only**, matching the rest of the platform.
- The package must be installed in the environment that runs views-models — models import it at run time.

```bash
pip install "views-skstepshifter @ git+https://github.com/views-platform/views-skstepshifter.git"
```

Algorithm-specific constraints
- The distributional random forest backend additionally needs R with the `drf` package. To keep this an optional requirement, DRF tests are opt-in (`pytest -m drf`).
- The TabPFN weights are licensed for non-commercial use only, and the download requires authentication via a Prior Labs account (see the [estimator overview](docs/estimators.md#tabpfn)). The package conflicts with views-pipeline-core's `python-dotenv<0.19` pin (through `ingester3`); uv installs resolve it with this package's `override-dependencies`, pip installs need `python-dotenv>=1.2.2` installed over the pin.

The tabular foundation models' weights are pulled from HuggingFace automatically at first use.
---

## 🚀 Usage

SK-Stepshifter is configured through the standard views-models config scripts. This section lists the keys this package owns or constrains, followed by complete example configs for a point model and a distributional hurdle model.

### Package-specific Config Keys

**In `config_meta.py`:**

| Key | Meaning | Type / values |
|---|---|---|
| `algorithm` | Selects the model variant — see the tables below. This determines the model class. | string; one of the algorithm keys listed below |
| `regression_targets` | The target column(s) to forecast, e.g. `["lr_ged_sb"]`. | list[str]; column names in the selected data |
| `prediction_format` | output type | string; the package only supports `"prediction_frame"` |
| `model_clf`, `model_reg` | Hurdle variants only: The classifier and regressor stage algorithms (from the single-stage algorithm variants below). | strings; `model_clf` ∈ `SkXGBClassifier`/ `SkLGBMClassifier`/ `SkRandomForestClassifier`/ `TabICLClassifier`/ `TabPFNClassifier`/ (`DummyClassifier`); `model_reg` - same as `algorithm` in a non-hurdle model |

Which `algorithm` values route where:

| `algorithm` | Variant | Also requires |
|---|---|---|
| `SkXGBRegressor`, `SkLGBMRegressor`, `SkRandomForestRegressor`, `TabICLRegressor`, `TabPFNRegressor`, (`DummyRegressor`) | point, single-stage | — |
| `NGBoostRegressor`, `RandomForestQuantileRegressor`, `DistributionalRandomForestRegressor`, `TabICLQuantileRegressor`, `TabPFNQuantileRegressor`, (`DummyDistributionalRegressor`) | distributional, single-stage | `n_posterior_samples` |
| `SkStepshifterHurdleModel` | point hurdle | `model_clf`, `model_reg` |
| `SkDistributionalHurdleModel` | distributional hurdle | `model_clf`, `model_reg`, `hurdle_strategy`, `n_posterior_samples` |

**In `config_hyperparameters.py`:**

| Key | Meaning | Type / values |
|---|---|---|
| `rng_seed` | Shared random seed across all random components. | integer ≥ 0 |
| `parameters` | Estimator settings passed along as kwargs. | dict — flat estimator kwargs (single stage), or nested dict of shape `{"clf": {...}, "reg": {...}}` (hurdles) |
| `hurdle_strategy` | How the "hurdle" combination for distributional predictions is performed. | `"shares"` (`round(p · n_draws)` non-zero regression draws are randomly chosen for the final prediction, with the remainder filled with zeroes) or `"quantiles"` (the same number of draws, taken at evenly spaced quantile levels of the sorted regression draws instead of at random); distributional hurdle only |
| `n_posterior_samples` | Number of draws from the predictive distribution included per prediction. For hurdle models, this is also the number of non-zero draws from the regressor from which the subset included in the final prediction is drawn. | integer ≥ 1; distributional variants only |
| `draw_order` | Output consistency toggle across distributional algorithms - sorted vs. randomized draws. | str - `"sorted"` (each cell's draws ascending, zeros first) or `"randomized"` (shuffled per cell); distributional variants only |
| `target_transform` | Transform applied to the training labels, inverted on every prediction before the output check. Labels only; features stay raw. | str - `"identity"` or `"log1p"` |
| `train_months` | How many of the last training months provide labels, the same months for every step. May break at very low values due to a minimum training data gate (1,000 rows; 100 positives) in the data selection logic. | `"all"`, or an integer ≥ 1 |
| `extended_conflict_features` | Toggle to derive additional conflict features for each fatality count variable (neighborhood sums `<target>_buffer`, pgm only; conflict history features `<target>_peace_duration`, `<target>_violence_duration` and `<target>_past_frequency`). Created since the datafactory only carries the basic counts, while viewser includes several conflict dynamics features directly. | bool |
| `history_duration` | The number of months considered for the calculation of conflict history features; caps duration features and determines the reference for past frequency. Required if `extended_conflict_features` is True. | integer ≥ 1 |
| `skip_predictions_delivery` | Platform key, whether to skip writing prediction parquet files during evaluation. | bool, required due to `prediction_format = "prediction_frame"` |

Configs are validated before anything runs — unknown estimator names, mismatched hurdle stages (e.g. a distributional regressor in a point hurdle), missing seeds, or wrong `parameters` shapes fail immediately with a message naming the valid options.

### Example: point model

```python
# config_meta.py
meta_config = {
    'name': 'my_point_model',
    'algorithm': 'SkXGBRegressor',  # any point catalog name
    'regression_targets': ['lr_ged_sb'],
    'queryset': '...',
    'level': 'cm',
    'creator': '...',
    'prediction_format': 'prediction_frame',
    'rolling_origin_stride': 1,
}

# config_hyperparameters.py
hyperparameters = {
    'steps': [*range(1, 37)],
    'time_steps': 36,
    'rng_seed': 9999,
    'parameters': {'n_estimators': 100, 'max_depth': 4},
    'target_transform': 'identity',
    'train_months': 'all',
    'extended_conflict_features': False,
    'skip_predictions_delivery': True,
}
```

### Example: distributional hurdle model

```python
# config_meta.py
meta_config = {
    'name': 'my_dist_hurdle_model',
    'algorithm': 'SkDistributionalHurdleModel',
    'model_clf': 'SkRandomForestClassifier',
    'model_reg': 'NGBoostRegressor',
    'regression_targets': ['lr_ged_sb'],
    'queryset': '...',
    'level': 'cm',
    'creator': '...',
    'prediction_format': 'prediction_frame',
    'rolling_origin_stride': 1,
}

# config_hyperparameters.py
hyperparameters = {
    'steps': [*range(1, 37)],
    'time_steps': 36,
    'rng_seed': 9999,
    'parameters': {
        'clf': {'n_estimators': 100},
        'reg': {'n_estimators': 200, 'learning_rate': 0.01},
    },
    'hurdle_strategy': 'shares',
    'n_posterior_samples': 1000,
    'target_transform': 'identity',
    'train_months': 'all',
    'extended_conflict_features': True,
    'history_duration': 120,
    'skip_predictions_delivery': True,
}
```

### Running

From the model directory, with the usual views-models CLI, e.g.:

```bash
python main.py -t -e -sa    # train + evaluate on the calibration partition
python main.py -f -sa       # forecast
```

The full list of CLI arguments — run types, sweeps, saved-data flags, and the rest — is documented in the [views-models README](https://github.com/views-platform/views-models#running-a-single-model).

The package's own test suite runs with `pytest tests/` (the R-based backend tests are opt-in via `pytest -m drf`).

---

## 🏗 Architecture

**Manager.** `SkStepshifterManager`, adapted from the views-stepshifter package and inheriting from core is the package orchestrator. Package-specific roles are selecting the right model class from the config's `algorithm`, resolving hyperparameter sweep values, loading and standardizing input data depending on the input format including creating the optional extended conflict features, selecting prediction origins for the run, saving and loading model artifacts, and converting model outputs into PredictionFrames.

**Models.** A base class controls the basic workflow and signatures for all variants — algorithm selection and the fit/predict logic. A model predicts all steps from one forecast origin given by the manager. The other variants extend it:

- `SkStepshifterModel` — Base Class: Implements point regressor selection, step-based data filtering, fit/predict logic, and output standardization.
- `SkDistributionalStepshifterModel` — adds the distributional regressors and the draw-valued output logic.
- `SkStepshifterHurdleModel` — adds the classifier and the combined two-stage fit/predict.
- `SkDistributionalHurdleModel` — adds the sample-based hurdle combination, drawing on both of the above.

Models internally rely on xarray DataArrays for data selection to ensure better auditability.

**Distributional.** Adapters around the base algorithms that give every distributional regressor a consistent prediction API — each returns `(n_rows, n_posterior_samples)` draws regardless of how the underlying library is shaped. Also contains scikit-learn compatible wrappers enabling customizations, such as the use of non-compatible algorithm implementations and exposing additional parameters.

**Infrastructure.** Contains config validation plus utility functions such as the conversions between views-frames and pandas/xarray formats, the dummy algorithms, and the extended conflict feature generation.

Decisions and conventions in this package (e.g. integer outputs, hurdle split, seeding, ...) and their implications are collected in the [conventions](docs/conventions.md) doc.

---

## 🗂 Project Structure

```plaintext
views-skstepshifter/
├── README.md               # this file
├── LICENSE                 # MIT
├── docs/                   # estimator overview, conventions and limitations
├── pyproject.toml          # project metadata (PEP 621), built with uv_build
├── tests/                  # contract suite
└── src/views_skstepshifter/
    ├── distributional/     # compatibility and output standardization wrappers for distributional models
    ├── infrastructure/     # config validation, data conversion, baseline dummies
    ├── manager/            # the platform-facing manager
    └── models/             # the base class and the extending variants
```

---

## 🤝 Contributing

We welcome contributions to this project! Please follow the guidelines in the [VIEWS Documentation](https://github.com/views-platform/docs).

---

## 📜 License

This project is licensed under the MIT License — see the [LICENSE](/LICENSE) file.

---

## 💬 Acknowledgements

<p align="center">
  <img src="https://raw.githubusercontent.com/views-platform/docs/main/images/views_funders.png" alt="Views Funders" width="80%">
</p>

Special thanks to the **VIEWS MD&D Team** for their collaboration and support.
