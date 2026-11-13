"""Model contracts for the four stepshifter variants.

Intent-level tests per ADR-005's tiers: training-data selection,
rolling-origin geometry, draw semantics, hurdle combination identities,
seeding, persistence, and loud failures. Assertions target documented
behavior, never code shape; expectations are analytic (computable from
the training data), never snapshots.

Models receive a (month, unit, feature) DataArray built through the real
boundary converters (see ``conftest.to_da``); ``fit`` sees the training
window only, ``predict`` the full input. Outputs are xarray-native:
evaluation returns ``{target: [DataArray]}`` (one per rolling-origin
sequence), forecasting ``{target: DataArray}``. The point variants emit
``(month_id, level)`` arrays; the distributional variants carry a
``draws`` axis.

The 13-sequence count is platform-fixed: core's
``_resolve_evaluation_sequence_number`` returns 13 for the ``standard``
evaluation type (rolling_origin_stride 12 + current step).
"""

import pickle

import numpy as np
import pytest
import xarray as xr
from sklearn.exceptions import NotFittedError
from views_skstepshifter.models.distributional_hurdle_model import SkDistributionalHurdleModel
from views_skstepshifter.models.distributional_model import SkDistributionalStepshifterModel
from views_skstepshifter.models.stepshifter_hurdle_model import SkStepshifterHurdleModel
from views_skstepshifter.models.stepshifter_model import SkStepshifterModel

from .conftest import (
    LATE_UNIT,
    N_UNITS,
    STEPS,
    TARGET,
    TRAIN,
    VANISH_UNIT,
    make_config,
    make_panel,
    to_da,
    train_window,
)

VARIANT_CLASSES = {
    'point_single': SkStepshifterModel,
    'point_hurdle': SkStepshifterHurdleModel,
    'dist_single': SkDistributionalStepshifterModel,
    'dist_hurdle': SkDistributionalHurdleModel,
}


class FixedPointRegressor:
    def __init__(self, value):
        self.value = value

    def predict(self, X):
        return np.full(len(X), self.value)


class FixedDistributionalRegressor:
    def __init__(self, value):
        self.value = value

    def predict(self, X, sample_size):
        return np.full((len(X), sample_size), self.value)


class CertainClassifier:
    def predict_proba(self, X):
        return np.tile([0.0, 1.0], (len(X), 1))


def fit_model(variant, da, partitions, **overrides):
    model = VARIANT_CLASSES[variant](make_config(variant, **overrides), partitions)
    model.fit(train_window(da))
    return model


def expected_months(sequence_number):
    return sorted(TRAIN[1] + sequence_number + step for step in STEPS)


def replace_first_step_model(model, variant, value):
    reg = (
        FixedDistributionalRegressor(value)
        if variant.startswith('dist_')
        else FixedPointRegressor(value)
    )
    model._models_by_target[TARGET][STEPS[0]] = (
        (CertainClassifier(), reg) if variant.endswith('_hurdle') else reg
    )


def predict_first_step(model, da):
    X = da.sel(month_id=TRAIN[1])
    return model._predict_step(STEPS[0], TRAIN[1], TARGET, X)


def encoded_da(months, units, features):
    """A DataArray whose values encode their own position.

    value = feature code * 1_000_000 + month * 1_000 + unit, with feature
    codes 1, 2, ... in the order given; e.g. the second feature at month
    123 and unit 3 holds 2_123_003.
    """
    feature_codes = np.arange(1, len(features) + 1)
    codes = (
        feature_codes[None, None, :] * 1_000_000
        + months[:, None, None] * 1_000
        + units[None, :, None]
    )
    return xr.DataArray(
        codes.astype(float),
        dims=('month_id', 'country_id', 'feature'),
        coords={'month_id': months, 'country_id': units, 'feature': features},
    )


def test_training_rows_pair_labels_with_lagged_features(partitions):
    """GREEN: each label at month ``t`` is paired with the features of the
    same unit at ``t - step``, the lagged target among them; the first
    ``step`` months provide no labels; a missing label drops its row, and
    a missing feature drops the row whose features come from that cell."""
    months, units = np.arange(121, 127), np.array([1, 2, 3])
    features = ['feat1', 'feat2', TARGET]
    da = encoded_da(months, units, features)
    da.loc[{'month_id': 124, 'country_id': 2, 'feature': 'feat1'}] = np.nan
    da.loc[{'month_id': 125, 'country_id': 3, 'feature': TARGET}] = np.nan
    model = SkStepshifterModel(make_config('point_single'), partitions)
    model._time = 'month_id'  # set by fit

    step = 2
    X, y = model._prepare_X_y_step(da, step, TARGET, data_threshold=0)

    # (label month, unit) pairs expected to survive: months 123-126, minus the
    # missing label (125, 3), the row fed by the missing feature (126, 2), and
    # the row fed by the missing lagged target (127 is outside the panel)
    expected_rows = [
        (t, u) for t in months[step:] for u in units if (t, u) not in {(125, 3), (126, 2)}
    ]
    assert len(y) == len(expected_rows)
    for (t, u), x_row, label in zip(expected_rows, X, y, strict=True):
        assert label == 3_000_000 + t * 1_000 + u
        expected_x = [code * 1_000_000 + (t - step) * 1_000 + u for code in (1, 2, 3)]
        assert x_row.tolist() == expected_x


@pytest.mark.parametrize('variant', VARIANT_CLASSES)
def test_calibration_returns_thirteen_diagonal_sequences(variant, da, partitions):
    """GREEN: each evaluation sequence predicts one DataArray per target,
    with months ``train_end + sequence + step`` on the time axis and dims
    (month, unit), plus ``draws`` for the distributional variants;
    forecasting returns a single DataArray per target (the sequence-0
    diagonal)."""
    model = fit_model(variant, da, partitions)
    expected_dims = ('month_id', 'country_id')
    if variant.startswith('dist_'):
        expected_dims += ('draws',)
    sequences = model.predict(da, 'calibration')[TARGET]
    assert len(sequences) == 13
    for sequence_number, sequence in enumerate(sequences):
        assert sequence.dims == expected_dims
        assert sorted(sequence.coords['month_id'].values) == expected_months(sequence_number)
    forecast = model.predict(da, 'forecasting')[TARGET]
    assert sorted(forecast.coords['month_id'].values) == expected_months(0)


@pytest.mark.parametrize('variant', ['dist_single', 'dist_hurdle'])
def test_distributional_outputs_carry_pred_samples_draws(variant, da, partitions):
    """GREEN: distributional variants emit ``pred_samples`` draws per
    cell."""
    forecast = fit_model(variant, da, partitions).predict(da, 'forecasting')[TARGET]
    assert forecast.sizes['draws'] == make_config(variant)['pred_samples']


@pytest.mark.parametrize('variant', ['point_single', 'dist_single'])
def test_negative_count_predictions_are_clipped_by_the_model(variant, da, partitions):
    """RED: the single-stage variants own count support and clip negative
    final predictions before they reach the frame boundary. (Hurdle
    regressor output is raised to 1 instead — see
    ``test_hurdle_positive_stage_is_raised_to_one``.)"""
    model = fit_model(variant, da, partitions)
    replace_first_step_model(model, variant, -2.0)
    assert (predict_first_step(model, da).values == 0).all()


@pytest.mark.parametrize('variant', ['point_hurdle', 'dist_hurdle'])
@pytest.mark.parametrize('raw_value', [-2.0, 0.0, 0.4])
def test_hurdle_positive_stage_is_raised_to_one(variant, raw_value, da, partitions):
    """RED: the hurdle regressor models ``y | y > 0``, so its output is
    raised to 1 before the stages combine — negative, zero, and
    sub-unit values alike. With a certain classifier (p = 1) the
    combined output equals 1."""
    model = fit_model(variant, da, partitions)
    replace_first_step_model(model, variant, raw_value)
    assert (predict_first_step(model, da).values == 1).all()


@pytest.mark.parametrize('variant', ['point_hurdle', 'dist_hurdle'])
def test_hurdle_positive_stage_above_floor_is_only_rounded(variant, da, partitions):
    """GREEN: positive-stage values already above the floor pass through,
    rounded to the nearest integer — the floor never inflates valid output."""
    model = fit_model(variant, da, partitions)
    replace_first_step_model(model, variant, 3.4)
    assert (predict_first_step(model, da).values == 3).all()


@pytest.mark.parametrize('variant', VARIANT_CLASSES)
def test_nonfinite_count_predictions_fail_in_the_model(variant, da, partitions):
    """RED: NaN/Inf estimator output fails with target and step context
    instead of reaching PredictionFrame construction."""
    model = fit_model(variant, da, partitions)
    replace_first_step_model(model, variant, np.nan)
    with pytest.raises(ValueError, match=f"target '{TARGET}'.*step {STEPS[0]}"):
        predict_first_step(model, da)


@pytest.mark.parametrize('hurdle_strategy', ['probabilistic', 'shares'])
def test_distributional_hurdle_combination(hurdle_strategy, da, partitions):
    """GREEN: the distributional hurdle emits integer draws clipped to
    zero, with the configured strategy setting the zero structure —
    ``probabilistic`` zeroes each draw independently with probability
    ``p``, ``shares`` keeps exactly ``round(p * n_draws)`` non-zero
    draws per unit."""
    model = fit_model('dist_hurdle', da, partitions, hurdle_strategy=hurdle_strategy)
    forecast = model.predict(da, 'forecasting')[TARGET]
    values = forecast.values
    assert np.issubdtype(values.dtype, np.integer)
    assert (values >= 0).all()
    if hurdle_strategy == 'shares':
        for step in STEPS:
            _, y_step = model._prepare_X_y_step(train_window(da), step, TARGET)
            expected_nonzero = round((y_step > 0).mean() * forecast.sizes['draws'])
            step_values = forecast.sel(month_id=TRAIN[1] + step).values
            assert (np.count_nonzero(step_values, axis=-1) == expected_nonzero).all()
    else:
        assert (values == 0).any()


def test_point_hurdle_is_probability_times_positive_count(partitions):
    """GREEN: with feature-blind stages (prior classifier, mean
    regressor) the point hurdle's prediction is exactly
    ``rint(P(y > 0) * max(rint(mean(y | y > 0)), 1))`` per step. The
    regression stage is mapped onto the positive integers before the
    product, and the product onto the count support. The target is built
    so that rounding the stage first changes the result (P ≈ 0.43 and
    mean ≈ 1.4 give 0 rather than 1), so the order of the two roundings
    is pinned."""
    panel = make_panel()
    rng = np.random.default_rng(0)
    positive = rng.uniform(size=len(panel)) < 0.43
    panel[TARGET] = np.where(positive, rng.choice([1.0, 2.0], size=len(panel), p=[0.6, 0.4]), 0.0)
    da = to_da(panel)
    model = fit_model('point_hurdle', da, partitions)
    forecast = model.predict(da, 'forecasting')[TARGET]
    for step in STEPS:
        _, y_step = model._prepare_X_y_step(train_window(da), step, TARGET)
        p, mean = (y_step > 0).mean(), y_step[y_step > 0].mean()
        expected = np.rint(p * max(np.rint(mean), 1))
        assert expected != np.rint(p * mean)  # the case discriminates the rounding order
        assert np.array_equal(
            forecast.sel(month_id=TRAIN[1] + step).values, np.full(N_UNITS, expected)
        )


@pytest.mark.parametrize('variant', VARIANT_CLASSES)
def test_all_outputs_are_non_negative_integers(variant, da, partitions):
    """GREEN: every variant's output lies on the count support —
    non-negative integer values, for point predictions as well as
    draws (the package-wide contract in ``_enforce_count_format``)."""
    for sequence in fit_model(variant, da, partitions).predict(da, 'calibration')[TARGET]:
        values = sequence.values
        assert (values >= 0).all()
        assert np.array_equal(values, np.rint(values))


def test_count_support_rounds_point_values_half_to_even():
    """BEIGE: the output gate clips negatives to zero, then rounds to the
    nearest integer with ``np.rint`` (halves to even), the same rule as
    the distributional wrappers' ``.round(0)``."""
    raw = np.array([-1.2, 0.3, 0.5, 1.5, 2.5, 2.7])
    out = SkStepshifterModel._enforce_count_format(raw, target=TARGET, step=1)
    assert np.array_equal(out, [0.0, 0.0, 0.0, 2.0, 2.0, 3.0])


def test_same_seed_reproduces_identical_forecasts(da, partitions):
    """GREEN: identically-configured fresh instances produce identical
    forecasts — the seeded-rng contract (config-declared seed owns
    estimator pins and combination masks)."""
    a = fit_model('dist_hurdle', da, partitions)
    b = fit_model('dist_hurdle', da, partitions)
    fa = a.predict(da, 'forecasting')[TARGET].values
    fb = b.predict(da, 'forecasting')[TARGET].values
    assert np.array_equal(fa, fb)


def test_predict_time_rng_advances_on_one_instance(da, partitions):
    """BEIGE: the hurdle-combination rng is created once at construction
    and *advances* across predict calls on the same fitted instance —
    two forecasts from one instance differ in their mask draws. This is
    intended: reproducibility is per-configuration, not per-call. The
    empirical regressor's own bootstrap re-seeds per call, so the draw
    values are stable and only the mask differs."""
    model = fit_model('dist_hurdle', da, partitions)
    first = model.predict(da, 'forecasting')[TARGET].values
    second = model.predict(da, 'forecasting')[TARGET].values
    assert not np.array_equal(first, second)


def test_ngboost_forecasts_are_owned_by_rng_seed(da, partitions):
    """GREEN: a sampling backend (NGBoost) reproduces identical draws
    under the same ``rng_seed`` and different draws under a different
    one — the config-declared seed reaches the estimator's sampling
    through its ``random_state`` pin, never numpy's global state. Run as
    the hurdle positive stage: the default LogNormal cannot fit the
    zero-inflated single-stage target."""

    def forecast(seed, global_seed):
        np.random.seed(global_seed)
        model = fit_model(
            'dist_hurdle',
            da,
            partitions,
            model_reg='NGBoostRegressor',
            parameters={'clf': {}, 'reg': {'n_estimators': 5}},
            pred_samples=20,
            rng_seed=seed,
        )
        return model.predict(da, 'forecasting')[TARGET].values

    assert np.array_equal(forecast(42, global_seed=0), forecast(42, global_seed=99))
    assert not np.array_equal(forecast(42, global_seed=0), forecast(7, global_seed=0))


def test_pickle_roundtrip_reproduces_first_forecast(da, partitions):
    """GREEN: a pickled model reproduces the first forecast of a same-seed
    fresh instance — the persistence contract the manager's artifacts
    rely on. The model carries no input data, so the forecast is made
    from the input passed to predict."""
    a = fit_model('dist_hurdle', da, partitions)
    loaded = pickle.loads(pickle.dumps(a))
    b = fit_model('dist_hurdle', da, partitions)
    fb = b.predict(da, 'forecasting')[TARGET].values
    fl = loaded.predict(da, 'forecasting')[TARGET].values
    assert np.array_equal(fb, fl)


def test_predicted_units_are_last_month_units(partitions):
    """GREEN: only units present in the panel's last month are predicted —
    a unit that disappeared before the last month is dropped entirely."""
    da = to_da(make_panel(vanish_unit=True))
    forecast = fit_model('point_single', da, partitions).predict(da, 'forecasting')[TARGET]
    units = set(forecast.coords['country_id'].values)
    assert VANISH_UNIT not in units
    assert len(units) == N_UNITS - 1


def test_missing_features_at_an_origin_fail_loudly(partitions):
    """RED: a unit with missing features at a forecast origin, here because
    it does not exist yet, means the data preparation left a gap — predict
    fails and names the unit instead of dropping it or handing NaN to the
    estimator (some estimators would silently predict from it)."""
    da = to_da(make_panel(late_unit=True))
    model = fit_model('point_single', da, partitions)
    with pytest.raises(ValueError, match=rf'Origin {TRAIN[1]}: 1 units .*\[{LATE_UNIT}\]'):
        model.predict(da, 'forecasting')


def test_multi_target_outputs_carry_every_target(partitions):
    """GREEN: every declared target gets its own DataArray, per
    sequence for evaluation and per forecast."""
    panel = make_panel()
    panel['y2'] = np.where(panel['feat2'] > 0.0, 7.0, 0.0)
    da = to_da(panel, targets=[TARGET, 'y2'])
    model = fit_model('point_single', da, partitions, regression_targets=[TARGET, 'y2'])
    evaluation = model.predict(da, 'calibration')
    assert set(evaluation) == {TARGET, 'y2'}
    assert all(len(sequences) == 13 for sequences in evaluation.values())
    assert set(model.predict(da, 'forecasting')) == {TARGET, 'y2'}


def test_single_step_configuration(da, partitions):
    """BEIGE: a one-step configuration predicts exactly its declared
    horizon."""
    model = fit_model('point_single', da, partitions, steps=[2])
    forecast = model.predict(da, 'forecasting')[TARGET]
    assert sorted(forecast.coords['month_id'].values) == [TRAIN[1] + 2]


def test_hurdle_classifier_random_state_is_pinned(da, partitions):
    """GREEN: both hurdle stages are seeded from the config-declared
    rng_seed whenever the estimator accepts a random_state (the
    dummies accept none and pass through untouched — that capability
    check is itself tested in test_dummies)."""
    model = fit_model(
        'point_hurdle',
        da,
        partitions,
        model_clf='RandomForestClassifier',
        model_reg='RandomForestRegressor',
        parameters={'clf': {'n_estimators': 2}, 'reg': {'n_estimators': 2}},
    )
    clf, reg = model._models_by_target[TARGET][STEPS[0]]
    assert clf.get_params()['random_state'] == 42
    assert reg.get_params()['random_state'] == 42


def test_unfitted_predict_raises_not_fitted(da, partitions):
    """RED: predict before fit fails loudly with sklearn's
    NotFittedError."""
    model = SkStepshifterModel(make_config('point_single'), partitions)
    with pytest.raises(NotFittedError):
        model.predict(da, 'calibration')


@pytest.mark.parametrize('change', ['reordered', 'missing'])
def test_predict_rejects_features_that_differ_from_training(change, da, partitions):
    """RED: the estimators see plain arrays, so an input whose features
    differ from the training features in names or order would be scored
    against the wrong columns — predict refuses it instead."""
    model = fit_model('point_single', da, partitions)
    features = list(da['feature'].values)
    changed = features[::-1] if change == 'reordered' else features[1:]
    with pytest.raises(ValueError, match='differ from the features the model was fit on'):
        model.predict(da.sel(feature=changed), 'forecasting')


def test_nonstandard_eval_type_is_rejected(da, partitions):
    """RED: the evaluation path rejects anything but the standard
    evaluation type."""
    model = fit_model('point_single', da, partitions)
    with pytest.raises(ValueError, match='standard'):
        model.predict(da, 'calibration', eval_type='complete')


def test_too_few_training_rows_fail_loudly(partitions):
    """RED: a step whose training window leaves fewer complete rows than
    the fit guardrail requires fails loudly instead of fitting on a
    sliver of data."""
    da = to_da(make_panel(n_units=50))
    with pytest.raises(ValueError, match='fewer than .* training rows'):
        fit_model('point_single', da, partitions)


def test_too_few_positive_observations_fail_loudly(panel, partitions):
    """RED: a training window with too few positive targets leaves the
    hurdle's positive stage without data to fit on — the fit fails
    loudly instead of silently."""
    da = to_da(panel.assign(**{TARGET: 0.0}))
    with pytest.raises(ValueError, match='Fewer than .* positive training observations'):
        fit_model('point_hurdle', da, partitions)
