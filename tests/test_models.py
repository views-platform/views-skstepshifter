"""Model contracts for the four stepshifter variants.

Intent-level tests per ADR-005's tiers: rolling-origin geometry, draw
semantics, hurdle combination identities, seeding, persistence, and
loud failures. Assertions target documented behavior, never code
shape; expectations are analytic (computable from the training panel),
never snapshots.

Outputs are xarray-native: evaluation returns ``{target: [DataArray]}``
(one per rolling-origin sequence), forecasting ``{target: DataArray}``.
The point variants emit ``(month_id, level)`` scalars; the
distributional variants carry a ``draws`` axis. The sample-axis
insertion and PredictionFrame construction are the manager's
views-frames boundary (see test_manager.py / test_frames.py).

The 13-sequence count is platform-fixed: core's
``_resolve_evaluation_sequence_number`` returns 13 for the ``standard``
evaluation type (rolling_origin_stride 12 + current step).
"""

import pickle

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError
from views_skstepshifter.models.distributional_hurdle_model import SkDistributionalHurdleModel
from views_skstepshifter.models.distributional_model import SkDistributionalStepshifterModel
from views_skstepshifter.models.stepshifter_hurdle_model import SkStepshifterHurdleModel
from views_skstepshifter.models.stepshifter_model import SkStepshifterModel

from .conftest import STEPS, TARGET, TRAIN, make_config, make_panel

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


def fit_model(variant, panel, partitions, **overrides):
    model = VARIANT_CLASSES[variant](make_config(variant, **overrides), partitions)
    model.fit(panel)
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


def predict_first_step(model):
    X = model._df_processed.xs(TRAIN[1], level=model._time, drop_level=False)[
        model._independent_variables
    ]
    return model._predict_step(STEPS[0], TRAIN[1], TARGET, X)


@pytest.mark.parametrize('variant', VARIANT_CLASSES)
def test_calibration_returns_thirteen_diagonal_sequences(variant, panel, partitions):
    """GREEN: each evaluation sequence predicts one DataArray per target,
    with months ``train_end + sequence + step`` on the time axis;
    forecasting returns a single DataArray per target (the sequence-0
    diagonal)."""
    model = fit_model(variant, panel, partitions)
    sequences = model.predict('calibration')[TARGET]
    assert len(sequences) == 13
    for sequence_number, da in enumerate(sequences):
        assert sorted(da.coords['month_id'].values) == expected_months(sequence_number)
    forecast = model.predict('forecasting')[TARGET]
    assert sorted(forecast.coords['month_id'].values) == expected_months(0)


@pytest.mark.parametrize('variant', ['point_single', 'point_hurdle'])
def test_point_predictions_are_scalar_arrays(variant, panel, partitions):
    """GREEN: point variants emit ``(month_id, level)`` arrays — one
    scalar per (month, unit) cell; no draws axis is manufactured here
    (the views-frames boundary inserts the sample axis)."""
    forecast = fit_model(variant, panel, partitions).predict('forecasting')[TARGET]
    assert forecast.dims == ('month_id', 'country_id')
    assert np.issubdtype(forecast.values.dtype, np.number)


@pytest.mark.parametrize('variant', ['dist_single', 'dist_hurdle'])
def test_distributional_outputs_carry_draw_axis(variant, panel, partitions):
    """GREEN: distributional variants emit a ``draws`` axis of
    ``pred_samples`` per cell.

    Int-and-clipped is the *hurdle combination's* contract; the
    single-stage draws are numeric values from the estimator (bootstrap
    values, rounded quantiles), so only axis size and numeric-ness are
    asserted here."""
    config = make_config(variant)
    forecast = fit_model(variant, panel, partitions).predict('forecasting')[TARGET]
    assert forecast.dims == ('month_id', 'country_id', 'draws')
    assert forecast.sizes['draws'] == config['pred_samples']
    assert np.issubdtype(forecast.values.dtype, np.number)


@pytest.mark.parametrize('variant', ['point_single', 'dist_single'])
def test_negative_count_predictions_are_clipped_by_the_model(variant, panel, partitions):
    """RED: the single-stage variants own count support and clip negative
    final predictions before they reach the frame boundary. (Hurdle
    regressor output is raised to 1 instead — see
    ``test_hurdle_positive_stage_is_raised_to_one``.)"""
    model = fit_model(variant, panel, partitions)
    replace_first_step_model(model, variant, -2.0)
    assert (predict_first_step(model).values == 0).all()


@pytest.mark.parametrize('variant', ['point_hurdle', 'dist_hurdle'])
@pytest.mark.parametrize('raw_value', [-2.0, 0.0, 0.4])
def test_hurdle_positive_stage_is_raised_to_one(variant, raw_value, panel, partitions):
    """RED: the hurdle regressor models ``y | y > 0``, so its output is
    raised to 1 before the stages combine — negative, zero, and
    sub-unit values alike. With a certain classifier (p = 1) the
    combined output equals 1."""
    model = fit_model(variant, panel, partitions)
    replace_first_step_model(model, variant, raw_value)
    assert (predict_first_step(model).values == 1).all()


@pytest.mark.parametrize('variant', ['point_hurdle', 'dist_hurdle'])
def test_hurdle_positive_stage_above_floor_is_only_rounded(variant, panel, partitions):
    """GREEN: positive-stage values already above the floor pass through,
    rounded to the nearest integer — the floor never inflates valid output."""
    model = fit_model(variant, panel, partitions)
    replace_first_step_model(model, variant, 3.4)
    assert (predict_first_step(model).values == 3).all()


@pytest.mark.parametrize('variant', VARIANT_CLASSES)
def test_nonfinite_count_predictions_fail_in_the_model(variant, panel, partitions):
    """RED: NaN/Inf estimator output fails with target and step context
    instead of reaching PredictionFrame construction."""
    model = fit_model(variant, panel, partitions)
    replace_first_step_model(model, variant, np.nan)
    with pytest.raises(ValueError, match=f"target '{TARGET}'.*step {STEPS[0]}"):
        predict_first_step(model)


@pytest.mark.parametrize('hurdle_strategy', ['probabilistic', 'shares'])
def test_distributional_hurdle_combination(hurdle_strategy, panel, partitions):
    """GREEN: the distributional hurdle emits integer draws clipped to
    zero, with the configured strategy setting the zero structure —
    ``probabilistic`` zeroes each draw independently with probability
    ``p``, ``shares`` keeps exactly ``round(p * n_draws)`` non-zero
    draws per unit."""
    model = fit_model('dist_hurdle', panel, partitions, hurdle_strategy=hurdle_strategy)
    forecast = model.predict('forecasting')[TARGET]
    values = forecast.values
    assert np.issubdtype(values.dtype, np.integer)
    assert (values >= 0).all()
    if hurdle_strategy == 'shares':
        _, y_step = model._prepare_X_y_step(STEPS[0], TARGET)
        p = (y_step > 0).mean()
        expected_nonzero = round(p * forecast.sizes['draws'])
        assert (np.count_nonzero(values, axis=2) == expected_nonzero).all()
    else:
        assert (values == 0).any()


@pytest.mark.parametrize('seed', [5, 18])
def test_point_hurdle_is_probability_times_positive_count(seed, partitions):
    """GREEN: with feature-blind stages (prior classifier, mean
    regressor) the point hurdle's prediction is exactly
    ``rint(P(y > 0) * max(rint(mean(y | y > 0)), 1))`` per step. The
    regression stage is mapped onto the positive integers before the
    product, and the product onto the count support. Seed 18 is a panel
    where rounding the stage first changes the result (1 vs 2), so the
    order of the two roundings is pinned."""
    model = fit_model('point_hurdle', make_panel(seed=seed), partitions)
    forecast = model.predict('forecasting')[TARGET]
    for step in STEPS:
        _, y_step = model._prepare_X_y_step(step, TARGET)
        positive_count = max(np.rint(y_step[y_step > 0].mean()), 1)
        expected = np.rint((y_step > 0).mean() * positive_count)
        assert np.array_equal(forecast.sel(month_id=TRAIN[1] + step).values, np.full(3, expected))


@pytest.mark.parametrize('variant', VARIANT_CLASSES)
def test_all_outputs_are_non_negative_integers(variant, panel, partitions):
    """GREEN: every variant's output lies on the count support —
    non-negative integer values, for point predictions as well as
    draws (the package-wide contract in ``_enforce_count_format``)."""
    for da in fit_model(variant, panel, partitions).predict('calibration')[TARGET]:
        values = da.values
        assert (values >= 0).all()
        assert np.array_equal(values, np.rint(values))


def test_count_support_rounds_point_values_half_to_even():
    """BEIGE: the output gate clips negatives to zero, then rounds to the
    nearest integer with ``np.rint`` (halves to even), the same rule as
    the distributional wrappers' ``.round(0)``."""
    raw = np.array([-1.2, 0.3, 0.5, 1.5, 2.5, 2.7])
    out = SkStepshifterModel._enforce_count_format(raw, target=TARGET, step=1)
    assert np.array_equal(out, [0.0, 0.0, 0.0, 2.0, 2.0, 3.0])


def test_same_seed_reproduces_identical_forecasts(panel, partitions):
    """GREEN: identically-configured fresh instances produce identical
    forecasts — the seeded-rng contract (config-declared seed owns
    estimator pins and combination masks)."""
    a = fit_model('dist_hurdle', panel, partitions)
    b = fit_model('dist_hurdle', panel, partitions)
    fa = a.predict('forecasting')[TARGET].values
    fb = b.predict('forecasting')[TARGET].values
    assert np.array_equal(fa, fb)


def test_predict_time_rng_advances_on_one_instance(panel, partitions):
    """BEIGE: the hurdle-combination rng is created once at construction
    and *advances* across predict calls on the same fitted instance —
    two forecasts from one instance differ in their mask draws. This is
    intended: reproducibility is per-configuration, not per-call. The
    empirical regressor's own bootstrap re-seeds per call, so the draw
    values are stable and only the mask differs."""
    model = fit_model('dist_hurdle', panel, partitions)
    first = model.predict('forecasting')[TARGET].values
    second = model.predict('forecasting')[TARGET].values
    assert not np.array_equal(first, second)


def test_ngboost_forecasts_are_owned_by_rng_seed(panel, partitions):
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
            panel,
            partitions,
            model_reg='NGBoostRegressor',
            parameters={'clf': {}, 'reg': {'n_estimators': 5}},
            pred_samples=20,
            rng_seed=seed,
        )
        return model.predict('forecasting')[TARGET].values

    assert np.array_equal(forecast(42, global_seed=0), forecast(42, global_seed=99))
    assert not np.array_equal(forecast(42, global_seed=0), forecast(7, global_seed=0))


def test_save_load_roundtrip_reproduces_first_forecast(panel, partitions, tmp_path):
    """GREEN: a pickled artifact reproduces the first forecast of a
    same-seed fresh instance — the persistence contract the manager's
    evaluate/forecast paths rely on."""
    a = fit_model('dist_hurdle', panel, partitions)
    path = tmp_path / 'model.pkl'
    a.save(path)
    b = fit_model('dist_hurdle', panel, partitions)
    with open(path, 'rb') as f:
        loaded = pickle.load(f)
    fb = b.predict('forecasting')[TARGET].values
    fl = loaded.predict('forecasting')[TARGET].values
    assert np.array_equal(fb, fl)


def test_save_failure_is_logged_and_raised(panel, partitions, tmp_path):
    """RED: artifact persistence failures stop training immediately;
    they are logged for diagnosis but never swallowed."""
    model = fit_model('point_single', panel, partitions)
    with pytest.raises(FileNotFoundError):
        model.save(tmp_path / 'no_such_dir' / 'model.pkl')


def test_predicted_units_are_last_month_units(panel, partitions):
    """GREEN: ``_process_data`` predicts exactly the units present in
    the last month — a unit that disappeared before the last month is
    dropped entirely."""
    model = fit_model('point_single', make_panel(vanish_unit=True), partitions)
    forecast = model.predict('forecasting')[TARGET]
    assert set(forecast.coords['country_id'].values) == {10, 20}


def test_last_month_only_unit_is_predicted(partitions):
    """GREEN: a unit present only in the last month is kept — the panel
    rectangle is zero-filled, giving it a synthetic zero history, and
    it still receives predictions for every step."""
    model = fit_model('point_single', make_panel(ghost_unit=True), partitions)
    forecast = model.predict('forecasting')[TARGET]
    assert set(forecast.coords['country_id'].values) == {10, 20, 30, 99}


def test_nan_targets_are_excluded_from_training(partitions):
    """BEIGE: rows with a NaN target are dropped from the training
    label set — the training-matrix row count equals the window count
    minus the NaN-target rows."""
    panel = make_panel(target_nan=True)
    model = fit_model('point_single', panel, partitions)
    for step in STEPS:
        X_step, _ = model._prepare_X_y_step(step, TARGET)
        t = panel.index.get_level_values('month_id')
        window = panel.loc[
            (t >= 1 + step) & (t >= TRAIN[0]) & (t <= TRAIN[1]) & panel[TARGET].notna()
        ]
        assert len(X_step) == len(window)


def test_multi_target_outputs_carry_every_target(partitions):
    """GREEN: every declared target gets its own DataArray, per
    sequence for evaluation and per forecast."""
    panel = make_panel()
    panel['y2'] = np.where(panel['feat2'] > 0.0, 7.0, 0.0)
    config = make_config('point_single', regression_targets=[TARGET, 'y2'])
    model = SkStepshifterModel(config, partitions)
    model.fit(panel)
    evaluation = model.predict('calibration')
    assert set(evaluation) == {TARGET, 'y2'}
    assert all(len(sequences) == 13 for sequences in evaluation.values())
    assert set(model.predict('forecasting')) == {TARGET, 'y2'}


def test_single_step_configuration(partitions):
    """BEIGE: a one-step configuration predicts exactly its declared
    horizon."""
    config = make_config('point_single', steps=[2])
    model = SkStepshifterModel(config, partitions)
    model.fit(make_panel())
    forecast = model.predict('forecasting')[TARGET]
    assert sorted(forecast.coords['month_id'].values) == [TRAIN[1] + 2]


def test_hurdle_classifier_random_state_is_pinned(panel, partitions):
    """GREEN: both hurdle stages are seeded from the config-declared
    rng_seed whenever the estimator accepts a random_state (the
    dummies accept none and pass through untouched — that capability
    check is itself tested in test_dummies)."""
    model = fit_model(
        'point_hurdle',
        panel,
        partitions,
        model_clf='RandomForestClassifier',
        model_reg='RandomForestRegressor',
        parameters={'clf': {'n_estimators': 2}, 'reg': {'n_estimators': 2}},
    )
    clf, reg = model.models[0]
    assert clf.get_params()['random_state'] == 42
    assert reg.get_params()['random_state'] == 42


def test_properties_expose_fitted_state(panel, partitions):
    """GREEN: ``steps``, ``targets``, ``config`` and ``models`` expose
    the fitted state — ``models`` flattens to a list for one target
    and keeps a per-target dict otherwise."""
    model = fit_model('point_hurdle', panel, partitions)
    assert model.steps == STEPS
    assert model.targets == [TARGET]
    assert model.config['rng_seed'] == 42
    assert isinstance(model.models, list) and len(model.models) == len(STEPS)
    config = make_config('point_single', regression_targets=[TARGET, 'y2'])
    panel2 = make_panel()
    panel2['y2'] = np.where(panel2['feat2'] > 0.0, 7.0, 0.0)
    two = SkStepshifterModel(config, partitions)
    two.fit(panel2)
    assert isinstance(two.models, dict) and set(two.models) == {TARGET, 'y2'}


@pytest.mark.parametrize('variant', VARIANT_CLASSES)
def test_unfitted_predict_raises_not_fitted(variant, partitions):
    """RED: predict before fit fails loudly with sklearn's
    NotFittedError."""
    model = VARIANT_CLASSES[variant](make_config(variant), partitions)
    with pytest.raises(NotFittedError):
        model.predict('calibration')


def test_nonstandard_eval_type_is_rejected(panel, partitions):
    """RED: the evaluation path rejects anything but the standard
    evaluation type."""
    model = fit_model('point_single', panel, partitions)
    with pytest.raises(ValueError, match='standard'):
        model.predict('calibration', eval_type='complete')


def test_unknown_hurdle_strategy_fails_at_predict_time(panel, partitions):
    """RED: an unknown strategy is the last-line defense behind the
    config gate — direct construction bypasses validation, and the
    combination itself must fail loudly at predict time."""
    model = fit_model('dist_hurdle', panel, partitions, hurdle_strategy='banana')
    with pytest.raises(ValueError, match='hurdle_strategy'):
        model.predict('forecasting')


def test_no_positive_observations_fails_loudly(panel, partitions):
    """RED: a training window without a single positive target leaves
    the positive stage unfit-able — the fit fails loudly instead of
    silently."""
    all_zero = panel.assign(**{TARGET: 0.0})
    with pytest.raises(ValueError, match='No positive training observations'):
        fit_model('point_hurdle', all_zero, partitions)
