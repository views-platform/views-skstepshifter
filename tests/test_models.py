"""Model contracts for the four stepshifter variants.

Intent-level tests per ADR-005's tiers: training-data selection,
forecast-origin geometry, draw semantics, hurdle combination identities,
seeding, persistence, and loud failures. Assertions target documented
behavior, never code shape; expectations are analytic (computable from
the training data), never snapshots.

Models receive a (month, unit, feature) DataArray built through the real
boundary converters (see ``conftest.to_da``); ``fit`` sees the training
window only, ``predict`` the full input and one forecast origin. Outputs
are xarray-native, ``{target: DataArray}`` per origin: the point variants
emit ``(month_id, level)`` arrays, the distributional variants carry a
``draws`` axis. Which origins a run predicts from is the manager's
concern (see test_manager.py).
"""

import pickle

import numpy as np
import pytest
import xarray as xr
from sklearn.exceptions import NotFittedError
from views_skstepshifter.models.stepshifter_model import SkStepshifterModel

from .conftest import (
    LATE_UNIT,
    N_UNITS,
    STEPS,
    TARGET,
    TRAIN,
    VANISH_UNIT,
    VARIANT_CLASSES,
    make_config,
    make_model,
    make_panel,
    to_da,
    train_window,
)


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


def y_for(model, da, target=TARGET):
    """Labels as fit passes them to ``_fit_by_step``: the target column in
    the declared transform's space."""
    return model._transform_target(da.sel(feature=target))


def fit_model(variant, da, **overrides):
    model = make_model(variant, **overrides)
    model.fit(train_window(da))
    return model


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


def test_training_rows_pair_labels_with_lagged_features():
    """GREEN: each label at month ``t`` is paired with the features of the
    same unit at ``t - step``, the lagged target among them; the first
    ``step`` months provide no labels; a missing label drops its row, and
    a missing feature drops the row whose features come from that cell."""
    months, units = np.arange(121, 127), np.array([1, 2, 3])
    features = ['feat1', 'feat2', TARGET]
    da = encoded_da(months, units, features)
    da.loc[{'month_id': 124, 'country_id': 2, 'feature': 'feat1'}] = np.nan
    da.loc[{'month_id': 125, 'country_id': 3, 'feature': TARGET}] = np.nan
    model = make_model('point_single')
    model._time = 'month_id'  # set by fit

    step = 2
    y = y_for(model, da)
    X, y = model._prepare_X_y_step(da, y, step, TARGET, data_threshold=0)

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
def test_predict_covers_every_step_from_the_origin(variant, da):
    """GREEN: predicting from an origin returns one DataArray per target,
    with months ``origin + step`` on the time axis and dims (month, unit),
    plus ``draws`` for the distributional variants. Any origin within the
    input works, not only the end of the training window."""
    model = fit_model(variant, da)
    expected_dims = ('month_id', 'country_id')
    if variant.startswith('dist_'):
        expected_dims += ('draws',)
    for origin in (TRAIN[1], TRAIN[1] + 12):
        forecast = model.predict(da, origin)[TARGET]
        assert forecast.dims == expected_dims
        assert sorted(forecast.coords['month_id'].values) == [origin + step for step in STEPS]


@pytest.mark.parametrize('variant', ['dist_single', 'dist_hurdle'])
def test_distributional_outputs_carry_pred_samples_draws(variant, da):
    """GREEN: distributional variants emit ``pred_samples`` draws per
    cell."""
    forecast = fit_model(variant, da).predict(da, TRAIN[1])[TARGET]
    assert forecast.sizes['draws'] == make_config(variant)['pred_samples']


@pytest.mark.parametrize('variant', ['point_single', 'dist_single'])
def test_negative_count_predictions_are_clipped_by_the_model(variant, da):
    """RED: the single-stage variants own count support and clip negative
    final predictions before they reach the frame boundary. (Hurdle
    regressor output is raised to 1 instead — see
    ``test_hurdle_positive_stage_is_raised_to_one``.)"""
    model = fit_model(variant, da)
    replace_first_step_model(model, variant, -2.0)
    assert (predict_first_step(model, da).values == 0).all()


@pytest.mark.parametrize('variant', ['point_hurdle', 'dist_hurdle'])
@pytest.mark.parametrize('raw_value', [-2.0, 0.0, 0.4])
def test_hurdle_positive_stage_is_raised_to_one(variant, raw_value, da):
    """RED: the hurdle regressor models ``y | y > 0``, so its output is
    raised to 1 before the stages combine — negative, zero, and
    sub-unit values alike. With a certain classifier (p = 1) the
    combined output equals 1."""
    model = fit_model(variant, da)
    replace_first_step_model(model, variant, raw_value)
    assert (predict_first_step(model, da).values == 1).all()


@pytest.mark.parametrize('variant', ['point_hurdle', 'dist_hurdle'])
def test_hurdle_positive_stage_above_floor_is_only_rounded(variant, da):
    """GREEN: positive-stage values already above the floor pass through,
    rounded to the nearest integer — the floor never inflates valid output."""
    model = fit_model(variant, da)
    replace_first_step_model(model, variant, 3.4)
    assert (predict_first_step(model, da).values == 3).all()


@pytest.mark.parametrize('variant', VARIANT_CLASSES)
def test_nonfinite_count_predictions_fail_in_the_model(variant, da):
    """RED: NaN/Inf estimator output fails with target and step context
    instead of reaching PredictionFrame construction."""
    model = fit_model(variant, da)
    replace_first_step_model(model, variant, np.nan)
    with pytest.raises(ValueError, match=f"target '{TARGET}'.*step {STEPS[0]}"):
        predict_first_step(model, da)


def test_log1p_transforms_training_labels_only(da):
    """GREEN: ``log1p`` compresses the training labels and nothing else —
    the features, including the lagged target, reach the estimator in
    raw space."""
    raw_model = make_model('point_single')
    log_model = make_model('point_single', target_transform='log1p')
    for model in (raw_model, log_model):
        model._time = 'month_id'
    X_raw, y_raw = raw_model._prepare_X_y_step(
        da, y_for(raw_model, da), STEPS[0], TARGET, data_threshold=0
    )
    X_log, y_log = log_model._prepare_X_y_step(
        da, y_for(log_model, da), STEPS[0], TARGET, data_threshold=0
    )
    assert np.allclose(y_log, np.log1p(y_raw))
    assert np.array_equal(X_log, X_raw)


@pytest.mark.parametrize('variant', ['point_single', 'dist_single'])
def test_log1p_predictions_are_inverted_before_the_count_check(variant, da):
    """GREEN: a log-space prediction of ``log1p(3.4)`` comes back as the
    raw count 3 — the inverse runs before the count check, so outputs
    are raw-space integers (un-inverted output would round to 1)."""
    model = fit_model(variant, da, target_transform='log1p')
    replace_first_step_model(model, variant, np.log1p(3.4))
    assert (predict_first_step(model, da).values == 3).all()


def test_log1p_log_space_negative_predictions_clip_to_zero(da):
    """BEIGE: a log-space prediction below zero maps into ``(-1, 0)``
    under the inverse, and the count check clips it to zero — never
    NaN."""
    model = fit_model('point_single', da, target_transform='log1p')
    replace_first_step_model(model, 'point_single', -3.0)
    assert (predict_first_step(model, da).values == 0).all()


@pytest.mark.parametrize('hurdle_strategy', ['probabilistic', 'shares'])
def test_log1p_hurdle_combination_operates_on_raw_draws(hurdle_strategy, da):
    """GREEN: the hurdle combination receives inverted, rounded raw
    counts — with a certain classifier every draw is the raw count 3, not
    the log-space value that un-inverted draws would round to."""
    model = fit_model('dist_hurdle', da, target_transform='log1p', hurdle_strategy=hurdle_strategy)
    replace_first_step_model(model, 'dist_hurdle', np.log1p(3.4))
    assert (predict_first_step(model, da).values == 3).all()


def test_log1p_rejects_negative_labels(da):
    """RED: a negative training label fails the fit loudly instead of
    becoming a silent NaN in transformed space."""
    da.loc[{'month_id': TRAIN[1], 'country_id': 10, 'feature': TARGET}] = -1.0
    model = make_model('point_single', target_transform='log1p')
    with pytest.raises(ValueError, match='negative labels'):
        model.fit(train_window(da))


def test_log1p_transform_is_baked_into_the_artifact(da):
    """GREEN: the transform pair is resolved at construction and pickles
    with the model, so a reloaded model inverts predictions without
    re-reading any config."""
    model = fit_model('point_single', da, target_transform='log1p')
    loaded = pickle.loads(pickle.dumps(model))
    replace_first_step_model(loaded, 'point_single', np.log1p(3.4))
    assert (predict_first_step(loaded, da).values == 3).all()


def test_transforms_round_trip_for_every_gate_value():
    """BEIGE: every transform name the gate accepts resolves to an
    invertible pair on non-negative values — the gate's closed set and
    the resolver stay in step."""
    from typing import get_args

    from views_skstepshifter.infrastructure.validation import _StepshifterConfigBase

    annotation = _StepshifterConfigBase.model_fields['target_transform'].annotation
    values = np.array([0.0, 1.5, 7.0])
    for name in get_args(annotation):
        model = make_model('point_single', target_transform=name)
        transformed = model._transform_target(values)
        assert np.allclose(model._inverse_target_transform(transformed), values)


def test_unknown_target_transform_name_fails_at_construction():
    """RED: a transform name outside the resolver (reachable only by
    direct construction, since the gate rejects it first) fails at
    construction, naming the problem."""
    with pytest.raises(ValueError, match='banana'):
        make_model('point_single', target_transform='banana')


@pytest.mark.parametrize('variant', ['dist_single', 'dist_hurdle'])
def test_draw_order_sorted_returns_ascending_draws(variant, da):
    """GREEN: ``sorted`` makes every cell's draws ascend, on every
    backend — the output order is a declared convention, not the
    estimator's native one."""
    forecast = fit_model(variant, da).predict(da, TRAIN[1])[TARGET]
    values = forecast.values
    assert (np.diff(values, axis=-1) >= 0).all()


@pytest.mark.parametrize('variant', ['dist_single', 'dist_hurdle'])
def test_draw_order_randomized_preserves_each_cells_distribution(variant, da):
    """GREEN: ``randomized`` only permutes within a cell — sorting the
    draws recovers exactly the ``sorted`` mode's output for the same
    seed, on both distributional variants."""
    sorted_values = fit_model(variant, da).predict(da, TRAIN[1])[TARGET].values
    random_values = (
        fit_model(variant, da, draw_order='randomized').predict(da, TRAIN[1])[TARGET].values
    )
    assert np.array_equal(np.sort(random_values, axis=-1), sorted_values)


@pytest.mark.parametrize('variant', ['dist_hurdle'])
def test_draw_order_randomized_is_reproducible_under_the_seed(variant, da):
    """GREEN: two identically configured models produce identical
    forecasts, including the randomized draw order. The hurdle variant
    is the harder case: its output mixes the combination generator and
    the fresh shuffle generator, and both must replay."""
    first = fit_model(variant, da, draw_order='randomized').predict(da, TRAIN[1])[TARGET]
    second = fit_model(variant, da, draw_order='randomized').predict(da, TRAIN[1])[TARGET]
    assert np.array_equal(first.values, second.values)


class DistinctDrawsRegressor:
    """Returns the draws 1, 2, ..., sample_size for every row, so any reordering is visible."""

    def predict(self, X, sample_size):
        return np.tile(np.arange(1, sample_size + 1, dtype=float), (len(X), 1))


@pytest.mark.parametrize('variant', ['dist_single', 'dist_hurdle'])
def test_draw_order_randomized_permutes_each_cell_independently(variant, da):
    """RED: ``randomized`` gives every cell its own permutation. A single
    permutation shared by all cells would keep draw j at the same rank
    everywhere, which is exactly the positional link the mode promises to
    remove."""
    model = fit_model(variant, da, draw_order='randomized')
    reg = DistinctDrawsRegressor()
    model._models_by_target[TARGET][STEPS[0]] = (
        (CertainClassifier(), reg) if variant.endswith('_hurdle') else reg
    )
    draws = predict_first_step(model, da).values[0]
    n_draws = draws.shape[-1]
    assert np.array_equal(
        np.sort(draws, axis=-1), np.tile(np.arange(1, n_draws + 1), (len(draws), 1))
    )
    assert len(np.unique(draws, axis=0)) > 1


def test_draw_order_randomized_differs_by_step_origin_and_target():
    """RED: the shuffle generator is derived per call, so steps, origins and
    targets do not share permutations, while identical calls reproduce."""
    model = make_model('dist_single', draw_order='randomized', regression_targets=[TARGET, 'y2'])

    def order(step, feature_month, target):
        draws = np.tile(np.arange(50), (20, 1))
        model._order_draws(draws, step=step, feature_month=feature_month, target=target)
        return draws

    reference = order(1, TRAIN[1], TARGET)
    assert np.array_equal(order(1, TRAIN[1], TARGET), reference)
    for other in (
        order(2, TRAIN[1], TARGET),
        order(1, TRAIN[1] + 1, TARGET),
        order(1, TRAIN[1], 'y2'),
    ):
        assert not np.array_equal(other, reference)


@pytest.mark.parametrize('hurdle_strategy', ['probabilistic', 'shares'])
def test_distributional_hurdle_combination(hurdle_strategy, da):
    """GREEN: the distributional hurdle emits integer draws clipped to
    zero, with the configured strategy setting the zero structure —
    ``probabilistic`` zeroes each draw independently with probability
    ``p``, ``shares`` keeps exactly ``round(p * n_draws)`` non-zero
    draws per unit."""
    model = fit_model('dist_hurdle', da, hurdle_strategy=hurdle_strategy)
    forecast = model.predict(da, TRAIN[1])[TARGET]
    values = forecast.values
    assert np.issubdtype(values.dtype, np.integer)
    assert (values >= 0).all()
    if hurdle_strategy == 'shares':
        for step in STEPS:
            y = y_for(model, train_window(da))
            _, y_step = model._prepare_X_y_step(train_window(da), y, step, TARGET)
            expected_nonzero = round((y_step > 0).mean() * forecast.sizes['draws'])
            step_values = forecast.sel(month_id=TRAIN[1] + step).values
            assert (np.count_nonzero(step_values, axis=-1) == expected_nonzero).all()
    else:
        assert (values == 0).any()


def test_point_hurdle_is_probability_times_positive_count():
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
    model = fit_model('point_hurdle', da)
    forecast = model.predict(da, TRAIN[1])[TARGET]
    for step in STEPS:
        y = y_for(model, train_window(da))
        _, y_step = model._prepare_X_y_step(train_window(da), y, step, TARGET)
        p, mean = (y_step > 0).mean(), y_step[y_step > 0].mean()
        expected = np.rint(p * max(np.rint(mean), 1))
        assert expected != np.rint(p * mean)  # the case discriminates the rounding order
        assert np.array_equal(
            forecast.sel(month_id=TRAIN[1] + step).values, np.full(N_UNITS, expected)
        )


@pytest.mark.parametrize('variant', VARIANT_CLASSES)
def test_all_outputs_are_non_negative_integers(variant, da):
    """GREEN: every variant's output lies on the count support —
    non-negative integer values, for point predictions as well as
    draws (the package-wide contract in ``_enforce_count_format``)."""
    model = fit_model(variant, da)
    for origin in range(TRAIN[1], TRAIN[1] + 13):
        values = model.predict(da, origin)[TARGET].values
        assert (values >= 0).all()
        assert np.array_equal(values, np.rint(values))


def test_count_support_rounds_point_values_half_to_even():
    """BEIGE: the output gate clips negatives to zero, then rounds to the
    nearest integer with ``np.rint`` (halves to even), the same rule as
    the distributional wrappers' ``.round(0)``."""
    raw = np.array([-1.2, 0.3, 0.5, 1.5, 2.5, 2.7])
    out = SkStepshifterModel._enforce_count_format(raw, target=TARGET, step=1)
    assert np.array_equal(out, [0.0, 0.0, 0.0, 2.0, 2.0, 3.0])


def test_same_seed_reproduces_identical_forecasts(da):
    """GREEN: identically-configured fresh instances produce identical
    forecasts — the seeded-rng contract (config-declared seed owns
    estimator pins and combination masks)."""
    a = fit_model('dist_hurdle', da)
    b = fit_model('dist_hurdle', da)
    fa = a.predict(da, TRAIN[1])[TARGET].values
    fb = b.predict(da, TRAIN[1])[TARGET].values
    assert np.array_equal(fa, fb)


def test_predict_time_rng_advances_on_one_instance(da):
    """BEIGE: the hurdle-combination rng is created once at construction
    and *advances* across predict calls on the same fitted instance —
    two forecasts from one instance differ in their mask draws. This is
    intended: reproducibility is per-configuration, not per-call. The
    empirical regressor's own bootstrap re-seeds per call, so the draw
    values are stable and only the mask differs."""
    model = fit_model('dist_hurdle', da)
    first = model.predict(da, TRAIN[1])[TARGET].values
    second = model.predict(da, TRAIN[1])[TARGET].values
    assert not np.array_equal(first, second)


def test_ngboost_forecasts_are_owned_by_rng_seed(da):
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
            model_reg='NGBoostRegressor',
            parameters={'clf': {}, 'reg': {'n_estimators': 5}},
            pred_samples=20,
            rng_seed=seed,
        )
        return model.predict(da, TRAIN[1])[TARGET].values

    assert np.array_equal(forecast(42, global_seed=0), forecast(42, global_seed=99))
    assert not np.array_equal(forecast(42, global_seed=0), forecast(7, global_seed=0))


def test_pickle_roundtrip_reproduces_first_forecast(da):
    """GREEN: a pickled model reproduces the first forecast of a same-seed
    fresh instance — the persistence contract the manager's artifacts
    rely on. The model carries no input data, so the forecast is made
    from the input passed to predict."""
    a = fit_model('dist_hurdle', da)
    loaded = pickle.loads(pickle.dumps(a))
    b = fit_model('dist_hurdle', da)
    fb = b.predict(da, TRAIN[1])[TARGET].values
    fl = loaded.predict(da, TRAIN[1])[TARGET].values
    assert np.array_equal(fb, fl)


def test_predicted_units_are_last_month_units():
    """GREEN: only units present in the panel's last month are predicted —
    a unit that disappeared before the last month is dropped entirely."""
    da = to_da(make_panel(vanish_unit=True))
    forecast = fit_model('point_single', da).predict(da, TRAIN[1])[TARGET]
    units = set(forecast.coords['country_id'].values)
    assert VANISH_UNIT not in units
    assert len(units) == N_UNITS - 1


def test_missing_features_at_an_origin_fail_loudly():
    """RED: a unit with missing features at a forecast origin, here because
    it does not exist yet, means the data preparation left a gap — predict
    fails and names the unit instead of dropping it or handing NaN to the
    estimator (some estimators would silently predict from it)."""
    da = to_da(make_panel(late_unit=True))
    model = fit_model('point_single', da)
    with pytest.raises(ValueError, match=rf'Origin {TRAIN[1]}: 1 units .*\[{LATE_UNIT}\]'):
        model.predict(da, TRAIN[1])


def test_multi_target_outputs_carry_every_target():
    """GREEN: every declared target gets its own DataArray from each
    origin."""
    panel = make_panel()
    panel['y2'] = np.where(panel['feat2'] > 0.0, 7.0, 0.0)
    da = to_da(panel, targets=[TARGET, 'y2'])
    model = fit_model('point_single', da, regression_targets=[TARGET, 'y2'])
    forecast = model.predict(da, TRAIN[1])
    assert set(forecast) == {TARGET, 'y2'}
    assert forecast['y2'].sizes == forecast[TARGET].sizes


def test_single_step_configuration(da):
    """BEIGE: a one-step configuration predicts exactly its declared
    horizon."""
    model = fit_model('point_single', da, steps=[2])
    forecast = model.predict(da, TRAIN[1])[TARGET]
    assert sorted(forecast.coords['month_id'].values) == [TRAIN[1] + 2]


def test_hurdle_classifier_random_state_is_pinned(da):
    """GREEN: both hurdle stages are seeded from the config-declared
    rng_seed whenever the estimator accepts a random_state (the
    dummies accept none and pass through untouched — that capability
    check is itself tested in test_dummies)."""
    model = fit_model(
        'point_hurdle',
        da,
        model_clf='RandomForestClassifier',
        model_reg='RandomForestRegressor',
        parameters={'clf': {'n_estimators': 2}, 'reg': {'n_estimators': 2}},
    )
    clf, reg = model._models_by_target[TARGET][STEPS[0]]
    assert clf.get_params()['random_state'] == 42
    assert reg.get_params()['random_state'] == 42


def test_unfitted_predict_raises_not_fitted(da):
    """RED: predict before fit fails loudly with sklearn's
    NotFittedError."""
    model = make_model('point_single')
    with pytest.raises(NotFittedError):
        model.predict(da, TRAIN[1])


@pytest.mark.parametrize('change', ['reordered', 'missing'])
def test_predict_rejects_features_that_differ_from_training(change, da):
    """RED: the estimators see plain arrays, so an input whose features
    differ from the training features in names or order would be scored
    against the wrong columns — predict refuses it instead."""
    model = fit_model('point_single', da)
    features = list(da['feature'].values)
    changed = features[::-1] if change == 'reordered' else features[1:]
    with pytest.raises(ValueError, match='differ from the features the model was fit on'):
        model.predict(da.sel(feature=changed), TRAIN[1])


def test_too_few_training_rows_fail_loudly():
    """RED: a step whose training window leaves fewer complete rows than
    the fit guardrail requires fails loudly instead of fitting on a
    sliver of data."""
    da = to_da(make_panel(n_units=50))
    with pytest.raises(ValueError, match='fewer than .* training rows'):
        fit_model('point_single', da)


def test_too_few_positive_observations_fail_loudly(panel):
    """RED: a training window with too few positive targets leaves the
    hurdle's positive stage without data to fit on — the fit fails
    loudly instead of silently."""
    da = to_da(panel.assign(**{TARGET: 0.0}))
    with pytest.raises(ValueError, match='Fewer than .* positive training observations'):
        fit_model('point_hurdle', da)
