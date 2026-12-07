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
    ENDING_UNIT,
    ENDING_UNIT_LAST_MONTH,
    N_UNITS,
    STEPS,
    TARGET,
    TRAIN,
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


class FixedProbabilityClassifier:
    def __init__(self, probabilities):
        self.probabilities = np.asarray(probabilities, dtype=float)

    def predict_proba(self, X):
        return np.column_stack([1 - self.probabilities, self.probabilities])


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


@pytest.mark.parametrize('step', [1, 3])
def test_train_months_keeps_the_last_months_of_labels_for_every_step(step):
    """GREEN: with a number of train_months, every step trains on labels
    from the same last ``train_months`` months, each still paired with the
    features of the same unit at ``t - step``."""
    months, units = np.arange(121, 133), np.array([1, 2])
    features = ['feat1', TARGET]
    da = encoded_da(months, units, features)
    model = make_model('point_single', train_months=4)
    model._time = 'month_id'  # set by fit

    X, y = model._prepare_X_y_step(da, y_for(model, da), step, TARGET, data_threshold=0)

    expected_rows = [(t, u) for t in months[-4:] for u in units]
    assert len(y) == len(expected_rows)
    for (t, u), x_row, label in zip(expected_rows, X, y, strict=True):
        assert label == 2_000_000 + t * 1_000 + u
        assert x_row[0] == 1_000_000 + (t - step) * 1_000 + u


def test_train_months_longer_than_the_data_fails_loudly():
    """RED: train_months that leave too few months for a step's lag
    raises, naming the months needed, instead of training on misaligned
    or silently fewer rows."""
    months, units = np.arange(121, 127), np.array([1, 2])
    da = encoded_da(months, units, ['feat1', TARGET])
    model = make_model('point_single', train_months=5)
    model._time = 'month_id'  # set by fit

    model._prepare_X_y_step(da, y_for(model, da), 1, TARGET, data_threshold=0)
    with pytest.raises(ValueError, match='needs at least 7 training months, got 6'):
        model._prepare_X_y_step(da, y_for(model, da), 2, TARGET, data_threshold=0)


@pytest.mark.parametrize('variant', VARIANT_CLASSES)
def test_predict_covers_every_step_from_the_origin(variant, da):
    """GREEN: predicting from an origin returns one DataArray per target,
    with months ``origin + step`` on the time axis and dims (month, unit),
    plus ``n_posterior_samples`` draws for the distributional variants. Any
    origin within the input works, not only the end of the training
    window."""
    model = fit_model(variant, da)
    expected_dims = ('month_id', 'country_id')
    if variant.startswith('dist_'):
        expected_dims += ('draws',)
    for origin in (TRAIN[1], TRAIN[1] + 12):
        forecast = model.predict(da, origin)[TARGET]
        assert forecast.dims == expected_dims
        assert sorted(forecast.coords['month_id'].values) == [origin + step for step in STEPS]
        if variant.startswith('dist_'):
            assert forecast.sizes['draws'] == make_config(variant)['n_posterior_samples']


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
@pytest.mark.parametrize(('raw_value', 'expected'), [(-2.0, 1), (0.0, 1), (0.4, 1), (3.4, 3)])
def test_hurdle_positive_stage_is_floored_at_one(variant, raw_value, expected, da):
    """RED: the hurdle regressor models ``y | y > 0``, so its output is
    floored at 1 before the stages combine — negative, zero, and
    sub-unit values alike; values above the floor reach the combination
    unchanged. With a certain classifier (p = 1) the combined output is
    the floored count, rounded once by the output check."""
    model = fit_model(variant, da)
    replace_first_step_model(model, variant, raw_value)
    assert (predict_first_step(model, da).values == expected).all()


@pytest.mark.parametrize('hurdle_strategy', ['shares', 'quantiles'])
def test_hurdle_regression_is_never_skipped_where_draws_are_kept(hurdle_strategy, da):
    """RED: skipping the regressor for units without kept draws must never
    skip a unit that keeps one. Every unit gets exactly as many regression
    draws as the combination's own round(p * n) keeps, including
    probabilities just around the half-draw ties, where a filter that
    rounds differently from the combination would drop or add a draw."""
    model = fit_model('dist_hurdle', da, hurdle_strategy=hurdle_strategy)
    n_units, n_draws = da.sizes['country_id'], model._n_posterior_samples
    ties = (np.arange(n_draws) + 0.5) / n_draws
    around_ties = np.concatenate([np.nextafter(ties, 0), ties, np.nextafter(ties, 1)])
    random = np.random.default_rng(0).uniform(size=n_units - len(around_ties) - 2)
    probabilities = np.concatenate([[0.0, 1.0], around_ties, random])
    model._models_by_target[TARGET][STEPS[0]] = (
        FixedProbabilityClassifier(probabilities),
        FixedDistributionalRegressor(7.0),
    )

    draws = predict_first_step(model, da).values[0]

    kept = np.array([round(p * n_draws) for p in probabilities])
    np.testing.assert_array_equal((draws == 7).sum(axis=1), kept)
    np.testing.assert_array_equal((draws == 0).sum(axis=1), n_draws - kept)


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


@pytest.mark.parametrize('variant', VARIANT_CLASSES)
def test_log1p_predictions_are_inverted_before_the_count_check(variant, da):
    """GREEN: a log-space prediction of ``log1p(3.4)`` comes back as the
    raw count 3 on every variant — the inverse runs before the count
    check and, in the hurdles, before the stages combine (un-inverted
    output would round to 1)."""
    model = fit_model(variant, da, target_transform='log1p')
    replace_first_step_model(model, variant, np.log1p(3.4))
    assert (predict_first_step(model, da).values == 3).all()


class ConstantQuantileForest:
    """Stand-in for a fitted quantile forest: one value for every quantile."""

    def __init__(self, value):
        self.value = value

    def predict(self, X, quantiles, interpolation):
        return np.full((len(X), len(quantiles)), self.value)


def test_log1p_inverts_wrapper_draws_before_any_rounding(da):
    """RED: a quantile backend's log-space draws reach the inverse
    transform unrounded through the real wrapper — rounding first would
    snap every draw to ``expm1`` of an integer (0, 2, 6, 19, 54, ...), here
    turning ``log1p(3.4)`` into 2 instead of 3."""
    model = fit_model(
        'dist_single',
        da,
        model_reg='RandomForestQuantileRegressor',
        parameters={'n_estimators': 2},
        target_transform='log1p',
    )
    model._models_by_target[TARGET][STEPS[0]] = ConstantQuantileForest(np.log1p(3.4))
    assert (predict_first_step(model, da).values == 3).all()


def test_log1p_rejects_negative_labels(da):
    """RED: a negative training label fails the fit loudly instead of
    becoming a silent NaN in transformed space."""
    da.loc[{'month_id': TRAIN[1], 'country_id': 10, 'feature': TARGET}] = -1.0
    model = make_model('point_single', target_transform='log1p')
    with pytest.raises(ValueError, match='negative labels'):
        model.fit(train_window(da))


@pytest.mark.parametrize('variant', ['dist_single', 'dist_hurdle'])
def test_draw_order_sorted_returns_ascending_draws(variant, da):
    """GREEN: ``sorted`` makes every cell's draws ascend, on every
    backend — the output order is a declared convention, not the
    estimator's native one."""
    forecast = fit_model(variant, da).predict(da, TRAIN[1])[TARGET]
    values = forecast.values
    assert (np.diff(values, axis=-1) >= 0).all()


def test_draw_order_does_not_change_which_draws_the_hurdle_keeps(da):
    """GREEN: the draw order runs after the hurdle combination, on its own
    generator, so ``randomized`` and ``sorted`` keep the same draws for
    the same seed — sorting the randomized output recovers the sorted
    output exactly."""
    sorted_values = fit_model('dist_hurdle', da).predict(da, TRAIN[1])[TARGET].values
    random_values = (
        fit_model('dist_hurdle', da, draw_order='randomized').predict(da, TRAIN[1])[TARGET].values
    )
    assert np.array_equal(np.sort(random_values, axis=-1), sorted_values)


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


def combine(hurdle_strategy, p, draws):
    """Run the hurdle combination on one month of per-unit probabilities and draws."""
    model = make_model('dist_hurdle', hurdle_strategy=hurdle_strategy)
    pred_binary = xr.DataArray(np.asarray(p, dtype=float)[None, :], dims=('month_id', 'country_id'))
    pred_positive = xr.DataArray(draws[None, :, :], dims=('month_id', 'country_id', 'draws'))
    return model._hurdle_combination(pred_binary, pred_positive).values[0]


@pytest.mark.parametrize('hurdle_strategy', ['shares', 'quantiles'])
def test_hurdle_combination_at_certain_probabilities(hurdle_strategy):
    """GREEN: p = 0 zeroes every draw, p = 1 keeps every draw — on both
    strategies."""
    draws = np.tile(np.arange(1, 21), (2, 1))
    combined = combine(hurdle_strategy, [0.0, 1.0], draws)
    assert (combined[0] == 0).all()
    assert np.array_equal(np.sort(combined[1]), draws[1])


def test_hurdle_combination_shares_keeps_exact_counts():
    """GREEN: ``shares`` keeps exactly ``round(p * n_draws)`` of each
    unit's draws, chosen without replacement, and zeroes the rest."""
    p = [0.25, 0.5, 0.33]
    draws = np.tile(np.arange(1, 21), (3, 1))
    combined = combine('shares', p, draws)
    for unit_p, unit_draws in zip(p, combined, strict=True):
        kept = unit_draws[unit_draws > 0]
        assert len(kept) == round(unit_p * 20)
        assert len(np.unique(kept)) == len(kept)


def test_hurdle_combination_quantiles_keeps_evenly_spaced_draws():
    """GREEN: ``quantiles`` keeps exactly ``round(p * n_draws)`` draws, taken
    at the slice midpoints of the sorted draws whatever their input order:
    p = 0.25 of 20 draws keeps levels 0.1, 0.3, 0.5, 0.7, 0.9, i.e. sorted
    positions 2, 6, 10, 14, 18."""
    draws = np.random.default_rng(0).permutation(np.arange(1, 21))[None, :]
    combined = combine('quantiles', [0.25], draws)[0]
    assert np.array_equal(combined[combined > 0], [3, 7, 11, 15, 19])
    assert (combined == 0).sum() == 15


def test_hurdle_combination_quantiles_single_draw_is_the_median():
    """BEIGE: when ``p`` leaves a single non-zero draw, ``quantiles`` keeps the
    draw at the median position, not a random one."""
    draws = np.tile(np.arange(1, 21), (1, 1))
    combined = combine('quantiles', [0.05], draws)[0]
    assert np.array_equal(combined[combined > 0], [11])


def test_hurdle_combination_quantiles_ignores_the_model_generator():
    """RED: ``quantiles`` makes no random choices, so models with different
    ``rng_seed`` produce identical draws, while ``shares`` does not."""
    draws = np.tile(np.arange(1, 101), (3, 1))
    p = [0.1, 0.37, 0.8]

    def run(strategy, seed):
        model = make_model('dist_hurdle', hurdle_strategy=strategy, rng_seed=seed)
        pred_binary = xr.DataArray(np.asarray(p)[None, :], dims=('month_id', 'country_id'))
        pred_positive = xr.DataArray(draws[None, :, :], dims=('month_id', 'country_id', 'draws'))
        return model._hurdle_combination(pred_binary, pred_positive).values[0]

    assert np.array_equal(run('quantiles', 1), run('quantiles', 2))
    assert not np.array_equal(run('shares', 1), run('shares', 2))


def test_point_hurdle_is_probability_times_positive_count():
    """GREEN: with feature-blind stages (prior classifier, mean
    regressor) the point hurdle's prediction is exactly
    ``rint(P(y > 0) * max(mean(y | y > 0), 1))`` per step. The
    regression stage is floored at 1 but not rounded: the product is
    the point forecast, rounded once at the end. The target is built so
    that rounding the stage first changes the result (P ≈ 0.43 and
    mean ≈ 1.4 give 0 instead of 1), so the dropped rounding stays
    dropped."""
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
        expected = np.rint(p * max(mean, 1))
        assert expected != np.rint(
            p * max(np.rint(mean), 1)
        )  # the case discriminates the dropped rounding
        assert np.array_equal(
            forecast.sel(month_id=TRAIN[1] + step).values, np.full(N_UNITS, expected)
        )


def test_count_format_clips_rounds_and_casts_to_int32():
    """GREEN: the shared output check clips negatives to zero and rounds
    to integer counts of dtype int32."""
    raw = np.array([-1.2, 0.3, 1.6, 2.7])
    out = SkStepshifterModel._enforce_count_format(raw, target=TARGET, step=1)
    assert out.dtype == np.int32
    assert np.array_equal(out, [0, 0, 2, 3])


@pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf])
def test_count_format_rejects_nonfinite_values(bad):
    """RED: non-finite predictions fail with target and step context."""
    with pytest.raises(ValueError, match=f"target '{TARGET}' at step 2"):
        SkStepshifterModel._enforce_count_format(np.array([1.0, bad]), target=TARGET, step=2)


def test_same_seed_reproduces_identical_forecasts(da):
    """GREEN: identically configured fresh instances produce identical
    forecasts. The randomized distributional hurdle is the hardest case:
    its output mixes the estimators' sampling, the combination generator
    and the draw-order generator, and all three must replay."""
    a = fit_model('dist_hurdle', da, draw_order='randomized')
    b = fit_model('dist_hurdle', da, draw_order='randomized')
    fa = a.predict(da, TRAIN[1])[TARGET].values
    fb = b.predict(da, TRAIN[1])[TARGET].values
    assert np.array_equal(fa, fb)


def test_pickle_roundtrip_reproduces_first_forecast(da):
    """GREEN: a pickled model reproduces the first forecast of a same-seed
    fresh instance — the persistence contract the manager's artifacts
    rely on. The model carries no input data, so the forecast is made
    from the input passed to predict; the target transform travels with
    the model."""
    a = fit_model('dist_hurdle', da, target_transform='log1p')
    loaded = pickle.loads(pickle.dumps(a))
    b = fit_model('dist_hurdle', da, target_transform='log1p')
    fb = b.predict(da, TRAIN[1])[TARGET].values
    fl = loaded.predict(da, TRAIN[1])[TARGET].values
    assert np.array_equal(fb, fl)


def test_missing_features_at_an_origin_fail_loudly():
    """RED: a unit with missing values at a forecast origin, here because
    it no longer exists, means the data preparation left a gap — predict
    fails and names the unit instead of dropping it or handing NaN to the
    estimator (some estimators would silently predict from it)."""
    da = to_da(make_panel(ending_unit=True))
    model = fit_model('point_single', da)
    origin = ENDING_UNIT_LAST_MONTH + 1
    with pytest.raises(ValueError, match=rf'Origin {origin}: 1 units .*\[{ENDING_UNIT}\]'):
        model.predict(da, origin)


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


@pytest.mark.parametrize('variant', ['point_single', 'point_hurdle'])
def test_estimator_random_state_is_pinned_to_rng_seed(variant, da):
    """GREEN: every fitted estimator, single-stage or either hurdle stage,
    carries the config's rng_seed as its random_state. Estimators without
    a random_state (the dummies) pass through untouched, which every
    hurdle test with a dummy classifier exercises."""
    overrides = {}
    if variant == 'point_hurdle':
        overrides = {
            'model_clf': 'SkRandomForestClassifier',
            'model_reg': 'SkRandomForestRegressor',
            'parameters': {'clf': {'n_estimators': 2}, 'reg': {'n_estimators': 2}},
        }
    model = fit_model(variant, da, **overrides)
    fitted = model._models_by_target[TARGET][STEPS[0]]
    estimators = fitted if variant == 'point_hurdle' else (fitted,)
    for estimator in estimators:
        assert estimator.get_params()['random_state'] == 42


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


class WrongShapeRegressor:
    def predict(self, X, sample_size):
        return np.zeros((len(X), sample_size - 2))


@pytest.mark.parametrize('variant', ['dist_single', 'dist_hurdle'])
def test_wrong_shape_regressor_output_fails_loudly(variant, da):
    """RED: a wrapper or estimator returning the wrong draw shape fails
    loudly rather than producing a silently misaligned output."""
    model = fit_model(variant, da)
    reg = WrongShapeRegressor()
    model._models_by_target[TARGET][STEPS[0]] = (
        (CertainClassifier(), reg) if variant.endswith('_hurdle') else reg
    )
    with pytest.raises(ValueError, match='draws with shape'):
        predict_first_step(model, da)


class NaNClassifier:
    def predict_proba(self, X):
        return np.full((len(X), 2), np.nan)


def test_nonfinite_classifier_probabilities_fail_loudly(da):
    """RED: in the distributional hurdle, NaN event probabilities fail with
    target and step context instead of reaching the hurdle combination."""
    model = fit_model('dist_hurdle', da)
    model._models_by_target[TARGET][STEPS[0]] = (NaNClassifier(), FixedDistributionalRegressor(2))
    with pytest.raises(ValueError, match=f"Classifier predictions for target '{TARGET}'"):
        predict_first_step(model, da)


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
