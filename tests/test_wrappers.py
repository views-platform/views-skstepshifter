"""Distributional wrapper contracts: the (len(X), sample_size) draw
shape every model-level consumer checks at its estimator boundary.

QRF and NGBoost run in the default suite with tiny estimators (seconds
on the synthetic panel). DRF is skip-by-default: importing the DRF
module runs a CRAN install attempt when R's ``drf`` package is
missing — a network side effect a test suite must never reach.
"""

import numpy as np
import pytest

PANEL_MONTHS = 40
PANEL_UNITS = 3


def panel_xy(seed=5, positive=True):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(PANEL_MONTHS * PANEL_UNITS, 2))
    if positive:
        y = rng.integers(1, 8, len(X)).astype(float)
    else:
        y = rng.integers(0, 8, len(X)).astype(float)
    return X, y


def test_qrf_predict_returns_draw_matrix():
    """GREEN: the quantile-forest wrapper returns (len(X), sample_size)
    draws from the fitted distribution."""
    from quantile_forest import RandomForestQuantileRegressor
    from views_skstepshifter.distributional.wrappers import qrf_predict

    X, y = panel_xy()
    qrf = RandomForestQuantileRegressor(n_estimators=5, random_state=42)
    qrf.fit(X, y)
    draws = qrf_predict(qrf, X, sample_size=10)
    assert draws.shape == (len(X), 10)
    assert np.issubdtype(draws.dtype, np.number)


def test_ngb_predict_returns_rounded_draw_matrix():
    """GREEN: the NGBoost wrapper returns (len(X), sample_size) rounded
    draws from the predictive distribution and applies no floor — the
    hurdle's positive-stage floor lives in the hurdle model, so
    single-stage NGBoost keeps its zeros."""
    from views_skstepshifter.distributional.ngboost import NGBRegressorWrapper
    from views_skstepshifter.distributional.wrappers import ngb_predict

    X, y = panel_xy()
    ngb = NGBRegressorWrapper(n_estimators=5, verbose=False, random_state=42)
    ngb.fit(X, y)
    draws = ngb_predict(ngb, X, sample_size=10)
    assert draws.shape == (len(X), 10)
    assert np.array_equal(draws, np.rint(draws))


def test_ngb_draws_are_seeded_by_random_state():
    """GREEN: NGBoost's predictive draws are seeded from the estimator's
    own ``random_state`` (the pin the models set from ``rng_seed``),
    never numpy's global state — same seed, identical draws whatever
    the global state; different seed, different draws."""
    from views_skstepshifter.distributional.ngboost import NGBRegressorWrapper
    from views_skstepshifter.distributional.wrappers import ngb_predict

    X, y = panel_xy()

    def draws(seed, global_seed):
        ngb = NGBRegressorWrapper(n_estimators=5, verbose=False, random_state=seed)
        ngb.fit(X, y)
        np.random.seed(global_seed)
        return ngb_predict(ngb, X, sample_size=50)

    assert np.array_equal(draws(42, global_seed=0), draws(42, global_seed=99))
    assert not np.array_equal(draws(42, global_seed=0), draws(7, global_seed=0))


def test_tabicl_predict_returns_draw_matrix():
    """GREEN: the TabICL wrapper returns (len(X), sample_size) draws —
    its quantile output type at the bin midpoints, matching the
    wrapper contract every model-level consumer checks."""
    from tabicl import TabICLRegressor
    from views_skstepshifter.distributional.wrappers import tabicl_predict

    X, y = panel_xy()
    tabicl = TabICLRegressor(n_estimators=1, random_state=42, verbose=False)
    tabicl.fit(X, y)
    draws = tabicl_predict(tabicl, X, sample_size=10)
    assert draws.shape == (len(X), 10)
    assert np.issubdtype(draws.dtype, np.number)


class RecordingQuantileModel:
    """Stand-in for the quantile backends: records the requested levels."""

    def predict(self, X, quantiles=None, alphas=None, **_):
        self.levels = np.asarray(quantiles if alphas is None else alphas)
        return np.zeros((len(X), len(self.levels)))


@pytest.mark.parametrize('wrapper', ['qrf_predict', 'tabicl_predict'])
@pytest.mark.parametrize('sample_size', [1, 10])
def test_quantile_wrappers_request_bin_midpoints(wrapper, sample_size):
    """BEIGE: both grid backends request the midpoints of ``sample_size``
    equal-probability bins, ``(k + 0.5) / sample_size`` — never the 0 and 1
    quantiles."""
    from views_skstepshifter.distributional import wrappers

    model = RecordingQuantileModel()
    getattr(wrappers, wrapper)(model, np.zeros((3, 2)), sample_size=sample_size)
    expected = (np.arange(sample_size) + 0.5) / sample_size
    np.testing.assert_allclose(model.levels, expected)


@pytest.mark.drf
def test_drf_predict_returns_draw_matrix():
    """GREEN (opt-in, `-m drf`): the DRF wrapper returns
    (len(X), sample_size) samples from the fitted forest weights.

    Opt-in because the in-process R substrate can hard-crash the
    interpreter (an R floating-point exception inside drf's fit takes
    down the whole pytest process) — the default suite must never run
    it."""
    pytest.importorskip('rpy2', reason='rpy2 unavailable — DRF tests skipped')

    from views_skstepshifter.distributional.drf import DistributionalRandomForestRegressor
    from views_skstepshifter.distributional.wrappers import drf_predict

    X, y = panel_xy()
    drf = DistributionalRandomForestRegressor(num_trees=10, random_state=42)
    drf.fit(X, y)
    draws = drf_predict(drf, X, sample_size=5)
    assert draws.shape == (len(X), 5)


@pytest.mark.drf
def test_drf_draws_are_seeded_by_random_state():
    """GREEN (opt-in, `-m drf`): DRF's weighted resampling is seeded from
    the estimator's own ``random_state`` — repeated draws from one fitted
    forest are identical; a different seed gives different draws (no
    hard-coded internal seed)."""
    pytest.importorskip('rpy2', reason='rpy2 unavailable — DRF tests skipped')

    from views_skstepshifter.distributional.drf import DistributionalRandomForestRegressor
    from views_skstepshifter.distributional.wrappers import drf_predict

    X, y = panel_xy()

    def fitted(seed):
        return DistributionalRandomForestRegressor(num_trees=10, random_state=seed).fit(X, y)

    drf = fitted(42)
    assert np.array_equal(drf_predict(drf, X, sample_size=20), drf_predict(drf, X, sample_size=20))
    assert not np.array_equal(
        drf_predict(drf, X, sample_size=20), drf_predict(fitted(7), X, sample_size=20)
    )


def test_model_rejects_wrong_shape_regressor_output(da, partitions):
    """RED: the model's own boundary check — a wrapper/estimator
    returning the wrong draw shape fails loudly rather than producing
    a silently misaligned frame."""
    from views_skstepshifter.models.distributional_model import SkDistributionalStepshifterModel

    from .conftest import make_config, train_window

    model = SkDistributionalStepshifterModel(make_config('dist_single'), partitions)
    model.fit(train_window(da))

    class WrongShapeRegressor:
        def predict(self, X, sample_size=5):
            return np.zeros((len(X), 3))

    model._models_by_target['y'][1] = WrongShapeRegressor()
    with pytest.raises(ValueError, match='draws with shape'):
        model.predict(da, 'forecasting')
