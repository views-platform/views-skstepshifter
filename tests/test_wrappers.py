"""Distributional wrapper contracts: the (len(X), sample_size) draw
shape every model-level consumer checks at its estimator boundary.

QRF and NGBoost run in the default suite with tiny estimators (seconds
on the synthetic panel). DRF is skip-by-default: importing the DRF
module runs a CRAN install attempt when R's ``drf`` package is
missing — a network side effect a test suite must never reach. The
real-model TabPFN tests are opt-in too (``-m tabpfn``): they need the
licensed weights, downloaded with a Prior Labs token.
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


def test_ngb_predict_returns_unrounded_draw_matrix():
    """GREEN: the NGBoost wrapper returns (len(X), sample_size) draws from
    the predictive distribution, unrounded — rounding belongs to the
    model, after the inverse target transform."""
    from views_skstepshifter.distributional.ngboost import NGBRegressorWrapper
    from views_skstepshifter.distributional.wrappers import ngb_predict

    X, y = panel_xy()
    ngb = NGBRegressorWrapper(n_estimators=5, verbose=False, random_state=42)
    ngb.fit(X, y)
    draws = ngb_predict(ngb, X, sample_size=10)
    assert draws.shape == (len(X), 10)
    assert not np.array_equal(draws, np.rint(draws))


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
    """Stand-in for the quantile backends: records the requested levels and
    returns a fractional value for every quantile."""

    def predict(self, X, quantiles=None, alphas=None, **_):
        self.levels = np.asarray(quantiles if alphas is None else alphas)
        return np.full((len(X), len(self.levels)), 0.4)


class RecordingPerLevelQuantileModel(RecordingQuantileModel):
    """Stand-in for TabPFN, which returns one array per quantile level."""

    def predict(self, X, quantiles=None, **_):
        draws = super().predict(X, quantiles=quantiles)
        return list(draws.T)


QUANTILE_WRAPPERS = [
    ('qrf_predict', RecordingQuantileModel),
    ('tabicl_predict', RecordingQuantileModel),
    ('tabpfn_predict', RecordingPerLevelQuantileModel),
]


@pytest.mark.parametrize('wrapper, stand_in', QUANTILE_WRAPPERS)
@pytest.mark.parametrize('sample_size', [1, 10])
def test_quantile_wrappers_request_bin_midpoints(wrapper, stand_in, sample_size):
    """BEIGE: every grid backend requests the midpoints of ``sample_size``
    equal-probability bins, ``(k + 0.5) / sample_size`` — never the 0 and 1
    quantiles — and returns a (len(X), sample_size) draw matrix."""
    from views_skstepshifter.distributional import wrappers

    model = stand_in()
    draws = getattr(wrappers, wrapper)(model, np.zeros((3, 2)), sample_size=sample_size)
    expected = (np.arange(sample_size) + 0.5) / sample_size
    np.testing.assert_allclose(model.levels, expected)
    assert draws.shape == (3, sample_size)


@pytest.mark.parametrize('wrapper, stand_in', QUANTILE_WRAPPERS)
def test_quantile_wrappers_leave_draws_unrounded(wrapper, stand_in):
    """GREEN: the quantile wrappers pass the backend's quantiles through
    unrounded — rounding belongs to the model, after the inverse target
    transform."""
    from views_skstepshifter.distributional import wrappers

    draws = getattr(wrappers, wrapper)(stand_in(), np.zeros((3, 2)), sample_size=4)
    assert np.allclose(draws, 0.4)


class LevelValuedTabPFN:
    """Stand-in for TabPFN whose every prediction equals its quantile level."""

    def predict(self, X, quantiles=None, **_):
        return [np.full(len(X), level) for level in quantiles]


@pytest.mark.parametrize('n_rows', [3, 4, 5])
def test_tabpfn_predict_puts_each_level_in_its_own_column(n_rows):
    """BEIGE: TabPFN's per-level arrays become the draw columns, never the
    rows — including when the row count equals the number of levels, where
    a transposed matrix would still have the right shape."""
    from views_skstepshifter.distributional.wrappers import tabpfn_predict

    draws = tabpfn_predict(LevelValuedTabPFN(), np.zeros((n_rows, 2)), sample_size=4)
    expected = np.tile((np.arange(4) + 0.5) / 4, (n_rows, 1))
    np.testing.assert_allclose(draws, expected)


@pytest.mark.tabpfn
def test_tabpfn_predict_returns_seeded_draw_matrix():
    """GREEN (opt-in): the TabPFN wrapper returns (len(X), sample_size)
    draws, non-decreasing across the quantile levels, and the same
    ``random_state`` reproduces them."""
    pytest.importorskip('tabpfn', reason='tabpfn unavailable — install the tabpfn extra')
    from tabpfn import TabPFNRegressor
    from views_skstepshifter.distributional.wrappers import tabpfn_predict

    X, y = panel_xy()

    def draws():
        model = TabPFNRegressor(n_estimators=1, random_state=42, device='cpu')
        model.fit(X, y)
        return tabpfn_predict(model, X, sample_size=10)

    first = draws()
    assert first.shape == (len(X), 10)
    assert np.all(np.diff(first, axis=1) >= 0)
    np.testing.assert_array_equal(first, draws())


@pytest.mark.tabpfn
def test_tabpfn_zero_inflated_preset_draws_exact_zeros():
    """GREEN (opt-in): with ``presets="zero_inflated"`` on a target with
    many zeros, the low quantile levels decode to exact zeros and no draw
    is negative or above the largest training target."""
    pytest.importorskip('tabpfn', reason='tabpfn unavailable — install the tabpfn extra')
    from tabpfn import TabPFNRegressor
    from views_skstepshifter.distributional.wrappers import tabpfn_predict

    rng = np.random.default_rng(5)
    X = rng.normal(size=(300, 2))
    y = np.where(rng.random(300) < 0.6, 0.0, np.exp(rng.normal(2, 1, 300)))
    model = TabPFNRegressor(n_estimators=1, random_state=42, device='cpu', presets='zero_inflated')
    model.fit(X, y)
    draws = tabpfn_predict(model, X, sample_size=10)
    assert np.any(draws == 0)
    assert np.all(draws >= 0)
    assert np.all(draws <= y.max())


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
