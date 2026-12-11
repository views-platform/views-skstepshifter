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


@pytest.mark.parametrize('dist', ['LogNormal', 'Normal', 'Exponential'])
def test_ngb_draws_are_the_predicted_distributions_quantiles(dist):
    """GREEN: for every distribution family the wrapper offers, NGBoost's
    draws are its predicted distribution's quantiles at the bin
    midpoints, one row per data point, ascending within the row, and
    unaffected by numpy's global random state."""
    from views_skstepshifter.distributional.ngboost import NGBRegressorWrapper
    from views_skstepshifter.distributional.wrappers import ngb_predict

    X, y = panel_xy()
    ngb = NGBRegressorWrapper(n_estimators=5, verbose=False, random_state=42, dist=dist).fit(X, y)
    np.random.seed(0)
    draws = ngb_predict(ngb, X, sample_size=8)
    np.random.seed(99)
    assert np.array_equal(draws, ngb_predict(ngb, X, sample_size=8))

    levels = (np.arange(8) + 0.5) / 8
    dist_of_row = ngb.estimator_.pred_dist(X[:1])
    np.testing.assert_allclose(draws[0], dist_of_row.ppf(levels).ravel())
    assert np.all(np.diff(draws, axis=1) > 0)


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


class RecordingNGBModel(RecordingQuantileModel):
    """Stand-in for the NGBoost wrapper, which returns quantiles from ``predict_quantiles``."""

    def predict_quantiles(self, X, quantiles=None):
        return self.predict(X, quantiles=quantiles)


class RecordingDRFModel(RecordingQuantileModel):
    """Stand-in for the DRF wrapper, which returns (row, target, level) quantiles."""

    def predict(self, X, functional=None, quantiles=None, **_):
        assert functional == 'quantile'
        return super().predict(X, quantiles=quantiles)[:, None, :]


class RecordingPerLevelQuantileModel(RecordingQuantileModel):
    """Stand-in for TabPFN, which returns one array per quantile level."""

    def predict(self, X, quantiles=None, **_):
        draws = super().predict(X, quantiles=quantiles)
        return list(draws.T)


class RecordingEpICLModel(RecordingQuantileModel):
    """Stand-in for the EpICL regressors, which return quantiles from ``predict_quantiles(X, alphas)``."""

    def predict_quantiles(self, X, alphas=None):
        return self.predict(X, alphas=alphas)


class RecordingKumoTabularModel(RecordingQuantileModel):
    """Stand-in for the Kumo-Tabular wrapper, which returns quantiles from ``predict_quantiles(X, quantiles)``."""

    def predict_quantiles(self, X, quantiles=None):
        return self.predict(X, quantiles=quantiles)


QUANTILE_WRAPPERS = [
    ('qrf_predict', RecordingQuantileModel),
    ('ngb_predict', RecordingNGBModel),
    ('drf_predict', RecordingDRFModel),
    ('tabicl_predict', RecordingQuantileModel),
    ('tabpfn_predict', RecordingPerLevelQuantileModel),
    ('epicl_predict', RecordingEpICLModel),
    ('kumo_tabular_predict', RecordingKumoTabularModel),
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
    (len(X), sample_size) quantiles of the fitted forest's weighted targets.

    Opt-in like every DRF test: it needs R with the drf package, and
    importing the DRF module installs drf from CRAN if it is missing — a
    network side effect the default suite must never reach."""
    pytest.importorskip('rpy2', reason='rpy2 unavailable — DRF tests skipped')

    from views_skstepshifter.distributional.drf import DistributionalRandomForestRegressor
    from views_skstepshifter.distributional.wrappers import drf_predict

    X, y = panel_xy()
    drf = DistributionalRandomForestRegressor(num_trees=30, random_state=42)
    drf.fit(X, y)
    draws = drf_predict(drf, X, sample_size=5)
    assert draws.shape == (len(X), 5)


@pytest.mark.drf
def test_drf_draws_are_reproducible_from_random_state():
    """GREEN (opt-in, `-m drf`): DRF's draws come from the estimator's own
    ``random_state`` — repeated draws from one fitted forest are
    identical; a different seed gives different draws (no hard-coded
    internal seed)."""
    pytest.importorskip('rpy2', reason='rpy2 unavailable — DRF tests skipped')

    from views_skstepshifter.distributional.drf import DistributionalRandomForestRegressor
    from views_skstepshifter.distributional.wrappers import drf_predict

    X, y = panel_xy()

    def fitted(seed):
        return DistributionalRandomForestRegressor(num_trees=30, random_state=seed).fit(X, y)

    drf = fitted(42)
    assert np.array_equal(drf_predict(drf, X, sample_size=20), drf_predict(drf, X, sample_size=20))
    assert not np.array_equal(
        drf_predict(drf, X, sample_size=20), drf_predict(fitted(7), X, sample_size=20)
    )


@pytest.mark.drf
def test_drf_fits_with_the_same_seed_are_identical_above_5000_rows():
    """RED (opt-in, `-m drf`): above 5,000 training rows, drf's default
    bandwidth comes from a subsample drawn with R's own generator, which
    drf's seed does not reach. Two fits with the same ``random_state``
    must still give identical forest weights."""
    pytest.importorskip('rpy2', reason='rpy2 unavailable — DRF tests skipped')

    from views_skstepshifter.distributional.drf import DistributionalRandomForestRegressor

    rng = np.random.default_rng(0)
    X = rng.normal(size=(6000, 3))
    y = np.exp(X[:, 0] + rng.normal(size=6000))

    def weights():
        drf = DistributionalRandomForestRegressor(num_trees=30, random_state=42).fit(X, y)
        return drf.predict(X[:20], functional='weights')

    assert np.array_equal(weights(), weights())


@pytest.mark.drf
@pytest.mark.parametrize(
    ('values', 'weights', 'levels', 'expected'),
    [
        ([0, 0, 0, 1, 1, 2, 5, 7, 17, 20], None, [0.25, 1 / 3, 0.6, 0.8, 0.95], [0, 1, 2, 7, 20]),
        ([1, 9, 10], [0.5, 0, 0.5], [0.4, 0.5, 0.6], [1, 1, 10]),
        ([0, 5, 5], [0.2, 0.1, 0.7], [0.2, 0.25], [0, 5]),
        ([0, 5, 5], [0.2, 0.7, 0.1], [0.2, 0.25], [0, 5]),
        ([9, 1, 10], [0, 0.5, 0.5], [0.0], [1]),
    ],
)
def test_weighted_quantile_is_the_weighted_distributions_quantile_function(
    values, weights, levels, expected
):
    """BEIGE (opt-in, `-m drf`): the weighted quantile is the smallest value
    whose cumulative weight reaches the level — equal weights match numpy's
    ``inverted_cdf``, a zero-weight value never appears or shifts the
    result, even at level 0, and the order of tied values does not matter."""
    pytest.importorskip('rpy2', reason='rpy2 unavailable — DRF tests skipped')

    from views_skstepshifter.distributional.drf import w_quantile

    np.testing.assert_array_equal(w_quantile(values, levels, sample_weight=weights), expected)
    if weights is None:
        np.testing.assert_array_equal(expected, np.quantile(values, levels, method='inverted_cdf'))


@pytest.mark.drf
def test_drf_refuses_fewer_than_30_trees():
    """RED (opt-in, `-m drf`): below 30 trees, drf's default ci.group.size is
    0 and R crashes the whole process; the wrapper refuses before reaching
    R, naming the limit."""
    pytest.importorskip('rpy2', reason='rpy2 unavailable — DRF tests skipped')

    from views_skstepshifter.distributional.drf import DistributionalRandomForestRegressor

    X, y = panel_xy()
    with pytest.raises(ValueError, match='at least 30'):
        DistributionalRandomForestRegressor(num_trees=29, random_state=42).fit(X, y)


class FakeKumoNetwork:
    """Stand-in for the shared Kumo-Tabular network: records its fit and
    predicts each row's quantile at level ``q`` as ``row_offset + q``."""

    def fit(self, x, y, num_estimators=None, estimator_batch_size=None, generator=None):
        self.fitted = {
            'x': x,
            'y': y,
            'num_estimators': num_estimators,
            'seed': generator.initial_seed(),
        }

    def predict(self, x):
        import torch
        from views_skstepshifter.distributional.kumo_tabular import KUMO_LEVELS

        offsets = x[:, :1].double()
        numerical = offsets + torch.as_tensor(KUMO_LEVELS)[None, :]
        return type('Prediction', (), {'numerical': numerical})()

    def clear(self):
        self.cleared = True


@pytest.fixture
def fake_kumo(monkeypatch):
    from views_skstepshifter.distributional import kumo_tabular

    network = FakeKumoNetwork()
    monkeypatch.setattr(kumo_tabular, '_network', lambda size, device: network)
    return network


def test_kumo_tabular_conditions_on_the_training_rows_with_its_seed(fake_kumo):
    """GREEN: each prediction conditions the shared network on the stored
    training rows, with the estimator's ensemble size and a generator
    seeded by its ``random_state``, and clears the network afterwards."""
    from views_skstepshifter.distributional.kumo_tabular import KumoTabularRegressor

    X, y = panel_xy()
    model = KumoTabularRegressor(n_estimators=3, random_state=11).fit(X, y)
    model.predict(X[:4])
    np.testing.assert_allclose(fake_kumo.fitted['x'].numpy(), X.astype(np.float32))
    np.testing.assert_allclose(fake_kumo.fitted['y'].numpy().ravel(), y)
    assert fake_kumo.fitted['num_estimators'] == 3
    assert fake_kumo.fitted['seed'] == 11
    assert fake_kumo.cleared


@pytest.mark.parametrize('levels', [[0.001, 0.5, 0.999], [0.0015, 0.25, 0.7505], [0.0, 1.0]])
def test_kumo_tabular_interpolates_between_its_999_quantiles(fake_kumo, levels):
    """BEIGE: levels on Kumo-Tabular's grid return its quantiles, levels
    between grid points are interpolated linearly, and levels beyond 0.001
    and 0.999 are clipped to them."""
    from views_skstepshifter.distributional.kumo_tabular import KumoTabularRegressor

    X = np.array([[0.0, 1.0], [10.0, 1.0]])
    model = KumoTabularRegressor().fit(X, np.ones(2))
    quantiles = model.predict_quantiles(X, quantiles=levels)
    expected = X[:, :1] + np.clip(levels, 0.001, 0.999)[None, :]
    np.testing.assert_allclose(quantiles, expected, atol=1e-6)


def test_kumo_tabular_point_prediction_is_the_mean_of_its_quantiles(fake_kumo):
    """GREEN: the point prediction is the mean of the 999 quantiles."""
    from views_skstepshifter.distributional.kumo_tabular import KUMO_LEVELS, KumoTabularRegressor

    X = np.array([[2.0, 0.0]])
    model = KumoTabularRegressor().fit(X, np.ones(1))
    np.testing.assert_allclose(model.predict(X), 2.0 + KUMO_LEVELS.mean(), atol=1e-6)


def test_kumo_tabular_estimator_pickles_without_the_network(fake_kumo):
    """RED: a fitted estimator carries its training rows and settings only;
    the network stays shared at module level, so an artifact of many steps
    does not hold one network copy per step."""
    import pickle

    from views_skstepshifter.distributional.kumo_tabular import KumoTabularRegressor

    X, y = panel_xy()
    model = KumoTabularRegressor(random_state=1).fit(X, y)
    model.predict(X[:2])
    restored = pickle.loads(pickle.dumps(model))
    assert set(vars(restored)) == {
        'size',
        'n_estimators',
        'estimator_batch_size',
        'device',
        'random_state',
        'X_',
        'y_',
    }
