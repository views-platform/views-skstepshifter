"""Standardized prediction functions for the distributional regressors.

The distributional backends produce draws in different ways and return
them in different shapes. Each function here wraps one backend so that
all of them can be called as ``wrapper(model, X, sample_size)`` and return
a draw matrix of shape ``(len(X), sample_size)``. The draws stay in the
estimator's target space and are not rounded: the models invert the
target transform first and then convert to counts. The models look up the
wrapper for their regressor in ``DISTRIBUTIONAL_PREDICTION_WRAPPERS``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from views_skstepshifter.infrastructure.dummies import dummy_predict

if TYPE_CHECKING:
    # Type-only imports for the DISTRIBUTIONAL_PREDICTION_WRAPPERS annotations.
    from epicl import EpICLRegressor
    from quantile_forest import RandomForestQuantileRegressor
    from tabicl import TabICLRegressor
    from tabpfn import TabPFNRegressor

    from views_skstepshifter.distributional.drf import (
        DistributionalRandomForestRegressor,
    )
    from views_skstepshifter.distributional.kumo_tabular import KumoTabularRegressor
    from views_skstepshifter.distributional.ngboost import NGBRegressorWrapper


def quantile_midpoints(sample_size: int) -> list[float]:
    """Return evenly spaced quantile levels for drawing from a quantile regressor.

    The levels are the midpoints of ``sample_size`` equal-probability bins,
    so each draw represents the same share of the distribution and the
    levels avoid 0 and 1, where parametric tails give extreme values.

    Args:
        sample_size (int): Number of draws.

    Returns:
        list[float]: The levels ``(k + 0.5) / sample_size`` for ``k = 0 …
        sample_size - 1``.
    """
    return list((np.arange(sample_size) + 0.5) / sample_size)


def qrf_predict(qrf: RandomForestQuantileRegressor, X, sample_size: int) -> np.ndarray:
    """Return quantile regression forest predictions in the standard draw format.

    The draws are the forest's predicted quantiles at evenly spaced levels.
    """
    quantiles = quantile_midpoints(sample_size)
    y_hat = qrf.predict(X, quantiles=quantiles, interpolation='linear')
    return y_hat


def drf_predict(drf: DistributionalRandomForestRegressor, X, sample_size: int) -> np.ndarray:
    """Return distributional random forest predictions in the standard draw format.

    The draws are the quantiles, at evenly spaced levels, of the training
    targets weighted by the forest for each row.
    """
    quantiles = quantile_midpoints(sample_size)
    y_hat = drf.predict(X, functional='quantile', quantiles=quantiles)
    return y_hat[:, 0, :]  # (row, target, level), with the single target of a stepshifter model


def ngb_predict(ngb: NGBRegressorWrapper, X, sample_size: int) -> np.ndarray:
    """Return NGBoost predictions in the standard draw format.

    The draws are the quantiles, at evenly spaced levels, of the
    distribution NGBoost predicts for each row.
    """
    quantiles = quantile_midpoints(sample_size)
    y_hat = ngb.predict_quantiles(X, quantiles=quantiles)
    return y_hat


def tabicl_predict(model: TabICLRegressor, X, sample_size: int) -> np.ndarray:
    """Return TabICL regressor predictions in the standard draw format.

    The draws are TabICL's predicted quantiles at evenly spaced levels.
    """
    alphas = quantile_midpoints(sample_size)
    y_hat = np.asarray(model.predict(X, output_type='quantiles', alphas=alphas))
    return y_hat


def tabpfn_predict(model: TabPFNRegressor, X, sample_size: int) -> np.ndarray:
    """Return TabPFN regressor predictions in the standard draw format.

    The draws are TabPFN's predicted quantiles at evenly spaced levels.
    TabPFN returns one array per level, which become the draw columns.
    """
    quantiles = quantile_midpoints(sample_size)
    per_level = model.predict(X, output_type='quantiles', quantiles=quantiles)
    y_hat = np.column_stack(per_level)
    return y_hat


def epicl_predict(model: EpICLRegressor, X, sample_size: int) -> np.ndarray:
    """Return EpICL regressor predictions in the standard draw format.

    The draws are the quantiles, at evenly spaced levels, of each row's
    marginal predictive distribution. Serves ``KumoEpiRegressor`` too,
    whose marginals are Kumo-Tabular's.
    """
    alphas = quantile_midpoints(sample_size)
    y_hat = model.predict_quantiles(X, alphas=alphas)
    return y_hat


def kumo_tabular_predict(model: KumoTabularRegressor, X, sample_size: int) -> np.ndarray:
    """Return Kumo-Tabular regressor predictions in the standard draw format.

    The draws are Kumo-Tabular's predicted quantiles, interpolated to
    evenly spaced levels.
    """
    quantiles = quantile_midpoints(sample_size)
    y_hat = model.predict_quantiles(X, quantiles=quantiles)
    return y_hat


# Keyed by the config's regressor names, which must match the models' resolvers.
DISTRIBUTIONAL_PREDICTION_WRAPPERS = {
    'NGBoostRegressor': ngb_predict,
    'RandomForestQuantileRegressor': qrf_predict,
    'DistributionalRandomForestRegressor': drf_predict,
    'DummyDistributionalRegressor': dummy_predict,
    'TabICLQuantileRegressor': tabicl_predict,
    'TabPFNQuantileRegressor': tabpfn_predict,
    'EpICLQuantileRegressor': epicl_predict,
    'KumoEpiQuantileRegressor': epicl_predict,
    'KumoTabularQuantileRegressor': kumo_tabular_predict,
}
