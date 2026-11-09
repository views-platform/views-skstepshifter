from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from views_skstepshifter.infrastructure.dummies import dummy_predict

if TYPE_CHECKING:
    # Type-only imports for the DISTRIBUTIONAL_PREDICTION_WRAPPERS annotations.
    from quantile_forest import RandomForestQuantileRegressor
    from tabicl import TabICLRegressor

    from views_skstepshifter.distributional.drf import (
        DistributionalRandomForestRegressor,
    )
    from views_skstepshifter.distributional.ngboost import NGBRegressorWrapper


def qrf_predict(qrf: RandomForestQuantileRegressor, X, sample_size: int) -> np.ndarray:
    """Wrapper function to ensure consistent prediction output of shape(len(X),
    sample_size) for Quantile Random Forest."""
    y_hat = qrf.predict(
        X, quantiles=list(np.linspace(0, 1, sample_size)), interpolation='linear'
    ).round(0)
    return y_hat


def drf_predict(drf: DistributionalRandomForestRegressor, X, sample_size: int) -> np.ndarray:
    """Wrapper function to ensure consistent prediction output of shape(len(X),
    sample_size) for Distributional Random Forest."""
    y_hat = drf.predict(X, functional='sample', n_samples=sample_size)
    y_hat = y_hat.squeeze()  # type: ignore
    return y_hat


def ngb_predict(ngb: NGBRegressorWrapper, X, sample_size: int) -> np.ndarray:
    """Wrapper function to ensure consistent prediction output of shape(len(X),
    sample_size) for NGBoost."""
    y_hat = ngb.predict(X, sample_size=sample_size)
    # predicted output includes 0 - replace with 1 in line with the non-zero prediction logic
    # expected by the hurdle combination strategies.
    y_hat[y_hat < 1] = 1
    return y_hat


def tabicl_predict(model: TabICLRegressor, X, sample_size: int) -> np.ndarray:
    """Wrapper function to ensure consistent prediction output of shape(len(X),
    sample_size) for TabICL via its quantile output type."""
    alphas = list(np.linspace(0.0, 1.0, sample_size))
    y_hat = np.asarray(model.predict(X, output_type='quantiles', alphas=alphas)).round(0)
    return y_hat


# unify predict signature across different distributional regressors
DISTRIBUTIONAL_PREDICTION_WRAPPERS = {
    'NGBoostRegressor': ngb_predict,
    'RandomForestQuantileRegressor': qrf_predict,
    'DistributionalRandomForestRegressor': drf_predict,
    'DummyDistributionalRegressor': dummy_predict,
    'TabICLQuantileRegressor': tabicl_predict,
}
