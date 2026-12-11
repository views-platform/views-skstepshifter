"""Scikit-learn compatible wrapper for NVIDIA's Kumo-Tabular regressor."""

from typing import Literal

import numpy as np
from sklearn.base import BaseEstimator, check_is_fitted

#: Kumo-Tabular's regression head predicts the quantiles at these levels.
KUMO_LEVELS = np.arange(1, 1000) / 1000

#: One network per size and device, shared by every estimator of the process.
_NETWORKS: dict = {}


def _network(size: str, device: str | None):
    """Return the shared Kumo-Tabular regression network for a size and device."""
    from sdm.models import KumoTabular

    key = (size, device)
    if key not in _NETWORKS:
        _NETWORKS[key] = KumoTabular(task='regression', size=size, device=device)
    return _NETWORKS[key]


class KumoTabularRegressor(BaseEstimator):
    """Scikit-learn compatible Kumo-Tabular regressor.

    Kumo-Tabular (``sdm.models.KumoTabular``) is an in-context foundation
    model that works on torch tensors and is seeded through a torch
    generator. This wrapper gives it the estimator interface the models
    construct, seed and fit: numpy input, a ``random_state`` that seeds the
    generator of the preprocessing ensemble, and quantiles at any levels.

    The network is not trained: it conditions on the training rows when it
    predicts. ``fit`` therefore only stores the rows, and every prediction
    runs them through the network together with the rows to predict. One
    network per size and device is shared by all estimators of the
    process, so a fitted estimator holds its rows and settings only. The
    regression head predicts 999 quantiles at the levels 0.001 to 0.999,
    averaged over the ensemble; other levels are interpolated linearly
    between them.

    Methods:
        fit: Store the training rows as the context of later predictions.
        predict: Return the mean of the predicted quantiles of each row.
        predict_quantiles: Return the predicted quantiles of each row at the given levels.
    """

    def __init__(
        self,
        size: Literal['small', 'medium', 'large'] = 'large',
        n_estimators: int = 8,
        estimator_batch_size: int | None = 1,
        device: str | None = None,
        random_state: int | None = None,
    ):
        self.size = size
        self.n_estimators = n_estimators
        self.estimator_batch_size = estimator_batch_size
        self.device = device
        self.random_state = random_state

    def fit(self, X, y) -> 'KumoTabularRegressor':
        """Store the training rows as the context of later predictions.

        Args:
            X (array-like): Training features.
            y (array-like): Training targets.

        Returns:
            KumoTabularRegressor: The fitted estimator.
        """
        self.X_ = np.asarray(X, dtype=np.float32)
        self.y_ = np.asarray(y, dtype=np.float32).reshape(-1, 1)
        return self

    def predict_quantiles(self, X, quantiles) -> np.ndarray:
        """Return the predicted quantiles of each row at the given levels.

        Args:
            X (array-like): Features of the rows to predict.
            quantiles (array-like): Levels in [0.001, 0.999]; levels outside
                are clipped to that range.

        Returns:
            np.ndarray: One row per row of ``X``, one column per level.
        """
        kumo_quantiles = self._kumo_quantiles(X)
        levels = np.clip(np.asarray(quantiles, dtype=float), KUMO_LEVELS[0], KUMO_LEVELS[-1])
        position = (levels - KUMO_LEVELS[0]) * 1000
        lower = np.floor(position).astype(int)
        upper = np.minimum(lower + 1, len(KUMO_LEVELS) - 1)
        weight = position - lower
        interpolated = kumo_quantiles[:, lower] * (1 - weight) + kumo_quantiles[:, upper] * weight
        return interpolated

    def predict(self, X) -> np.ndarray:
        """Return the mean of the predicted quantiles of each row.

        Args:
            X (array-like): Features of the rows to predict.

        Returns:
            np.ndarray: One value per row of ``X``.
        """
        mean = self._kumo_quantiles(X).mean(axis=1)
        return mean

    def _kumo_quantiles(self, X) -> np.ndarray:
        """Return Kumo-Tabular's 999 quantiles of each row, conditioned on the training rows."""
        import torch

        check_is_fitted(self, 'X_')
        network = _network(self.size, self.device)
        generator = torch.Generator()
        if self.random_state is not None:
            generator.manual_seed(self.random_state)
        network.fit(
            self._tensor(self.X_),
            self._tensor(self.y_),
            num_estimators=self.n_estimators,
            estimator_batch_size=self.estimator_batch_size,
            generator=generator,
        )
        prediction = network.predict(self._tensor(X))
        network.clear()
        return prediction.numerical.detach().cpu().numpy().astype(float)

    def _tensor(self, values):
        """Return values as a float32 tensor on the estimator's device."""
        import torch

        return torch.as_tensor(np.asarray(values, dtype=np.float32), device=self.device)
