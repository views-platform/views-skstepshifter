from __future__ import annotations

import logging

import numpy as np
import xarray as xr

from views_skstepshifter.distributional.wrappers import (
    DISTRIBUTIONAL_PREDICTION_WRAPPERS,
)
from views_skstepshifter.infrastructure.tabpfn import share_tabpfn_models
from views_skstepshifter.models.stepshifter_model import SkStepshifterModel

logger = logging.getLogger(__name__)


class SkDistributionalStepshifterModel(SkStepshifterModel):
    """Stepshifter model that predicts a sample of draws for each unit and month.

    It uses regressors that estimate a predictive distribution for each
    row, so every forecast includes its uncertainty. Fitting and the
    prediction loop are inherited from ``SkStepshifterModel``; only the
    estimator catalog and the per-step prediction differ.

    Args:
        config (dict): Merged model config, including ``n_posterior_samples``.
        parameters (dict): Estimator keyword arguments, resolved by the
            manager.

    Methods:
        _resolve_reg_model: Return the estimator class for a
            distributional regressor name.
        _order_draws: Order each cell's draws per the declared
            ``draw_order``.
        _predict_step: Predict a sample of draws per unit for one forecast
            step.
    """

    def __init__(self, config: dict, parameters: dict):
        super().__init__(config, parameters)
        self._n_posterior_samples = config['n_posterior_samples']
        self._model_reg = config['model_reg']
        self._draw_order = config['draw_order']

    def _order_draws(
        self, draws: np.ndarray, *, step: int, feature_month: int, target: str
    ) -> None:
        """Order each cell's draws in place per the declared ``draw_order``.

        Both orders are permutations within a cell, so the per-cell
        distribution is unchanged. ``"randomized"`` permutes every cell
        independently, with a generator derived from ``rng_seed``, the
        target, the origin and the step: draw positions carry no information
        across cells, steps, origins or targets, and the same seed still
        reproduces the same forecast. ``draws`` is modified in place; both
        call sites pass freshly built arrays.

        Args:
            draws (np.ndarray): Integer draws, with the draws on the last
                axis.
            step (int): Forecast step of the draws.
            feature_month (int): Forecast origin of the draws.
            target (str): Target of the draws.
        """
        if self._draw_order == 'sorted':
            draws.sort(axis=-1)
            return
        # A generator per call, separate from the modelling pseudorandomness
        # and distinct for every target, origin and step
        seed = [self._rng_seed, self.targets.index(target), feature_month, step]
        rng = np.random.default_rng(seed)
        rng.permuted(draws, axis=-1, out=draws)

    def _resolve_reg_model(self, func_name: str) -> type:
        """Return the estimator class for a distributional regressor name.

        The names match the keys of ``DISTRIBUTIONAL_PREDICTION_WRAPPERS``,
        which provide the matching prediction functions. Backends are
        imported lazily.

        Raises:
            ValueError: If the name is not a supported distributional
                regressor.
        """

        match func_name:
            case 'NGBoostRegressor':
                from views_skstepshifter.distributional.ngboost import (
                    NGBRegressorWrapper,
                )

                return NGBRegressorWrapper
            case 'RandomForestQuantileRegressor':
                from quantile_forest import RandomForestQuantileRegressor

                return RandomForestQuantileRegressor
            case 'DistributionalRandomForestRegressor':
                from views_skstepshifter.distributional.drf import (
                    DistributionalRandomForestRegressor,
                )

                return DistributionalRandomForestRegressor
            case 'DummyDistributionalRegressor':
                from views_skstepshifter.infrastructure.dummies import (
                    EmpiricalDummyRegressor,
                )

                return EmpiricalDummyRegressor
            case 'TabICLQuantileRegressor':
                from tabicl import TabICLRegressor

                return TabICLRegressor
            case 'TabPFNQuantileRegressor':
                share_tabpfn_models()
                from tabpfn import TabPFNRegressor

                return TabPFNRegressor
            case 'EpICLQuantileRegressor':
                from epicl import EpICLRegressor

                return EpICLRegressor
            case 'KumoEpiQuantileRegressor':
                from epicl import KumoEpiRegressor

                return KumoEpiRegressor
            case 'KumoTabularQuantileRegressor':
                from views_skstepshifter.distributional.kumo_tabular import (
                    KumoTabularRegressor,
                )

                return KumoTabularRegressor
            case _:
                raise ValueError(
                    f'Model {func_name} is not a valid forecasting model or is not supported now. '
                    f'Change the model in the config file.'
                )

    def _predict_step(
        self,
        step: int,
        feature_month: int,
        target: str,
        X: xr.DataArray,
    ) -> xr.DataArray:
        """Predict a sample of draws per unit for one forecast step.

        Args:
            step (int): Forecast step; the prediction lands at
                ``feature_month + step``.
            feature_month (int): Forecast origin, the month the features are
                taken from.
            target (str): Target to predict.
            X (xr.DataArray): Features at the forecast origin, with dims
                (unit, feature).

        Returns:
            xr.DataArray: ``n_posterior_samples`` draws per unit, named
            ``pred_<target>``, with dims (month, unit, draws).

        Raises:
            ValueError: If the prediction function returns an unexpected
                shape.
        """
        output_month = feature_month + step

        model = self._models_by_target[target][step]

        preds_raw = np.asarray(
            DISTRIBUTIONAL_PREDICTION_WRAPPERS[self._model_reg](
                model, X.values, self._n_posterior_samples
            )
        )
        if preds_raw.shape != (len(X), self._n_posterior_samples):
            raise ValueError(
                f'Distributional regressor for step {step} returned '
                f'draws with shape {preds_raw.shape}; expected '
                f'{(len(X), self._n_posterior_samples)}. Check the wrapper.'
            )
        preds_raw = self._inverse_target_transform(preds_raw)
        preds_raw = self._enforce_count_format(preds_raw, target=target, step=step)
        self._order_draws(preds_raw, step=step, feature_month=feature_month, target=target)

        return xr.DataArray(
            data=preds_raw[np.newaxis, :, :],
            dims=[self._time, self._level, 'draws'],
            coords={
                self._time: [output_month],
                self._level: X[self._level].values,
                'draws': np.arange(self._n_posterior_samples),
            },
            name=f'pred_{target}',
        )
