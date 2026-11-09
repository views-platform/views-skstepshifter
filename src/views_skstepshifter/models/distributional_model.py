from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import xarray as xr

from views_skstepshifter.distributional.wrappers import (
    DISTRIBUTIONAL_PREDICTION_WRAPPERS,
)
from views_skstepshifter.models.stepshifter_model import SkStepshifterModel

logger = logging.getLogger(__name__)


class SkDistributionalStepshifterModel(SkStepshifterModel):
    """Distributional stepshifter: draw-valued outputs from natively
    distributional regressors.

    Inherits the point machinery (fit, data preparation, ``predict``
    scaffolding) and overrides the regressor catalog and the
    per-step/sequence prediction to emit ``pred_samples`` draws per
    cell instead of scalars.
    """

    def __init__(self, config, partitioner_dict):
        super().__init__(config, partitioner_dict)
        self._pred_samples = config['pred_samples']

    def _resolve_reg_model(self, func_name: str):
        """
        Lookup table for supported distributional regression models.

        The imports are lazy per branch (mirroring DISTRIBUTIONAL_PREDICTION_WRAPPERS' key
        set): a backend module is only imported when a config actually
        selects it.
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
        X: pd.DataFrame,
    ) -> xr.DataArray:
        """Draw-valued prediction for one step.

        Diagonal: the covariate snapshot at ``feature_month`` is the
        feature matrix, and the output lands at
        ``feature_month + step`` — ``pred_samples`` draws per (month,
        level) coordinate, dims ``(month_id, level, draws)``.

        Args:
            step: the forecast horizon.
            feature_month: the rolling-origin month the output lands
                relative to (``feature_month + step``).
            target: the target the output is named after.
            X: the feature snapshot at the origin, extracted once per
                sequence by ``_predict_sequence`` and shared by every
                step.

        Returns:
            An ``xr.DataArray`` named ``pred_<target>``.
        """
        output_month = feature_month + step

        model = self._models_by_target[target][step]

        preds_raw = np.asarray(
            DISTRIBUTIONAL_PREDICTION_WRAPPERS[self._config['model_reg']](
                model, X, self._pred_samples
            )
        )
        if preds_raw.shape != (len(X), self._pred_samples):
            raise ValueError(
                f'Distributional regressor for step {step} returned '
                f'draws with shape {preds_raw.shape}; expected '
                f'{(len(X), self._pred_samples)}. Check the wrapper.'
            )
        preds_raw = self._enforce_count_support(preds_raw, target=target, step=step)

        return xr.DataArray(
            data=preds_raw[np.newaxis, :, :],
            dims=[self._time, self._level, 'draws'],
            coords={
                self._time: [output_month],
                self._level: X.index.get_level_values(self._level).to_numpy(),
                'draws': np.arange(self._pred_samples),
            },
            name=f'pred_{target}',
        )

    def _predict_sequence(
        self,
        sequence_number,
        target: str,
    ) -> xr.DataArray:
        """One rolling-origin sequence as a native DataArray.

        The concatenated result is the model's canonical output: dims
        ``(month_id, level, draws)`` with ``pred_samples`` draws per
        (month, unit) cell. The views-frames boundary lives in the
        manager, never here.
        """
        feature_month = self._train_end + sequence_number
        X = self._df_processed.xs(feature_month, level=self._time, drop_level=False)[
            self._independent_variables
        ]

        preds_by_step = [self._predict_step(step, feature_month, target, X) for step in self._steps]
        return xr.concat(preds_by_step, dim=self._time)
