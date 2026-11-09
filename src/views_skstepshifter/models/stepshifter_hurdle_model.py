from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm

from views_skstepshifter.models.stepshifter_model import SkStepshifterModel

logger = logging.getLogger(__name__)


class SkStepshifterHurdleModel(SkStepshifterModel):
    """Two-stage point hurdle: a probabilistic binary classifier for
    P(target > 0) and a point regressor for E[y | y > 0], combined by
    the direct product ``p * y_hat``.

    This class owns the hurdle machinery shared with the distributional
    hurdle: the classifier resolver and the two-stage ``_fit_by_step``.
    ``_reg`` resolves through the point catalog inherited from the base.
    """

    def __init__(self, config: dict, partitioner_dict: dict[str, list[int]]):
        super().__init__(config, partitioner_dict)
        params = config['parameters']
        self._clf_params = params['clf']
        self._reg_params = params['reg']

        self._clf = self._resolve_clf_model(self._config['model_clf'])

    def _resolve_clf_model(self, func_name: str):
        """Lookup table for supported classification models.

        The imports are lazy per branch: a backend is only imported
        when a config actually selects it, at fit time.
        """

        match func_name:
            case 'XGBClassifier':
                from xgboost import XGBClassifier

                return XGBClassifier
            case 'RandomForestClassifier':
                from sklearn.ensemble import RandomForestClassifier

                return RandomForestClassifier
            case 'LGBMClassifier':
                from lightgbm.sklearn import LGBMClassifier

                return LGBMClassifier
            case 'DummyClassifier':
                from views_skstepshifter.infrastructure.dummies import (
                    PriorDummyClassifier,
                )

                return PriorDummyClassifier
            case 'TabICLClassifier':
                from tabicl import TabICLClassifier

                return TabICLClassifier
            case _:
                raise ValueError(
                    f'Model {func_name} is not a valid classifier model or is not supported now. '
                    f'Change the model in the config file.'
                )

    def _enforce_positive_count_predictions(
        self, predictions: np.ndarray, *, target: str, step: int
    ) -> np.ndarray:
        """Map positive-stage regressor output onto the support of
        ``y | y > 0``: positive integers.

        Shared by both hurdles and applied to the regressor output
        before the stages are combined. Runs the base count gate first
        (nonfinite rejection, clip, ``np.rint``), then raises every value
        to at least 1.
        """
        # Hurdle convention: Hurdle regression stage always predicts positive counts,
        # zeros are merged in through the classifier in hurdle combination
        counts = self._enforce_count_format(predictions, target=target, step=step)
        return np.maximum(counts, 1)

    def _fit_by_step(self, target: str) -> dict[int, Any]:
        hurdle_component_models = {}
        for step in tqdm(self._steps, desc=f'fits for {target}'):
            X_step, y_step = self._prepare_X_y_step(step, target)

            clf_model = self._set_random_state(self._clf(**self._clf_params))
            clf_model.fit(X_step, (y_step > 0).astype(int))

            positive = y_step > 0
            if not positive.any():
                raise ValueError(
                    f'No positive training observations for target '
                    f"'{target}' at step {step}; the positive stage "
                    f'cannot be fit.'
                )
            positive_model = self._set_random_state(self._reg(**self._reg_params))
            positive_model.fit(X_step.loc[positive], y_step.loc[positive])
            hurdle_component_models[step] = (clf_model, positive_model)
        return hurdle_component_models

    def _predict_step(
        self,
        step: int,
        feature_month: int,
        target: str,
        X: pd.DataFrame,
    ) -> xr.DataArray:
        """Hurdle point prediction for one step: ``p * y_hat``.

        Diagonal: the covariate snapshot at ``feature_month`` feeds both
        stages; the output lands at ``feature_month + step`` — a scalar
        per (month, level) coordinate, dims ``(month_id, level)``.

        Args:
            step: the forecast horizon.
            feature_month: the rolling-origin month the output lands
                relative to (``feature_month + step``).
            target: the target the output is named after.
            X: the feature snapshot at the origin, extracted once per
                sequence by ``_predict_sequence`` and shared by both
                stages and every step.

        Returns:
            An ``xr.DataArray`` named ``pred_<target>``.
        """
        output_month = feature_month + step

        clf, reg = self._models_by_target[target][step]

        preds_clf = np.asarray(clf.predict_proba(X)[:, 1])
        preds_reg = np.asarray(reg.predict(X))
        preds_reg = self._enforce_positive_count_predictions(preds_reg, target=target, step=step)
        preds = preds_clf * preds_reg
        if preds.shape != (len(X),):
            raise ValueError(
                f'Hurdle stages for step {step} produced predictions with '
                f'shape {preds.shape}; expected {(len(X),)}.'
            )
        preds = self._enforce_count_format(preds, target=target, step=step)

        return xr.DataArray(
            data=preds[np.newaxis, :],
            dims=[self._time, self._level],
            coords={
                self._time: [output_month],
                self._level: X.index.get_level_values(self._level).to_numpy(),
            },
            name=f'pred_{target}',
        )
