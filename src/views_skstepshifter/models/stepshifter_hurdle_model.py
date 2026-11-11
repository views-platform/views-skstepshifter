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
    """Two-stage point model that combines a classifier and a regressor.

    Hurdle models handle zero-inflated counts in two stages. A classifier
    estimates the probability ``p`` that a unit has any events, and a
    regressor fit on the positive rows only estimates the count given that
    it does. The forecast is ``p * y_hat``, rounded to an integer. The
    two-stage fit and the classifier catalog are shared with the
    distributional hurdle. ``fit``, ``predict`` and ``save`` are inherited
    from ``SkStepshifterModel``.

    Args:
        config (dict): Merged model config, with ``model_clf``, ``model_reg``
            and ``parameters`` split into ``clf`` and ``reg``.
        partitioner_dict (dict[str, list[int]]): The run's ``train`` and
            ``test`` month ranges.

    Methods:
        _resolve_clf_model: Return the estimator class for a classifier
            name.
        _enforce_positive_count_predictions: Validate regression-stage
            predictions and convert them to positive integer counts.
        _fit_by_step: Fit the classifier and the regressor for each
            forecast step of a target.
        _predict_step: Predict one forecast step as the event probability
            times the predicted count.
    """

    def __init__(self, config: dict, partitioner_dict: dict[str, list[int]]):
        super().__init__(config, partitioner_dict)
        params = config['parameters']
        self._clf_params = params['clf']
        self._reg_params = params['reg']

        self._clf = self._resolve_clf_model(self._config['model_clf'])

    def _resolve_clf_model(self, func_name: str) -> type:
        """Return the estimator class for a classifier name.

        Backends are imported lazily, so only the selected one has to be
        installed.

        Raises:
            ValueError: If the name is not a supported classifier.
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
        """Validate regression-stage predictions and convert them to positive integer counts.

        The regressor estimates the count given that a unit has events, so
        its output is rounded and raised to at least 1. Zeros come only
        from the classifier. Both hurdle variants apply this before
        combining the two stages.

        Args:
            predictions (np.ndarray): Regressor predictions or draws.
            target (str): Target name, for error messages.
            step (int): Forecast step, for error messages.

        Returns:
            np.ndarray: The predictions as integers of at least 1.
        """
        # Hurdle convention: Hurdle regression stage always predicts positive counts,
        # zeros are merged in through the classifier in hurdle combination
        counts = self._enforce_count_format(predictions, target=target, step=step)
        return np.maximum(counts, 1)

    def _fit_by_step(self, target: str) -> dict[int, Any]:
        """Fit the classifier and the regressor for each forecast step of a target.

        The classifier is fit on all training rows to predict ``y > 0``.
        The regressor is fit on the positive rows only.

        Args:
            target (str): Target column to fit.

        Returns:
            dict[int, Any]: ``(classifier, regressor)`` pairs, keyed by step.

        Raises:
            ValueError: If a step has no positive training rows.
        """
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
        """Predict one forecast step as the event probability times the predicted count.

        Args:
            step (int): Forecast step; the prediction lands at
                ``feature_month + step``.
            feature_month (int): Forecast origin, the month the features are
                taken from.
            target (str): Target to predict.
            X (pd.DataFrame): Features at the forecast origin, one row per
                unit.

        Returns:
            xr.DataArray: Point predictions named ``pred_<target>``, with dims
            (month, unit).

        Raises:
            ValueError: If the stages return an unexpected shape.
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
