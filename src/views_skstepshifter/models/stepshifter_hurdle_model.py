from __future__ import annotations

import logging
from typing import Any

import numpy as np
import xarray as xr
from tqdm import tqdm

from views_skstepshifter.infrastructure.tabpfn import share_tabpfn_models
from views_skstepshifter.models.stepshifter_model import SkStepshifterModel

logger = logging.getLogger(__name__)


class SkStepshifterHurdleModel(SkStepshifterModel):
    """Two-stage point model that combines a classifier and a regressor.

    Hurdle models handle zero-inflated counts in two stages. A classifier
    estimates the probability ``p`` that a unit has any events, and a
    regressor fit on the positive rows only estimates the count given that
    it does, floored at 1. The forecast is ``p * y_hat``, rounded to an
    integer. The
    two-stage fit and the classifier catalog are shared with the
    distributional hurdle. ``fit`` and ``predict`` are inherited from
    ``SkStepshifterModel``.

    Args:
        config (dict): Merged model config, with ``model_clf`` and
            ``model_reg``.
        parameters (dict): Stage keyword arguments, resolved by the manager,
            in the shape ``{"clf": {...}, "reg": {...}}``.

    Methods:
        _resolve_clf_model: Return the estimator class for a classifier
            name.
        _fit_by_step: Fit the classifier and the regressor for each
            forecast step of a target.
        _predict_step: Predict one forecast step as the event probability
            times the predicted count.
    """

    def __init__(self, config: dict, parameters: dict):
        super().__init__(config, parameters)
        # overwrite standard single dict reg_params
        self._clf_params = parameters['clf']
        self._reg_params = parameters['reg']

        self._clf = self._resolve_clf_model(config['model_clf'])

    def _resolve_clf_model(self, func_name: str) -> type:
        """Return the estimator class for a classifier name.

        Backends are imported lazily, so only the selected one has to be
        installed.

        Raises:
            ValueError: If the name is not a supported classifier.
        """

        match func_name:
            case 'SkXGBClassifier':
                from xgboost import XGBClassifier

                return XGBClassifier
            case 'SkRandomForestClassifier':
                from sklearn.ensemble import RandomForestClassifier

                return RandomForestClassifier
            case 'SkLGBMClassifier':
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
            case 'TabPFNClassifier':
                share_tabpfn_models()
                from tabpfn import TabPFNClassifier

                return TabPFNClassifier
            case _:
                raise ValueError(
                    f'Model {func_name} is not a valid classifier model or is not supported now. '
                    f'Change the model in the config file.'
                )

    def _fit_by_step(
        self, X: xr.DataArray, y: xr.DataArray, target: str, pos_threshold: int = 100
    ) -> dict[int, Any]:
        """Fit the classifier and the regressor for each forecast step of a target.

        The classifier is fit on all training rows to predict ``y > 0``.
        The regressor is fit on the positive rows only.

        Args:
            X (xr.DataArray): Training features with dims (month, unit,
                feature).
            y (xr.DataArray): The target column's labels, in the declared
                transform's space, with dims (month, unit).
            target (str): Target column name, for progress and error
                messages.
            pos_threshold (int): Minimum number of positive rows the step
                must provide.

        Returns:
            dict[int, Any]: ``(classifier, regressor)`` pairs, keyed by step.

        Raises:
            ValueError: If a step has fewer than ``pos_threshold`` positive
                training rows.
        """
        hurdle_component_models = {}
        for step in tqdm(self._steps, desc=f'fits for {target}'):
            X_step, y_step = self._prepare_X_y_step(X, y, step, target)

            clf_model = self._set_random_state(self._clf(**self._clf_params))
            clf_model.fit(X_step, (y_step > 0).astype(int))

            positive = y_step > 0
            if positive.sum() < pos_threshold:
                raise ValueError(
                    f'Fewer than {pos_threshold} positive training observations for target '
                    f"'{target}' at step {step}; the positive stage will not be fit. "
                    'Check the data or lower this threshold in the implementation.'
                )
            positive_model = self._set_random_state(self._reg(**self._reg_params))
            positive_model.fit(X_step[positive], y_step[positive])
            hurdle_component_models[step] = (clf_model, positive_model)
        return hurdle_component_models

    def _predict_step(
        self,
        step: int,
        feature_month: int,
        target: str,
        X: xr.DataArray,
    ) -> xr.DataArray:
        """Predict one forecast step as the event probability times the predicted count.

        Args:
            step (int): Forecast step; the prediction lands at
                ``feature_month + step``.
            feature_month (int): Forecast origin, the month the features are
                taken from.
            target (str): Target to predict.
            X (xr.DataArray): Features at the forecast origin, with dims
                (unit, feature).

        Returns:
            xr.DataArray: Point predictions named ``pred_<target>``, with dims
            (month, unit).

        Raises:
            ValueError: If the stages return an unexpected shape.
        """
        output_month = feature_month + step

        clf, reg = self._models_by_target[target][step]

        preds_clf = np.asarray(clf.predict_proba(X.values)[:, 1])

        preds_reg = np.asarray(reg.predict(X.values))
        preds_reg = self._inverse_target_transform(preds_reg)
        # The regression stage estimates E[y | y > 0], which is at least 1 for counts;
        # zeros come from the classifier.
        preds_reg = np.maximum(preds_reg, 1)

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
                self._level: X[self._level].values,
            },
            name=f'pred_{target}',
        )
