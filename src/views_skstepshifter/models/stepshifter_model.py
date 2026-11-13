from __future__ import annotations

import logging
from typing import Any

import numpy as np
import xarray as xr
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted
from tqdm import tqdm
from views_pipeline_core.managers.model import ForecastingModelManager

logger = logging.getLogger(__name__)


class SkStepshifterModel(BaseEstimator):
    """Stepshifter model that fits one point regressor per forecast step and target.

    This is the base class of the model family. The model for step ``s``
    learns to predict month ``t`` from the features at month ``t - s``.
    Forecasts are made from one or more origins after the end of the
    training window. The input is a (month, unit, feature) DataArray
    prepared by the manager. Fitting, the prediction loop and estimator
    seeding are implemented here and shared by all variants.
    Subclasses replace the estimator catalog and the per-step prediction,
    and the hurdle variants also replace the fit.

    Args:
        config (dict): Merged model config, already checked by the config gate.
        partitioner_dict (dict[str, list[int]]): The run's ``train`` and
            ``test`` month ranges.

    Attributes:
        steps: The configured forecast steps.
        targets: The configured target names.
        config: The merged model config.
        rng: Random generator seeded from ``rng_seed``, used for
            model-level sampling.
        is_fitted_: Set by ``fit`` once every estimator is trained;
            ``predict`` requires it.

    Methods:
        fit: Fit the estimators for all forecast steps and targets.
        predict: Generate predictions for all targets.
        _set_random_state: Set an estimator's ``random_state`` to the
            config's ``rng_seed``.
        _enforce_count_format: Validate predictions and convert them to
            non-negative integer counts.
        _resolve_reg_model: Return the estimator class for a point
            regressor name.
        _prepare_X_y_step: Build the feature matrix and labels for one
            forecast step.
        _fit_by_step: Fit one estimator per forecast step for a target.
        _predict_step: Predict one forecast step from the features at the
            forecast origin.
        _predict_sequence: Predict all forecast steps from one origin.
    """

    def __init__(self, config: dict, partitioner_dict: dict[str, list[int]]):
        self._config = config
        # extract run-relevant config
        self._steps = config['steps']
        self._train_start, self._train_end = partitioner_dict['train']
        self._test_start, self._test_end = partitioner_dict['test']
        self._reg = self._resolve_reg_model(config['model_reg'])
        self._reg_params = config['parameters']
        # setup storage of fitted models
        self._models_by_target: dict[str, dict[int, object]] = {}
        self._targets = config['regression_targets']

        self._rng_seed = config['rng_seed']
        self.rng = np.random.default_rng(self._rng_seed)

    def _set_random_state(self, estimator: BaseEstimator) -> BaseEstimator:
        """Set an estimator's ``random_state`` to the config's ``rng_seed``.

        This is the only way the seed reaches the estimators. Estimators
        without a ``random_state`` parameter are returned unchanged.
        """
        if 'random_state' in estimator.get_params():
            estimator.set_params(random_state=self._rng_seed)
        return estimator

    @staticmethod
    def _enforce_count_format(predictions: np.ndarray, *, target: str, step: int) -> np.ndarray:
        """Validate predictions and convert them to non-negative integer counts.

        Predictions are deliberately rounded to integers. The targets are fatality counts,
        and a fractional count has no meaning in practice. This also works in combination with
        the hurdle convention that its regression stage always predicts positive counts
        (zeros are merged in through the classifier). Every model variant applies
        this to its raw predictions.

        Args:
            predictions (np.ndarray): Raw predictions or draws.
            target (str): Target name, for the error message.
            step (int): Forecast step, for the error message.

        Returns:
            np.ndarray: The predictions clipped at zero and rounded to
            integers.

        Raises:
            ValueError: If any prediction is NaN or infinite.
        """
        if not np.isfinite(predictions).all():
            raise ValueError(
                f"Predictions for target '{target}' at step {step} contain NaN or infinity."
            )

        return np.rint(np.clip(predictions, 0, None))

    def _resolve_reg_model(self, func_name: str) -> type:
        """Return the estimator class for a point regressor name.

        Backends are imported lazily, so only the selected one has to be
        installed.

        Raises:
            ValueError: If the name is not a supported point regressor.
        """

        match func_name:
            case 'XGBRegressor':
                from xgboost import XGBRegressor

                return XGBRegressor
            case 'LGBMRegressor':
                from lightgbm.sklearn import LGBMRegressor

                return LGBMRegressor
            case 'RandomForestRegressor':
                from sklearn.ensemble import RandomForestRegressor

                return RandomForestRegressor
            case 'DummyRegressor':
                from sklearn.dummy import DummyRegressor

                return DummyRegressor
            case 'TabICLRegressor':
                from tabicl import TabICLRegressor

                return TabICLRegressor
            case _:
                raise ValueError(
                    f'Model {func_name} is not a valid point regression model or is not supported now. '
                    f'Change the model in the config file.'
                )

    def _prepare_X_y_step(
        self, da: xr.DataArray, step: int, target: str, data_threshold: int = 10000
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build the feature matrix and labels for one forecast step.

        Each label at month ``t`` is paired with the features at month
        ``t - step``, for every unit. All features are used, including the
        targets, which enter as their lagged values. The first ``step``
        months have no features that far back and provide no labels. Rows
        with a missing label or incomplete features are dropped.
        Stage-specific label handling, such as the hurdles' split at zero,
        happens after this, in ``_fit_by_step``.

        Args:
            da (xr.DataArray): Training data with dims (month, unit, feature).
            step (int): Forecast step, i.e. the covariate lag.
            target (str): Target column to use as the label.
            data_threshold (int): Minimum number of complete rows the
                step must provide.

        Returns:
            tuple[np.ndarray, np.ndarray]: Features of shape (rows, features)
            and labels of shape (rows,), one row per (month, unit).

        Raises:
            ValueError: If fewer than ``data_threshold`` complete rows
                remain.
        """
        # labels from month t, features from month t - step
        X = da.isel({self._time: slice(None, -step)})
        y = da.sel(feature=target).isel({self._time: slice(step, None)})
        X_step = X.values.reshape(-1, X.sizes['feature'])
        y_step = y.values.reshape(-1)

        keep = ~np.isnan(y_step)
        X_step, y_step = X_step[keep], y_step[keep]

        na_free = ~np.isnan(X_step).any(axis=1)
        if not na_free.all():
            n_dropped = int((~na_free).sum())
            logger.info(
                f"Step {step}, target '{target}': dropped {n_dropped} of "
                f'{len(X_step)} training rows with NaN features.'
            )
            X_step, y_step = X_step[na_free], y_step[na_free]
        # Guardrail: Minimum number of rows to fit on
        if len(X_step) < data_threshold:
            raise ValueError(
                f"Step {step}, target '{target}': fewer than {data_threshold} training rows "
                f'without NaN features — check the data input.'
            )
        return X_step, y_step

    def _fit_by_step(self, da: xr.DataArray, target: str) -> dict[int, Any]:
        """Fit one estimator per forecast step for a target.

        Args:
            da (xr.DataArray): Training data with dims (month, unit, feature).
            target (str): Target column to fit.

        Returns:
            dict[int, Any]: The fitted estimators, keyed by step.
        """
        step_models = {}
        for step in tqdm(self.steps, desc=f'fits for {target}'):
            X_step, y_step = self._prepare_X_y_step(da, step, target)
            model = self._set_random_state(self._reg(**self._reg_params))
            model.fit(X_step, y_step)
            step_models[step] = model
        return step_models

    def fit(self, da: xr.DataArray) -> None:
        """Fit the estimators for all forecast steps and targets.

        Args:
            da (xr.DataArray): Training data with dims (month, unit, feature),
                ending at the last month of the training window.

        Raises:
            ValueError: If a forecast step leaves fewer complete rows than
                the fit guardrail requires, or, in the hurdle variants,
                fewer positive rows.
        """
        self._time, self._level = da.dims[0], da.dims[1]
        # Store features so predict can check its input against the training data
        self._features = da['feature'].values

        for target in self.targets:
            self._models_by_target[target] = self._fit_by_step(da, target)

        self.is_fitted_ = True

    def _predict_step(
        self,
        step: int,
        feature_month: int,
        target: str,
        X: xr.DataArray,
    ) -> xr.DataArray:
        """Predict one forecast step from the features at the forecast origin.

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
            ValueError: If any prediction is NaN or infinite.
        """
        output_month = feature_month + step

        model = self._models_by_target[target][step]

        preds_raw = np.asarray(model.predict(X.values))  # type: ignore

        preds_raw = self._enforce_count_format(preds_raw, target=target, step=step)

        return xr.DataArray(
            data=preds_raw[np.newaxis, :],
            dims=[self._time, self._level],
            coords={
                self._time: [output_month],
                self._level: X[self._level].values,
            },
            name=f'pred_{target}',
        )

    def _predict_sequence(
        self,
        da: xr.DataArray,
        sequence_number: int,
        target: str,
    ) -> xr.DataArray:
        """Predict all forecast steps from one origin.

        Args:
            da (xr.DataArray): Input data with dims (month, unit, feature),
                covering the forecast origins.
            sequence_number (int): Offset of the origin after the end of the
                training window.
            target (str): Target to predict.

        Returns:
            xr.DataArray: The sequence's predictions over all steps,
            concatenated along the time dimension.

        Raises:
            ValueError: If any unit has a missing feature at the origin.
        """
        feature_month = self._train_end + sequence_number
        X = da.sel({self._time: feature_month})

        incomplete = np.isnan(X.values).any(axis=1)
        if incomplete.any():
            units = X[self._level].values[incomplete]
            raise ValueError(
                f'Origin {feature_month}: {len(units)} units have missing features, '
                f'check the preprocessing: {units.tolist()}'
            )

        preds_by_step = [self._predict_step(step, feature_month, target, X) for step in self.steps]
        return xr.concat(preds_by_step, dim=self._time)

    def predict(
        self, da: xr.DataArray, run_type: str, eval_type: str = 'standard'
    ) -> dict[str, list[xr.DataArray]] | dict[str, xr.DataArray]:
        """Generate predictions for all targets.

        The output structure matches the platform's prediction-frame
        contract, so the manager can convert it directly.

        Args:
            da (xr.DataArray): Input data with dims (month, unit, feature),
                covering the forecast origins.
            run_type (str): ``"forecasting"`` for a single forecast from the
                end of the training window; any other run type evaluates over
                all rolling origins.
            eval_type (str): Evaluation scheme; only ``"standard"`` is
                supported.

        Returns:
            dict[str, list[xr.DataArray]] | dict[str, xr.DataArray]: For
            forecasting, one array per target. For evaluation, a list of arrays
            per target, one per rolling origin.

        Raises:
            NotFittedError: If the model has not been fit.
            ValueError: If the features of ``da`` differ from those the model
                was fit on, in names or order, if a unit has missing features
                at a forecast origin, or if ``eval_type`` is not
                ``"standard"``.
        """
        check_is_fitted(self, 'is_fitted_')
        # The estimators see plain arrays, check that input matches training features
        features = da['feature'].values
        if not np.array_equal(features, self._features):
            raise ValueError(
                f'Input features {list(features)} differ from the features the model '
                f'was fit on {list(self._features)}, in names or order.'
            )

        if run_type != 'forecasting':
            if eval_type != 'standard':
                raise ValueError(
                    f"{eval_type} is not supported now. Please use 'standard' evaluation type."
                )

            total_sequence_number = ForecastingModelManager._resolve_evaluation_sequence_number(
                eval_type
            )
            predictions = {
                target: [
                    self._predict_sequence(da, sequence_number, target)
                    for sequence_number in range(total_sequence_number)
                ]
                for target in self.targets
            }
        else:
            predictions = {target: self._predict_sequence(da, 0, target) for target in self.targets}
        return predictions

    @property
    def steps(self) -> list[int]:
        """The configured forecast steps."""
        return self._steps

    @property
    def targets(self) -> list[str]:
        """The configured target names."""
        return self._targets

    @property
    def config(self) -> dict:
        """The merged model config."""
        return self._config
