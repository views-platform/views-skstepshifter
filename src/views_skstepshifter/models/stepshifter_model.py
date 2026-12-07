from __future__ import annotations

import logging
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import xarray as xr
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted
from tqdm import tqdm

from views_skstepshifter.infrastructure.tabpfn import share_tabpfn_models

logger = logging.getLogger(__name__)

# LightGBM records generated feature names even when fit on arrays, so sklearn
# warns on every array predict although fit and predict inputs match.
warnings.filterwarnings(
    'ignore',
    message='X does not have valid feature names, but LGBM.* was fitted with feature names',
    category=UserWarning,
)


# Target transform functions
def _identity(values: xr.DataArray | np.ndarray) -> xr.DataArray | np.ndarray:
    """Return the values unchanged."""
    return values


def _log1p(values: xr.DataArray | np.ndarray) -> xr.DataArray | np.ndarray:
    """Return ``log1p`` of the values, rejecting negative labels."""
    if np.any(values < 0):
        raise ValueError('log1p target transform received negative labels')
    return np.log1p(values)


class SkStepshifterModel(BaseEstimator):
    """Stepshifter model that fits one point regressor per forecast step and target.

    This is the base class of the model family. The model for step ``s``
    learns to predict month ``t`` from the features at month ``t - s``.
    The input is a (month, unit, feature) DataArray prepared by the
    manager, which also chooses the forecast origins; the model knows
    nothing about run types or partitions. Fitting, prediction from an
    origin and estimator seeding are implemented here and shared by all
    variants. Subclasses replace the estimator catalog and the per-step
    prediction, and the hurdle variants also replace the fit.

    Args:
        config (dict): Merged model config, already checked by the config gate.
        parameters (dict): Estimator keyword arguments, resolved by the
            manager.

    Attributes:
        steps: The configured forecast steps.
        targets: The configured target names.
        rng: Random generator seeded from ``rng_seed``, used for
            model-level sampling.
        is_fitted_: Set by ``fit`` once every estimator is trained;
            ``predict`` requires it.

    Methods:
        fit: Fit the estimators for all forecast steps and targets.
        predict: Predict all forecast steps for every target from one
            forecast origin.
        _set_random_state: Set an estimator's ``random_state`` to the
            config's ``rng_seed``.
        _enforce_count_format: Validate predictions and convert them to
            non-negative integer counts.
        _resolve_reg_model: Return the estimator class for a point
            regressor name.
        _resolve_target_transform: Return the forward and inverse target
            transform for a transform name.
        _prepare_X_y_step: Build the feature matrix and labels for one
            forecast step.
        _fit_by_step: Fit one estimator per forecast step for a target.
        _predict_step: Predict one forecast step from the features at the
            forecast origin.
        _check_is_fitted: Check that the model is fitted and that the input
            carries its training features.
    """

    def __init__(self, config: dict, parameters: dict):
        # extract run-relevant config
        self._steps = config['steps']
        self._reg = self._resolve_reg_model(config['model_reg'])
        self._reg_params = parameters
        # setup storage of fitted models
        self._models_by_target: dict[str, dict[int, object]] = {}
        self._targets = config['regression_targets']
        self._train_months = config['train_months']

        transform_funcs = self._resolve_target_transform(config['target_transform'])
        self._transform_target, self._inverse_target_transform = transform_funcs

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
        and a fractional count has no meaning in practice. Every model variant applies
        this: the single-stage variants to their predictions, the point hurdle to the
        combined forecast, and the distributional hurdle to the regression draws, which
        the hurdle combination then keeps or sets to zero.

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

        return np.rint(np.clip(predictions, 0, None)).astype(np.int32)

    def _resolve_reg_model(self, func_name: str) -> type:
        """Return the estimator class for a point regressor name.

        Backends are imported lazily, so only the selected one has to be
        installed.

        Raises:
            ValueError: If the name is not a supported point regressor.
        """

        match func_name:
            case 'SkXGBRegressor':
                from xgboost import XGBRegressor

                return XGBRegressor
            case 'SkLGBMRegressor':
                from lightgbm.sklearn import LGBMRegressor

                return LGBMRegressor
            case 'SkRandomForestRegressor':
                from sklearn.ensemble import RandomForestRegressor

                return RandomForestRegressor
            case 'DummyRegressor':
                from sklearn.dummy import DummyRegressor

                return DummyRegressor
            case 'TabICLRegressor':
                from tabicl import TabICLRegressor

                return TabICLRegressor
            case 'TabPFNRegressor':
                share_tabpfn_models()
                from tabpfn import TabPFNRegressor

                return TabPFNRegressor
            case _:
                raise ValueError(
                    f'Model {func_name} is not a valid point regression model or is not supported now. '
                    f'Change the model in the config file.'
                )

    def _resolve_target_transform(self, target_transform: str) -> tuple[Callable, Callable]:
        """Return the forward and inverse target transform for a transform name.

        Raises:
            ValueError: If the name is not a supported target transform.
        """
        match target_transform:
            case 'identity':
                return _identity, _identity
            case 'log1p':
                return _log1p, np.expm1
            case _:
                raise ValueError(
                    f'Target transform {target_transform!r} is not supported now. '
                    f'Change target_transform in the config file.'
                )

    def _prepare_X_y_step(
        self,
        X: xr.DataArray,
        y: xr.DataArray,
        step: int,
        target: str,
        data_threshold: int = 1000,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build the feature matrix and labels for one forecast step.

        Each label at month ``t`` is paired with the features at month
        ``t - step``, for every unit. All features are used, including the
        targets, which enter as their lagged values. The first ``step``
        months have no features that far back and provide no labels. Unless
        the config's ``train_months`` is ``"all"``, only that many of the
        last months provide labels, the same months for every step, to
        bound the size of large training sets. Rows with a missing label or
        incomplete features are dropped. Stage-specific label handling,
        such as the hurdles' split at zero, happens after this, in
        ``_fit_by_step``.

        Args:
            X (xr.DataArray): Training features with dims (month, unit,
                feature). Transforms never touch them.
            y (xr.DataArray): The target column's labels, in the declared
                transform's space, with dims (month, unit).
            step (int): Forecast step, i.e. the covariate lag.
            target (str): Target column name, for error context.
            data_threshold (int): Minimum number of complete rows the
                step must provide.

        Returns:
            tuple[np.ndarray, np.ndarray]: Features of shape (rows, features)
            and labels of shape (rows,), one row per (month, unit).

        Raises:
            ValueError: If the training data is shorter than
                ``train_months + step`` months, or if fewer than
                ``data_threshold`` complete rows remain.
        """
        n_months = X.sizes[self._time]
        if self._train_months == 'all':
            label_start = step
        else:
            label_start = n_months - self._train_months
            if label_start < step:
                raise ValueError(
                    f"Step {step}, target '{target}': train_months of "
                    f'{self._train_months} needs at least '
                    f'{self._train_months + step} training months, got {n_months}.'
                )
        # labels from month t, features from month t - step
        X_lagged = X.isel({self._time: slice(label_start - step, -step)})
        y_step = y.isel({self._time: slice(label_start, None)})
        X_step = X_lagged.values.reshape(-1, X_lagged.sizes['feature'])
        y_step = y_step.values.reshape(-1)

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

    def _fit_by_step(self, X: xr.DataArray, y: xr.DataArray, target: str) -> dict[int, Any]:
        """Fit one estimator per forecast step for a target.

        Args:
            X (xr.DataArray): Training features with dims (month, unit,
                feature).
            y (xr.DataArray): The target column's labels, in the declared
                transform's space, with dims (month, unit).
            target (str): Target column name, for progress and error
                messages.

        Returns:
            dict[int, Any]: The fitted estimators, keyed by step.
        """
        step_models = {}
        for step in tqdm(self.steps, desc=f'fits for {target}'):
            X_step, y_step = self._prepare_X_y_step(X, y, step, target)
            model = self._set_random_state(self._reg(**self._reg_params))
            model.fit(X_step, y_step)
            step_models[step] = model
        return step_models

    def fit(self, da: xr.DataArray) -> None:
        """Fit the estimators for all forecast steps and targets.

        For each target, creates X, y, applies the specified `target_transform`
        and passes them on the stepwise fit method. Stores fit attributes.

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
            y = self._transform_target(da.sel(feature=target))
            self._models_by_target[target] = self._fit_by_step(da, y, target)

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

        model = self._models_by_target[target][step]

        preds_raw = np.asarray(model.predict(X.values))  # type: ignore
        preds_raw = self._inverse_target_transform(preds_raw)
        preds_raw = self._enforce_count_format(preds_raw, target=target, step=step)

        output_month = feature_month + step
        return xr.DataArray(
            data=preds_raw[np.newaxis, :],
            dims=[self._time, self._level],
            coords={
                self._time: [output_month],
                self._level: X[self._level].values,
            },
            name=f'pred_{target}',
        )

    def predict(
        self,
        da: xr.DataArray,
        feature_month: int,
    ) -> dict[str, xr.DataArray]:
        """Predict all forecast steps for every target from one forecast origin.

        Every step's prediction is made from the features at the origin, so
        step ``s`` lands at ``feature_month + s``. Every unit must have
        complete features at the origin: a missing value there means the
        data preparation left a gap, so it fails rather than dropping the
        unit or passing the gap to the estimator.

        Args:
            da (xr.DataArray): Input data with dims (month, unit, feature),
                covering the origin.
            feature_month (int): Forecast origin, the month the features are
                taken from.

        Returns:
            dict[str, xr.DataArray]: Per target, the predictions over all
            steps, with dims (month, unit), plus ``draws`` in the
            distributional variants.

        Raises:
            NotFittedError: If the model has not been fit.
            ValueError: If the input's features differ from the training
                features, or a unit has a missing feature at the origin.
        """
        self._check_is_fitted(da)
        X = da.sel({self._time: feature_month})

        incomplete = np.isnan(X.values).any(axis=1)
        if incomplete.any():
            units = X[self._level].values[incomplete]
            raise ValueError(
                f'Origin {feature_month}: {len(units)} units have missing features, '
                f'check the preprocessing: {units.tolist()}'
            )

        predictions = {}
        for target in self.targets:
            preds_by_step = [
                self._predict_step(step, feature_month, target, X) for step in self.steps
            ]
            predictions[target] = xr.concat(preds_by_step, dim=self._time)

        return predictions

    def _check_is_fitted(self, da: xr.DataArray) -> None:
        """Check that the model is fitted and that the input carries its training features.

        The estimators see plain arrays, so an input whose features differ
        from the training features in names or order would be scored
        against the wrong columns without any error.

        Args:
            da (xr.DataArray): Input data with dims (month, unit, feature).

        Raises:
            NotFittedError: If the model has not been fit.
            ValueError: If the input's features differ from the training
                features, in names or order.
        """
        check_is_fitted(self, 'is_fitted_')
        # The estimators see plain arrays, check that input matches training features
        features = da['feature'].values
        if not np.array_equal(features, self._features):
            raise ValueError(
                f'Input features {list(features)} differ from the features the model '
                f'was fit on {list(self._features)}, in names or order.'
            )

    @property
    def steps(self) -> list[int]:
        """The configured forecast steps."""
        return self._steps

    @property
    def targets(self) -> list[str]:
        """The configured target names."""
        return self._targets
