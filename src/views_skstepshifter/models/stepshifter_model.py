from __future__ import annotations

import logging
import pickle
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
from sklearn.base import BaseEstimator
from sklearn.impute import SimpleImputer
from sklearn.utils.validation import check_is_fitted
from tqdm import tqdm
from views_pipeline_core.managers.model import ForecastingModelManager

logger = logging.getLogger(__name__)


class SkStepshifterModel(BaseEstimator):
    """Stepshifter model that fits one point regressor per forecast step and target.

    This is the base class of the model family. The model for step ``s``
    learns to predict month ``t`` from the features at month ``t - s``.
    Forecasts are made from one or more origins after the end of the
    training window. Data preparation, fitting, the prediction loop and
    estimator seeding are implemented here and shared by all variants.
    Subclasses replace the estimator catalog and the per-step prediction,
    and the hurdle variants also replace the fit.

    Args:
        config (dict): Merged model config, already checked by the config gate.
        partitioner_dict (dict[str, list[int]]): The run's ``train`` and
            ``test`` month ranges.

    Attributes:
        models: The fitted estimators.
        steps: The configured forecast steps.
        targets: The configured target names.
        config: The merged model config.
        rng: Random generator seeded from ``rng_seed``, used for
            model-level sampling.

    Methods:
        fit: Fit the estimators for all forecast steps and targets.
        predict: Generate predictions for all targets.
        save: Save the fitted model as a pickle file.
        _set_random_state: Set an estimator's ``random_state`` to the
            config's ``rng_seed``.
        _enforce_count_format: Validate predictions and convert them to
            non-negative integer counts.
        _resolve_reg_model: Return the estimator class for a point
            regressor name.
        _process_data: Prepare the input panel for training and prediction.
        _prepare_X_y_step: Build the feature matrix and labels for one
            forecast step.
        _fit_by_step: Fit one estimator per forecast step for a target.
        _predict_step: Predict one forecast step from the features at the
            forecast origin.
        _predict_sequence: Predict all forecast steps from one origin.
    """

    def __init__(self, config: dict, partitioner_dict: dict[str, list[int]]):
        self._config = config
        self._steps = config['steps']
        self._reg_params = config['parameters']
        self._train_start, self._train_end = partitioner_dict['train']
        self._test_start, self._test_end = partitioner_dict['test']
        self._models = {}
        self._models_by_target: dict[str, dict[int, object]] = {}

        # Target contract (regression-only, non-empty list of names) is owned
        # by infrastructure.validation.validate_config; the manager audits
        # every config before construction.
        self._target_names = config['regression_targets']
        # Backward-compatible alias used in downstream tests and subclasses.
        self._targets = self._target_names[0]

        self._rng_seed = config['rng_seed']
        self.rng = np.random.default_rng(self._rng_seed)
        self._reg = self._resolve_reg_model(self._config['model_reg'])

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

        Every model variant applies this to its predictions before
        returning them.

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
        # Predictions are deliberately rounded to integers. The targets are fatality counts,
        # and a fractional count has no meaning in practice. This also works in combination with
        # the hurdle convention that its regression stage always predicts positive counts
        # (zeros are merged in through the classifier).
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

    def _process_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare the input panel for training and prediction.

        Only units present in the panel's last month are modelled. Months
        where such a unit is missing are filled with zeros, so every unit
        has a full history, and missing feature values are median-imputed.

        Args:
            df (pd.DataFrame): Panel indexed by (time, unit), with features and
                targets as columns.

        Returns:
            pd.DataFrame: The rectangular, imputed panel.
        """

        # set up
        self._time = df.index.names[0]
        self._level = df.index.names[1]
        self._independent_variables = [c for c in df.columns if c not in self._target_names]

        last_month_id = df.index.get_level_values(self._time).max()
        existing_country_ids = df.loc[last_month_id].index.unique()
        df = df[df.index.get_level_values(self._level).isin(existing_country_ids)]

        all_months = df.index.get_level_values(self._time).unique()
        all_combinations = pd.MultiIndex.from_product(
            [all_months, existing_country_ids], names=[self._time, self._level]
        )
        missing_combinations = all_combinations.difference(df.index)

        missing_df = pd.DataFrame(0, index=missing_combinations, columns=df.columns)
        df = pd.concat([df, missing_df]).sort_index()

        ## No target transforms for now

        # Imputation for missing data
        df[self._independent_variables] = SimpleImputer(strategy='median').fit_transform(
            df[self._independent_variables]
        )
        return df

    def _prepare_X_y_step(self, step: int, target: str) -> tuple[pd.DataFrame, pd.Series]:
        """Build the feature matrix and labels for one forecast step.

        Each label at month ``t`` is paired with the features at month
        ``t - step``. The features are shifted on the full panel before
        any rows are selected, so the pairing is always exactly ``step``
        calendar months apart. Rows are then limited to the
        training window, and rows with incomplete features are dropped.
        Stage-specific label handling, such as the hurdles' split at zero,
        happens after this, in ``_fit_by_step``.

        Args:
            step (int): Forecast step, i.e. the covariate lag.
            target (str): Target column to use as the label.

        Returns:
            tuple[pd.DataFrame, pd.Series]: Features and labels, row-aligned on
            the training-window months.

        Raises:
            ValueError: If no complete feature rows remain.
        """
        panel = self._df_processed

        X = panel[self._independent_variables].groupby(level=self._level, sort=False).shift(step)
        y = panel[target]

        t = panel.index.get_level_values(self._time)
        month_first = t.min()
        keep = (
            (t >= month_first + step)
            & (t >= self._train_start)
            & (t <= self._train_end)
            & y.notna()
        )
        X_step, y_step = X.loc[keep], y.loc[keep]

        na_free = X_step.notna().all(axis=1)
        if not na_free.all():
            n_dropped = int((~na_free).sum())
            logger.info(
                f"Step {step}, target '{target}': dropped {n_dropped} of "
                f'{len(X_step)} training rows with NaN features.'
            )
            X_step, y_step = X_step.loc[na_free], y_step.loc[na_free]
        if X_step.empty:
            raise ValueError(
                f"Step {step}, target '{target}': every training row has "
                f'NaN features — no complete rows remain to fit on.'
            )
        return X_step, y_step

    def _fit_by_step(self, target: str) -> dict[int, Any]:
        """Fit one estimator per forecast step for a target.

        Args:
            target (str): Target column to fit.

        Returns:
            dict[int, Any]: The fitted estimators, keyed by step.
        """
        step_models = {}
        for step in tqdm(self._steps, desc=f'fits for {target}'):
            X_step, y_step = self._prepare_X_y_step(step, target)
            model = self._set_random_state(self._reg(**self._reg_params))
            model.fit(X_step, y_step)
            step_models[step] = model
        return step_models

    def fit(self, df: pd.DataFrame) -> None:
        """Fit the estimators for all forecast steps and targets.

        The processed panel is stored on the model, because prediction
        reads the features at the forecast origins from it.

        Args:
            df (pd.DataFrame): Panel indexed by (time, unit), covering the
                training window and the forecast origins.
        """
        self._df_processed = self._process_data(df)

        self._models_by_target = {}

        for target in self._target_names:
            self._models_by_target[target] = self._fit_by_step(target)

        self.is_fitted_ = True

    def _predict_step(
        self,
        step: int,
        feature_month: int,
        target: str,
        X: pd.DataFrame,
    ) -> xr.DataArray:
        """Predict one forecast step from the features at the forecast origin.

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
            ValueError: If the estimator returns an unexpected shape.
        """
        output_month = feature_month + step

        model = self._models_by_target[target][step]

        preds_raw = np.asarray(model.predict(X))  # type: ignore
        if preds_raw.shape != (len(X),):
            raise ValueError(
                f'Regressor for step {step} returned predictions with '
                f'shape {preds_raw.shape}; expected {(len(X),)}.'
            )
        preds_raw = self._enforce_count_format(preds_raw, target=target, step=step)

        return xr.DataArray(
            data=preds_raw[np.newaxis, :],
            dims=[self._time, self._level],
            coords={
                self._time: [output_month],
                self._level: X.index.get_level_values(self._level).to_numpy(),
            },
            name=f'pred_{target}',
        )

    def _predict_sequence(
        self,
        sequence_number: int,
        target: str,
    ) -> xr.DataArray:
        """Predict all forecast steps from one origin.

        Args:
            sequence_number (int): Offset of the origin after the end of the
                training window.
            target (str): Target to predict.

        Returns:
            xr.DataArray: The sequence's predictions over all steps,
            concatenated along the time dimension.
        """
        feature_month = self._train_end + sequence_number
        X = self._df_processed.xs(feature_month, level=self._time, drop_level=False)[
            self._independent_variables
        ]

        preds_by_step = [self._predict_step(step, feature_month, target, X) for step in self._steps]
        return xr.concat(preds_by_step, dim=self._time)

    def predict(
        self, run_type: str, eval_type: str = 'standard'
    ) -> dict[str, list[xr.DataArray]] | dict[str, xr.DataArray]:
        """Generate predictions for all targets.

        The output structure matches the platform's prediction-frame
        contract, so the manager can convert it directly.

        Args:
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
            ValueError: If ``eval_type`` is not ``"standard"``.
        """
        check_is_fitted(self, 'is_fitted_')

        if run_type != 'forecasting':
            if eval_type != 'standard':
                raise ValueError(
                    f"{eval_type} is not supported now. Please use 'standard' evaluation type."
                )

            total_sequence_number = ForecastingModelManager._resolve_evaluation_sequence_number(
                eval_type
            )
            return {
                target: [
                    self._predict_sequence(sequence_number, target)
                    for sequence_number in range(total_sequence_number)
                ]
                for target in self.targets
            }
        return {target: self._predict_sequence(0, target) for target in self.targets}

    def save(self, path: str) -> None:
        """Save the fitted model as a pickle file."""
        try:
            with open(path, 'wb') as file:
                pickle.dump(self, file)
            logger.info(f'Model successfully saved to {path}')
        except Exception:
            logger.exception('Failed to save model')
            raise

    @property
    def models(self) -> list | dict[str, list]:
        """The fitted estimators, as a list over steps for a single target
        or a dict of such lists per target."""
        if len(self._target_names) == 1:
            return list(self._models_by_target[self._targets].values())
        return {
            target: list(target_models.values())
            for target, target_models in self._models_by_target.items()
        }

    @property
    def steps(self) -> list[int]:
        """The configured forecast steps."""
        return self._steps

    @property
    def targets(self) -> list[str]:
        """The configured target names."""
        return self._target_names

    @property
    def config(self) -> dict:
        """The merged model config."""
        return self._config
