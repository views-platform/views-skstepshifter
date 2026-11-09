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
    """Point stepshifter: one native tabular regressor per step and target.

    The rolling-origin design shared by the whole family: for sequence
    ``s`` the covariate snapshot at month ``train_end + s`` is the
    feature matrix, and each step's prediction lands at
    ``origin + step``. Point predictions are scalars in ``pred_<target>``.

    Subclasses override ``_resolve_reg_model`` and the
    ``_predict_step``/``_predict_sequence`` pair; the Hurdle subclass
    additionally overrides ``_fit_by_step`` (two-stage fit). ``fit``,
    ``predict``, the data preparation, and the estimator seeding never
    change per variant.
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

    def _set_random_state(self, estimator):
        """Seed ``estimator`` from the config-declared ``rng_seed`` when it accepts one.

        Estimators without a ``random_state`` parameter (the dummies)
        pass through untouched; this is a capability check, not a
        silent skip of a misconfigured seed.
        """
        if 'random_state' in estimator.get_params():
            estimator.set_params(random_state=self._rng_seed)
        return estimator

    @staticmethod
    def _enforce_count_format(predictions: np.ndarray, *, target: str, step: int) -> np.ndarray:
        """Reject nonfinite forecasts and ensure predictions represent fatality counts.

        The single output gate for every variant: point predictions, the
        point hurdle's ``p * y_hat``, and distributional draws all pass
        through here. Negative values are clipped to zero, then values are
        rounded to the nearest integer (``np.rint``, halves to even, the
        same rule as the wrappers' ``.round(0)``).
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

    def _resolve_reg_model(self, func_name: str):
        """Lookup table for supported point regression models.

        The imports are lazy per branch (mirroring the distributional
        resolvers): a backend is only imported when a config actually
        selects it.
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

    def _process_data(self, df: pd.DataFrame):
        """
        Countries appear and disappear, so we are predicting countries that exist in the last month of the training data.
        If the country appeared earlier but don't have data previously, we will fill the missing data with 0.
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
        """Horizon-aligned training matrix for one step.

        X = the covariates at month ``t - step`` per unit (the only lag the
        stepshifter design uses), y = the target at month ``t``.

        Order of operations, explicit and load-bearing:
        1. shift the FULL processed panel's covariates by ``step`` — a label
           month ``t`` pairs with the covariate snapshot at calendar month
           ``t - step``, whatever the panel holds there;
        2. mask label rows to the train window ``[_train_start, _train_end]``
           and cut the first ``step`` panel months (no feature exists
           ``step`` months before the panel start);
        3. drop rows whose feature snapshot contains NaN — the estimators
           cannot train on incomplete covariates, and the paired label
           rows go with them to keep X and y row-aligned.

        Stage-specific label derivation (binary ``y > 0`` for the
        hurdle classifier, positive-row filtering for the hurdle
        regressor) deliberately lives in the hurdle ``_fit_by_step``,
        never here: it selects *label rows*, never covariate rows.
        Filtering the frame before shifting would instead pair a label
        month ``t`` with the covariates of the step-th previous
        *surviving* row.

        The shift assumes the panel rectangle guaranteed by
        ``_process_data`` (every unit present in every month), so a
        per-unit positional shift equals a calendar-month shift.

        Args:
            step: the forecast horizon (covariate lag) to shift by.
            target: the target column for y.

        Returns:
            (X, y): feature frame and label series, row-aligned on the
            training-window label months.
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
        step_models = {}
        for step in tqdm(self._steps, desc=f'fits for {target}'):
            X_step, y_step = self._prepare_X_y_step(step, target)
            model = self._set_random_state(self._reg(**self._reg_params))
            model.fit(X_step, y_step)
            step_models[step] = model
        return step_models

    def fit(self, df: pd.DataFrame):
        """
        Train the per-step regressors for each target.

        Each step's model is fit on the horizon-aligned training matrix
        from ``_prepare_X_y_step`` (features at ``t - step``, label at
        ``t``) and stored in ``_models_by_target[target][step]`` for
        ``_predict_sequence``.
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
        """Point prediction for one step.

        Diagonal: the covariate snapshot at ``feature_month`` is the
        feature matrix, and the output lands at
        ``feature_month + step`` — a scalar per (month, level)
        coordinate, dims ``(month_id, level)``.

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
        sequence_number,
        target: str,
    ) -> xr.DataArray:
        """One rolling-origin sequence as a native DataArray.

        The concatenated result is the model's canonical output: dims
        ``(month_id, level)`` with one scalar per (month, unit) cell
        and the sequence's step months along the time dimension. The
        views-frames boundary (sample-axis insertion, frame
        construction) lives in the manager, never here.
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
        """Predictions as per-target DataArrays.

        Evaluation runs return ``{target: [sequence_0, …, sequence_12]}``
        — one DataArray per rolling-origin sequence per target.
        Forecasting returns ``{target: DataArray}`` — the sequence-0
        diagonal over all steps. The shapes mirror the platform's
        prediction-frame contract one-to-one; the manager converts at
        the views-frames boundary.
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

    def save(self, path: str):
        try:
            with open(path, 'wb') as file:
                pickle.dump(self, file)
            logger.info(f'Model successfully saved to {path}')
        except Exception:
            logger.exception('Failed to save model')
            raise

    @property
    def models(self):
        if len(self._target_names) == 1:
            return list(self._models_by_target[self._targets].values())
        return {
            target: list(target_models.values())
            for target, target_models in self._models_by_target.items()
        }

    @property
    def steps(self):
        return self._steps

    @property
    def targets(self):
        return self._target_names

    @property
    def config(self):
        return self._config
