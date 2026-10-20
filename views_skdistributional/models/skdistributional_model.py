from __future__ import annotations

import multiprocessing
import os
import pickle
import numpy as np
import pandas as pd
import logging
from sklearn.base import BaseEstimator
from sklearn.impute import SimpleImputer
from sklearn.utils.validation import check_is_fitted
from typing import Any, List, Dict, Literal, Optional, Tuple, TYPE_CHECKING
import xarray as xr
from views_pipeline_core.managers.model import ForecastingModelManager
from tqdm import tqdm
from views_skdistributional.distributional.wrappers import PREDICTION_WRAPPERS

logger = logging.getLogger(__name__)


class SkDistributionalStepshifterModel(BaseEstimator):
    """ Currently set up for distributional point prediction only"""
    def __init__(self, config: Dict, partitioner_dict: Dict[str, List[int]]):
        self._config = config
        self._steps = config["steps"]
        self._reg_params = self._get_parameters(config)
        self._train_start, self._train_end = partitioner_dict["train"]
        self._test_start, self._test_end = partitioner_dict["test"]
        self._models = {}
        self._models_by_target: Dict[str, Dict[int, object]] = {}

        # Multiple targets handling
        if not isinstance(config["regression_targets"], list):
            raise ValueError("Dependent variable must be a list")
        if len(config["regression_targets"]) == 0:
            raise ValueError("Dependent variable list cannot be empty")
        self._target_names = config["regression_targets"]
        # Backward-compatible alias used in downstream tests and subclasses.
        self._targets = self._target_names[0]
        self._reg = self._resolve_distreg_model(self._config["model_reg"])
        self._pred_samples = config["pred_samples"]
        self.rng = np.random.default_rng(config["rng_seed"]) # TODO: here?

    def _resolve_clf_model(self, func_name: str):
        """Lookup table for supported classification models"""

        match func_name:
            case "XGBClassifier":
                from xgboost import XGBClassifier
                return XGBClassifier
            case "RandomForestClassifier":
                from sklearn.ensemble import RandomForestClassifier
                return RandomForestClassifier
            case "LGBMClassifier":
                from lightgbm.sklearn import LGBMClassifier
                return LGBMClassifier
            case "DummyClassifier":
                from views_skdistributional.infrastructure.dummies import PriorDummyClassifier
                return PriorDummyClassifier
            case _:
                raise ValueError(
                    f"Model {func_name} is not a valid classifier model or is not supported now. "
                    f"Change the model in the config file."
                )
    
    def _resolve_distreg_model(self, func_name: str):
        """
        Lookup table for supported distributional regression models.

        The imports are lazy per branch (mirroring PREDICTION_WRAPPERS' key
        set): a backend module is only imported when a config actually
        selects it, at fit time.
        """

        match func_name:
            case "NGBoostRegressor":
                from views_skdistributional.distributional.ngboost import NGBRegressorWrapper
                return NGBRegressorWrapper
            case "RandomForestQuantileRegressor":
                from quantile_forest import RandomForestQuantileRegressor
                return RandomForestQuantileRegressor
            case "DistributionalRandomForestRegressor":
                from views_skdistributional.distributional.drf import (
                    DistributionalRandomForestRegressor,
                )
                return DistributionalRandomForestRegressor
            case "DummyDistributionalRegressor":
                from views_skdistributional.infrastructure.dummies import EmpiricalDummyRegressor
                return EmpiricalDummyRegressor
            case _:
                raise ValueError(
                    f"Model {func_name} is not a valid forecasting model or is not supported now. "
                    f"Change the model in the config file."
                )
    def _prepare_X_y_step(
            self, step: int, target: str
        ) -> Tuple[pd.DataFrame, pd.Series]:
            """Horizon-aligned training matrix for one step, shared by both stages.
    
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
            classifier, positive-row filtering for the regressor) deliberately
            lives in ``fit``, never here: it selects *label rows*, never
            covariate rows. Filtering the frame before shifting would instead
            pair a label month ``t`` with the covariates of the step-th
            previous *surviving* row.
    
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
    
            X = panel[self._independent_variables].groupby(
                level=self._level, sort=False
            ).shift(step)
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
                    f"{len(X_step)} training rows with NaN features."
                )
                X_step, y_step = X_step.loc[na_free], y_step.loc[na_free]
            if X_step.empty:
                raise ValueError(
                    f"Step {step}, target '{target}': every training row has "
                    f"NaN features — no complete rows remain to fit on."
                )
            return X_step, y_step
        
    def _get_parameters(self, config: Dict):
        """
        Get the parameters from the config file.
        If not sweep, then get directly from the config file, otherwise have to remove some parameters.
        """

        if config["sweep"]:
            parameters = {k: v for k, v in config.items() if k in ["clf", "reg"]}
        else:
            parameters = config["parameters"]

        return parameters

    def _process_data(self, df: pd.DataFrame):
        """
        Countries appear and disappear, so we are predicting countries that exist in the last month of the training data.
        If the country appeared earlier but don't have data previously, we will fill the missing data with 0.
        """

        # set up
        self._time = df.index.names[0]
        self._level = df.index.names[1]
        self._independent_variables = [
            c for c in df.columns if c not in self._target_names
        ]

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
        df[self._independent_variables] = SimpleImputer(strategy="median").fit_transform(df[self._independent_variables])
        return df

    def _fit_by_step(self, target: str) -> dict[int, Any]:
        step_models = {}
        for step in tqdm(self._steps, desc=f"fits for {target}"):
            X_step, y_step = self._prepare_X_y_step(step, target)
            model = self._reg(**self._reg_params)
            # set random state if possible
            if "random_state" in model.get_params():
                model.set_params(random_state= self.config["rng_seed"])
            model.fit(X_step, y_step)
            step_models[step] = model
        return step_models
    
    def fit(self, df: pd.DataFrame):
        """
        Train the binary classifier and distributional regressor per target
        and step.

        Both stages share the horizon-aligned training matrix from
        ``_prepare_X_y_step`` (features at ``t - step``, label at ``t``):
        the classifier is fit on ``1[y > 0]`` over all aligned rows; the
        distributional regressor is fit on the positive-label rows only.
        Trained ``(classifier, regressor)`` pairs are stored in
        ``_models_by_target[target][step]`` for ``predict_sequence``.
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
            X: Optional[pd.DataFrame] = None,
        ) -> xr.DataArray:
            """Unified per-step prediction for one hurdle stage.
    
            Diagonal: for ``sequence_number`` ``s`` the rolling origin is month
            ``train_end + s``; the covariate snapshot at the origin is the
            feature matrix, and the output lands at ``origin + step`` — the
            same month for both stages.
    
            - ``hurdle_step="clf"``: the native classifier's
              ``predict_proba(X)[:, 1]`` (binary setting: class 1 is the event
              probability P(target > 0)), dims ``(month_id, level)``.
            - ``hurdle_step="reg"``: the distributional regressor's
              ``pred_samples`` draws, dims ``(month_id, level, draws)``.
    
            Args:
                model: the fitted stage model for this step.
                step: the forecast horizon.
                sequence_number: the rolling-origin sequence index.
                hurdle_step: which stage to predict, ``"clf"`` or ``"reg"``.
                target: the target the output is named after; defaults to the
                    single target.
                X: optional pre-extracted feature snapshot at the origin, so
                    ``predict_sequence`` can share one extraction between both
                    stages.
    
            Returns:
                An ``xr.DataArray`` named ``pred_<target>``.
            """
            output_month = feature_month + step
            
            model = self._models_by_target[target][step]
    
            if X is None:
                X = self._df_processed.xs(
                    feature_month, level=self._time, drop_level=False
                )[self._independent_variables]
    
            preds_raw = np.asarray(
                PREDICTION_WRAPPERS[self._config["model_reg"]](model, X, self._pred_samples)
            )
            if preds_raw.shape != (len(X), self._pred_samples):
                raise ValueError(
                    f"Distributional regressor for step {step} returned "
                    f"draws with shape {preds_raw.shape}; expected "
                    f"{(len(X), self._pred_samples)}."
                )

            preds = xr.DataArray(
                data=preds_raw[np.newaxis, :, :],
                dims=[self._time, self._level, "draws"],
                coords={
                    self._time: [output_month],
                    self._level: X.index.get_level_values(self._level).to_numpy(),
                    "draws": np.arange(self._pred_samples),
                },
                name=f"pred_{target}",
            )

            return preds

    def _predict_sequence(
        self,
        sequence_number,
        target: str,        
    ) -> pd.DataFrame:
        
        feature_month = self._train_end + sequence_number
        X = self._df_processed.xs(
            feature_month, level=self._time, drop_level=False
        )[self._independent_variables]
        
        preds_by_step = [
            self._predict_step(step, feature_month, target, X)
            for step in self._steps
        ]
        preds_sequence = xr.concat(preds_by_step, dim=self._time)
        # TODO: revamp / remove for views_frames
        
        stacked = preds_sequence.stack(cell=(self._time, self._level)).transpose(
                    "cell", "draws"
                )
        df = pd.DataFrame(
            {f"pred_{target}": [row.tolist() for row in stacked.values]},
            index=stacked.indexes["cell"].set_names([self._time, self._level]),
        ).sort_index()
        return df

    def predict(self, run_type: str, eval_type: str = "standard") -> pd.DataFrame | list[pd.DataFrame]:
        check_is_fitted(self, "is_fitted_")

        if run_type != "forecasting":
            if eval_type != "standard":
                raise ValueError(
                    f"{eval_type} is not supported now. Please use 'standard' evaluation type."
                )

            total_sequence_number = (
                ForecastingModelManager._resolve_evaluation_sequence_number(eval_type)
            )
        else:
            total_sequence_number = 1
        
        # TODO: revamp for views-frames
        preds = []
        for sequence_number in range(total_sequence_number):
            preds_sequence = []
            for target in self.targets:
                preds_sequence.append(self._predict_sequence(sequence_number, target))
            preds_sequence = pd.concat(preds_sequence, axis=1)
            preds.append(preds_sequence)

        if run_type != "forecasting":
            return preds
        else:
            return preds[0]


    def save(self, path: str):
        try:
            with open(path, "wb") as file:
                pickle.dump(self, file)
            logger.info(f"Model successfully saved to {path}")
        except Exception as e:
            logger.exception(f"Failed to save model: {e}")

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
