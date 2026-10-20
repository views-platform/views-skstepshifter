from __future__ import annotations
import os

from views_pipeline_core.managers.model import ForecastingModelManager
from views_skdistributional.models.skdistributional_model import SkDistributionalStepshifterModel, PREDICTION_WRAPPERS
from views_skdistributional.infrastructure.dummies import dummy_predict
from sklearn.utils.validation import check_is_fitted
from sklearn.impute import SimpleImputer
import pandas as pd
from typing import Any, List, Dict, Literal, Optional, Tuple, TYPE_CHECKING
import numpy as np
import logging
import multiprocessing
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
import xarray as xr

logger = logging.getLogger(__name__)


class SkDistributionalHurdleModel(SkDistributionalStepshifterModel):
    """ Two-stage distributional hurdle model: a probabilistic binary
    classifier for P(target > threhosld) and a natively distributional positive-stage
    regressor, combined per the configured ``hurdle_strategy``."""

    def __init__(self, config: Dict, partitioner_dict: Dict[str, List[int]]):
        super().__init__(config, partitioner_dict)
        params = self._get_parameters(config)
        self._clf_params = params["clf"]
        self._reg_params = params["reg"]
        
        self._clf = self._resolve_clf_model(self._config["model_clf"])
        self._reg = self._resolve_distreg_model(self._config["model_reg"])
        
        self._hurdle_strategy = config["hurdle_strategy"]
        self._hurdle_threshold = config["hurdle_threshold"]
        self.rng = np.random.default_rng()


    def _fit_by_step(self, target: str) -> dict[int, Any]:
        hurdle_component_models = {}
        for step in tqdm(self._steps, desc=f"fits for {target}"):
            X_step, y_step = self._prepare_X_y_step(step, target)

            clf_model = self._clf(**self._clf_params)
            if "random_state" in clf_model.get_params():
                clf_model.set_params(random_state= self.config["rng_seed"])
            
            clf_model.fit(X_step, (y_step > self._hurdle_threshold).astype(int))

            positive = y_step > self._hurdle_threshold
            if not positive.any(): # TODO: add a threshold rather than any
                raise ValueError(
                    f"No positive training observations for target "
                    f"'{target}' at step {step}; the positive stage "
                    f"cannot be fit."
                )
            positive_model = self._reg(**self._reg_params)
            if "random_state" in clf_model.get_params():
                positive_model.set_params(random_state= self.config["rng_seed"])
            positive_model.fit(X_step.loc[positive], y_step.loc[positive])
            hurdle_component_models[step] = (clf_model, positive_model)
        return hurdle_component_models
        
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

        if X is None:
            X = self._df_processed.xs(
                feature_month, level=self._time, drop_level=False
            )[self._independent_variables]

        clf, reg = self._models_by_target[target][step]
        
        preds_clf = np.asarray(clf.predict_proba(X)[:, 1])
        preds_clf = xr.DataArray(
            data=preds_clf[np.newaxis, :],
            dims=[self._time, self._level],
            coords={
                self._time: [output_month],
                self._level: X.index.get_level_values(self._level).to_numpy(),
            },
            name=f"pred_{target}",
        )

        preds_reg = np.asarray(
            PREDICTION_WRAPPERS[self._config["model_reg"]](reg, X, self._pred_samples)
        )
        if preds_reg.shape != (len(X), self._pred_samples):
            raise ValueError(
                f"Distributional regressor for step {step} returned "
                f"draws with shape {preds_reg.shape}; expected "
                f"{(len(X), self._pred_samples)}."
            )

        preds_reg = xr.DataArray(
            data=preds_reg[np.newaxis, :, :],
            dims=[self._time, self._level, "draws"],
            coords={
                self._time: [output_month],
                self._level: X.index.get_level_values(self._level).to_numpy(),
                "draws": np.arange(self._pred_samples),
            },
            name=f"pred_{target}",
        )

        return self._hurdle_combination(
            preds_clf, preds_reg
        )
    
    def _hurdle_combination(
        self,
        pred_binary: xr.DataArray,
        pred_positive: xr.DataArray,
    ) -> xr.DataArray:
        """Combine the binary and positive stages into the per-sequence output.

        ``xr.apply_ufunc`` maps the per-unit hurdle combination over the
        (month, unit) coordinates with ``draws`` as the core dimension:
        one scalar event probability per coordinate, paired with the
        unit's distributional draw vector. Strategy dispatch on the
        configured ``hurdle_strategy``:

        - ``"probabilistic"``: each regression draw survives with
          probability ``p`` (uniform draw > ``p`` zeroes it) — ``p`` sets
          the zero share in expectation.
        - ``"shares"``: a fixed share of ``round(p * n_draws)`` draws is
          kept (sampled without replacement), the rest zeroed.

        The legacy ``"shurf"`` combination is currently disabled (dormant
        branch retained below); the gate rejects it at config-audit time.
        Each unit's result is cast to int and clipped to ``[0, None)``.

        This class controls the whole xarray workflow — both stage arrays
        are assembled by ``predict_sequence`` from one shared feature
        snapshot, so their (month, unit) coordinates are identical by
        construction; ``apply_ufunc`` matches by dimension name, so no
        transpose or positional pairing is needed. The per-draw sample
        count is already checked at the estimator boundary in
        ``_predict_by_step``.

        Args:
            pred_binary: the binary stage — event probabilities,
                dims (month_id, level).
            pred_positive: the positive stage draws,
                dims (month_id, level, draws).
            target: the target the output column is named after; defaults
                to the single target.

        Returns:
            A DataFrame indexed by (month_id, level), one column
            ``pred_<target>``, each cell the unit's combined draws as a plain
            list (uniform length across all cells).
        """
        strategy = self._hurdle_strategy
        rng = self.rng
        
        HURDLE_STRATEGIES = {"probabilistic", "shares"}
        if strategy not in HURDLE_STRATEGIES:
            raise ValueError(
                f"Unknown hurdle_strategy '{strategy}'. "
                f"Available: {HURDLE_STRATEGIES}"
            )


        def hurdle_draws(p: float, draws: np.ndarray) -> np.ndarray:
            p = float(np.clip(p, 0.0, 1.0))
            sample_size = len(draws)
            if strategy == "probabilistic":
                mask = rng.uniform(size=sample_size) > p
                combined = draws.copy()
                combined[mask] = 0
            else:  # shares
                n_non_zero = round(p * sample_size)
                n_zero = sample_size - n_non_zero
                zeroes = np.zeros(n_zero)
                non_zeroes = rng.choice(draws, size=n_non_zero, replace=False)
                combined = np.concatenate([zeroes, non_zeroes])
            # elif strategy == "shurf":  # TODO: re-enable and fix check
            #     clf_draws = rng.binomial(1, p, size=sample_size)
            #     combined = clf_draws * draws
            return np.clip(combined.astype(int), 0, None)

        combined = xr.apply_ufunc(
            hurdle_draws,
            pred_binary,
            pred_positive,
            input_core_dims=[(), ("draws",)],
            output_core_dims=[("draws",)],
            output_dtypes=[int],
            vectorize=True,
        )

        return combined
