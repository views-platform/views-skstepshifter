from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from views_skdistributional.distributional.wrappers import (
    DISTRIBUTIONAL_PREDICTION_WRAPPERS,
)
from views_skdistributional.models.distributional_model import (
    SkDistributionalStepshifterModel,
)
from views_skdistributional.models.stepshifter_hurdle_model import (
    SkStepshifterHurdleModel,
)


class SkDistributionalHurdleModel(SkStepshifterHurdleModel, SkDistributionalStepshifterModel):
    """Two-stage distributional hurdle: a probabilistic binary
    classifier for P(target > threshold) and a natively distributional
    positive-stage regressor, combined per the configured
    ``hurdle_strategy``.

    The base order is load-bearing: the point hurdle comes first so its
    two-stage ``_fit_by_step`` and ``_resolve_clf_model`` win over the
    single-stage definitions up the other branch — reversed bases would
    silently fit and predict a single-stage regressor. ``_reg``
    resolves through the distributional catalog (the base ``__init__``
    dispatches on the most-derived ``_resolve_reg_model`` override),
    and ``_predict_step`` must stay overridden here: without it the
    point hurdle's ``p * y_hat`` product would be inherited and the
    draws silently discarded.
    """

    def __init__(self, config: dict, partitioner_dict: dict[str, list[int]]):
        super().__init__(config, partitioner_dict)
        self._hurdle_strategy = config['hurdle_strategy']

    def _predict_step(
        self,
        step: int,
        feature_month: int,
        target: str,
        X: pd.DataFrame,
    ) -> xr.DataArray:
        """Hurdle draw prediction for one step: probabilities paired with draws.

        Diagonal: the covariate snapshot at ``feature_month`` feeds both
        stages; the output lands at ``feature_month + step`` — the
        binary stage's event probabilities, dims ``(month_id, level)``,
        combined with the positive stage's ``pred_samples`` draws,
        dims ``(month_id, level, draws)``.

        Args:
            step: the forecast horizon.
            feature_month: the rolling-origin month the output lands
                relative to (``feature_month + step``).
            target: the target the output is named after.
            X: the feature snapshot at the origin, extracted once per
                sequence by ``_predict_sequence`` and shared by both
                stages and every step.

        Returns:
            An ``xr.DataArray`` named ``pred_<target>`` — the combined
            draws per (month, level, draws) coordinate.
        """
        output_month = feature_month + step

        clf, reg = self._models_by_target[target][step]

        preds_clf = np.asarray(clf.predict_proba(X)[:, 1])
        if not np.isfinite(preds_clf).all():
            raise ValueError(
                f"Classifier predictions for target '{target}' at step {step} "
                f'contain NaN or infinity.'
            )
        preds_clf = xr.DataArray(
            data=preds_clf[np.newaxis, :],
            dims=[self._time, self._level],
            coords={
                self._time: [output_month],
                self._level: X.index.get_level_values(self._level).to_numpy(),
            },
            name=f'pred_{target}',
        )

        preds_reg = np.asarray(
            DISTRIBUTIONAL_PREDICTION_WRAPPERS[self._config['model_reg']](
                reg, X, self._pred_samples
            )
        )
        if preds_reg.shape != (len(X), self._pred_samples):
            raise ValueError(
                f'Distributional regressor for step {step} returned '
                f'draws with shape {preds_reg.shape}; expected '
                f'{(len(X), self._pred_samples)}.'
            )
        preds_reg = self._enforce_count_support(preds_reg, target=target, step=step)

        preds_reg = xr.DataArray(
            data=preds_reg[np.newaxis, :, :],
            dims=[self._time, self._level, 'draws'],
            coords={
                self._time: [output_month],
                self._level: X.index.get_level_values(self._level).to_numpy(),
                'draws': np.arange(self._pred_samples),
            },
            name=f'pred_{target}',
        )

        return self._hurdle_combination(preds_clf, preds_reg)

    def _hurdle_combination(
        self,
        pred_binary: xr.DataArray,
        pred_positive: xr.DataArray,
    ) -> xr.DataArray:
        """Combine the binary and positive stages into the step output.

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

        Each unit's result is cast to int and clipped to ``[0, None)``.

        This class controls the whole xarray workflow — both stage arrays
        are assembled by ``_predict_step`` from one shared feature
        snapshot, so their (month, unit) coordinates are identical by
        construction; ``apply_ufunc`` matches by dimension name, so no
        transpose or positional pairing is needed. The per-draw sample
        count is already checked at the estimator boundary in
        ``_predict_step``.

        Args:
            pred_binary: the binary stage — event probabilities,
                dims (month_id, level).
            pred_positive: the positive stage draws,
                dims (month_id, level, draws).

        Returns:
            An ``xr.DataArray`` — the combined draws per (month_id,
            level, draws) coordinate, integers clipped to ``[0, None)``.
        """
        strategy = self._hurdle_strategy
        rng = self.rng

        HURDLE_STRATEGIES = {'probabilistic', 'shares'}
        if strategy not in HURDLE_STRATEGIES:
            raise ValueError(
                f"Unknown hurdle_strategy '{strategy}'. Available: {HURDLE_STRATEGIES}"
            )

        def hurdle_draws(p: float, draws: np.ndarray) -> np.ndarray:
            p = float(np.clip(p, 0.0, 1.0))
            sample_size = len(draws)
            if strategy == 'probabilistic':
                mask = rng.uniform(size=sample_size) > p
                combined = draws.copy()
                combined[mask] = 0
            else:  # shares
                n_non_zero = round(p * sample_size)
                n_zero = sample_size - n_non_zero
                zeroes = np.zeros(n_zero)
                non_zeroes = rng.choice(draws, size=n_non_zero, replace=False)
                combined = np.concatenate([zeroes, non_zeroes])
            return np.clip(combined.astype(int), 0, None)

        combined = xr.apply_ufunc(
            hurdle_draws,
            pred_binary,
            pred_positive,
            input_core_dims=[(), ('draws',)],
            output_core_dims=[('draws',)],
            output_dtypes=[int],
            vectorize=True,
        )

        return combined
