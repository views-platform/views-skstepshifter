from __future__ import annotations

import numpy as np
import xarray as xr

from views_skstepshifter.distributional.wrappers import (
    DISTRIBUTIONAL_PREDICTION_WRAPPERS,
)
from views_skstepshifter.models.distributional_model import (
    SkDistributionalStepshifterModel,
)
from views_skstepshifter.models.stepshifter_hurdle_model import (
    SkStepshifterHurdleModel,
)


class SkDistributionalHurdleModel(SkStepshifterHurdleModel, SkDistributionalStepshifterModel):
    """Two-stage distributional model that combines a classifier with a distributional regressor.

    The classifier estimates the probability ``p`` that a unit has any
    events. A distributional regressor fit on the positive rows provides
    draws of the count, and ``hurdle_strategy`` determines how ``p`` sets
    some of those draws to zero.

    The order of the base classes matters. The point hurdle comes first,
    so its two-stage fit and classifier catalog take precedence, while the
    regressor catalog resolves to the distributional one. ``_predict_step``
    must be overridden here; otherwise the point hurdle's product would
    replace the draws.

    Args:
        config (dict): Merged model config, including ``hurdle_strategy`` and
            ``n_posterior_samples``.
        parameters (dict): Stage keyword arguments, resolved by the manager,
            in the shape ``{"clf": {...}, "reg": {...}}``.

    Methods:
        _predict_step: Predict one forecast step by combining classifier
            probabilities with regression draws.
        _hurdle_combination: Set regression draws to zero according to
            each unit's event probability.
    """

    def __init__(self, config: dict, parameters: dict):
        super().__init__(config, parameters)
        self._hurdle_strategy = config['hurdle_strategy']

    def _predict_step(
        self,
        step: int,
        feature_month: int,
        target: str,
        X: xr.DataArray,
    ) -> xr.DataArray:
        """Predict one forecast step by combining classifier probabilities with regression draws.

        For efficiency, the regressor only predicts the units that keep at least one regression 
        draw in the combination based on the classification probabilities instead of replacing
        with zeroes afterwards.
        
        Args:
            step (int): Forecast step; the prediction lands at
                ``feature_month + step``.
            feature_month (int): Forecast origin, the month the features are
                taken from.
            target (str): Target to predict.
            X (xr.DataArray): Features at the forecast origin, with dims
                (unit, feature).

        Returns:
            xr.DataArray: Combined draws named ``pred_<target>``, with dims
            (month, unit, draws).

        Raises:
            ValueError: If the classifier returns non-finite probabilities
                or the regressor's draws have an unexpected shape.
        """
        output_month = feature_month + step

        clf, reg = self._models_by_target[target][step]

        preds_clf = np.asarray(clf.predict_proba(X.values)[:, 1])
        if not np.isfinite(preds_clf).all():
            raise ValueError(
                f"Classifier predictions for target '{target}' at step {step} "
                f'contain NaN or infinity.'
            )
        # The hurdle combination keeps round(p * n_draws) regression draws per unit, so only units
        # where that count is above 0 need the regressor; np.rint rounds halves to even like round.
        needs_regression = np.rint(preds_clf * self._n_posterior_samples) > 0
        n_needed = int(needs_regression.sum())
        if n_needed == 0:
            raise ValueError("Classifier exclusively returns near-zero probabilities, something is almost certainly wrong...)")

        # Units without any kept draw get placeholder draws with zeroes
        preds_reg = np.zeros((len(X), self._n_posterior_samples))
        preds_reg_nonzero = np.asarray(
            DISTRIBUTIONAL_PREDICTION_WRAPPERS[self._model_reg](
                reg, X.values[needs_regression], self._n_posterior_samples
            )
        )
        if preds_reg_nonzero.shape != (n_needed, self._n_posterior_samples):
            raise ValueError(
                f'Distributional regressor for step {step} returned '
                f'draws with shape {preds_reg_nonzero.shape}; expected '
                f'{(n_needed, self._n_posterior_samples)}.'
            )
        preds_reg_nonzero = self._inverse_target_transform(preds_reg_nonzero)
        preds_reg_nonzero = self._enforce_count_format(preds_reg_nonzero, target=target, step=step)
        # Hurdle convention: Hurdle regression stage always predicts positive counts,
        # zeros are merged in through the classifier in hurdle combination
        preds_reg[needs_regression] = np.maximum(preds_reg_nonzero, 1)

        preds_clf = xr.DataArray(
            data=preds_clf[np.newaxis, :],
            dims=[self._time, self._level],
            coords={
                self._time: [output_month],
                self._level: X[self._level].values,
            },
            name=f'pred_{target}',
        )

        preds_reg = xr.DataArray(
            data=preds_reg[np.newaxis, :, :],
            dims=[self._time, self._level, 'draws'],
            coords={
                self._time: [output_month],
                self._level: X[self._level].values,
                'draws': np.arange(self._n_posterior_samples),
            },
            name=f'pred_{target}',
        )

        combined = self._hurdle_combination(preds_clf, preds_reg)
        # Order once on the combined (month, unit, draws) array, independently per cell
        self._order_draws(combined.data, step=step, feature_month=feature_month, target=target)
        return combined

    def _hurdle_combination(
        self,
        pred_binary: xr.DataArray,
        pred_positive: xr.DataArray,
    ) -> xr.DataArray:
        """Set regression draws to zero according to each unit's event probability.

        Both strategies keep exactly ``round(p * n_draws)`` of a unit's draws
        and fill the rest with zeros. They differ in which draws are kept.
        With ``"shares"``, the kept draws are chosen at random, using the
        model's generator seeded from ``rng_seed``. With ``"quantiles"``,
        kept draw ``j`` of ``n`` is taken from the sorted draws at quantile
        level ``(j + 0.5) / n``, the midpoint of the ``j``-th of ``n``
        equal-probability slices, so even a few kept draws span the shape of
        the regression distribution. The strategy is validated by the config
        gate.

        Args:
            pred_binary (xr.DataArray): Event probabilities, dims (month,
                unit).
            pred_positive (xr.DataArray): Regression draws, dims (month, unit,
                draws).

        Returns:
            xr.DataArray: The combined integer draws, dims (month, unit,
            draws).

        Raises:
            ValueError: If a unit that keeps draws has a regression draw below
                1, such as the zero placeholder of a unit the regressor skipped.
        """
        kept = np.rint(pred_binary.values * pred_positive.sizes['draws']) > 0
        if (pred_positive.values[kept] < 1).any():
            raise ValueError('A unit that keeps regression draws has draws below 1; was its regression skipped?')
        strategy = self._hurdle_strategy
        rng = self.rng

        def hurdle_draws(p: float, draws: np.ndarray) -> np.ndarray:
            """Apply the hurdle strategy to one unit's draws."""
            sample_size = len(draws)
            # n_non_zero has a corresponding probability filter in _predict_step above
            n_non_zero = round(p * sample_size)
            if strategy == 'quantiles':
                levels = (np.arange(n_non_zero) + 0.5) / n_non_zero
                positions = (levels * sample_size).astype(int)
                non_zeroes = np.sort(draws)[positions]
            else:  # shares
                non_zeroes = rng.choice(draws, size=n_non_zero, replace=False)
            zeroes = np.zeros(sample_size - n_non_zero)
            combined = np.concatenate([zeroes, non_zeroes])
            return np.clip(combined.astype(np.int32), 0, None)

        combined = xr.apply_ufunc(
            hurdle_draws,
            pred_binary,
            pred_positive,
            input_core_dims=[(), ('draws',)],
            output_core_dims=[('draws',)],
            output_dtypes=[np.int32],
            vectorize=True,
        )

        return combined
