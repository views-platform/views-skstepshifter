"""Scikit-learn compatible wrapper for NGBoost's ``NGBRegressor``."""

import warnings
from typing import Literal

import numpy as np
from ngboost import NGBRegressor
from ngboost.distns import Exponential, LogNormal, Normal
from ngboost.scores import CRPScore, LogScore
from sklearn.base import BaseEstimator, check_is_fitted, clone
from sklearn.tree import DecisionTreeRegressor


class NGBRegressorWrapper(BaseEstimator):
    """Scikit-learn compatible NGBoost regressor with configurable base-learner settings.

    NGBoost expects its base learner as an estimator object, which cannot
    be set from a config or a sweep. This wrapper exposes the settings of
    the base decision tree as ``base_*`` parameters and builds the tree in
    ``fit``. All other parameters are passed to ``NGBRegressor``
    unchanged. ``dist`` and ``score`` are given by name: ``"LogNormal"``,
    ``"Normal"`` or ``"Exponential"``, and ``"CRPScore"`` or
    ``"LogScore"``.

    The default ``LogNormal`` distribution cannot fit targets that contain
    zeros. Use it as the regression stage of a hurdle model, or choose
    another distribution.

    Methods:
        fit: Fit the NGBoost model.
        predict: Sample from the predicted distribution of each row.
    """

    def __init__(
        self,
        base_criterion: Literal[
            'squared_error', 'friedman_mse', 'absolute_error', 'poisson'
        ] = 'friedman_mse',
        base_splitter: Literal['best', 'random'] = 'random',
        base_max_depth: int = 3,
        dist: str = 'LogNormal',
        score: str = 'CRPScore',
        natural_gradient=True,
        n_estimators: int = 500,
        learning_rate: float = 0.01,
        minibatch_frac: float = 1.0,
        col_sample: float = 1.0,
        verbose: bool = False,
        verbose_eval: int = 100,
        tol: float = 1e-4,
        random_state: int | None = None,
        validation_fraction: float = 0.1,
        early_stopping_rounds: int | None = None,
    ):
        self.base_criterion = base_criterion
        self.base_splitter = base_splitter
        self.base_max_depth = base_max_depth
        self.dist = dist
        self.score = score
        self.natural_gradient = natural_gradient
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.minibatch_frac = minibatch_frac
        self.col_sample = col_sample
        self.verbose = verbose
        self.verbose_eval = verbose_eval
        self.tol = tol
        self.random_state = random_state
        self.validation_fraction = validation_fraction
        self.early_stopping_rounds = early_stopping_rounds

    def fit(self, X, y) -> 'NGBRegressorWrapper':
        """Fit the NGBoost model.

        Args:
            X (array-like): Training features.
            y (array-like): Training targets.

        Returns:
            NGBRegressorWrapper: The fitted estimator.
        """
        base_estimator = DecisionTreeRegressor(
            criterion=self.base_criterion,
            splitter=self.base_splitter,  # type: ignore
            max_depth=self.base_max_depth,
            random_state=self.random_state,
        )
        dists = {'LogNormal': LogNormal, 'Normal': Normal, 'Exponential': Exponential}
        scores = {'CRPScore': CRPScore, 'LogScore': LogScore}
        ngb = NGBRegressor(
            Dist=dists[self.dist],
            Score=scores[self.score],
            Base=base_estimator,
            natural_gradient=self.natural_gradient,
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            minibatch_frac=self.minibatch_frac,
            col_sample=self.col_sample,
            verbose=self.verbose,
            verbose_eval=self.verbose_eval,
            tol=self.tol,
            random_state=self.random_state,
            validation_fraction=self.validation_fraction,
            early_stopping_rounds=self.early_stopping_rounds,
        )
        self.estimator_ = clone(ngb)
        # tends to get runtime warnings from CRPS scorer that are quite annoying
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            self.estimator_.fit(X, y)
        self.is_fitted_ = True
        return self

    def predict(self, X, sample_size: int = 1000) -> np.ndarray:
        """Sample from the predicted distribution of each row.

        Each call creates a new generator from ``random_state``, so the
        same seed reproduces the same draws.

        Args:
            X (array-like): Rows to predict.
            sample_size (int): Number of draws per row.

        Returns:
            np.ndarray: Rounded draws of shape ``(len(X), sample_size)``.
        """
        check_is_fitted(self, 'is_fitted_')
        rng = np.random.default_rng(self.random_state)
        y_dist = self.estimator_.pred_dist(X)
        # the ngboost distribution delegates rvs to its frozen scipy distribution,
        # whose parameters are per-row arrays: size (sample_size, n_rows) broadcasts
        # one independent column of draws per row.
        y_hat = y_dist.rvs(size=(sample_size, len(X)), random_state=rng).T.round(0)
        return y_hat
