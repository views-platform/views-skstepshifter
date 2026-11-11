"""Dummy estimators that ignore the features and predict from the training targets.

They serve as baselines and allow fast end-to-end runs for debugging. In a
hurdle model, using a dummy for one stage means a sweep's metric changes
only with the settings of the other stage.
"""

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.utils.validation import check_is_fitted


class PriorDummyClassifier(DummyClassifier):
    """Classifier that predicts the training share of positives for every row.

    This is a ``DummyClassifier`` with ``strategy="prior"`` fixed, so it
    can be created from an empty parameter dict. Its methods are
    inherited from ``DummyClassifier``.
    """

    def __init__(self):
        super().__init__(strategy='prior')


class EmpiricalDummyRegressor(BaseEstimator):
    """Distributional regressor that resamples the training targets.

    Every row receives the same forecast, a sample drawn from the targets
    the model was fit on. In a single-stage model these are all targets;
    as a hurdle's regression stage they are the positive targets only.

    Args:
        random_state (int | None): Seed for the resampling, set from
            ``rng_seed`` by the models.

    Methods:
        fit: Store the training targets.
        predict: Draw ``sample_size`` training targets per row, with
            replacement.
    """

    def __init__(self, random_state: int | None = None):
        self.random_state = random_state

    def fit(self, X, y) -> 'EmpiricalDummyRegressor':
        """Store the training targets.

        Args:
            X (array-like): Training features; ignored.
            y (array-like): Training targets.

        Returns:
            EmpiricalDummyRegressor: The fitted estimator.

        Raises:
            ValueError: If ``y`` is empty.
        """
        y = np.asarray(y, dtype=float)
        if y.size == 0:
            raise ValueError('EmpiricalDummyRegressor fit on an empty label set.')
        self.values_ = y
        self.is_fitted_ = True
        return self

    def predict(self, X, sample_size: int = 1000) -> np.ndarray:
        """Draw ``sample_size`` training targets per row, with replacement.

        Args:
            X (array-like): Rows to predict; only their number is used.
            sample_size (int): Number of draws per row.

        Returns:
            np.ndarray: Draws of shape ``(len(X), sample_size)``.
        """
        check_is_fitted(self, 'is_fitted_')
        n_rows = len(X)
        rng = np.random.default_rng(self.random_state)
        return rng.choice(self.values_, size=(n_rows, sample_size), replace=True)


def dummy_predict(model: EmpiricalDummyRegressor, X, sample_size: int) -> np.ndarray:
    """Return ``EmpiricalDummyRegressor`` predictions in the standard draw format.

    Registered in ``DISTRIBUTIONAL_PREDICTION_WRAPPERS``.
    """
    return model.predict(X, sample_size=sample_size)
