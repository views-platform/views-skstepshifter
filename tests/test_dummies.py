"""Baseline estimator contracts (the feature-blind dummies).

The dummies double as sweep stage-pins and baselines; their contracts
are the exact values the analytic model tests rely on (prior
probability, bootstrap shape) plus loud failure modes.
"""

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError
from views_skdistributional.infrastructure.dummies import (
    EmpiricalDummyRegressor,
    PriorDummyClassifier,
    dummy_predict,
)


def test_prior_classifier_returns_training_base_rate():
    """GREEN: strategy='prior' — predict_proba's positive column is the
    training share of positive labels, for every row."""
    clf = PriorDummyClassifier()
    X = np.zeros((4, 2))
    clf.fit(X, np.array([0, 1, 0, 1]))
    proba = clf.predict_proba(X)
    assert proba.shape == (4, 2)
    assert np.allclose(proba[:, 1], 0.5)


def test_empirical_regressor_bootstraps_fitted_values():
    """GREEN: predict draws ``sample_size`` values with replacement
    from the fitted values, per row."""
    reg = EmpiricalDummyRegressor()
    reg.fit(np.zeros((3, 2)), np.array([1.0, 2.0, 3.0]))
    draws = reg.predict(np.zeros((5, 2)), sample_size=10)
    assert draws.shape == (5, 10)
    assert set(np.unique(draws)) <= {1.0, 2.0, 3.0}


def test_empirical_regressor_is_seeded_by_random_state():
    """GREEN: the bootstrap is deterministic under the family seeding
    contract — same seed, identical draws; different seed, different
    draws."""

    def draws(seed):
        reg = EmpiricalDummyRegressor(random_state=seed)
        reg.fit(np.zeros((3, 2)), np.arange(1.0, 100.0))
        return reg.predict(np.zeros((2, 2)), sample_size=20)

    assert np.array_equal(draws(42), draws(42))
    assert not np.array_equal(draws(42), draws(7))


def test_empirical_regressor_exposes_random_state():
    """GREEN: ``random_state`` is a first-class parameter — the base
    ``_set_random_state`` pin discovers it through get_params (the
    set_params lesson: a no-arg __init__ hides the parameter surface)."""
    reg = EmpiricalDummyRegressor()
    assert 'random_state' in reg.get_params()
    reg.set_params(random_state=42)
    assert reg.get_params()['random_state'] == 42


def test_empirical_regressor_empty_labels_fail_loudly():
    """RED: an empty label set is a configuration error upstream — fit
    fails loudly instead of predicting from nothing."""
    reg = EmpiricalDummyRegressor()
    with pytest.raises(ValueError, match='empty label set'):
        reg.fit(np.zeros((0, 2)), np.array([]))


def test_unfitted_predictions_fail_loudly():
    """RED: predict before fit raises sklearn's NotFittedError — both
    dummies."""
    with pytest.raises(NotFittedError):
        PriorDummyClassifier().predict_proba(np.zeros((1, 2)))
    with pytest.raises(NotFittedError):
        EmpiricalDummyRegressor().predict(np.zeros((1, 2)), sample_size=5)


def test_dummy_predict_adapter_shape():
    """GREEN: the DISTRIBUTIONAL_PREDICTION_WRAPPERS adapter returns
    the (len(X), sample_size) bootstrap matrix."""
    reg = EmpiricalDummyRegressor()
    reg.fit(np.zeros((3, 2)), np.array([1.0, 2.0, 3.0]))
    out = dummy_predict(reg, np.zeros((6, 2)), 7)
    assert out.shape == (6, 7)
