"""Estimator-catalog contracts.

GREEN: every package-owned catalog name resolves to its estimator class
through the variant's resolver. RED: unknown names fail loudly. The
sync tests pin wrapper dispatch and the target transforms to the
validation contract. The TabPFN tests pin that resolving a TabPFN name
turns on the built-model sharing its estimators rely on.
"""

import os
from typing import get_args

import numpy as np
import pytest
from views_skstepshifter.distributional.wrappers import DISTRIBUTIONAL_PREDICTION_WRAPPERS
from views_skstepshifter.infrastructure.validation import (
    CLASSIFIERS,
    DISTRIBUTIONAL_REGRESSORS,
    POINT_REGRESSORS,
    _StepshifterConfigBase,
)

from .conftest import make_model


def point_model():
    return make_model('point_single')


def dist_model():
    return make_model('dist_single')


def hurdle_model():
    return make_model('point_hurdle')


@pytest.mark.parametrize('name', POINT_REGRESSORS)
def test_point_catalog_resolves(name):
    """GREEN: each documented point-catalog name resolves to its
    estimator class (the resolver branch is the sync point)."""
    assert isinstance(point_model()._resolve_reg_model(name), type)


@pytest.mark.parametrize(
    'name', DISTRIBUTIONAL_REGRESSORS - {'DistributionalRandomForestRegressor'}
)
def test_distributional_catalog_resolves(name):
    """GREEN: each documented distributional name resolves to its
    estimator class."""
    assert isinstance(dist_model()._resolve_reg_model(name), type)


@pytest.mark.drf
def test_drf_catalog_resolves():
    """GREEN (opt-in): the R-backed catalog branch resolves when its
    substrate is explicitly enabled."""
    pytest.importorskip('rpy2', reason='rpy2 unavailable — DRF tests skipped')
    from views_skstepshifter.distributional.drf import DistributionalRandomForestRegressor

    assert (
        dist_model()._resolve_reg_model('DistributionalRandomForestRegressor')
        is DistributionalRandomForestRegressor
    )


@pytest.mark.parametrize('name', CLASSIFIERS)
def test_classifier_catalog_resolves(name):
    """GREEN: each documented classifier name resolves through the
    hurdle's resolver."""
    assert isinstance(hurdle_model()._resolve_clf_model(name), type)


TABPFN_RESOLUTIONS = [
    (point_model, '_resolve_reg_model', 'TabPFNRegressor'),
    (dist_model, '_resolve_reg_model', 'TabPFNQuantileRegressor'),
    (hurdle_model, '_resolve_clf_model', 'TabPFNClassifier'),
]


@pytest.mark.parametrize(('make', 'resolver', 'name'), TABPFN_RESOLUTIONS)
def test_tabpfn_resolution_turns_on_model_sharing(monkeypatch, make, resolver, name):
    """GREEN: resolving a TabPFN name sets a built-model cache of two
    entries, so the run's estimators share one model per task instead of
    holding (and pickling) a copy each."""
    monkeypatch.delenv('TABPFN_MODEL_CACHE_SIZE', raising=False)
    getattr(make(), resolver)(name)
    assert os.environ['TABPFN_MODEL_CACHE_SIZE'] == '2'


@pytest.mark.parametrize(('make', 'resolver', 'name'), TABPFN_RESOLUTIONS)
def test_tabpfn_resolution_keeps_a_user_cache_size(monkeypatch, make, resolver, name):
    """BEIGE: a cache size the user has already set is never overridden."""
    monkeypatch.setenv('TABPFN_MODEL_CACHE_SIZE', '5')
    getattr(make(), resolver)(name)
    assert os.environ['TABPFN_MODEL_CACHE_SIZE'] == '5'


def test_unknown_names_fail_loudly():
    """RED: a name outside the catalogs fails loudly, pointing at the
    config file — never an implicit default."""
    for resolver, name in [
        (point_model()._resolve_reg_model, 'BananaRegressor'),
        (dist_model()._resolve_reg_model, 'BananaRegressor'),
        (hurdle_model()._resolve_clf_model, 'BananaClassifier'),
        (point_model()._resolve_target_transform, 'banana'),
    ]:
        with pytest.raises(ValueError, match='config file'):
            resolver(name)


def test_wrapper_dispatch_matches_the_distributional_catalog():
    """RED (drift): wrapper dispatch must cover exactly the
    distributional names owned by the package config contract."""
    assert set(DISTRIBUTIONAL_PREDICTION_WRAPPERS) == DISTRIBUTIONAL_REGRESSORS


def test_every_gate_transform_resolves_to_an_inverse_pair():
    """RED (drift): every transform name the gate accepts resolves to a
    forward and inverse pair that round-trips non-negative labels."""
    annotation = _StepshifterConfigBase.model_fields['target_transform'].annotation
    values = np.array([0.0, 1.5, 7.0])
    for name in get_args(annotation):
        forward, inverse = point_model()._resolve_target_transform(name)
        assert np.allclose(inverse(forward(values)), values)
