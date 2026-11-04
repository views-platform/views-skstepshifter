"""Estimator-catalog contracts.

GREEN: every package-owned catalog name resolves to its estimator class
through the variant's resolver. RED: unknown names fail loudly. The
catalog-sync test pins wrapper dispatch to the validation contract.
"""

import pytest
from views_skdistributional.distributional.wrappers import DISTRIBUTIONAL_PREDICTION_WRAPPERS
from views_skdistributional.infrastructure.validation import (
    CLASSIFIERS,
    DISTRIBUTIONAL_REGRESSORS,
    POINT_REGRESSORS,
)
from views_skdistributional.models.distributional_model import SkDistributionalStepshifterModel
from views_skdistributional.models.stepshifter_hurdle_model import SkStepshifterHurdleModel
from views_skdistributional.models.stepshifter_model import SkStepshifterModel

from .conftest import make_config

PARTITIONS = {'train': [1, 20], 'test': [21, 40]}


def point_model():
    return SkStepshifterModel(make_config('point_single'), PARTITIONS)


def dist_model():
    return SkDistributionalStepshifterModel(make_config('dist_single'), PARTITIONS)


def hurdle_model():
    return SkStepshifterHurdleModel(make_config('point_hurdle'), PARTITIONS)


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
    from views_skdistributional.distributional.drf import DistributionalRandomForestRegressor

    assert (
        dist_model()._resolve_reg_model('DistributionalRandomForestRegressor')
        is DistributionalRandomForestRegressor
    )


@pytest.mark.parametrize('name', CLASSIFIERS)
def test_classifier_catalog_resolves(name):
    """GREEN: each documented classifier name resolves through the
    hurdle's resolver."""
    assert isinstance(hurdle_model()._resolve_clf_model(name), type)


def test_unknown_names_fail_loudly():
    """RED: a name outside the catalogs fails loudly, pointing at the
    config file — never an implicit default."""
    for resolver, name in [
        (point_model()._resolve_reg_model, 'BananaRegressor'),
        (dist_model()._resolve_reg_model, 'BananaRegressor'),
        (hurdle_model()._resolve_clf_model, 'BananaClassifier'),
    ]:
        with pytest.raises(ValueError, match='config file'):
            resolver(name)


def test_catalogs_stay_in_sync():
    """RED (drift): wrapper dispatch must cover exactly the
    distributional names owned by the package config contract."""
    assert set(DISTRIBUTIONAL_PREDICTION_WRAPPERS) == DISTRIBUTIONAL_REGRESSORS
    assert POINT_REGRESSORS
    assert CLASSIFIERS


def test_catalog_sync_survives_rename_churn():
    """RED (drift): make_config's variant presets must stay routable —
    each preset's algorithm must be a member of its own catalog."""
    presets = {v: make_config(v)['algorithm'] for v in ('point_single', 'dist_single')}
    assert presets['point_single'] in POINT_REGRESSORS
    assert presets['dist_single'] in DISTRIBUTIONAL_REGRESSORS
