"""Config-contract tests for the pydantic validation module.

All three ADR-005 tiers: the four schemas' happy paths (GREEN), the
boundary values of every constrained field (BEIGE), and the adversarial
inputs each guard exists for (RED). Errors surface as
``ConfigContractError`` with per-field diagnostics — never a raw
pydantic ValidationError.
"""

import pytest
from views_skstepshifter.infrastructure.validation import (
    ConfigContractError,
    validate_config,
)

from .conftest import make_config

VALID = {
    variant: {**make_config(variant), 'level': 'cm'}
    for variant in ('point_single', 'point_hurdle', 'dist_single', 'dist_hurdle')
}


@pytest.mark.parametrize('variant', VALID)
def test_valid_configs_pass_with_platform_noise(variant):
    """GREEN: each variant's config validates; platform-mandatory and
    machinery-injected keys in the merged config are ignored, not
    owned, by this contract."""
    validate_config(
        {
            **VALID[variant],
            'name': 'm',
            'level': 'cm',
            'steps': [1],
            'sweep': False,
            'run_type': 'calibration',
            'creator': 'agent',
        }
    )


@pytest.mark.parametrize(
    'variant, schema_name',
    [
        ('point_single', 'PointRegressorConfig'),
        ('dist_single', 'DistributionalRegressorConfig'),
        ('point_hurdle', 'PointHurdleConfig'),
        ('dist_hurdle', 'DistributionalHurdleConfig'),
    ],
)
def test_dispatch_selects_the_schema_on_algorithm(variant, schema_name):
    """GREEN: the algorithm value routes the config to exactly one
    schema — observable through the schema name in the error
    diagnostics."""
    with pytest.raises(ConfigContractError, match=schema_name):
        validate_config({**VALID[variant], 'rng_seed': None})


def test_unknown_algorithm_is_rejected_with_catalog():
    """RED: an algorithm outside the four catalogs fails loudly,
    including the origin stepshifter family names this package split
    from."""
    for alien in ('DshurfModel', 'ShurfModel', 'XGBRFRegressor', None, 42):
        with pytest.raises(ConfigContractError, match='Unknown algorithm'):
            validate_config({**VALID['point_single'], 'algorithm': alien})


@pytest.mark.parametrize(
    'variant, override, field',
    [
        ('point_hurdle', {'model_reg': 'DummyDistributionalRegressor'}, 'model_reg'),
        ('dist_hurdle', {'model_reg': 'DummyRegressor'}, 'model_reg'),
        ('point_hurdle', {'model_clf': 'BananaClassifier'}, 'model_clf'),
        ('dist_hurdle', {'model_clf': 'BananaClassifier'}, 'model_clf'),
    ],
)
def test_hurdle_estimators_must_match_the_declared_variant(variant, override, field):
    """RED: stage estimators must belong to the package catalog selected
    by the hurdle algorithm; manager routing must never receive a
    point/distributional mismatch that passed the config gate."""
    with pytest.raises(ConfigContractError, match=field):
        validate_config({**VALID[variant], **override})


_SHARED_KEYS = {
    'parameters',
    'rng_seed',
    'regression_targets',
    'target_transform',
    'level',
    'train_months',
}
_DRAW_KEYS = {'pred_samples', 'draw_order'}
_STAGE_KEYS = {'model_clf', 'model_reg'}
REQUIRED_KEYS = {
    'point_single': _SHARED_KEYS,
    'dist_single': _SHARED_KEYS | _DRAW_KEYS,
    'point_hurdle': _SHARED_KEYS | _STAGE_KEYS,
    'dist_hurdle': _SHARED_KEYS | _DRAW_KEYS | _STAGE_KEYS | {'hurdle_strategy'},
}


@pytest.mark.parametrize(
    'variant, key',
    [(variant, key) for variant, keys in REQUIRED_KEYS.items() for key in sorted(keys)],
)
def test_required_keys_have_no_default(variant, key):
    """RED: every key of a variant's contract is required — omitting one
    fails, naming it, instead of falling back to a default."""
    config = {k: v for k, v in VALID[variant].items() if k != key}
    with pytest.raises(ConfigContractError, match=key):
        validate_config(config)


@pytest.mark.parametrize(
    'variant, field, bad_value',
    [
        ('point_single', 'rng_seed', -1),
        ('dist_single', 'pred_samples', 0),
        ('point_single', 'regression_targets', []),
        ('point_single', 'target_transform', 'asinh'),
        ('dist_single', 'draw_order', 'descending'),
        ('dist_hurdle', 'hurdle_strategy', 'banana'),
    ],
)
def test_values_outside_the_contract_are_rejected(variant, field, bad_value):
    """BEIGE: each constrained field rejects values below its minimum or
    outside its declared set, naming the field."""
    with pytest.raises(ConfigContractError, match=field):
        validate_config({**VALID[variant], field: bad_value})


@pytest.mark.parametrize('field', ['rng_seed', 'pred_samples', 'train_months'])
def test_bools_masquerading_as_numbers_are_rejected(field):
    """RED: pydantic's lax mode would coerce True to 1 silently — the
    mode="before" guards must catch the raw bool first."""
    variant = {
        'rng_seed': 'point_single',
        'pred_samples': 'dist_single',
        'train_months': 'point_single',
    }[field]
    with pytest.raises(ConfigContractError) as error:
        validate_config({**VALID[variant], 'level': 'pgm', field: True})
    assert 'bool' in str(error.value)


@pytest.mark.parametrize('variant', VALID)
@pytest.mark.parametrize('level', ['cm', 'pgm'])
def test_all_train_months_are_accepted_at_every_level(variant, level):
    """GREEN: "all" keeps every training month and is valid at any level."""
    validate_config({**VALID[variant], 'level': level, 'train_months': 'all'})


@pytest.mark.parametrize('variant', VALID)
def test_limited_train_months_are_accepted_at_pgm_level(variant):
    """GREEN: a pgm config may limit its training labels to a number of
    months, for every variant."""
    validate_config({**VALID[variant], 'level': 'pgm', 'train_months': 60})


@pytest.mark.parametrize('bad_value', [0, -12, 'ALL', 'none', None, 60.5])
def test_train_months_outside_the_contract_are_rejected(bad_value):
    """BEIGE: train_months is "all" or a whole number of at least 1 month;
    1 is the smallest accepted, anything else fails, naming the field."""
    validate_config({**VALID['point_single'], 'level': 'pgm', 'train_months': 1})
    with pytest.raises(ConfigContractError, match='train_months'):
        validate_config({**VALID['point_single'], 'level': 'pgm', 'train_months': bad_value})


@pytest.mark.parametrize('variant', VALID)
def test_limited_train_months_are_rejected_below_pgm_level(variant):
    """RED: limited train_months in a cm config fail loudly instead of
    silently shortening the cm training data."""
    with pytest.raises(ConfigContractError, match='only supported at pgm level'):
        validate_config({**VALID[variant], 'train_months': 60})


@pytest.mark.parametrize('variant', ['point_hurdle', 'dist_hurdle'])
class TestHurdleStageKwargs:
    def test_flat_parameters_are_rejected(self, variant):
        """RED: hurdle parameters must carry exactly the clf/reg stage
        kwargs — a flat estimator dict is a config mistake, and the
        single-stage shape must not silently pass a hurdle."""
        with pytest.raises(ConfigContractError, match="exactly the keys \\['clf', 'reg'\\]"):
            validate_config({**VALID[variant], 'parameters': {'n_estimators': 5}})

    def test_extra_stage_keys_are_rejected(self, variant):
        """RED: a stray third key is a typo or drift — exact set, not
        subset."""
        with pytest.raises(ConfigContractError, match="got \\['clf', 'reg', 'typo'\\]"):
            validate_config({**VALID[variant], 'parameters': {'clf': {}, 'reg': {}, 'typo': {}}})

    def test_non_mapping_stage_kwargs_are_rejected(self, variant):
        """RED: a stage's value must itself be a kwargs mapping."""
        with pytest.raises(ConfigContractError, match='parameters.clf must be a mapping'):
            validate_config({**VALID[variant], 'parameters': {'clf': 5, 'reg': {}}})


def test_errors_are_config_contract_errors_not_raw_validation_errors():
    """GREEN: the public error type wraps pydantic diagnostics with the
    package prefix — consumers catch ConfigContractError, never
    pydantic's ValidationError."""
    with pytest.raises(ConfigContractError) as error:
        validate_config({**VALID['point_single'], 'parameters': [1, 2]})
    assert str(error.value).startswith('views-skstepshifter config contract violated:')
    assert 'parameters' in str(error.value)
