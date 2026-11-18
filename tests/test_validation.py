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
    PointHurdleConfig,
    validate_config,
)

from .conftest import make_config

VALID = {
    variant: make_config(variant)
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


def test_unknown_hurdle_strategy_is_rejected():
    """RED: the config gate is the only check on ``hurdle_strategy``; an
    unknown strategy must fail there, naming the field."""
    with pytest.raises(ConfigContractError, match='hurdle_strategy'):
        validate_config({**VALID['dist_hurdle'], 'hurdle_strategy': 'banana'})


@pytest.mark.parametrize(
    'field, bad_value, message',
    [
        ('rng_seed', -1, 'greater than or equal to 0'),
        ('pred_samples', 0, 'greater than or equal to 1'),
        ('regression_targets', [], 'at least 1 item'),
    ],
)
def test_field_boundaries_are_enforced(field, bad_value, message):
    """BEIGE: the declared minimum boundaries of every constrained
    field reject with the pydantic diagnostic."""
    variant = {
        'rng_seed': 'point_single',
        'pred_samples': 'dist_single',
        'regression_targets': 'point_single',
    }[field]
    with pytest.raises(ConfigContractError) as error:
        validate_config({**VALID[variant], field: bad_value})
    assert message in str(error.value)


@pytest.mark.parametrize('field', ['rng_seed', 'pred_samples'])
def test_bools_masquerading_as_numbers_are_rejected(field):
    """RED: pydantic's lax mode would coerce True to 1 silently — the
    mode="before" guards must catch the raw bool first."""
    variant = {
        'rng_seed': 'point_single',
        'pred_samples': 'dist_single',
    }[field]
    with pytest.raises(ConfigContractError) as error:
        validate_config({**VALID[variant], field: True})
    assert 'bool' in str(error.value)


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


def test_point_hurdle_does_not_require_distributional_keys():
    """BEIGE: the point hurdle has no draw semantics — pred_samples,
    hurdle_strategy and draw_order are absent from its contract."""
    missing = {'pred_samples', 'hurdle_strategy', 'draw_order'} - set(
        PointHurdleConfig.model_fields
    )
    assert missing == {'pred_samples', 'hurdle_strategy', 'draw_order'}


def test_errors_are_config_contract_errors_not_raw_validation_errors():
    """GREEN: the public error type wraps pydantic diagnostics with the
    package prefix — consumers catch ConfigContractError, never
    pydantic's ValidationError."""
    with pytest.raises(ConfigContractError) as error:
        validate_config({**VALID['point_single'], 'parameters': [1, 2]})
    assert str(error.value).startswith('views-skstepshifter config contract violated:')
    assert 'parameters' in str(error.value)


@pytest.mark.parametrize('variant', VALID)
def test_log1p_target_transform_is_valid(variant):
    """GREEN: ``log1p`` is accepted for every variant."""
    validate_config({**VALID[variant], 'target_transform': 'log1p'})


@pytest.mark.parametrize('variant', VALID)
def test_missing_target_transform_is_rejected(variant):
    """RED: ``target_transform`` is required with no default — a config
    cannot silently train in a transformed space by omission."""
    config = {k: v for k, v in VALID[variant].items() if k != 'target_transform'}
    with pytest.raises(ConfigContractError, match='target_transform'):
        validate_config(config)


def test_unknown_target_transform_is_rejected():
    """RED: only registry names are valid — an unregistered transform
    fails instead of passing through to the models."""
    with pytest.raises(ConfigContractError, match='target_transform'):
        validate_config({**VALID['point_single'], 'target_transform': 'asinh'})


@pytest.mark.parametrize('variant', ['dist_single', 'dist_hurdle'])
def test_missing_draw_order_is_rejected(variant):
    """RED: ``draw_order`` is required on the distributional variants —
    the output order is a declared convention, never an implicit one."""
    config = {k: v for k, v in VALID[variant].items() if k != 'draw_order'}
    with pytest.raises(ConfigContractError, match='draw_order'):
        validate_config(config)


def test_unknown_draw_order_is_rejected():
    """RED: only the two declared orders are valid."""
    with pytest.raises(ConfigContractError, match='draw_order'):
        validate_config({**VALID['dist_single'], 'draw_order': 'descending'})
