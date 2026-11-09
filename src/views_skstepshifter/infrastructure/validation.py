"""Config contract for views-skstepshifter models, as pydantic schemas.

The four variants each declare a schema here:

- :class:`PointRegressorConfig` — the point single-stage variant,
  whose ``algorithm`` value is itself the point regressor name;
- :class:`DistributionalRegressorConfig` — the distributional
  single-stage variant, whose ``algorithm`` value is itself the
  distributional regressor name (mirroring the model resolvers'
  catalog, ``DISTRIBUTIONAL_PREDICTION_WRAPPERS`` keys — extend both together);
- :class:`PointHurdleConfig` — the point Hurdle variant, which
  additionally declares its stage estimators (``model_clf`` /
  ``model_reg``) and ``hurdle_threshold``;
- :class:`DistributionalHurdleConfig` — the distributional Hurdle
  variant, which adds ``hurdle_strategy`` and ``pred_samples`` on top.

Every variant requires ``rng_seed``: the base model class seeds both
its own generator and estimator ``random_state`` pins from it.
Estimator-name validity and point/distributional compatibility are
enforced here; model resolvers remain the construction-time backstop.

``validate_config`` extracts the schema's keys from the merged config
dict and validates through the selected schema. Every other key in
the merged config — the platform-mandatory surface (``name``,
``level``, ``creator``, ``steps``, ``algorithm`` presence,
``time_steps``, ``prediction_format``, ``rolling_origin_stride``,
targets/metrics, maturity), and machinery-injected keys such as
``sweep`` and ``run_type`` — is neither added nor owned by this
package and is deliberately not validated here.

Importable statically (e.g. from a views-models config check) or at
training time from the manager, on the same merged config dict.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any, Literal, Self, get_args

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

logger = logging.getLogger(__name__)

PointRegressorName = Literal[
    'XGBRegressor',
    'LGBMRegressor',
    'RandomForestRegressor',
    'DummyRegressor',
    'TabICLRegressor',
]
DistributionalRegressorName = Literal[
    'NGBoostRegressor',
    'RandomForestQuantileRegressor',
    'DistributionalRandomForestRegressor',
    'DummyDistributionalRegressor',
    'TabICLQuantileRegressor',
]
ClassifierName = Literal[
    'XGBClassifier',
    'RandomForestClassifier',
    'LGBMClassifier',
    'DummyClassifier',
    'TabICLClassifier',
]

POINT_REGRESSORS = frozenset(get_args(PointRegressorName))
DISTRIBUTIONAL_REGRESSORS = frozenset(get_args(DistributionalRegressorName))
CLASSIFIERS = frozenset(get_args(ClassifierName))


class ConfigContractError(ValueError):
    """A merged model config violates the views-skstepshifter contract."""


def _reject_bool(value: Any, name: str) -> Any:
    """Reject bools masquerading as ints/floats before pydantic coerces them.

    Pydantic's lax mode accepts ``True`` as ``1``/``1.0`` — silently,
    before ordinary validators run — so every numeric field check that
    must not take a bool runs through this ``mode="before"`` helper.
    """
    if isinstance(value, bool):
        # ValueError, not TypeError: pydantic only wraps ValueError into a
        # ValidationError here — a TypeError would propagate raw past the
        # except ValidationError mapping in validate_config.
        raise ValueError(f'{name} must be an integer, not a bool')  # noqa: TRY004
    return value


def _ensure_stage_kwargs(parameters: Mapping[str, Any]) -> None:
    """Hurdle contract: ``parameters`` carries exactly the ``clf`` and
    ``reg`` stage-kwargs mappings, nothing else."""
    expected = {'clf', 'reg'}
    keys = set(parameters)
    if keys != expected:
        raise ValueError(
            f'parameters must contain exactly the keys {sorted(expected)}, got {sorted(keys)}'
        )
    for stage in expected:
        if not isinstance(parameters[stage], Mapping):
            # ValueError, not TypeError: pydantic only wraps ValueError into
            # a ValidationError here — a TypeError would propagate raw past
            # the except ValidationError mapping in validate_config.
            raise ValueError(  # noqa: TRY004
                f'parameters.{stage} must be a mapping, got {type(parameters[stage]).__name__}'
            )


class _StepshifterConfigBase(BaseModel):
    """Fields every variant reads."""

    model_config = ConfigDict(extra='ignore')

    parameters: Mapping[str, Any]
    rng_seed: int = Field(ge=0)
    regression_targets: list[str] = Field(min_length=1)

    @field_validator('rng_seed', mode='before')
    @classmethod
    def _rng_seed_not_bool(cls, value: int) -> int:
        return _reject_bool(value, 'rng_seed')


class PointRegressorConfig(_StepshifterConfigBase):
    """Point single-stage variant: ``algorithm`` selects the point regressor."""

    algorithm: PointRegressorName


class DistributionalRegressorConfig(_StepshifterConfigBase):
    """Distributional single-stage variant: ``algorithm`` selects the
    distributional regressor."""

    algorithm: DistributionalRegressorName
    pred_samples: int = Field(ge=1)

    @field_validator('pred_samples', mode='before')
    @classmethod
    def _pred_samples_not_bool(cls, value: int) -> int:
        return _reject_bool(value, 'pred_samples')


class PointHurdleConfig(_StepshifterConfigBase):
    """Point Hurdle variant: stage estimators and the threshold."""

    algorithm: Literal['SkStepshifterHurdleModel']
    model_clf: ClassifierName
    model_reg: PointRegressorName
    hurdle_threshold: int = Field(ge=0)

    @field_validator('hurdle_threshold', mode='before')
    @classmethod
    def _hurdle_threshold_not_bool(cls, value: int) -> int:
        return _reject_bool(value, 'hurdle_threshold')

    @model_validator(mode='after')
    def _parameters_hold_stage_kwargs(self) -> Self:
        _ensure_stage_kwargs(self.parameters)
        return self


class DistributionalHurdleConfig(DistributionalRegressorConfig):
    """Distributional Hurdle variant: stage estimators, the combination
    settings, and draw-valued output."""

    algorithm: Literal['SkDistributionalHurdleModel']  # type: ignore[assignment]
    model_clf: ClassifierName
    model_reg: DistributionalRegressorName
    hurdle_strategy: Literal['probabilistic', 'shares']
    hurdle_threshold: int = Field(ge=0)

    @field_validator('hurdle_threshold', mode='before')
    @classmethod
    def _hurdle_threshold_not_bool(cls, value: int) -> int:
        return _reject_bool(value, 'hurdle_threshold')

    @model_validator(mode='after')
    def _parameters_hold_stage_kwargs(self) -> Self:
        _ensure_stage_kwargs(self.parameters)
        return self


_DISTRIBUTIONAL_HURDLE_ALGORITHM = 'SkDistributionalHurdleModel'
_POINT_HURDLE_ALGORITHM = 'SkStepshifterHurdleModel'
_VIOLATION = 'views-skstepshifter config contract violated:'


def _fail(message: str) -> None:
    logger.error(f'{_VIOLATION} {message}')
    raise ConfigContractError(f'{_VIOLATION} {message}')


def validate_config(config: Mapping[str, Any]) -> None:
    """Validate the views-skstepshifter portion of a merged model config.

    Selects the schema on ``algorithm`` (the value the manager routes
    on), extracts that schema's keys from ``config``, and validates the
    extracted payload. Unknown keys in the merged config are ignored:
    they belong to the platform surface, not this contract.

    Args:
        config: the merged config dict as passed to the model
            constructor (and as already audited by ``CoreConfigSniffer``
            for the platform-mandatory keys).

    Raises:
        ConfigContractError: on the first violation, with the
            per-field pydantic diagnostics included. Nothing is
            silently defaulted or coerced.
    """
    algorithm = config.get('algorithm')
    if algorithm == _DISTRIBUTIONAL_HURDLE_ALGORITHM:
        schema: type[BaseModel] = DistributionalHurdleConfig
    elif algorithm == _POINT_HURDLE_ALGORITHM:
        schema = PointHurdleConfig
    elif algorithm in DISTRIBUTIONAL_REGRESSORS:
        schema = DistributionalRegressorConfig
    elif algorithm in POINT_REGRESSORS:
        schema = PointRegressorConfig
    else:
        _fail(
            f'Unknown algorithm {algorithm!r}. Supported: '
            f'{sorted(DISTRIBUTIONAL_REGRESSORS | POINT_REGRESSORS | {_DISTRIBUTIONAL_HURDLE_ALGORITHM, _POINT_HURDLE_ALGORITHM})}.'
        )

    payload = {key: config[key] for key in schema.model_fields if key in config}
    try:
        schema.model_validate(payload)
    except ValidationError as error:
        details = '; '.join(
            f'{".".join(str(loc) for loc in issue["loc"]) or "<root>"}: {issue["msg"]}'
            for issue in error.errors()
        )
        _fail(f'invalid {schema.__name__} — {details}')
