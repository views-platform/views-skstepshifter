"""Configuration validation for views-skstepshifter models.

Each model variant has a pydantic schema. Together they define what a
views-skstepshifter config must contain: the supported estimator names,
the valid combinations of hurdle stages, and the settings each variant
requires. Platform keys owned by views-pipeline-core are not checked
here.

The estimator catalogs below must stay in step with the models' resolvers
and with ``DISTRIBUTIONAL_PREDICTION_WRAPPERS``; extend them together.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Annotated, Any, Literal, Self, get_args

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
    'SkXGBRegressor',
    'SkLGBMRegressor',
    'SkRandomForestRegressor',
    'DummyRegressor',
    'TabICLRegressor',
    'TabPFNRegressor',
]
DistributionalRegressorName = Literal[
    'NGBoostRegressor',
    'RandomForestQuantileRegressor',
    'DistributionalRandomForestRegressor',
    'DummyDistributionalRegressor',
    'TabICLQuantileRegressor',
    'TabPFNQuantileRegressor',
    'EpICLQuantileRegressor',
    'KumoEpiQuantileRegressor',
    'KumoTabularQuantileRegressor',
]
ClassifierName = Literal[
    'SkXGBClassifier',
    'SkRandomForestClassifier',
    'SkLGBMClassifier',
    'DummyClassifier',
    'TabICLClassifier',
    'TabPFNClassifier',
]
POINT_REGRESSORS = frozenset(get_args(PointRegressorName))
DISTRIBUTIONAL_REGRESSORS = frozenset(get_args(DistributionalRegressorName))
CLASSIFIERS = frozenset(get_args(ClassifierName))


class ConfigContractError(ValueError):
    """Raised when a merged model config violates the views-skstepshifter contract."""


def _reject_bool(value: Any, name: str) -> Any:
    """Reject a bool for a numeric field, which pydantic would accept as 1 or 0.

    Raises:
        ValueError: If ``value`` is a bool.
    """
    if isinstance(value, bool):
        # ValueError, not TypeError: pydantic only wraps ValueError into a
        # ValidationError here — a TypeError would propagate raw past the
        # except ValidationError mapping in validate_config.
        raise ValueError(f'{name} must be an integer, not a bool')  # noqa: TRY004
    return value


def _ensure_stage_kwargs(parameters: Mapping[str, Any]) -> None:
    """Check that hurdle ``parameters`` hold exactly a ``clf`` and a ``reg`` mapping.

    Raises:
        ValueError: If other keys are present or a stage is not a mapping.
    """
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
    """Configuration fields shared by all model variants.

    ``train_months`` sets how many of the last training months provide
    labels: ``"all"``, or a number of months. ``extended_conflict_features``
    switches on the conflict features the manager derives from the fatality
    variables, and ``history_duration`` is the number of months that caps
    their history; it is required with the features and unused without them.

    Methods:
        _rng_seed_not_bool: Reject a bool ``rng_seed``.
        _train_months_not_bool: Reject a bool ``train_months``.
        _history_duration_not_bool: Reject a bool ``history_duration``.
        _history_duration_with_the_features: Require ``history_duration``
            when the extended conflict features are on.
    """

    model_config = ConfigDict(extra='ignore')

    parameters: Mapping[str, Any]
    rng_seed: int = Field(ge=0)
    regression_targets: list[str] = Field(min_length=1)
    target_transform: Literal['identity', 'log1p']
    train_months: Annotated[int, Field(ge=1)] | Literal['all']
    extended_conflict_features: bool = Field(strict=True)
    history_duration: Annotated[int, Field(ge=1)] | None = None

    @field_validator('rng_seed', mode='before')
    @classmethod
    def _rng_seed_not_bool(cls, value: int) -> int:
        """Reject a bool ``rng_seed``."""
        return _reject_bool(value, 'rng_seed')

    @field_validator('train_months', mode='before')
    @classmethod
    def _train_months_not_bool(cls, value: int | str) -> int | str:
        """Reject a bool ``train_months``."""
        return _reject_bool(value, 'train_months')

    @field_validator('history_duration', mode='before')
    @classmethod
    def _history_duration_not_bool(cls, value: int | None) -> int | None:
        """Reject a bool ``history_duration``."""
        return _reject_bool(value, 'history_duration')

    @model_validator(mode='after')
    def _history_duration_with_the_features(self) -> Self:
        """Require ``history_duration`` when the extended conflict features are on."""
        if self.extended_conflict_features and self.history_duration is None:
            raise ValueError('history_duration is required when extended_conflict_features is true')
        return self


class PointRegressorConfig(_StepshifterConfigBase):
    """Configuration schema for single-stage point models.

    ``algorithm`` names the point regressor.
    """

    algorithm: PointRegressorName


class DistributionalRegressorConfig(_StepshifterConfigBase):
    """Configuration schema for single-stage distributional models.

    ``algorithm`` names the distributional regressor.

    Methods:
        _n_posterior_samples_not_bool: Reject a bool ``n_posterior_samples``.
    """

    algorithm: DistributionalRegressorName
    n_posterior_samples: int = Field(ge=1)
    draw_order: Literal['sorted', 'randomized']

    @field_validator('n_posterior_samples', mode='before')
    @classmethod
    def _n_posterior_samples_not_bool(cls, value: int) -> int:
        """Reject a bool ``n_posterior_samples``."""
        return _reject_bool(value, 'n_posterior_samples')


class PointHurdleConfig(_StepshifterConfigBase):
    """Configuration schema for point hurdle models.

    Methods:
        _parameters_hold_stage_kwargs: Require ``parameters`` to hold the
            ``clf`` and ``reg`` stage settings.
    """

    algorithm: Literal['SkStepshifterHurdleModel']
    model_clf: ClassifierName
    model_reg: PointRegressorName

    @model_validator(mode='after')
    def _parameters_hold_stage_kwargs(self) -> Self:
        """Require ``parameters`` to hold the ``clf`` and ``reg`` stage settings."""
        _ensure_stage_kwargs(self.parameters)
        return self


class DistributionalHurdleConfig(DistributionalRegressorConfig):
    """Configuration schema for distributional hurdle models.

    Methods:
        _parameters_hold_stage_kwargs: Require ``parameters`` to hold the
            ``clf`` and ``reg`` stage settings.
    """

    algorithm: Literal['SkDistributionalHurdleModel']  # type: ignore[assignment]
    model_clf: ClassifierName
    model_reg: DistributionalRegressorName
    hurdle_strategy: Literal['shares', 'quantiles']

    @model_validator(mode='after')
    def _parameters_hold_stage_kwargs(self) -> Self:
        """Require ``parameters`` to hold the ``clf`` and ``reg`` stage settings."""
        _ensure_stage_kwargs(self.parameters)
        return self


_DISTRIBUTIONAL_HURDLE_ALGORITHM = 'SkDistributionalHurdleModel'
_POINT_HURDLE_ALGORITHM = 'SkStepshifterHurdleModel'
_VIOLATION = 'views-skstepshifter config contract violated:'


def _fail(message: str) -> None:
    """Log a contract violation and raise ``ConfigContractError``."""
    logger.error(f'{_VIOLATION} {message}')
    raise ConfigContractError(f'{_VIOLATION} {message}')


def validate_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the package-specific part of a merged model config.

    The schema is selected by ``algorithm``, the same value the manager
    uses to choose the model class. Keys that the schema does not define
    are ignored, because they belong to the platform. No values are
    defaulted or coerced. The manager calls this before training, and it
    can also be called directly, for example to check model configs in
    views-models.

    Args:
        config (Mapping[str, Any]): The merged model config.

    Returns:
        dict[str, Any]: The validated values of the keys the package owns,
        which the manager stores with a trained model and compares when the
        model is loaded.

    Raises:
        ConfigContractError: If the config violates the contract, with
            every failing field listed.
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

    return _validate_schema(schema, config)


def _validate_schema(schema: type[BaseModel], config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the keys of a config that a schema defines and return their validated values.

    Fails with every failing field listed.
    """
    payload = {key: config[key] for key in schema.model_fields if key in config}
    try:
        validated = schema.model_validate(payload)
    except ValidationError as error:
        details = '; '.join(
            f'{".".join(str(loc) for loc in issue["loc"]) or "<root>"}: {issue["msg"]}'
            for issue in error.errors()
        )
        _fail(f'invalid {schema.__name__} — {details}')
    return validated.model_dump()
