"""Config contract for views-skdistributional models, as pydantic schemas.

The two variants each declare a schema here:

- :class:`RegressorConfig` — the single-stage variant, whose
  ``algorithm`` value is itself the distributional regressor name
  (mirroring the model resolvers' catalog, ``PREDICTION_WRAPPERS``
  keys — extend both together);
- :class:`DistributionalHurdleConfig` — the Hurdle variant, which
  additionally declares its stage estimators (``model_clf`` /
  ``model_reg``) and the combination settings. Estimator-name
  validity is enforced by the model resolvers at construction time;
  the schemas carry key presence and value shape only.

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
from typing import Any, Literal, Mapping, Self, get_args

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

logger = logging.getLogger(__name__)


class ConfigContractError(ValueError):
    """A merged model config violates the views-skdistributional contract."""


class RegressorConfig(BaseModel):
    """Single-stage variant: ``algorithm`` selects the distributional regressor."""

    model_config = ConfigDict(extra="ignore")

    algorithm: Literal[
        "NGBoostRegressor",
        "RandomForestQuantileRegressor",
        "DistributionalRandomForestRegressor",
        "DummyDistributionalRegressor",
    ]
    parameters: Mapping[str, Any]
    pred_samples: int = Field(ge=1)
    regression_targets: list[str] = Field(min_length=1)

    @field_validator("pred_samples", mode="before")
    @classmethod
    def _pred_samples_not_bool(cls, value: int) -> int:
        if isinstance(value, bool):
            raise ValueError("pred_samples must be an integer, not a bool")
        return value


class DistributionalHurdleConfig(RegressorConfig):
    """Hurdle variant: stage estimators and the combination settings.

    ``parameters`` is inherited as a plain mapping and constrained by
    an after-validator: it must carry exactly the ``clf`` and ``reg``
    stage-kwargs mappings, nothing else.
    """

    algorithm: Literal["SkDistributionalHurdleModel"]  # type: ignore[assignment]
    model_clf: str
    model_reg: str
    hurdle_strategy: Literal["probabilistic", "shares"]
    hurdle_threshold: int = Field(ge=0)

    @field_validator("hurdle_threshold", mode="before")
    @classmethod
    def _hurdle_threshold_not_bool(cls, value: float) -> float:
        if isinstance(value, bool):
            raise ValueError("hurdle_threshold must be a number, not a bool")
        return value

    @model_validator(mode="after")
    def _parameters_hold_stage_kwargs(self) -> Self:
        expected = {"clf", "reg"}
        keys = set(self.parameters)
        if keys != expected:
            raise ValueError(
                f"parameters must contain exactly the keys {sorted(expected)}, "
                f"got {sorted(keys)}"
            )
        for stage in expected:
            if not isinstance(self.parameters[stage], Mapping):
                raise ValueError(
                    f"parameters.{stage} must be a mapping, "
                    f"got {type(self.parameters[stage]).__name__}"
                )
        return self


_HURDLE_ALGORITHM = "SkDistributionalHurdleModel"
_REGRESSOR_ALGORITHMS = frozenset(
    get_args(RegressorConfig.model_fields["algorithm"].annotation)
)

_VIOLATION = "views-skdistributional config contract violated:"


def _fail(message: str) -> None:
    logger.error(f"{_VIOLATION} {message}")
    raise ConfigContractError(f"{_VIOLATION} {message}")


def validate_config(config: Mapping[str, Any]) -> None:
    """Validate the views-skdistributional portion of a merged model config.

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
    algorithm = config.get("algorithm")
    if algorithm == _HURDLE_ALGORITHM:
        schema = DistributionalHurdleConfig
    elif algorithm in _REGRESSOR_ALGORITHMS:
        schema = RegressorConfig
    else:
        _fail(
            f"Unknown algorithm {algorithm!r}. Supported: "
            f"{sorted(_REGRESSOR_ALGORITHMS | {_HURDLE_ALGORITHM})}."
        )

    payload = {key: config[key] for key in schema.model_fields if key in config}
    try:
        schema.model_validate(payload)
    except ValidationError as error:
        details = "; ".join(
            f"{'.'.join(str(loc) for loc in issue['loc']) or '<root>'}: {issue['msg']}"
            for issue in error.errors()
        )
        _fail(f"invalid {schema.__name__} — {details}")
