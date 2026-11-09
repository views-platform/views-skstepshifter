"""xarray <-> views-frames converters.

The models' canonical internal form is xarray; views-frames is the
platform boundary. The explicit sample axis (``S >= 1``, views-frames
ADR-012) is a views-frames concern and is inserted HERE, never in the
models: point arrays arrive as ``(month_id, level)`` and gain a
length-1 sample axis; distributional arrays arrive with their draws
axis and pass through as ``(N, S)``.

Row order of the constructed frames is C-order over
``(month_id, level)`` — the same order the models' retired
stack-to-DataFrame path produced.
"""

from __future__ import annotations

import logging

import numpy as np
import xarray as xr
from views_frames import (
    FeatureFrame,
    FrameMetadata,
    PredictionFrame,
    SpatialLevel,
    SpatioTemporalIndex,
)

logger = logging.getLogger(__name__)


def prediction_frame_from_xarray(
    da: xr.DataArray,
    level: str,
    metadata: FrameMetadata | None = None,
) -> PredictionFrame:
    """Convert a model output DataArray into a ``PredictionFrame``.

    Args:
        da: dims ``(time, entity)`` — point, the sample axis is
            inserted as length 1 — or ``(time, entity, draws)`` with
            ``S = len(draws)``. The first two dims are the time and
            entity axes in order, as the model family constructs them.
        level: the platform level key (``'cm'`` / ``'pgm'``).
        metadata: typed provenance; ``FrameMetadata()`` when omitted.

    Returns:
        A ``PredictionFrame`` with ``values (N, S)`` float32, ``N`` in
        C-order over ``(time, entity)``, and identifiers from the
        DataArray's coordinates.
    """
    dims = da.dims
    if len(dims) not in (2, 3):
        raise ValueError(f'DataArray must have dims (time, entity[, draws]), got {dims!r}.')
    time_name, entity_name = dims[0], dims[1]
    months = np.asarray(da.coords[time_name].values)
    units = np.asarray(da.coords[entity_name].values)
    values = np.asarray(da.values, dtype=np.float32)
    if values.ndim == 2:
        values = values.reshape(-1, 1)
    elif values.ndim == 3:
        values = values.reshape(-1, values.shape[2])
    else:
        raise ValueError(f'Unexpected values shape {da.values.shape} for dims {dims!r}.')

    n_rows = len(months) * len(units)
    if values.shape[0] != n_rows:
        raise ValueError(
            f'Values have {values.shape[0]} rows but the (time, entity) grid holds {n_rows} cells.'
        )

    time = np.repeat(months, len(units)).astype(np.int64)
    unit = np.tile(units, len(months)).astype(np.int64)

    try:
        spatial_level = SpatialLevel(level)
    except ValueError:
        raise ValueError(
            f'Unknown level {level!r}. Supported: {[e.value for e in SpatialLevel]}.'
        ) from None

    return PredictionFrame(
        y_pred=values,
        index=SpatioTemporalIndex(time=time, unit=unit, level=spatial_level),
        metadata=metadata if metadata is not None else FrameMetadata(),
    )


def xarray_from_feature_frame(
    ff: FeatureFrame,
    targets: list[str] | None = None,
) -> xr.Dataset:
    """Convert a ``FeatureFrame`` into a panel Dataset.

    The inverse direction of :func:`prediction_frame_from_xarray`,
    for the input side: identifiers become the time/entity coordinates
    and every column (features and targets alike — the frame carries
    targets among ``y_features``) becomes a ``(time, entity)`` data
    var, float32.

    Requires the full observation grid: the rows must cover every
    ``(time, entity)`` combination exactly once (observed input frames
    are ``S = 1`` and rectangular by construction; a ragged frame is a
    data error, not something to fill silently).

    Args:
        ff: a frame with ``values (N, F, S=1)``.
        targets: names that must be present among ``ff.feature_names``
            — recorded in ``ds.attrs['targets']`` and validated loudly;
            the caller separates them from features downstream.

    Returns:
        An ``xr.Dataset`` with dims ``(month_id, <entity>, S=1)``
        squeezed to ``(month_id, <entity>)`` per var.
    """
    entity_column = ff.index.level.entity_column
    time = np.asarray(ff.identifiers['time'], dtype=np.int64)
    unit = np.asarray(ff.identifiers['unit'], dtype=np.int64)
    values = np.asarray(ff.values, dtype=np.float32)

    if values.ndim != 3 or values.shape[2] != 1:
        raise ValueError(
            f'FeatureFrame values must be (N, F, 1) for observed data, got {values.shape}.'
        )
    if len(time) != values.shape[0] or len(unit) != values.shape[0]:
        raise ValueError('FeatureFrame identifiers and values disagree on row count.')

    if targets is not None:
        missing = [name for name in targets if name not in ff.feature_names]
        if missing:
            raise ValueError(
                f'Targets {missing} are absent from the FeatureFrame columns '
                f'{list(ff.feature_names)} — the frame must carry them as features.'
            )

    months, time_index = np.unique(time, return_inverse=True)
    units, unit_index = np.unique(unit, return_inverse=True)
    grid_shape = (len(months), len(units))
    if values.shape[0] != grid_shape[0] * grid_shape[1]:
        raise ValueError(
            f'FeatureFrame rows ({values.shape[0]}) do not cover the full '
            f'({grid_shape[0]} x {grid_shape[1]}) (time, entity) grid.'
        )

    data_vars = {}
    flat = values[:, :, 0]
    for position, name in enumerate(ff.feature_names):
        column = np.full(grid_shape, np.nan, dtype=np.float32)
        column[time_index, unit_index] = flat[:, position]
        data_vars[name] = (('month_id', entity_column), column)

    ds = xr.Dataset(
        data_vars,
        coords={'month_id': months, entity_column: units},
    )
    ds.attrs['targets'] = list(targets) if targets is not None else []
    return ds
