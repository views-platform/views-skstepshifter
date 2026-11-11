"""Conversion between the models' xarray arrays and views-frames.

The models work with xarray, while views-frames is the platform's
exchange format. Frame-specific details, such as the sample axis that
every PredictionFrame has, are handled here so the models do not need to
know about them.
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
    """Convert one model output array into a PredictionFrame.

    Point predictions get a sample axis of length 1, and distributional
    predictions keep their draws as samples.

    Args:
        da (xr.DataArray): Model output with dims (time, unit) or (time, unit,
            draws).
        level (str): Platform level key, e.g. ``"cm"`` or ``"pgm"``.
        metadata (FrameMetadata | None): Provenance to attach; empty metadata
            when omitted.

    Returns:
        PredictionFrame: A PredictionFrame with one row per (time, unit) cell.

    Raises:
        ValueError: If the array's dims, values and coordinates do not
            form a complete (time, unit) grid, or the level is unknown.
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
    """Convert an observed FeatureFrame into an xarray Dataset.

    This is the input-side counterpart of
    :func:`prediction_frame_from_xarray`. Every column, features and
    targets alike, becomes a (time, unit) variable. The frame must cover
    the full (time, unit) grid; an incomplete frame is treated as a data
    error rather than filled.

    Args:
        ff (FeatureFrame): Observed frame with a single sample.
        targets (list[str] | None): Columns that must be present; recorded in
            ``ds.attrs["targets"]``.

    Returns:
        xr.Dataset: A Dataset with one (month_id, unit) variable per column.

    Raises:
        ValueError: If the frame is not a complete single-sample grid, or
            a target column is missing.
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
