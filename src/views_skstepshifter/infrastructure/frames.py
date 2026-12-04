"""Conversion between the platform's data formats and the models' xarray arrays.

The models work with xarray, while views-frames is the platform's
exchange format. On the input side, DataFrame inputs are converted to
FeatureFrames on the complete (time, unit) grid, FeatureFrames are
reshaped into the DataArray the models receive, and feature gaps are
filled with training-period medians. On the output side, model arrays become
PredictionFrames. Frame-specific details, such as the sample axis that
every PredictionFrame has, are handled here so the models do not need to
know about them.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import xarray as xr
from sklearn.impute import SimpleImputer
from views_frames import (
    FeatureFrame,
    FrameMetadata,
    PredictionFrame,
    SpatialLevel,
    SpatioTemporalIndex,
)

logger = logging.getLogger(__name__)


def xarray_to_prediction_frame(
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


def dataframe_to_feature_frame(df: pd.DataFrame, level: str, train_end: int) -> FeatureFrame:
    """Convert a DataFrame input to a FeatureFrame on the complete (time, unit) grid.

    Only units present in the last training month, the first forecast
    origin, are modelled (core ADR-064). A unit that disappears after it
    stays in the frame, so predictions from later origins fail on its
    missing values. Months in
    which such a unit does not appear in the input, such as those before a
    country existed, are added as missing values, so the frame is a
    complete grid like a datafactory FeatureFrame. Missing values are not
    filled here; see ``impute_training_data``.

    Args:
        df (pd.DataFrame): Panel indexed by (time, unit), with features and
            targets as columns.
        level (str): Platform level key, e.g. ``"cm"``.
        train_end (int): Last month of the training window.

    Returns:
        FeatureFrame: The panel as a time-major frame.
    """
    # TODO: temporary fix. The Gleditsch-Ward country code is an identifier, not a
    # feature, but my dev querysets carries it; remove once in production.
    df = df.drop(columns=['lr_gleditsch_ward'], errors='ignore')

    time, unit = df.index.names[0], df.index.names[1]

    df = df.sort_index()
    existing_country_ids = df.loc[train_end].index.unique()
    df = df.loc[df.index.get_level_values(unit).isin(existing_country_ids)]

    # full combination of time and unit filled with NAs
    months = df.index.get_level_values(time).unique()
    all_combinations = pd.MultiIndex.from_product(
        [months, existing_country_ids], names=[time, unit]
    )
    df = df.reindex(all_combinations)

    index = SpatioTemporalIndex(
        time=all_combinations.get_level_values(time).to_numpy(),
        unit=all_combinations.get_level_values(unit).to_numpy(),
        level=SpatialLevel(level),
    )
    ff = FeatureFrame.from_2d(df.to_numpy(), index, list(df.columns))
    return ff


def feature_frame_to_xarray(ff: FeatureFrame) -> xr.DataArray:
    """Reshape a FeatureFrame into a (month, unit, feature) DataArray.

    The frame must be a complete (time, unit) grid in time-major order with
    sorted units, so its row axis reshapes directly into (month, unit).
    The DataArray shares the frame's values, including a memory map.

    Args:
        ff (FeatureFrame): Observed frame with a single sample.

    Returns:
        xr.DataArray: The frame's values with dims (month_id, unit,
        feature).
    """
    assert np.array_equal(ff.index.argsort(), np.arange(ff.n_rows)), (
        'FeatureFrame rows are not sorted time-major by (time, unit).'
    )
    entity_column = ff.index.level.entity_column
    months = np.unique(ff.index.time)
    units = np.unique(ff.index.unit)
    values = ff.values[:, :, 0].reshape(len(months), len(units), ff.n_features)
    return xr.DataArray(
        values,
        dims=('month_id', entity_column, 'feature'),
        coords={'month_id': months, entity_column: units, 'feature': ff.feature_names},
    )


def impute_training_data(da: xr.DataArray, targets: list[str], train_end: int) -> xr.DataArray:
    """Fill missing feature values with each feature's median over the training period.

    Both input formats pass through this step, so DataFrame and FeatureFrame
    input are imputed by the same rule. Only the training period shapes the
    medians, so later months never leak into the fill. Targets are never
    imputed: a missing target stays missing and never becomes a label, and
    because targets also enter as lagged features, rows built on a unit-month
    without a target still drop out of training. When no feature has a gap,
    the input is returned as is, so a memory-mapped array stays mapped;
    otherwise the result is an in-memory copy.

    Args:
        da (xr.DataArray): Input data with dims (month, unit, feature).
        targets (list[str]): Target features, excluded from imputation.
        train_end (int): Last month of the training period; the medians are
            computed up to and including this month.

    Returns:
        xr.DataArray: The input with its feature gaps filled.

    Raises:
        ValueError: If a feature with gaps has no observed value in the
            training period, so it has no median to fill with.
    """
    time = da.dims[0]
    gap_features = [
        name
        for name in da['feature'].values
        if name not in targets and np.isnan(da.sel(feature=name).values).any()
    ]
    if not gap_features:
        return da

    gaps = da.sel(feature=gap_features)
    train_rows = gaps.sel({time: slice(None, train_end)}).values.reshape(-1, len(gap_features))

    never_observed = [
        name for name, column in zip(gap_features, train_rows.T) if np.isnan(column).all()
    ]
    if never_observed:
        raise ValueError(
            f'Features {never_observed} have no observed value up to month {train_end}, '
            f'so they have no median to fill with; adjust the data selection.'
        )

    imputer = SimpleImputer(strategy='median').fit(train_rows)
    filled = imputer.transform(gaps.values.reshape(-1, len(gap_features)))
    logger.info(
        f'Filled {int(np.isnan(gaps.values).sum())} missing values in {gap_features} '
        f'with training-period medians.'
    )

    imputed = da.copy()
    imputed.loc[{'feature': gap_features}] = filled.reshape(gaps.shape)
    return imputed
