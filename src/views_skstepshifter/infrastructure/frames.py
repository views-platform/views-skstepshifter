"""Conversion between the platform's data formats and the models' xarray arrays.

The models work with xarray, while views-frames is the platform's
exchange format. On the input side, DataFrame inputs are preprocessed
and converted to FeatureFrames, and FeatureFrames are reshaped into the
DataArray the models receive. On the output side, model arrays become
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


def dataframe_to_feature_frame(
    df: pd.DataFrame,
    level: str,
    targets: list[str],
    train_end: int,
) -> FeatureFrame:
    """Preprocess a DataFrame input and convert it to a FeatureFrame.

    Only units present in the panel's last month are modelled. Missing
    feature values are filled with each feature's median over the training
    period; targets are not imputed. Months in which a unit does not appear
    in the input, such as those before a country existed, are added as
    missing values, so the frame is a complete (time, unit) grid.

    Args:
        df (pd.DataFrame): Panel indexed by (time, unit), with features and
            targets as columns.
        level (str): Platform level key, e.g. ``"cm"``.
        targets (list[str]): Target columns, excluded from imputation.
        train_end (int): Last month of the training period; the imputation
            medians are computed up to and including this month.

    Returns:
        FeatureFrame: The preprocessed panel as a time-major frame.
    """
    # TODO: temporary fix. The Gleditsch-Ward country code is an identifier, not a
    # feature, but many viewser querysets carry it; remove once they no longer do.
    df = df.drop(columns=['lr_gleditsch_ward'], errors='ignore')

    time, unit = df.index.names[0], df.index.names[1]
    independent_variables = [c for c in df.columns if c not in targets]

    df = df.sort_index()
    last_month_id = df.index.get_level_values(time).max()
    existing_country_ids = df.loc[last_month_id].index.unique()
    df = df.loc[df.index.get_level_values(unit).isin(existing_country_ids)]

    # Imputation for missing feature values, with medians from the training period
    impute_index = df.loc[slice(None, train_end)].index
    imputer = SimpleImputer(strategy='median').fit(df.loc[impute_index, independent_variables])
    df[independent_variables] = imputer.transform(df[independent_variables])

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
