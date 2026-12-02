"""Spatial features derived from the PRIO-GRID neighbourhood of each cell."""

from functools import cache

import numpy as np
import xarray as xr

FATALITY_VARIABLES = ['lr_ged_sb', 'lr_ged_ns', 'lr_ged_os']


# Spatial diffusion
def adjust_dateline_neighbors(
    pgid: int, simple_neighbors: list[int], grid_width: int = 720
) -> list[int]:
    """Adjust neighbor IDs for dateline wrapping in the PRIO-GRID.

    Corrects neighbor IDs calculated via simple arithmetic when the central
    cell (`pgid`) is on the left or right edge of the grid.

    Args:
        pgid (int): The ID of the central grid cell.
        simple_neighbors (list[int]): The list of neighbor IDs generated using
            simple arithmetic (e.g., pgid +/- 1, etc.).
        grid_width (int): The number of cells along the longitude dimension.
            Defaults to the PRIO-GRID's 720.

    Returns:
        list[int]: The list of neighbor IDs with corrections applied for
            dateline wrapping.
    """
    adjusted_neighbors = []

    pgid_mod = pgid % grid_width
    if pgid_mod == 1:  # Center cell is on the LEFT edge (e.g., pgid=1, 721, ...)
        # Neighbors whose simple calculation would incorrectly land on the right edge
        # (modulo 0) need to be wrapped back to the *correct* right edge neighbor ID
        # relative to the central cell's row.
        for n in simple_neighbors:
            if n % grid_width == 0:
                adjusted_neighbors.append(n + grid_width)
            else:
                adjusted_neighbors.append(n)

    elif pgid_mod == 0:  # Center cell is on the RIGHT edge (e.g., pgid=720, 1440, ...)
        # Neighbors whose simple calculation would incorrectly land on the left edge
        # (modulo 1) need to be wrapped back to the *correct* left edge neighbor ID
        # relative to the central cell's row.
        for n in simple_neighbors:
            if n % grid_width == 1:
                adjusted_neighbors.append(n - grid_width)
            else:
                adjusted_neighbors.append(n)
    else:
        # Center cell is not on a vertical edge, everything is fine.
        adjusted_neighbors = simple_neighbors

    return adjusted_neighbors


@cache
def get_neighboring_cells(pgid: int, keep_center: bool = False) -> list[int]:
    """Return all directly neighboring grid cells, with or without the cell itself.

    [ ][ ][ ][ ][ ]
    [ ][X][X][X][ ]
    [ ][X][O][X][ ]
    [ ][X][X][X][ ]
    [ ][ ][ ][ ][ ]

    Args:
        pgid (int): The priogrid id of the cell.
        keep_center (bool): Whether to include the cell itself.

    Returns:
        list[int]: List of grid cell ids.
    """
    neighborhood = [
        pgid - 1,
        pgid + 1,
        pgid - 720,
        pgid + 720,
        (pgid - 720) - 1,
        (pgid - 720) + 1,
        (pgid + 720) - 1,
        (pgid + 720) + 1,
    ]
    neighborhood = adjust_dateline_neighbors(pgid, neighborhood)
    if keep_center:
        neighborhood.append(pgid)
    return neighborhood


def add_grid_buffer_features(da: xr.DataArray) -> xr.DataArray:
    """Add, for each fatality variable in the data, the sum of its values in the surrounding cells.

    Each new feature ``<variable>_buffer`` holds, per month and cell, the sum of the
    variable over the cell's neighbors in the same month, without the cell itself.
    Neighbors missing from the data (oceans etc.) or without a value count as 0.

    Args:
        da (xr.DataArray): PRIO-GRID data with dims (month, unit, feature).

    Returns:
        xr.DataArray: The input with one ``<variable>_buffer`` feature appended per
        fatality variable it holds.

    Raises:
        ValueError: If the data is not on the PRIO-GRID or holds none of the fatality variables.
    """
    unit = da.dims[1]
    if unit != 'priogrid_id':
        raise ValueError(
            f"Grid buffer features need PRIO-GRID data with unit 'priogrid_id', got {unit!r}."
        )
    variables = [var for var in FATALITY_VARIABLES if var in da['feature'].values]
    if not variables:
        raise ValueError(f'None of the fatality variables {FATALITY_VARIABLES} is in the data.')

    pgids = da[unit].values
    position = {pgid: i for i, pgid in enumerate(pgids)}  # where each cell sits in the data
    values = da.sel(feature=variables).values  # dims (month, unit, variable)

    buffer = np.zeros_like(values)
    for i, pgid in enumerate(pgids):
        # only use the neighbors we actually have in the data (accounting for oceans etc.)
        neighbors = [position[n] for n in get_neighboring_cells(int(pgid)) if n in position]
        buffer[:, i, :] = np.nansum(values[:, neighbors, :], axis=1)

    buffer_da = xr.DataArray(
        buffer,
        dims=da.dims,
        coords={
            da.dims[0]: da[da.dims[0]].values,
            unit: pgids,
            'feature': [f'{var}_buffer' for var in variables],
        },
    )
    return xr.concat([da, buffer_da], dim='feature')


def add_conflict_history_features(da: xr.DataArray, max_duration: int) -> xr.DataArray:
    """Add, for each fatality variable, the durations of peace and violence and the past frequency of violence.

    A month counts as violent when the variable is above 0. For every month and cell, the new
    features ``<variable>_peace_duration``, ``<variable>_violence_duration`` and
    ``<variable>_past_frequency`` describe the cell's history up to and including that month.

    Args:
        da (xr.DataArray): Data with dims (month, unit, feature).
        max_duration (int): Number of months that caps both durations and is the window the
            past frequency counts over.

    Returns:
        xr.DataArray: The input with three features appended per fatality variable it holds.

    Raises:
        ValueError: If the data holds none of the fatality variables.
    """
    variables = [var for var in FATALITY_VARIABLES if var in da['feature'].values]
    if not variables:
        raise ValueError(f'None of the fatality variables {FATALITY_VARIABLES} is in the data.')

    time, unit = da.dims[0], da.dims[1]
    da = da.sortby(time)
    values = da.sel(feature=variables).values  # dims (month, unit, variable)
    # the helpers expect dummies: 1 for a month with violence, 0 without, NaN without data
    dummies = np.where(np.isnan(values), np.nan, (values > 0).astype(float))

    # every cell and variable is its own time series; the helpers handle them all at once
    peace = peace_duration(dummies, max_duration)
    violence = violence_duration(dummies, max_duration)
    frequency = past_violence_frequency(dummies, max_duration)

    names = [
        *(f'{var}_peace_duration' for var in variables),
        *(f'{var}_violence_duration' for var in variables),
        *(f'{var}_past_frequency' for var in variables),
    ]
    history_da = xr.DataArray(
        np.concatenate([peace, violence, frequency], axis=2),
        dims=da.dims,
        coords={time: da[time].values, unit: da[unit].values, 'feature': names},
    )
    return xr.concat([da, history_da], dim='feature')


def peace_duration(dummies: np.ndarray, limit: int) -> np.ndarray:
    """
    Calculates the number of time units (assumed are months) there has been NO violence
    based on dummies representing time series of whether violence has occurred.

    The months are gone through in order, and each month updates all time series at once.

    Args:
        dummies (np.ndarray): time series of violence along the first axis, one or more
            series along the other axes; 1 where violence was present, 0 where not and
            NaN without data.
        limit (int): maximum duration in months. Before the first violence, peace counts
            from the first month with data.

    Returns:
        np.ndarray: number of uninterrupted 0 values counting backwards from each month,
            capped at the limit, NaN in months without data; the shape of ``dummies``.
    """
    durations = np.full(dummies.shape, np.nan)
    d = np.zeros(
        dummies.shape[1:]
    )  # before the first violence, peace counts from the start of the data
    violence = np.zeros(dummies.shape[1:])  # convention: initialize as "no prior violence"
    for t, x in enumerate(dummies):  # x: this month's value of every series
        # NA condition: a series without data this month keeps its state and gets no value
        has_data = ~np.isnan(x)
        violence_after_peace = has_data & (x == 1) & (violence == 0)
        peace_after_violence = has_data & (x == 0) & (violence == 1)
        peace_after_peace = has_data & (x == 0) & (violence == 0)
        # duration logic
        d = np.where(violence_after_peace, 0, d)
        violence = np.where(violence_after_peace, 1, violence)
        d = np.where(peace_after_violence, d + 1, d)
        violence = np.where(peace_after_violence, 0, violence)
        d = np.where(peace_after_peace, d + 1, d)
        # path (x == 1) & (violence == 1): violence after violence
        # violence == 1: violence in previous month => d == 0
        # x == 1: violence in current month, d stays 0
        # d already initialized to 0 or set to 0, no action needed
        durations[t] = np.where(has_data, d, np.nan)
    return np.minimum(durations, limit)


# very similar to peace duration
def violence_duration(dummies: np.ndarray, limit: int) -> np.ndarray:
    """
    Calculates the number of time units (assumed are months) there has been ANY violence
    based on dummies representing time series of whether violence has occurred.

    The months are gone through in order, and each month updates all time series at once.

    Args:
        dummies (np.ndarray): time series of violence along the first axis, one or more
            series along the other axes; 1 where violence was present, 0 where not and
            NaN without data.
        limit (int): maximum duration in months.

    Returns:
        np.ndarray: number of uninterrupted 1 values counting backwards from each month,
            capped at the limit, NaN in months without data; the shape of ``dummies``.
    """
    durations = np.full(dummies.shape, np.nan)
    d = np.zeros(dummies.shape[1:])
    violence = np.zeros(dummies.shape[1:])  # convention: initialize as "no prior violence"
    for t, x in enumerate(dummies):  # x: this month's value of every series
        # NA condition: a series without data this month keeps its state and gets no value
        has_data = ~np.isnan(x)
        violence_after_peace = has_data & (x == 1) & (violence == 0)
        violence_after_violence = has_data & (x == 1) & (violence == 1)
        peace_after_violence = has_data & (x == 0) & (violence == 1)
        # duration logic
        d = np.where(violence_after_peace, 1, d)
        violence = np.where(violence_after_peace, 1, violence)
        d = np.where(violence_after_violence, d + 1, d)
        d = np.where(peace_after_violence, 0, d)
        violence = np.where(peace_after_violence, 0, violence)
        # path (x == 0) & (violence == 0):
        # violence == 0: no violence in previous month => d == 0
        # x == 0: no violence in current month, d stays 0
        # d already initialized to 0 or set to 0, no action needed
        durations[t] = np.where(has_data, d, np.nan)
    return np.minimum(durations, limit)


def past_violence_frequency(dummies: np.ndarray, limit: int) -> np.ndarray:
    """
    Calculates the share of months with violence in the specified timeframe based on
    dummies recording the occurence of violence over time.


    Args:
        dummies (np.ndarray): time series of violence along the first axis, one or more
            series along the other axes; 1 where violence was present, 0 where not and
            NaN without data.
        limit (int): Number of months to consider.

    Returns:
        np.ndarray: share of months with violence among the months with data in the
            timeframe up to and including each month, NaN in months without data; the
            shape of ``dummies``.
    """
    # occurrences up to each month, minus those up to the month before the window
    counts = np.cumsum(np.nan_to_num(dummies), axis=0)
    counts_before_window = np.zeros_like(counts)
    counts_before_window[limit:] = counts[:-limit]
    # the same for the months with data, which are fewer at the start of the series
    available = np.cumsum(~np.isnan(dummies), axis=0)
    available_before_window = np.zeros_like(available)
    available_before_window[limit:] = available[:-limit]
    # a month with data always counts itself, so only months without data could divide by 0
    frequency = (counts - counts_before_window) / np.maximum(available - available_before_window, 1)
    # months without data stay without a value
    frequency[np.isnan(dummies)] = np.nan
    return frequency
