"""Tests for the pgm features the manager adds: neighbour sums and conflict history.

All three ADR-005 tiers: known answers on small grids and series (GREEN),
the limit, window and missing-data boundaries (BEIGE), and the inputs the
guards exist for (RED).
"""

import numpy as np
import pytest
import xarray as xr
from views_skstepshifter.infrastructure.features import (
    add_conflict_history_features,
    add_grid_buffer_features,
    past_violence_frequency,
    peace_duration,
    violence_duration,
)

NAN = np.nan


def grid(values: dict[int, list[float]], features=('lr_ged_sb',), unit='priogrid_id') -> xr.DataArray:
    """A (month, unit, feature) array in which every feature holds the given series of its unit."""
    pgids = sorted(values)
    series = np.array([values[pgid] for pgid in pgids], dtype=float).T  # dims (month, unit)
    data = np.repeat(series[:, :, None], len(features), axis=2)
    return xr.DataArray(
        data,
        dims=('month_id', unit, 'feature'),
        coords={'month_id': np.arange(series.shape[0]), unit: pgids, 'feature': list(features)},
    )


def test_buffer_sums_the_neighbours_without_the_cell():
    """GREEN: a cell's buffer is the sum over its eight neighbours in the
    same month; the cell's own value is not included."""
    centre = 720 * 100 + 300
    neighbours = [
        centre - 1, centre + 1, centre - 720, centre + 720,
        centre - 721, centre - 719, centre + 719, centre + 721,
    ]
    values = {centre: [100.0], **{pgid: [float(k + 1)] for k, pgid in enumerate(neighbours)}}
    buffer = add_grid_buffer_features(grid(values)).sel(feature='lr_ged_sb_buffer', priogrid_id=centre)
    assert buffer.item() == sum(range(1, 9))


def test_buffer_wraps_around_the_dateline():
    """GREEN: a cell in the first column has its western neighbours in the
    last column of the grid: the same row's (+719), the row above's (+1439)
    and the row below's (-1)."""
    west_edge = 720 * 100 + 1
    values = {west_edge: [0.0], west_edge + 719: [1.0], west_edge + 1439: [10.0], west_edge - 1: [100.0]}
    buffer = add_grid_buffer_features(grid(values)).sel(feature='lr_ged_sb_buffer', priogrid_id=west_edge)
    assert buffer.item() == 111.0


def test_buffer_counts_missing_neighbours_and_values_as_zero():
    """BEIGE: neighbours absent from the data (oceans) or without a value add
    nothing, so the buffer itself never has gaps."""
    centre = 720 * 100 + 300
    values = {centre: [1.0, 1.0], centre + 1: [NAN, 4.0]}
    buffer = add_grid_buffer_features(grid(values)).sel(feature='lr_ged_sb_buffer', priogrid_id=centre)
    np.testing.assert_array_equal(buffer.values, [0.0, 4.0])


def test_buffer_refuses_country_data():
    """RED: the neighbourhood is PRIO-GRID arithmetic, so country-level data
    fails loudly instead of summing unrelated country ids."""
    with pytest.raises(ValueError, match='priogrid_id'):
        add_grid_buffer_features(grid({1: [1.0], 2: [2.0]}, unit='country_id'))


def test_buffer_needs_a_fatality_variable():
    """RED: data without any fatality variable has nothing to sum."""
    with pytest.raises(ValueError, match='fatality variables'):
        add_grid_buffer_features(grid({1: [1.0]}, features=('other',)))


@pytest.mark.parametrize(
    ('series', 'peace', 'violence'),
    [
        ([0, 0, 1, 0], [1, 2, 0, 1], [0, 0, 1, 0]),
        ([1, 1, 0, 0, 1, 0], [0, 0, 1, 2, 0, 1], [1, 2, 0, 0, 1, 0]),
        ([NAN, 1, NAN, 0], [NAN, 0, NAN, 1], [NAN, 1, NAN, 0]),
    ],
)
def test_durations_count_back_to_the_last_change(series, peace, violence):
    """GREEN: peace counts the months since the last violence, violence the
    uninterrupted violent months; before any violence, peace counts from the
    start of the data."""
    dummies = np.array(series, dtype=float)
    np.testing.assert_array_equal(peace_duration(dummies, 120), peace)
    np.testing.assert_array_equal(violence_duration(dummies, 120), violence)


def test_durations_are_capped_at_the_limit():
    """BEIGE: neither duration exceeds the limit in months."""
    np.testing.assert_array_equal(violence_duration(np.ones(5), 3), [1, 2, 3, 3, 3])
    np.testing.assert_array_equal(peace_duration(np.r_[1.0, np.zeros(4)], 3), [0, 1, 2, 3, 3])


@pytest.mark.parametrize(
    ('series', 'peace'),
    [([NAN, NAN, NAN], [NAN, NAN, NAN]), ([NAN, 0, 0], [NAN, 1, 2]), ([0, 0, 0], [1, 2, 2])],
)
def test_no_violence_counts_peace_up_to_the_limit_and_keeps_missing_months(series, peace):
    """BEIGE: without any violence, peace counts the months with data up to
    the limit, and violence and frequency are 0; months without data stay
    NaN."""
    dummies = np.array(series, dtype=float)
    missing = np.isnan(dummies)
    np.testing.assert_array_equal(peace_duration(dummies, 2), peace)
    np.testing.assert_array_equal(violence_duration(dummies, 120), np.where(missing, NAN, 0))
    np.testing.assert_array_equal(past_violence_frequency(dummies, 12), np.where(missing, NAN, 0))


def test_frequency_is_the_violent_share_of_the_available_months():
    """BEIGE: the share divides by the months with data in the window, so the
    start of the series and gaps do not pull it down."""
    dummies = np.array([0, 1, NAN, 1, 0], dtype=float)
    np.testing.assert_array_equal(past_violence_frequency(dummies, 3), [0, 0.5, NAN, 1, 0.5])


def test_history_features_are_appended_per_variable():
    """GREEN: each fatality variable gets its three history features, and a
    count above 0 counts as a violent month."""
    da = grid({1: [0, 5, 0]}, features=('lr_ged_sb', 'lr_ged_ns', 'other'))
    out = add_conflict_history_features(da, max_duration=12)
    added = [name for name in out['feature'].values if name not in da['feature'].values]
    assert sorted(added) == sorted(
        f'{var}_{name}'
        for var in ('lr_ged_sb', 'lr_ged_ns')
        for name in ('peace_duration', 'violence_duration', 'past_frequency')
    )
    np.testing.assert_array_equal(out.sel(feature='lr_ged_sb_peace_duration', priogrid_id=1), [1, 0, 1])
    np.testing.assert_array_equal(out.sel(feature='lr_ged_sb_violence_duration', priogrid_id=1), [0, 1, 0])


@pytest.mark.parametrize('helper', [peace_duration, violence_duration, past_violence_frequency])
def test_helpers_treat_every_series_on_its_own(helper):
    """GREEN: given many series at once, along the axes after the month axis,
    each series gets the same result as on its own."""
    rng = np.random.default_rng(0)
    dummies = (rng.uniform(size=(40, 6, 2)) < 0.3).astype(float)
    dummies[:5, 1, 0] = NAN
    dummies[rng.uniform(size=dummies.shape) < 0.1] = NAN
    together = helper(dummies, 12)
    for unit in range(dummies.shape[1]):
        for variable in range(dummies.shape[2]):
            np.testing.assert_array_equal(together[:, unit, variable], helper(dummies[:, unit, variable], 12))
