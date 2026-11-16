"""Converter contracts for the package's data boundary.

Output side: the sample axis (``S >= 1``, views-frames ADR-012) is
inserted at this boundary, never in the models: point arrays gain a
length-1 axis here, distributional arrays pass theirs through.
Identifier order is C-order over ``(month_id, level)``. The frames
constructed here must satisfy views-frames' own published conformance
suite — the same contract every consumer re-checks in CI.

Input side: DataFrame inputs are converted to FeatureFrames on the
complete (time, unit) grid, FeatureFrames are reshaped into the
(month, unit, feature) DataArray the models receive, and feature gaps are
filled with training-period medians.
"""

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from views_frames import FeatureFrame, FrameMetadata, SpatialLevel, SpatioTemporalIndex
from views_frames.conformance import assert_frame_contract
from views_skstepshifter.infrastructure.frames import (
    dataframe_to_feature_frame,
    feature_frame_to_xarray,
    impute_training_data,
    xarray_to_prediction_frame,
)

MONTHS = np.array([21, 23], dtype=np.int64)
UNITS = np.array([10, 20, 30], dtype=np.int64)


def point_array(values=None):
    values = np.asarray(values if values is not None else np.arange(6).reshape(2, 3))
    return xr.DataArray(
        values, dims=('month_id', 'country_id'), coords={'month_id': MONTHS, 'country_id': UNITS}
    )


def draws_array(sample_size=4):
    values = np.arange(2 * 3 * sample_size).reshape(2, 3, sample_size)
    return xr.DataArray(
        values,
        dims=('month_id', 'country_id', 'draws'),
        coords={'month_id': MONTHS, 'country_id': UNITS, 'draws': np.arange(sample_size)},
    )


def test_point_array_gains_sample_axis_of_one():
    """GREEN: a 2-D (time, entity) array converts with the sample axis
    inserted — S=1 is a views-frames concern, not the model's."""
    pf = xarray_to_prediction_frame(point_array(), level='cm')
    assert pf.values.shape == (6, 1)
    assert pf.sample_count == 1
    assert not pf.is_sample
    assert np.array_equal(pf.values[:, 0], np.arange(6).reshape(2, 3).ravel())
    assert pf.values.dtype == np.float32


def test_draws_array_passes_sample_axis_through():
    """GREEN: a (time, entity, draws) array converts with its draws
    axis intact as the sample axis."""
    pf = xarray_to_prediction_frame(draws_array(sample_size=4), level='cm')
    assert pf.values.shape == (6, 4)
    assert pf.sample_count == 4
    assert pf.is_sample


def test_identifier_order_is_c_order_over_time_entity():
    """GREEN: identifiers are the coordinate meshgrid in C-order over
    (month_id, level) — the same order the retired stack-to-DataFrame
    path produced."""
    pf = xarray_to_prediction_frame(draws_array(), level='cm')
    assert np.array_equal(pf.identifiers['time'], [21, 21, 21, 23, 23, 23])
    assert np.array_equal(pf.identifiers['unit'], [10, 20, 30, 10, 20, 30])


def test_level_maps_to_spatial_level():
    """GREEN: the platform level key maps onto the frame's SpatialLevel
    enum; unknown keys fail loudly."""
    assert xarray_to_prediction_frame(point_array(), level='pgm').index.level is SpatialLevel.PGM
    with pytest.raises(ValueError, match='Unknown level'):
        xarray_to_prediction_frame(point_array(), level='galaxy')


def test_metadata_is_carried():
    """GREEN: typed provenance passes through; omitted metadata
    defaults to the empty FrameMetadata."""
    metadata = FrameMetadata(model='m', run_type='calibration', seed=42)
    pf = xarray_to_prediction_frame(point_array(), level='cm', metadata=metadata)
    assert pf.metadata.model == 'm'
    assert pf.metadata.seed == 42
    default = xarray_to_prediction_frame(point_array(), level='cm')
    assert default.metadata.model is None


def test_converted_frames_satisfy_the_conformance_contract():
    """GREEN: the frames this package hands to the platform satisfy
    views-frames' published conformance suite — the same check any
    consumer runs in CI."""
    assert_frame_contract(xarray_to_prediction_frame(point_array(), level='cm'))
    assert_frame_contract(xarray_to_prediction_frame(draws_array(), level='cm'))


def test_unknown_dims_fail_loudly():
    """RED: the converter accepts exactly the model family's output
    shapes — anything else is a construction bug upstream."""
    bad = xr.DataArray(np.zeros((2, 3, 4, 5)), dims=('a', 'b', 'c', 'd'))
    with pytest.raises(ValueError, match='dims'):
        xarray_to_prediction_frame(bad, level='cm')
    flat = xr.DataArray(np.zeros(6), dims=('month_id',))
    with pytest.raises(ValueError, match='dims'):
        xarray_to_prediction_frame(flat, level='cm')


def small_panel():
    """Two units over four months, train_end 2; unit 20 is missing in month 1.

    ``feat`` has a NaN in each period. Its training-period values are
    1 and 5 (median 3); the test period holds 100s, which would pull a
    full-period median far away. ``y`` has a NaN target in month 3.
    """
    index = pd.MultiIndex.from_tuples(
        [(1, 10), (2, 10), (2, 20), (3, 10), (3, 20), (4, 10), (4, 20)],
        names=['month_id', 'country_id'],
    )
    return pd.DataFrame(
        {
            'feat': [1.0, np.nan, 5.0, 100.0, 100.0, np.nan, 100.0],
            'y': [0.0, 1.0, 2.0, np.nan, 3.0, 4.0, 5.0],
        },
        index=index,
    )


def converted_small_panel(df=None):
    ff = dataframe_to_feature_frame(small_panel() if df is None else df, level='cm')
    return feature_frame_to_xarray(ff)


def imputed_small_panel():
    return impute_training_data(converted_small_panel(), targets=['y'], train_end=2)


def test_months_before_a_unit_appears_are_added_as_missing():
    """GREEN: the DataFrame converter completes the frame to the full
    (time, unit) grid, and the added unit-months are entirely missing; it
    fills nothing itself."""
    da = converted_small_panel()
    assert da.sizes == {'month_id': 4, 'country_id': 2, 'feature': 2}
    assert np.isnan(da.sel(month_id=1, country_id=20).values).all()
    assert np.isnan(da.sel(month_id=2, country_id=10, feature='feat').item())


def test_only_last_month_units_are_kept():
    """GREEN: a unit absent from the panel's last month is dropped."""
    df = small_panel().drop(index=(4, 20))
    da = converted_small_panel(df)
    assert da['country_id'].values.tolist() == [10]


def test_row_order_of_the_input_does_not_matter():
    """BEIGE: a shuffled input converts to the same array as a sorted one,
    because nothing guarantees a cached DataFrame arrives sorted."""
    shuffled = small_panel().sample(frac=1, random_state=0)
    assert converted_small_panel(shuffled).identical(converted_small_panel())


def test_feature_gaps_are_filled_with_training_period_medians():
    """GREEN: missing feature values, in the training and the test period
    alike, are filled with the feature's median over the training period
    only — test-period values never shape the fill (no leakage)."""
    feat = imputed_small_panel().sel(feature='feat')
    assert feat.sel(month_id=2, country_id=10).item() == 3.0
    assert feat.sel(month_id=4, country_id=10).item() == 3.0


def test_targets_are_never_imputed():
    """GREEN: a missing target stays missing, so it can never become a
    made-up training label. That includes the months before a unit
    exists: their features are filled, but the missing target, which also
    enters as a lagged feature, keeps those rows out of training."""
    da = imputed_small_panel()
    assert np.isnan(da.sel(month_id=3, country_id=10, feature='y').item())
    assert np.isnan(da.sel(month_id=1, country_id=20, feature='y').item())
    assert da.sel(month_id=1, country_id=20, feature='feat').item() == 3.0


def test_feature_without_training_values_fails_loudly():
    """RED: a feature with gaps but no observed value in the training
    period has no median to fill with — the data selection needs
    adjusting, so imputation refuses instead of guessing."""
    df = small_panel()
    df.loc[df.index.get_level_values('month_id') <= 2, 'feat'] = np.nan
    with pytest.raises(ValueError, match=r"\['feat'\] have no observed value up to month 2"):
        impute_training_data(converted_small_panel(df), targets=['y'], train_end=2)


def test_input_without_feature_gaps_is_returned_unchanged():
    """GREEN: with nothing to fill, the input array itself comes back, so a
    memory-mapped frame stays mapped instead of being copied into memory.
    Gaps in targets alone do not count."""
    df = small_panel()
    df.loc[(1, 20), :] = [1.0, 0.0]  # complete the grid
    df['feat'] = 1.0
    da = converted_small_panel(df)
    assert np.isnan(da.sel(feature='y').values).any()
    assert impute_training_data(da, targets=['y'], train_end=2) is da


def encoded_feature_frame():
    """A time-major frame whose values encode month, unit and feature:
    value = month * 1_000 + unit * 10 + feature position."""
    months, units, names = np.array([21, 23]), np.array([10, 20, 30]), ['feat1', 'y']
    time = np.repeat(months, len(units))
    unit = np.tile(units, len(months))
    values = time[:, None] * 1_000 + unit[:, None] * 10 + np.arange(len(names))[None, :]
    index = SpatioTemporalIndex(time=time, unit=unit, level=SpatialLevel.CM)
    return FeatureFrame.from_2d(values.astype(np.float32), index, names)


def test_feature_frame_values_land_at_their_month_unit_and_feature():
    """GREEN: the frame reshapes into (month_id, unit, feature), with every
    value at its own coordinates."""
    da = feature_frame_to_xarray(encoded_feature_frame())
    assert da.dims == ('month_id', 'country_id', 'feature')
    for month in (21, 23):
        for unit in (10, 20, 30):
            for position, name in enumerate(['feat1', 'y']):
                value = da.sel(month_id=month, country_id=unit, feature=name).item()
                assert value == month * 1_000 + unit * 10 + position


def test_feature_frame_conversion_shares_memory():
    """GREEN: the DataArray is a view on the frame's values, so a
    memory-mapped frame is not copied into memory."""
    ff = encoded_feature_frame()
    assert np.shares_memory(feature_frame_to_xarray(ff).values, ff.values)


def test_unsorted_feature_frame_fails_loudly():
    """RED: the reshape relies on time-major row order; a frame in any
    other order would put values under the wrong labels without an error,
    so it is refused."""
    ff = encoded_feature_frame()
    order = np.arange(ff.n_rows)[::-1]
    index = SpatioTemporalIndex(
        time=ff.index.time[order], unit=ff.index.unit[order], level=SpatialLevel.CM
    )
    reversed_ff = FeatureFrame.from_2d(ff.values[order, :, 0], index, list(ff.feature_names))
    with pytest.raises(AssertionError, match='time-major'):
        feature_frame_to_xarray(reversed_ff)
