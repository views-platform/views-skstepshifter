"""Converter contracts for the xarray <-> views-frames boundary.

The sample axis (``S >= 1``, views-frames ADR-012) is inserted at this
boundary, never in the models: point arrays gain a length-1 axis here,
distributional arrays pass theirs through. Identifier order is C-order
over ``(month_id, level)``. The frames constructed here must satisfy
views-frames' own published conformance suite — the same contract every
consumer re-checks in CI.
"""

import numpy as np
import pytest
import xarray as xr
from views_frames import FeatureFrame, FrameMetadata, SpatialLevel, SpatioTemporalIndex
from views_frames.conformance import assert_frame_contract
from views_skdistributional.infrastructure.frames import (
    prediction_frame_from_xarray,
    xarray_from_feature_frame,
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
    pf = prediction_frame_from_xarray(point_array(), level='cm')
    assert pf.values.shape == (6, 1)
    assert pf.sample_count == 1
    assert not pf.is_sample
    assert np.array_equal(pf.values[:, 0], np.arange(6).reshape(2, 3).ravel())
    assert pf.values.dtype == np.float32


def test_draws_array_passes_sample_axis_through():
    """GREEN: a (time, entity, draws) array converts with its draws
    axis intact as the sample axis."""
    pf = prediction_frame_from_xarray(draws_array(sample_size=4), level='cm')
    assert pf.values.shape == (6, 4)
    assert pf.sample_count == 4
    assert pf.is_sample


def test_identifier_order_is_c_order_over_time_entity():
    """GREEN: identifiers are the coordinate meshgrid in C-order over
    (month_id, level) — the same order the retired stack-to-DataFrame
    path produced."""
    pf = prediction_frame_from_xarray(draws_array(), level='cm')
    assert np.array_equal(pf.identifiers['time'], [21, 21, 21, 23, 23, 23])
    assert np.array_equal(pf.identifiers['unit'], [10, 20, 30, 10, 20, 30])


def test_level_maps_to_spatial_level():
    """GREEN: the platform level key maps onto the frame's SpatialLevel
    enum; unknown keys fail loudly."""
    assert prediction_frame_from_xarray(point_array(), level='pgm').index.level is SpatialLevel.PGM
    with pytest.raises(ValueError, match='Unknown level'):
        prediction_frame_from_xarray(point_array(), level='galaxy')


def test_metadata_is_carried():
    """GREEN: typed provenance passes through; omitted metadata
    defaults to the empty FrameMetadata."""
    metadata = FrameMetadata(model='m', run_type='calibration', seed=42)
    pf = prediction_frame_from_xarray(point_array(), level='cm', metadata=metadata)
    assert pf.metadata.model == 'm'
    assert pf.metadata.seed == 42
    default = prediction_frame_from_xarray(point_array(), level='cm')
    assert default.metadata.model is None


def test_converted_frames_satisfy_the_conformance_contract():
    """GREEN: the frames this package hands to the platform satisfy
    views-frames' published conformance suite — the same check any
    consumer runs in CI."""
    assert_frame_contract(prediction_frame_from_xarray(point_array(), level='cm'))
    assert_frame_contract(prediction_frame_from_xarray(draws_array(), level='cm'))


def test_unknown_dims_fail_loudly():
    """RED: the converter accepts exactly the model family's output
    shapes — anything else is a construction bug upstream."""
    bad = xr.DataArray(np.zeros((2, 3, 4, 5)), dims=('a', 'b', 'c', 'd'))
    with pytest.raises(ValueError, match='dims'):
        prediction_frame_from_xarray(bad, level='cm')
    flat = xr.DataArray(np.zeros(6), dims=('month_id',))
    with pytest.raises(ValueError, match='dims'):
        prediction_frame_from_xarray(flat, level='cm')


def _feature_frame(months=(21, 23), units=(10, 20, 30)):
    index = SpatioTemporalIndex(
        time=np.repeat(np.asarray(months), len(units)),
        unit=np.tile(np.asarray(units), len(months)),
        level=SpatialLevel.CM,
    )
    names = ['feat1', 'feat2', 'y']
    values = np.random.default_rng(0).normal(size=(len(months) * len(units), len(names), 1))
    return FeatureFrame(y_features=values, index=index, feature_names=names)


def test_feature_frame_becomes_panel_dataset():
    """GREEN: identifiers become the time/entity coordinates and every
    column becomes a (month_id, entity) data var, float32, with the
    S=1 observed axis squeezed away."""
    ds = xarray_from_feature_frame(_feature_frame(), targets=['y'])
    assert set(ds.data_vars) == {'feat1', 'feat2', 'y'}
    assert ds['y'].dims == ('month_id', 'country_id')
    assert np.array_equal(ds.coords['month_id'].values, [21, 23])
    assert np.array_equal(ds.coords['country_id'].values, [10, 20, 30])
    assert ds['y'].values.dtype == np.float32
    assert ds.attrs['targets'] == ['y']


def test_missing_targets_fail_loudly():
    """RED: targets must be carried among the frame's columns — a name
    absent from the frame is a fetch-side error, not a silent skip."""
    with pytest.raises(ValueError, match='absent from the FeatureFrame'):
        xarray_from_feature_frame(_feature_frame(), targets=['not_a_column'])


def test_non_grid_feature_frame_fails_loudly():
    """RED: the input converter requires the full observation grid — a
    ragged frame is a data error, not something to fill silently."""
    index = SpatioTemporalIndex(
        time=np.array([21, 21, 23]), unit=np.array([10, 20, 10]), level=SpatialLevel.CM
    )
    values = np.zeros((3, 2, 1), dtype=np.float32)
    ff = FeatureFrame(y_features=values, index=index, feature_names=['a', 'b'])
    with pytest.raises(ValueError, match='full'):
        xarray_from_feature_frame(ff)


def test_sampled_feature_frame_fails_loudly():
    """RED: observed input frames are S=1 — a sampled frame reaching
    the input converter is a fetch-side bug."""
    index = SpatioTemporalIndex(
        time=np.array([21, 21]), unit=np.array([10, 20]), level=SpatialLevel.CM
    )
    values = np.zeros((2, 2, 7), dtype=np.float32)
    ff = FeatureFrame(y_features=values, index=index, feature_names=['a', 'b'])
    with pytest.raises(ValueError, match='observed data'):
        xarray_from_feature_frame(ff)
