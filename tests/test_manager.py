"""Manager contracts: routing, run-type parameter resolution, data
loading, the views-frames output boundary, and artifact handling.

Bulk coverage runs on a mocked model path with a real
``ConfigurationManager`` merge (see ``conftest.make_manager``); one
real-scaffold smoke test covers the actual ``ModelPathManager``
boundary. Input data reaches the manager as a cached parquet (viewser
DataFrame path) or a saved FeatureFrame (datafactory path). Outputs are
PredictionFrames (the DataFrame output convention was dropped); the
manager's conversion is the only sample-axis insertion point.
"""

import gzip
import pickle
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import xarray as xr
from views_frames import (
    FeatureFrame,
    PredictionFrame,
    SpatialLevel,
    SpatioTemporalIndex,
)
from views_pipeline_core.data.model_path import ModelPathManager
from views_skstepshifter.infrastructure.validation import ConfigContractError
from views_skstepshifter.manager.skstep_manager import SkStepshifterManager
from views_skstepshifter.models.distributional_hurdle_model import (
    SkDistributionalHurdleModel,
)
from views_skstepshifter.models.distributional_model import (
    SkDistributionalStepshifterModel,
)
from views_skstepshifter.models.stepshifter_hurdle_model import SkStepshifterHurdleModel
from views_skstepshifter.models.stepshifter_model import SkStepshifterModel

from .conftest import STEPS, TARGET, TRAIN, make_model, make_panel, train_window

ROUTED_CLASSES = {
    'point_single': (SkStepshifterModel, (False, False)),
    'point_hurdle': (SkStepshifterHurdleModel, (True, False)),
    'dist_single': (SkDistributionalStepshifterModel, (False, True)),
    'dist_hurdle': (SkDistributionalHurdleModel, (True, True)),
}


def write_cache(manager, panel):
    """Write a panel where the manager reads its cached DataFrame input."""
    panel.to_parquet(manager._get_cached_data_path())


def save_frame_cache(manager, panel, tmp_path):
    """Save a panel as the manager's FeatureFrame cache, built directly from the
    panel rather than through the package's DataFrame converter."""
    index = SpatioTemporalIndex(
        time=panel.index.get_level_values('month_id').to_numpy(),
        unit=panel.index.get_level_values('country_id').to_numpy(),
        level=SpatialLevel.CM,
    )
    frame = FeatureFrame.from_2d(panel.to_numpy(dtype=np.float32), index, list(panel.columns))
    frame.save(tmp_path / 'frame_cache')
    manager._data_format = 'feature_frame'
    manager._cached_frame_path = tmp_path / 'frame_cache'


@pytest.mark.parametrize('variant', ROUTED_CLASSES)
def test_routing_selects_class_and_flags(variant, make_manager):
    """GREEN: the algorithm value routes to the variant's model class
    with the hurdle/distributional flags the routing computes."""
    expected_class, expected_flags = ROUTED_CLASSES[variant]
    manager = make_manager(variant)
    assert (manager._is_hurdle, manager._is_distributional) == expected_flags
    model = manager._get_model(manager._resolve_parameters())
    assert type(model) is expected_class


@pytest.mark.parametrize('variant', ['point_single', 'dist_single'])
def test_single_stage_injection_preserves_config(variant, make_manager):
    """RED (pin): single-stage variants inject ``model_reg`` from the
    algorithm value into the *full* config — steps, targets and
    parameters must survive. The origin stepshifter manager replaces
    the whole config dict here; that clobbering bug must never return."""
    manager = make_manager(variant)
    model = manager._get_model(manager._resolve_parameters())
    assert manager.configs['steps'] == [1, 3]
    assert manager.configs['regression_targets'] == [TARGET]
    assert model.steps == [1, 3]
    assert model.targets == [TARGET]
    assert model._reg_params == manager.configs['parameters']
    assert manager.configs['model_reg'] == manager.configs['algorithm']


@pytest.mark.parametrize(
    'meta_override', [{'prediction_format': 'dataframe'}, {'prediction_format': None}]
)
def test_manager_requires_prediction_frame_format(make_manager, meta_override):
    """RED: the package emits PredictionFrames only — the DataFrame
    output convention was dropped, and the manager refuses to construct
    under a different declaration instead of silently converting."""
    with pytest.raises(ValueError, match='prediction_format'):
        make_manager('point_single', meta_overrides=meta_override)


def test_resolve_parameters_is_noop_for_single_runs(make_manager):
    """GREEN: single runs carry the declared parameter shape — the
    manager passes it on unchanged."""
    manager = make_manager('point_hurdle')
    assert manager._resolve_parameters() == manager.configs['parameters']


def test_sweep_hurdle_points_flatten_to_stage_kwargs(make_manager):
    """GREEN: sweep points arrive flat (W&B cannot nest dicts) as
    clf_*/reg_*-prefixed keys; the manager rebuilds the nested
    stage-kwargs shape the models consume."""
    manager = make_manager(
        'dist_hurdle',
        sweep=True,
        extra_configs={'clf_n_estimators': 3, 'reg_num_trees': 50},
    )
    assert manager._resolve_parameters() == {
        'clf': {'n_estimators': 3},
        'reg': {'num_trees': 50},
    }


def test_sweep_single_stage_points_flatten_to_flat_kwargs(make_manager):
    """GREEN: single-stage sweep points arrive as reg_*-prefixed keys
    and resolve to the flat estimator kwargs."""
    manager = make_manager('dist_single', sweep=True, extra_configs={'reg_n_estimators': 7})
    assert manager._resolve_parameters() == {'n_estimators': 7}


def test_validation_precedes_parameter_resolution(make_manager):
    """RED (pin order): a sweep config with an invalid declared value
    fails at validation, before the flattening — sweeps must carry a
    valid ``parameters`` in addition to their flat sweep keys."""
    manager = make_manager(
        'dist_hurdle',
        sweep=True,
        extra_configs={'clf_n_estimators': 3},
        hp_overrides={'rng_seed': None},
    )
    with pytest.raises(ConfigContractError, match='rng_seed'):
        manager._train_model_artifact()


def test_sweep_with_broken_declared_parameters_is_rejected(make_manager):
    """BEIGE: sweep keys never substitute for the declared
    ``parameters`` — validation requires both."""
    manager = make_manager(
        'dist_hurdle',
        sweep=True,
        extra_configs={'clf_n_estimators': 3, 'reg_num_trees': 50},
        hp_overrides={'parameters': None},
    )
    with pytest.raises(ConfigContractError, match='parameters'):
        manager._train_model_artifact()


def test_train_model_artifact_trains_and_saves(make_manager, panel):
    """GREEN: the training path end-to-end — validation, resolution,
    fit on the cached data, and a pickled artifact in the artifacts
    directory."""
    manager = make_manager('point_single')
    write_cache(manager, panel)
    model = manager._train_model_artifact()
    assert model.is_fitted_
    saved = list(Path(manager._model_path.artifacts).glob('*.pkl'))
    assert len(saved) == 1


def test_sweep_training_saves_no_artifact(make_manager, panel):
    """GREEN: a sweep run trains but writes no artifact — core hands the
    returned model straight to ``_evaluate_sweep``."""
    manager = make_manager('point_single', sweep=True, extra_configs={'reg_n_estimators': 5})
    write_cache(manager, panel)
    model = manager._train_model_artifact()
    assert model.is_fitted_
    assert not list(Path(manager._model_path.artifacts).glob('*.pkl'))


def test_fit_sees_only_the_training_window(make_manager, panel):
    """RED (leakage): the manager cuts the input at the end of the
    training window before fitting. With a mean regressor, poisoning
    every target after ``train_end`` leaves the forecast unchanged."""

    def forecast(panel):
        manager = make_manager(
            'point_single',
            meta_overrides={'algorithm': 'DummyRegressor'},
            hp_overrides={'parameters': {}},
        )
        write_cache(manager, panel)
        model = manager._train_model_artifact()
        return model.predict(manager._load_da(), TRAIN[1])[TARGET].values

    poisoned = panel.copy()
    after_train = poisoned.index.get_level_values('month_id') > TRAIN[1]
    poisoned.loc[after_train, TARGET] = 1e6
    assert np.array_equal(forecast(poisoned), forecast(panel))


@pytest.mark.parametrize('data_format', ['dataframe', 'feature_frame'])
def test_missing_target_column_fails_loudly(data_format, make_manager, panel, tmp_path):
    """RED: the targets also enter as lagged features, so input without a
    target column is refused when the data is loaded, for both input
    formats — core's input checks do not look at the columns."""
    manager = make_manager('point_single')
    without_target = panel.drop(columns=TARGET)
    if data_format == 'dataframe':
        write_cache(manager, without_target)
    else:
        save_frame_cache(manager, without_target, tmp_path)
    with pytest.raises(ValueError, match='absent from the input columns'):
        manager._load_da()


def test_feature_frame_input_loads_like_dataframe_input(make_manager, tmp_path):
    """GREEN: a complete panel loads to the same DataArray through the
    datafactory FeatureFrame path (memory-mapped from the frame cache)
    as through the viewser DataFrame path."""
    panel = make_panel(feature_nan=False)
    from_dataframe = make_manager('point_single')
    write_cache(from_dataframe, panel)
    from_frame = make_manager('point_single')
    save_frame_cache(from_frame, panel, tmp_path)
    xr.testing.assert_identical(from_frame._load_da(), from_dataframe._load_da())


def test_feature_frame_input_is_imputed_like_dataframe_input(make_manager, tmp_path):
    """GREEN: feature gaps in datafactory FeatureFrame input are filled with
    training-period medians as well — both input formats pass through the
    same imputation step."""
    panel = make_panel(feature_nan=False)
    gap = (TRAIN[1] + 5, 10)  # a test-period cell, filled from training months only
    panel.loc[gap, 'feat2'] = np.nan
    manager = make_manager('point_single')
    save_frame_cache(manager, panel, tmp_path)

    da = manager._load_da()

    train_values = panel.loc[panel.index.get_level_values('month_id') <= TRAIN[1], 'feat2']
    filled = da.sel(month_id=gap[0], country_id=gap[1], feature='feat2').item()
    assert np.isclose(filled, np.median(train_values.to_numpy(dtype=np.float32)))


@pytest.fixture
def manager_with_artifact(make_manager, da, panel):
    """A manager with cached input data and a real fitted point model
    pickled into its artifacts directory."""
    manager = make_manager('point_single')
    write_cache(manager, panel)
    model = make_model('point_single')
    model.fit(train_window(da))
    artifact = Path(manager._model_path.artifacts) / 'test_model_20240101_120000.pkl'
    # Artifacts are gzip-compressed pickles (see _save_model); the fixture
    # writes the same on-disk format it simulates.
    with gzip.open(artifact, 'wb', compresslevel=2) as f:
        pickle.dump(model, f)
    manager._model_path.get_latest_model_artifact_path.return_value = artifact
    return manager


def test_evaluate_model_artifact_returns_prediction_frames(manager_with_artifact):
    """GREEN: a CLI artifact name without the .pkl suffix is completed
    and the artifact evaluates to the ADR-042 contract — per target, a
    list of 13 PredictionFrames with the sample axis inserted (point
    outputs gain S=1) and config-stamped provenance."""
    frames = manager_with_artifact._evaluate_model_artifact(
        'standard', 'test_model_20240101_120000'
    )
    assert set(frames) == {TARGET}
    assert len(frames[TARGET]) == 13
    pf = frames[TARGET][0]
    assert isinstance(pf, PredictionFrame)
    assert pf.values.dtype == np.float32
    assert pf.sample_count == 1
    assert pf.metadata.model == 'test_model'
    assert pf.metadata.run_type == 'calibration'
    assert pf.metadata.seed == 42


def test_evaluation_predicts_from_thirteen_rolling_origins(manager_with_artifact):
    """GREEN: evaluation predicts from one origin per rolling-origin
    sequence — 13 for the ``standard`` type, as core resolves it — starting
    at the end of the training window, so sequence ``i`` covers the months
    ``train_end + i + step``."""
    frames = manager_with_artifact._evaluate_model_artifact('standard', '')
    assert len(frames[TARGET]) == 13
    for sequence_number, pf in enumerate(frames[TARGET]):
        months = sorted(np.unique(pf.identifiers['time']).tolist())
        assert months == [TRAIN[1] + sequence_number + step for step in STEPS]


def test_evaluate_model_artifact_defaults_to_latest(manager_with_artifact):
    """GREEN: without an artifact name, the latest run-type artifact is
    used (resolved by ModelPathManager)."""
    frames = manager_with_artifact._evaluate_model_artifact('standard', '')
    assert len(frames[TARGET]) == 13


def test_forecast_model_artifact_predicts_without_eval_type(manager_with_artifact):
    """GREEN: the forecasting path calls predict with the run type only
    — one PredictionFrame per target over the full horizon comes back,
    identifiers covering the sequence-0 diagonal months."""
    manager = manager_with_artifact
    manager.configs = {**manager.configs, 'run_type': 'forecasting'}
    frames = manager._forecast_model_artifact('')
    assert set(frames) == {TARGET}
    pf = frames[TARGET]
    assert isinstance(pf, PredictionFrame)
    assert pf.sample_count == 1
    assert sorted(np.unique(pf.identifiers['time'])) == [TRAIN[1] + 1, TRAIN[1] + 3]


def test_missing_artifact_fails_before_data_is_loaded(make_manager):
    """RED: a missing artifact fails loudly (logged, then raised) — never
    an empty or silent return — and before the input data is read."""
    manager = make_manager('point_single')
    with patch.object(manager, '_load_da') as load_da, pytest.raises(FileNotFoundError):
        manager._evaluate_model_artifact('standard', 'does_not_exist')
    load_da.assert_not_called()


def test_evaluate_sweep_returns_prediction_frames(make_manager, da, panel):
    """GREEN: the sweep evaluation path returns the ADR-042 contract
    shape, converted through the same boundary as the artifact paths."""
    model = make_model('point_single')
    model.fit(train_window(da))
    manager = make_manager('point_single', sweep=True)
    write_cache(manager, panel)
    frames = manager._evaluate_sweep('standard', model)
    assert set(frames) == {TARGET}
    assert len(frames[TARGET]) == 13
    assert all(isinstance(pf, PredictionFrame) for pf in frames[TARGET])


def test_real_scaffold_manager_smoke(scaffold):
    """GREEN (one real-boundary smoke — the exception to the mocked
    manager, per the conftest fidelity note): a real ModelPathManager
    resolves a real model directory, the config scripts load from disk
    through the real script-config seam, the merged config drives the
    flags and the prediction-format gate, and the dist-hurdle routes to
    its class fully wired.

    The class-level root cache is set and restored around the test —
    ModelPathManager discovers the project root once per process and
    every other test runs on mocks.
    """
    previous_root = ModelPathManager._root
    ModelPathManager._root = scaffold
    try:
        manager = SkStepshifterManager(ModelPathManager('quiet_probe'))
        assert (manager._is_hurdle, manager._is_distributional) == (True, True)
        model = manager._get_model(manager.configs['parameters'])
        assert type(model) is SkDistributionalHurdleModel
        assert model._steps == [1, 3]
        assert model._rng_seed == 42
        assert model._pred_samples == 5
        assert model._clf_params == {} and model._reg_params == {}
    finally:
        ModelPathManager._root = previous_root
