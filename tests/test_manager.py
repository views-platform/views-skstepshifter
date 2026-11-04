"""Manager contracts: routing, run-type parameter resolution, the
views-frames output boundary, and artifact handling.

Bulk coverage runs on a mocked model path with a real
``ConfigurationManager`` merge (see ``conftest.make_manager``); one
real-scaffold smoke test covers the actual ``ModelPathManager``
boundary. Outputs are PredictionFrames (the DataFrame output
convention was dropped); the manager's conversion is the only
sample-axis insertion point.
"""

import pickle
from pathlib import Path

import numpy as np
import pytest
from views_frames import PredictionFrame
from views_pipeline_core.data.model_path import ModelPathManager
from views_skdistributional.infrastructure.validation import ConfigContractError
from views_skdistributional.manager.skstep_manager import SkDistributionalManager
from views_skdistributional.models.distributional_hurdle_model import SkDistributionalHurdleModel
from views_skdistributional.models.distributional_model import SkDistributionalStepshifterModel
from views_skdistributional.models.stepshifter_hurdle_model import SkStepshifterHurdleModel
from views_skdistributional.models.stepshifter_model import SkStepshifterModel

from .conftest import TARGET, TRAIN, make_config

ROUTED_CLASSES = {
    'point_single': (SkStepshifterModel, (False, False)),
    'point_hurdle': (SkStepshifterHurdleModel, (True, False)),
    'dist_single': (SkDistributionalStepshifterModel, (False, True)),
    'dist_hurdle': (SkDistributionalHurdleModel, (True, True)),
}


@pytest.mark.parametrize('variant', ROUTED_CLASSES)
def test_routing_selects_class_and_flags(variant, make_manager, partitions):
    """GREEN: the algorithm value routes to the variant's model class
    with the hurdle/distributional flags the routing computes."""
    expected_class, expected_flags = ROUTED_CLASSES[variant]
    manager = make_manager(variant)
    assert (manager._is_hurdle, manager._is_distributional) == expected_flags
    model = manager._get_model(partitions)
    assert type(model) is expected_class


@pytest.mark.parametrize('variant', ['point_single', 'dist_single'])
def test_single_stage_injection_preserves_config(variant, make_manager, partitions):
    """RED (pin): single-stage variants inject ``model_reg`` from the
    algorithm value into the *full* config — steps, targets and
    parameters must survive. The origin stepshifter manager replaces
    the whole config dict here; that clobbering bug must never return."""
    manager = make_manager(variant)
    model = manager._get_model(partitions)
    assert manager.configs['steps'] == [1, 3]
    assert manager.configs['regression_targets'] == [TARGET]
    assert model._steps == [1, 3]
    assert model._target_names == [TARGET]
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
    manager must not reshape it."""
    manager = make_manager('point_hurdle')
    before = dict(manager.configs['parameters'])
    manager._resolve_parameters()
    assert manager.configs['parameters'] == before


def test_sweep_hurdle_points_flatten_to_stage_kwargs(make_manager):
    """GREEN: sweep points arrive flat (W&B cannot nest dicts) as
    clf_*/reg_*-prefixed keys; the manager rebuilds the nested
    stage-kwargs shape the models consume."""
    manager = make_manager(
        'dist_hurdle', sweep=True, extra_configs={'clf_n_estimators': 3, 'reg_num_trees': 50}
    )
    manager._resolve_parameters()
    assert manager.configs['parameters'] == {
        'clf': {'n_estimators': 3},
        'reg': {'num_trees': 50},
    }


def test_sweep_single_stage_points_flatten_to_flat_kwargs(make_manager):
    """GREEN: single-stage sweep points arrive as reg_*-prefixed keys
    and resolve to the flat estimator kwargs."""
    manager = make_manager('dist_single', sweep=True, extra_configs={'reg_n_estimators': 7})
    manager._resolve_parameters()
    assert manager.configs['parameters'] == {'n_estimators': 7}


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


def test_train_model_artifact_trains_and_saves(make_manager, panel, tmp_path):
    """GREEN: the training path end-to-end — validation, resolution,
    fit on the cached data, and a pickled artifact in the artifacts
    directory (non-sweep runs save; sweep runs do not)."""
    cache = tmp_path / 'cached.parquet'
    panel.to_parquet(cache)
    manager = make_manager('point_single')
    manager._cached_data_path = cache
    model = manager._train_model_artifact()
    assert model.is_fitted_
    assert model.steps == [1, 3]
    saved = list(Path(manager._model_path.artifacts).glob('*.pkl'))
    assert len(saved) == 1


@pytest.fixture
def fitted_point_model_and_manager(make_manager, panel, tmp_path):
    """A real fitted point model pickled into the manager's artifacts
    directory, plus its manager."""
    manager = make_manager('point_single')
    model = SkStepshifterModel(make_config('point_single'), {'train': TRAIN, 'test': [21, 40]})
    model.fit(panel)
    artifact = Path(manager._model_path.artifacts) / 'test_model_20240101_120000.pkl'
    with open(artifact, 'wb') as f:
        pickle.dump(model, f)
    manager._model_path.get_latest_model_artifact_path.return_value = artifact
    return model, manager, artifact


def test_evaluate_model_artifact_returns_prediction_frames(fitted_point_model_and_manager):
    """GREEN: a CLI artifact name without the .pkl suffix is completed
    and the artifact evaluates to the ADR-042 contract — per target, a
    list of 13 PredictionFrames with the sample axis inserted (point
    outputs gain S=1) and config-stamped provenance."""
    _, manager, _ = fitted_point_model_and_manager
    frames = manager._evaluate_model_artifact('standard', 'test_model_20240101_120000')
    assert set(frames) == {TARGET}
    assert len(frames[TARGET]) == 13
    pf = frames[TARGET][0]
    assert isinstance(pf, PredictionFrame)
    assert pf.values.dtype == np.float32
    assert pf.sample_count == 1
    assert pf.metadata.model == 'test_model'
    assert pf.metadata.run_type == 'calibration'
    assert pf.metadata.seed == 42


def test_evaluate_model_artifact_defaults_to_latest(fitted_point_model_and_manager):
    """GREEN: without an artifact name, the latest run-type artifact is
    used (resolved by ModelPathManager)."""
    _, manager, _ = fitted_point_model_and_manager
    frames = manager._evaluate_model_artifact('standard', '')
    assert len(frames[TARGET]) == 13


def test_forecast_model_artifact_predicts_without_eval_type(fitted_point_model_and_manager):
    """GREEN: the forecasting path calls predict with the run type only
    — one PredictionFrame per target over the full horizon comes back,
    identifiers covering the sequence-0 diagonal months."""
    _, manager, _ = fitted_point_model_and_manager
    manager.configs = {**manager.configs, 'run_type': 'forecasting'}
    frames = manager._forecast_model_artifact('')
    assert set(frames) == {TARGET}
    pf = frames[TARGET]
    assert isinstance(pf, PredictionFrame)
    assert pf.sample_count == 1
    assert sorted(np.unique(pf.identifiers['time'])) == [TRAIN[1] + 1, TRAIN[1] + 3]


def test_missing_artifact_raises_file_not_found(make_manager):
    """RED: a missing artifact fails loudly (logged, then raised) —
    never an empty or silent return."""
    manager = make_manager('point_single')
    with pytest.raises(FileNotFoundError):
        manager._evaluate_model_artifact('standard', 'does_not_exist')


def test_evaluate_sweep_returns_prediction_frames(make_manager, panel, partitions):
    """GREEN: the sweep evaluation path returns the ADR-042 contract
    shape, converted through the same boundary as the artifact paths."""
    model = SkStepshifterModel(make_config('point_single'), partitions)
    model.fit(panel)
    manager = make_manager('point_single', sweep=True)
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
        manager = SkDistributionalManager(ModelPathManager('quiet_probe'))
        assert (manager._is_hurdle, manager._is_distributional) == (True, True)
        model = manager._get_model({'train': TRAIN, 'test': [21, 40]})
        assert type(model) is SkDistributionalHurdleModel
        assert model._steps == [1, 3]
        assert model._rng_seed == 42
        assert model._pred_samples == 5
        assert model._clf_params == {} and model._reg_params == {}
    finally:
        ModelPathManager._root = previous_root
