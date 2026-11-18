"""Shared fixtures for the views-skstepshifter test suite.

Tier taxonomy per views-pipeline-core ADR-005 (GREEN = intended
functionality, BEIGE = boundary conditions, RED = adversarial): each
test's docstring names its tier. The taxonomy is a way of thinking
about coverage, not a measured mechanism.

The panel factory encodes the structural constraints every model test
depends on:

- the panel spans at least 13 months past ``train_end``, because
  evaluation sequences read feature months up to ``train_end + 12``;
- every step's training window clears the models' fit guardrails: at
  least 10,000 complete rows, and for the hurdles at least 1,000
  positive rows. At step 3, 17 label months × 600 units = 10,200 rows,
  of which roughly 38 % are positive.

Model tests receive the panel the way the manager hands it over: through
the real boundary converters as a (month, unit, feature) DataArray, with
``fit`` seeing only the training window.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from views_pipeline_core.managers.model import ModelPathManager
from views_skstepshifter.infrastructure.frames import (
    dataframe_to_feature_frame,
    feature_frame_to_xarray,
    impute_training_data,
)
from views_skstepshifter.manager.skstep_manager import SkStepshifterManager
from views_skstepshifter.models.distributional_hurdle_model import (
    SkDistributionalHurdleModel,
)
from views_skstepshifter.models.distributional_model import (
    SkDistributionalStepshifterModel,
)
from views_skstepshifter.models.stepshifter_hurdle_model import SkStepshifterHurdleModel
from views_skstepshifter.models.stepshifter_model import SkStepshifterModel

TRAIN = [1, 20]
TEST = [21, 40]
STEPS = [1, 3]
TARGET = 'y'
N_UNITS = 600
VANISH_UNIT = 30
LATE_UNIT = 99
LATE_UNIT_FIRST_MONTH = 25


def make_panel(
    *,
    n_units: int = N_UNITS,
    vanish_unit: bool = False,
    late_unit: bool = False,
    feature_nan: bool = True,
    seed: int = 5,
) -> pd.DataFrame:
    """Deterministic synthetic panel shaped like a viewser DataFrame input.

    MultiIndex (month_id, country_id) over months 1-40 and units
    10, 20, ..., float64, two features and one zero-inflated integer
    target tied to ``feat1``. The knobs make individual boundary and
    model intents observable:

    - ``vanish_unit``: unit 30 disappears from month 38 on, so the
      last-month filter drops it from the outputs;
    - ``late_unit``: unit 99 first appears in month 25, so it has no
      training rows and missing features at the earlier forecast
      origins;
    - ``feature_nan``: five NaN feature cells, filled by the imputer.
    """
    months = np.arange(1, 41)
    units = np.arange(1, n_units + 1) * 10
    index = pd.MultiIndex.from_product([months, units], names=['month_id', 'country_id'])
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {'feat1': rng.normal(size=len(index)), 'feat2': rng.normal(size=len(index))},
        index=index,
    )
    df[TARGET] = np.where(df['feat1'] > 0.3, rng.integers(1, 8, len(index)), 0).astype(float)
    if feature_nan:
        df.iloc[:5, df.columns.get_loc('feat2')] = np.nan
    if vanish_unit:
        drop = df.index[
            (df.index.get_level_values('month_id') >= 38)
            & (df.index.get_level_values('country_id') == VANISH_UNIT)
        ]
        df = df.drop(index=drop)
    if late_unit:
        late_months = np.arange(LATE_UNIT_FIRST_MONTH, 41)
        late = pd.DataFrame(
            {'feat1': 0.5, 'feat2': 0.5, TARGET: 1.0},
            index=pd.MultiIndex.from_product(
                [late_months, [LATE_UNIT]], names=['month_id', 'country_id']
            ),
        )
        df = pd.concat([df, late]).sort_index()
    return df


def to_da(panel: pd.DataFrame, targets: list[str] | None = None) -> xr.DataArray:
    """Convert a panel into the model input through the real boundary steps,
    in the order the manager applies them."""
    ff = dataframe_to_feature_frame(panel, level='cm')
    da = feature_frame_to_xarray(ff)
    return impute_training_data(da, targets=targets or [TARGET], train_end=TRAIN[1])


def train_window(da: xr.DataArray) -> xr.DataArray:
    """Cut the input at the end of the training window, as the manager does before ``fit``."""
    return da.sel(month_id=slice(None, TRAIN[1]))


def make_config(variant: str, **overrides: Any) -> dict:
    """The four variant presets — the single churn point for algorithm
    names and config-key spellings.

    Class names and catalogs are in flux; when they change, this
    function is the only config-side edit. Direct model construction
    ignores the ``algorithm`` key; the manager and validation consume
    it.
    """
    config = {
        'steps': list(STEPS),
        'regression_targets': [TARGET],
        'rng_seed': 42,
        'target_transform': 'identity',
        'algorithm': {
            'point_single': 'RandomForestRegressor',
            'point_hurdle': 'SkStepshifterHurdleModel',
            'dist_single': 'DummyDistributionalRegressor',
            'dist_hurdle': 'SkDistributionalHurdleModel',
        }[variant],
    }
    if variant == 'point_single':
        config.update(model_reg='RandomForestRegressor', parameters={'n_estimators': 5})
    elif variant == 'point_hurdle':
        config.update(
            model_clf='DummyClassifier',
            model_reg='DummyRegressor',
            parameters={'clf': {}, 'reg': {}},
        )
    elif variant == 'dist_single':
        config.update(
            model_reg='DummyDistributionalRegressor',
            parameters={},
            pred_samples=5,
            draw_order='sorted',
        )
    elif variant == 'dist_hurdle':
        config.update(
            model_clf='DummyClassifier',
            model_reg='DummyDistributionalRegressor',
            parameters={'clf': {}, 'reg': {}},
            pred_samples=5,
            hurdle_strategy='probabilistic',
            draw_order='sorted',
        )
    else:
        raise ValueError(f'Unknown variant {variant!r}')
    config.update(overrides)
    return config


VARIANT_CLASSES = {
    'point_single': SkStepshifterModel,
    'point_hurdle': SkStepshifterHurdleModel,
    'dist_single': SkDistributionalStepshifterModel,
    'dist_hurdle': SkDistributionalHurdleModel,
}


def make_model(variant: str, **overrides: Any) -> SkStepshifterModel:
    """An unfitted model of the variant, built from its config preset with the
    preset's declared parameters, as the manager does for single runs."""
    config = make_config(variant, **overrides)
    return VARIANT_CLASSES[variant](config, config['parameters'])


@pytest.fixture
def panel() -> pd.DataFrame:
    return make_panel()


@pytest.fixture
def da(panel: pd.DataFrame) -> xr.DataArray:
    return to_da(panel)


@pytest.fixture
def make_manager(tmp_path: Path) -> Callable[..., SkStepshifterManager]:
    """Factory for real ``SkStepshifterManager`` instances on a mocked
    model path.

    GREEN manager tests run through the real configuration-manager
    merge (real ``ConfigurationManager``, mocked file loads) so the
    merged-config semantics are the ones the pipeline uses.
    ``logging`` and ``artifacts`` point into ``tmp_path`` — the origin
    repo's version of this recipe points ``logging`` at a bare
    ``MagicMock`` and litters a junk directory into the CWD; that wart
    is not copied. ``sweep`` and ``run_type`` are set through the
    runtime merge-setter, as ``execute_single_run`` does.

    Fidelity note (ADR-005): this is *Asserted* fidelity at the config
    boundary — ``ModelPathManager`` and the execute flow stay mocked.
    The one real-scaffold smoke test in ``test_manager.py`` is the
    exception that covers the real boundary.
    """

    def _make(
        variant: str,
        *,
        sweep: bool = False,
        extra_configs: dict | None = None,
        hp_overrides: dict | None = None,
        meta_overrides: dict | None = None,
    ) -> SkStepshifterManager:
        full = make_config(variant)
        meta = {
            'name': 'test_model',
            'algorithm': full['algorithm'],
            'creator': 'agent',
            'level': 'cm',
            'steps': full['steps'],
            'time_steps': 36,
            'prediction_format': 'prediction_frame',
            'skip_predictions_delivery': True,
            'rolling_origin_stride': 12,
            'regression_targets': full['regression_targets'],
            'regression_point_metrics': ['MSE'],
        }
        meta.update(meta_overrides or {})
        hp = {
            k: v for k, v in full.items() if k not in ('algorithm', 'steps', 'regression_targets')
        }
        hp.update(hp_overrides or {})
        deployment = {'deployment_status': 'shadow'}
        partitions_config = {
            'calibration': {'train': TRAIN, 'test': TEST},
            'validation': {'train': TRAIN, 'test': TEST},
        }
        sweep_config = {'name': 'test_model'}
        files = {
            'config_meta.py': meta,
            'config_hyperparameters.py': hp,
            'config_deployment.py': deployment,
            'config_partitions.py': partitions_config,
            'config_sweep.py': sweep_config,
        }

        mock_path = MagicMock(spec=ModelPathManager)
        artifacts = tmp_path / 'artifacts'
        artifacts.mkdir(exist_ok=True)
        mock_path.target = 'model'
        mock_path.model_dir = str(tmp_path)
        mock_path.models = tmp_path
        mock_path.model_name = 'test_model'
        mock_path.artifacts = artifacts
        mock_path.logging = tmp_path / 'logs'
        mock_path.data_raw = tmp_path / 'data' / 'raw'

        with patch.object(
            SkStepshifterManager,
            '_load_config',
            side_effect=lambda file, func: files.get(file),
        ):
            manager = SkStepshifterManager(mock_path, use_prediction_store=False)

        manager._data_loader = MagicMock()
        manager._data_loader.partition_dict = {'train': TRAIN, 'test': TEST}
        manager._cached_data_path = tmp_path / 'cached_data.parquet'
        manager._data_format = 'dataframe'
        manager.configs = {
            **manager.configs,
            'sweep': sweep,
            'run_type': 'calibration',
            **(extra_configs or {}),
        }
        return manager

    return _make


@pytest.fixture(scope='session')
def scaffold(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A minimal but real model directory: six required config scripts,
    main.py, README.md and the standard subdirectories, resolved by a
    real ``ModelPathManager``.

    Used by exactly one smoke test (see ``test_manager.py``); the
    configuration content matches the dist-hurdle variant.
    """
    root = tmp_path_factory.mktemp('scaffold_root')
    (root / 'pyproject.toml').write_text('[project]\nname = "scaffold"\n')
    model_dir = root / 'models' / 'quiet_probe'
    configs = model_dir / 'configs'
    configs.mkdir(parents=True)
    for sub in (
        'artifacts',
        'data/generated',
        'data/processed',
        'data/raw',
        'logs',
        'notebooks',
        'reports',
    ):
        (model_dir / sub).mkdir(parents=True)
    (model_dir / 'main.py').touch()
    (model_dir / 'README.md').touch()
    (configs / 'config_sweep.py').write_text(
        'def get_sweep_config():\n    return {"name": "quiet_probe"}\n'
    )
    (configs / 'config_queryset.py').write_text('def get_queryset():\n    return {}\n')
    (configs / 'config_partitions.py').write_text(
        'def generate(steps: int = 2):\n'
        '    return {"calibration": {"train": [1, 20], "test": [21, 40]},\n'
        '            "validation": {"train": [1, 20], "test": [21, 40]}}\n'
    )
    (configs / 'config_deployment.py').write_text(
        'def get_deployment_config():\n    return {"deployment_status": "shadow"}\n'
    )
    (configs / 'config_meta.py').write_text(
        'def get_meta_config():\n'
        '    return {"name": "quiet_probe", "algorithm": "SkDistributionalHurdleModel",\n'
        '        "creator": "agent", "level": "cm", "steps": [1, 3], "time_steps": 36,\n'
        '        "prediction_format": "prediction_frame", "skip_predictions_delivery": True,\n'
        '        "rolling_origin_stride": 12,\n'
        '        "regression_targets": ["y"], "regression_point_metrics": ["MSE"]}\n'
    )
    (configs / 'config_hyperparameters.py').write_text(
        'def get_hp_config():\n'
        '    return {"parameters": {"clf": {}, "reg": {}}, "rng_seed": 42,\n'
        '        "pred_samples": 5, "hurdle_strategy": "probabilistic",\n'
        '        "target_transform": "identity", "draw_order": "sorted",\n'
        '        "model_clf": "DummyClassifier",\n'
        '        "model_reg": "DummyDistributionalRegressor"}\n'
    )
    return root
