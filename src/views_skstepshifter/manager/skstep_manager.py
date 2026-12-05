import gzip
import logging
import pickle
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import xarray as xr
from tqdm import tqdm
from views_frames import FeatureFrame, FrameMetadata, PredictionFrame
from views_pipeline_core.files.utils import generate_model_file_name, read_dataframe
from views_pipeline_core.managers.model import ForecastingModelManager, ModelPathManager
from views_pipeline_core.managers.prediction.prediction_frame_io import load_pf, save_pf
from views_pipeline_core.modules.dataloaders.datafactory_contract import (
    DATA_FORMAT_DATAFRAME,
    DATA_FORMAT_FEATURE_FRAME,
)

from views_skstepshifter.infrastructure.features import (
    add_conflict_history_features,
    add_grid_buffer_features,
)
from views_skstepshifter.infrastructure.frames import (
    dataframe_to_feature_frame,
    feature_frame_to_xarray,
    impute_training_data,
    xarray_to_prediction_frame,
)
from views_skstepshifter.infrastructure.validation import (
    DISTRIBUTIONAL_REGRESSORS,
    ConfigContractError,
    validate_config,
)
from views_skstepshifter.models.distributional_hurdle_model import SkDistributionalHurdleModel
from views_skstepshifter.models.distributional_model import SkDistributionalStepshifterModel
from views_skstepshifter.models.stepshifter_hurdle_model import SkStepshifterHurdleModel
from views_skstepshifter.models.stepshifter_model import SkStepshifterModel

logger = logging.getLogger(__name__)


class SkStepshifterManager(ForecastingModelManager):
    """Pipeline manager for views-skstepshifter models.

    Extends the views-pipeline-core manager with the package-specific
    steps. It selects the model class from the config, rebuilds sweep
    parameters into the shape the models expect, loads the input data,
    orchestrates the prediction run(s), saves and loads model artifacts,
    and converts model output into PredictionFrames. The models themselves
    do not depend on the run type or on whether a sweep is running.

    Args:
        model_path (ModelPathManager): Path manager of the model directory.
        wandb_notifications (bool): Whether to send W&B notifications.
        use_prediction_store (bool): Whether to use the prediction store.

    Raises:
        ValueError: If the config does not declare
            ``prediction_format="prediction_frame"``.

    Methods:
        _load_da: Load the run's input data as a (month, unit, feature)
            DataArray.
        _prediction_frames: Convert the model's predictions from one origin
            into PredictionFrames with run metadata.
        _resolve_parameters: Return the estimator parameters in the shape
            the model variant expects.
        _get_model: Create the model variant selected by the config's
            ``algorithm``.
        _train_model_artifact: Validate the config, train the model, and
            save it unless a sweep is running.
        _evaluate_model_artifact: Load a saved model and generate
            evaluation predictions.
        _evaluate_model_artifact_streaming: Load a saved model and hand
            its evaluation predictions to core one origin at a time.
        _forecast_model_artifact: Load a saved model and generate a
            forecast.
        _save_model: Save a fitted model as a gzip-compressed pickle for
            the current run type.
        _load_model: Load a saved model artifact.
        _get_forecast_origins: Return the forecast origins of the run.
        _evaluate_sweep: Generate evaluation predictions from a model
            trained in a sweep run.
    """

    def __init__(
        self,
        model_path: ModelPathManager,
        wandb_notifications: bool = False,
        use_prediction_store: bool = False,
    ) -> None:
        super().__init__(model_path, wandb_notifications, use_prediction_store)
        if self.configs.get('prediction_format') != 'prediction_frame':
            raise ValueError(
                'views-skstepshifter models emit prediction_frames only — set '
                'prediction_format="prediction_frame" (and skip_predictions_delivery) '
                'in config_meta.py.'
            )
        self._is_hurdle = self.configs['algorithm'] in {
            'SkStepshifterHurdleModel',
            'SkDistributionalHurdleModel',
        }
        reg_name = self.configs['model_reg'] if self._is_hurdle else self.configs['algorithm']
        self._is_distributional = reg_name in DISTRIBUTIONAL_REGRESSORS
        self._da: xr.DataArray | None = None

    def _load_da(self) -> xr.DataArray:
        """Load the run's input data as a (month, unit, feature) DataArray.

        Handles both viewser and datafactory input. Both formats end up as one FeatureFrame:
        DataFrame inputs are converted to the complete grid, FeatureFrame inputs are
        memory-mapped from the frame cache. Feature gaps in either are then filled with
        training-period medians. The result is stored as an attribute for the rest of the run.

        Raises:
            ValueError: If the run's data format is not supported, a target is
                missing from the input columns, or a feature with gaps has no
                observed value in the training period.
        """

        if self._da is not None:
            return self._da

        if self._data_format == DATA_FORMAT_DATAFRAME:
            ff = dataframe_to_feature_frame(
                read_dataframe(self._get_cached_data_path()),
                level=self.configs['level'],
                train_end=self._data_loader.partition_dict['train'][1],
            )
        elif self._data_format == DATA_FORMAT_FEATURE_FRAME:
            ff = FeatureFrame.load(self._get_cached_frame_path(), mmap=True)
        else:
            raise ValueError(f'Unsupported data format {self._data_format!r}.')

        # Ensure targets are contained in data selection
        missing = [t for t in self.configs['regression_targets'] if t not in ff.feature_names]
        if missing:
            raise ValueError(
                f'Targets {missing} are absent from the input columns '
                f'{list(ff.feature_names)}; the input must carry them as columns.'
            )

        da = feature_frame_to_xarray(ff)

        if self.configs['extended_conflict_features']:
            logger.info(
                f'Adding extended conflict features with history set to '
                f'{self.configs["history_duration"]} months.'
            )
            da = add_conflict_history_features(da, max_duration=self.configs['history_duration'])
            if self.configs['level'] == 'pgm':
                da = add_grid_buffer_features(da)

        self._da = impute_training_data(
            da,
            targets=self.configs['regression_targets'],
            train_end=self._data_loader.partition_dict['train'][1],
        )
        return self._da

    def _prediction_frames(
        self, predictions: dict[str, xr.DataArray]
    ) -> dict[str, PredictionFrame]:
        """Convert the model's predictions from one origin into PredictionFrames with run metadata.

        Args:
            predictions (dict[str, xr.DataArray]): The model's predictions
                from one origin, one array per target.

        Returns:
            dict[str, PredictionFrame]: One PredictionFrame per target.
        """
        metadata = FrameMetadata(
            model=self.configs['name'],
            run_type=self.configs.get('run_type'),
            timestamp=self.configs.get('timestamp'),
            seed=self.configs.get('rng_seed'),
        )
        level = self.configs['level']
        frames = {
            target: xarray_to_prediction_frame(array, level=level, metadata=metadata)
            for target, array in predictions.items()
        }
        return frames

    def _resolve_parameters(self) -> dict[str, Any]:
        """Return the estimator parameters in the shape the model variant expects.

        Single runs declare ``parameters`` in that shape already, so they are
        returned as declared. W&B sweeps cannot pass nested dicts, so sweep
        parameters arrive as flat ``clf_*`` and ``reg_*`` keys. These are
        rebuilt into flat keyword arguments for single-stage models, or
        ``clf`` and ``reg`` dicts for hurdle models. The configs are left
        unchanged.

        Returns:
            dict[str, Any]: Estimator keyword arguments for single-stage
            models, or ``{"clf": {...}, "reg": {...}}`` for hurdle models.
        """
        if not self.configs['sweep']:
            return self.configs['parameters']

        clf = {
            key[len('clf_') :]: value
            for key, value in self.configs.items()
            if key.startswith('clf_')
        }
        reg = {
            key[len('reg_') :]: value
            for key, value in self.configs.items()
            if key.startswith('reg_')
        }
        if self._is_hurdle:
            resolved = {'clf': clf, 'reg': reg}
        else:
            resolved = reg
        return resolved

    def _get_model(self, parameters: dict[str, Any]) -> SkStepshifterModel:
        """Create the model variant selected by the config's ``algorithm``.

        Args:
            parameters (dict[str, Any]): Estimator parameters, as returned
                by ``_resolve_parameters``.

        Returns:
            SkStepshifterModel: An unfitted model of the matching variant.
        """
        if self._is_hurdle:
            if self._is_distributional:
                model = SkDistributionalHurdleModel(self.configs, parameters)
            else:
                model = SkStepshifterHurdleModel(self.configs, parameters)
        else:
            # The single-stage variants select their regressor through the
            # ``algorithm`` value itself; inject it as ``model_reg``
            # rather than replacing the config
            self.configs = {**self.configs, 'model_reg': self.configs['algorithm']}
            if self._is_distributional:
                model = SkDistributionalStepshifterModel(self.configs, parameters)
            else:
                model = SkStepshifterModel(self.configs, parameters)

        return model

    def _save_model(self, model: SkStepshifterModel, config_record: dict[str, Any]) -> None:
        """Save a fitted model with the config it was trained with, as a gzip-compressed pickle for the run type.

        The config is the validated record ``_train_model_artifact`` keeps
        in ``_config_record``.
        """
        filename = generate_model_file_name(self.configs['run_type'], file_extension='.pkl')
        artifact = {'model': model, 'config': config_record}
        try:
            with gzip.open(self._model_path.artifacts / filename, 'wb', compresslevel=2) as f:
                pickle.dump(artifact, f)
            logger.info(
                f'Model successfully (gzip-compressed) saved to '
                f'{self._model_path.artifacts / filename}'
            )
        except Exception:
            logger.exception(f'Failed to save model to {self._model_path.artifacts / filename}')
            raise

    def _load_model(self, artifact_name: str) -> SkStepshifterModel:
        """Load a saved model artifact.

        The artifact is the one named, or the latest one for the run type
        when no name is given. Its timestamp is recorded in the configs, so
        the predictions carry it in their metadata. Artifacts are
        gzip-compressed pickles. The config the model was trained with must
        match the current one in every key the package owns.

        Args:
            artifact_name (str): Artifact to load; the latest one for the
                run type when empty.

        Returns:
            SkStepshifterModel: The loaded model.

        Raises:
            FileNotFoundError: If the artifact does not exist. Artifacts are
                read as gzip-compressed pickles; an uncompressed file fails
                with ``BadGzipFile``.
            ConfigContractError: If the artifact carries no record of its
                training config, or that config differs from the current one.
        """
        if artifact_name:
            logger.info(f'Using (non-default) artifact: {artifact_name}')

            if not artifact_name.endswith('.pkl'):
                artifact_name += '.pkl'
            path_artifact = self._model_path.artifacts / artifact_name
        else:
            # use the latest model artifact based on the run type
            path_artifact = self._model_path.get_latest_model_artifact_path(
                self.configs['run_type']
            )
            logger.info(
                f'Using latest (default) run type ({self.configs["run_type"]}) specific '
                f'artifact {path_artifact.name}'
            )

        self.configs = {'timestamp': path_artifact.stem[-15:]}

        try:
            with gzip.open(path_artifact, 'rb') as f:
                artifact = pickle.load(f)
        except FileNotFoundError:
            logger.exception(f'Model artifact not found at {path_artifact}')
            raise

        if not isinstance(artifact, dict) or set(artifact) != {'model', 'config'}:
            raise ConfigContractError(
                f'Artifact {path_artifact.name} carries no record of the config it was trained with; '
                'retrain the model.'
            )
        trained, current = artifact['config'], validate_config(self.config)
        differing = [
            key
            for key in sorted(trained.keys() | current.keys())
            if trained.get(key) != current.get(key)
        ]
        if differing:
            details = '; '.join(
                f'{key}: artifact {trained.get(key)!r}, config {current.get(key)!r}'
                for key in differing
            )
            raise ConfigContractError(
                f'Artifact {path_artifact.name} was trained with a different config ({details}); '
                'retrain the model or restore the config.'
            )
        return artifact['model']

    def _get_forecast_origins(self, eval_type: str = 'standard') -> list[int]:
        """Return the forecast origins of the run.

        Evaluation runs predict from one origin per rolling-origin sequence,
        starting at the end of the training window. The number of sequences
        comes from core's resolver for ``eval_type``. Forecasting runs
        predict from the end of the training window only.

        Args:
            eval_type (str): Evaluation scheme; ignored in forecasting runs.

        Returns:
            list[int]: The feature months to predict from, in order.

        Raises:
            NotImplementedError: If core does not implement ``eval_type``.
            ValueError: If core does not recognize ``eval_type``.
        """
        train_end = self._data_loader.partition_dict['train'][1]
        if self.configs['run_type'] == 'forecasting':
            return [train_end]
        total_sequence_number = self._resolve_evaluation_sequence_number(eval_type)
        return [train_end + sequence_number for sequence_number in range(total_sequence_number)]

    def _train_model_artifact(self) -> SkStepshifterModel:
        """Validate the config, train the model, and save it with its config unless a sweep is running.

        Returns:
            SkStepshifterModel: The fitted model.

        Raises:
            ConfigContractError: If the config violates the package's
                contract.
        """

        config_record = validate_config(self.config)

        parameters = self._resolve_parameters()
        skstepshift_model = self._get_model(parameters)

        # load the data
        da = self._load_da()

        # Only pass data up to the end of the training window to fit
        partitioner_dict = self._data_loader.partition_dict
        train_end = partitioner_dict['train'][1]
        skstepshift_model.fit(da.sel(month_id=slice(None, train_end)))

        if not self.configs['sweep']:
            self._save_model(skstepshift_model, config_record)
        return skstepshift_model

    def _evaluate_model_artifact(
        self, eval_type: str, artifact_name: str
    ) -> dict[str, list[PredictionFrame]]:
        """Load a saved model and generate evaluation predictions.

        Core evaluates through ``_evaluate_model_artifact_streaming``
        instead. This batch version is required by core's interface and
        serves as the reference the streaming path is tested against.

        Args:
            eval_type (str): Evaluation scheme.
            artifact_name (str): Artifact to load; the latest one for the run
                type when empty.

        Returns:
            dict[str, list[PredictionFrame]]: Per target, one PredictionFrame
            per rolling origin.

        Raises:
            FileNotFoundError: If the artifact does not exist.
        """
        skstepshift_model = self._load_model(artifact_name)
        da = self._load_da()
        targets = self.configs['regression_targets']
        output_frames: dict[str, list[PredictionFrame]] = {target: [] for target in targets}
        origins = self._get_forecast_origins(eval_type)
        for origin in tqdm(origins, desc='predicting sequences'):
            origin_frames = self._prediction_frames(skstepshift_model.predict(da, origin))
            for target in targets:
                output_frames[target].append(origin_frames[target])
        return output_frames

    def _evaluate_model_artifact_streaming(
        self,
        eval_type: str,
        artifact_name: str,
        origin_sink: Callable[[int, dict[str, PredictionFrame]], None],
    ) -> None:
        """Load a saved model and hand its evaluation predictions to core one origin at a time.

        Core calls this in evaluation runs instead of
        ``_evaluate_model_artifact``. Its sink saves each origin's frames to
        disk and frees them, and core reloads them memory-mapped for the
        metrics. Predicting origin by origin therefore keeps only one
        origin's predictions in memory, which full pgm grids need.

        Args:
            eval_type (str): Evaluation scheme.
            artifact_name (str): Artifact to load; the latest one for the run
                type when empty.
            origin_sink (Callable[[int, dict[str, PredictionFrame]], None]):
                Core's callback, called with each origin's index and its
                PredictionFrames by target.

        Raises:
            FileNotFoundError: If the artifact does not exist.
        """
        skstepshift_model = self._load_model(artifact_name)
        da = self._load_da()
        origins = self._get_forecast_origins(eval_type)
        for origin_index, origin in enumerate(tqdm(origins, desc='predicting sequences')):
            predictions = skstepshift_model.predict(da, origin)
            frames = self._prediction_frames(predictions)
            del predictions
            origin_sink(origin_index, frames)

    def _forecast_model_artifact(self, artifact_name: str) -> dict[str, PredictionFrame]:
        """Load a saved model and generate a forecast.

        Args:
            artifact_name (str): Artifact to load; the latest one for the run
                type when empty.

        Returns:
            dict[str, PredictionFrame]: One PredictionFrame per target over all
            forecast steps.

        Raises:
            FileNotFoundError: If the artifact does not exist.
        """
        skstepshift_model = self._load_model(artifact_name)
        da = self._load_da()
        origins = self._get_forecast_origins()
        assert len(origins) == 1
        predictions = skstepshift_model.predict(da, origins[0])
        return self._prediction_frames(predictions)

    def _evaluate_sweep(self, eval_type: str, model: Any) -> dict[str, list[PredictionFrame]]:
        """Generate evaluation predictions from a model trained in a sweep run.

        Core has no streaming path for sweeps and needs every origin's
        frames at once. At pgm level, where these do not fit in memory, each
        origin is predicted, written to a temporary directory in the model's
        ``data/generated`` folder and returned memory-mapped, so only the
        pages core reads are held in RAM. The directory is removed before
        returning: the mapped files stay readable until core releases the
        frames, and their disk space is freed then (POSIX file semantics).

        Args:
            eval_type (str): Evaluation scheme.
            model (Any): The model trained in this sweep run.

        Returns:
            dict[str, list[PredictionFrame]]: Per target, one PredictionFrame
            per rolling origin.
        """
        da = self._load_da()
        level = self.configs['level']
        targets = self.configs['regression_targets']
        frames: dict[str, list[PredictionFrame]] = {target: [] for target in targets}
        origins = self._get_forecast_origins(eval_type)
        if level != 'pgm':
            for origin in tqdm(origins, desc='predicting sequences'):
                origin_frames = self._prediction_frames(model.predict(da, origin))
                for target in targets:
                    frames[target].append(origin_frames[target])
            return frames

        with tempfile.TemporaryDirectory(
            prefix='sweep_staging_', dir=self._model_path.data_generated
        ) as staging:
            for origin_index, origin in enumerate(tqdm(origins, desc='predicting sequences')):
                origin_frames = self._prediction_frames(model.predict(da, origin))
                for target in targets:
                    frame = origin_frames[target]
                    directory = Path(staging) / f'origin_{origin_index}' / target
                    save_pf(frame, directory)
                    mapped = load_pf(directory, level, mmap=True).with_metadata(frame.metadata)
                    frames[target].append(mapped)
        return frames
