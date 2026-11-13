import logging
import pickle
from typing import Any

import xarray as xr
from views_frames import FeatureFrame, FrameMetadata, PredictionFrame
from views_pipeline_core.files.utils import generate_model_file_name, read_dataframe
from views_pipeline_core.managers.model import ForecastingModelManager, ModelPathManager
from views_pipeline_core.modules.dataloaders.datafactory_contract import (
    DATA_FORMAT_DATAFRAME,
    DATA_FORMAT_FEATURE_FRAME,
)

from views_skstepshifter.infrastructure.frames import (
    dataframe_to_feature_frame,
    feature_frame_to_xarray,
    xarray_to_prediction_frame,
)
from views_skstepshifter.infrastructure.validation import (
    DISTRIBUTIONAL_REGRESSORS,
    validate_config,
)
from views_skstepshifter.models.distributional_hurdle_model import SkDistributionalHurdleModel
from views_skstepshifter.models.distributional_model import SkDistributionalStepshifterModel
from views_skstepshifter.models.stepshifter_hurdle_model import SkStepshifterHurdleModel
from views_skstepshifter.models.stepshifter_model import SkStepshifterModel

logger = logging.getLogger(__name__)


class SkDistributionalManager(ForecastingModelManager):
    """Pipeline manager for views-skstepshifter models.

    Extends the views-pipeline-core manager with the package-specific
    steps. It selects the model class from the config, rebuilds sweep
    parameters into the shape the models expect, and converts model output
    into PredictionFrames. The models themselves do not depend on the run
    type or on whether a sweep is running.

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
        _prediction_frames: Convert model output into PredictionFrames with
            run metadata.
        _resolve_parameters: Rebuild sweep parameters into the shape the
            model variant expects.
        _get_model: Create the model variant selected by the config's
            ``algorithm``.
        _train_model_artifact: Validate the config, train the model, and
            save it unless a sweep is running.
        _evaluate_model_artifact: Load a saved model and generate
            evaluation predictions.
        _forecast_model_artifact: Load a saved model and generate a
            forecast.
        _save_model: Save a fitted model as an artifact for the current
            run type.
        _load_model: Resolve an artifact by name and load it.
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
        DataFrame inputs are preprocessed and converted, FeatureFrame inputs are memory-mapped
        from the frame cache. The result is stored as an attribute for the rest of the run.

        Raises:
            ValueError: If the run's data format is not supported, or a
                target is missing from the input columns.
        """

        if self._da is not None:
            return self._da

        if self._data_format == DATA_FORMAT_DATAFRAME:
            ff = dataframe_to_feature_frame(
                read_dataframe(self._get_cached_data_path()),
                level=self.configs['level'],
                targets=self.configs['regression_targets'],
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

        self._da = feature_frame_to_xarray(ff)
        return self._da

    def _prediction_frames(self, predictions: dict) -> dict:
        """Convert model output into PredictionFrames with run metadata.

        Args:
            predictions (dict): The model's output: one array per target for
                forecasting, a list of arrays per target for evaluation.

        Returns:
            dict: The same structure with PredictionFrames in place of arrays.
        """
        metadata = FrameMetadata(
            model=self.configs['name'],
            run_type=self.configs.get('run_type'),
            timestamp=self.configs.get('timestamp'),
            seed=self.configs.get('rng_seed'),
        )
        level = self.configs['level']
        frames = {}
        for target, arrays in predictions.items():
            if isinstance(arrays, list):
                frames[target] = [
                    xarray_to_prediction_frame(da, level=level, metadata=metadata) for da in arrays
                ]
            else:
                frames[target] = xarray_to_prediction_frame(
                    arrays,
                    level=level,
                    metadata=metadata,
                )
        return frames

    def _resolve_parameters(self) -> None:
        """Rebuild sweep parameters into the shape the model variant expects.

        W&B sweeps cannot pass nested dicts, so sweep parameters arrive as
        flat ``clf_*`` and ``reg_*`` keys. They are rebuilt into flat
        keyword arguments for single-stage models, or ``clf`` and ``reg``
        dicts for hurdle models. Single runs already have the right shape
        and are left unchanged.
        """
        if not self.configs['sweep']:
            return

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
        self.configs = {**self.configs, 'parameters': resolved}

    def _get_model(self, partitioner_dict: dict) -> SkStepshifterModel:
        """Create the model variant selected by the config's ``algorithm``.

        Args:
            partitioner_dict (dict): The run's ``train`` and ``test`` month
                ranges.

        Returns:
            SkStepshifterModel: An unfitted model of the matching variant.
        """
        if self._is_hurdle:
            if self._is_distributional:
                model = SkDistributionalHurdleModel(self.configs, partitioner_dict)
            else:
                model = SkStepshifterHurdleModel(self.configs, partitioner_dict)
        else:
            # The single-stage variants select their regressor through the
            # ``algorithm`` value itself; inject it as ``model_reg``
            # rather than replacing the config — the model constructor
            # reads steps/targets/parameters from the same dict.
            self.configs = {**self.configs, 'model_reg': self.configs['algorithm']}
            if self._is_distributional:
                model = SkDistributionalStepshifterModel(self.configs, partitioner_dict)
            else:
                model = SkStepshifterModel(self.configs, partitioner_dict)

        return model

    def _save_model(self, model: SkStepshifterModel) -> None:
        """Save a fitted model as an artifact for the current run type."""
        filename = generate_model_file_name(self.configs['run_type'], file_extension='.pkl')
        try:
            with open(self._model_path.artifacts / filename, 'wb') as f:
                pickle.dump(model, f)
            logger.info(f'Model successfully saved to {self._model_path.artifacts / filename}')
        except Exception:
            logger.exception(f'Failed to save model to {self._model_path.artifacts / filename}')
            raise

    def _load_model(self, artifact_name: str) -> SkStepshifterModel:
        """Resolve an artifact by name, or the latest one for the run type,
        and load it, recording its timestamp in the configs.

        Args:
            artifact_name (str): Artifact to load; the latest one for the
                run type when empty.

        Returns:
            SkStepshifterModel: The loaded model.

        Raises:
            FileNotFoundError: If the artifact does not exist.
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
            with open(path_artifact, 'rb') as f:
                return pickle.load(f)
        except FileNotFoundError:
            logger.exception(f'Model artifact not found at {path_artifact}')
            raise

    def _train_model_artifact(self) -> SkStepshifterModel:
        """Validate the config, train the model, and save it unless a sweep is running.

        Returns:
            SkStepshifterModel: The fitted model.

        Raises:
            ConfigContractError: If the config violates the package's
                contract.
        """

        validate_config(self.config)

        self._resolve_parameters()

        partitioner_dict = self._data_loader.partition_dict
        stepshift_model = self._get_model(partitioner_dict)

        # load the data
        da = self._load_da()

        # Only pass data up to the end of the training window to fit
        train_end = partitioner_dict['train'][1]
        stepshift_model.fit(da.sel(month_id=slice(None, train_end)))

        if not self.configs['sweep']:
            # TODO: artifacts no longer carry their input data, so they are only
            # meaningful together with the frame cache. Revisit tying an artifact to
            # the cache's provenance record, and how that relates to artifact naming
            # (generate_model_file_name).
            self._save_model(stepshift_model)
        return stepshift_model

    def _evaluate_model_artifact(
        self, eval_type: str, artifact_name: str
    ) -> dict[str, list[PredictionFrame]]:
        """Load a saved model and generate evaluation predictions.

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
        stepshift_model = self._load_model(artifact_name)
        da = self._load_da()
        predictions = stepshift_model.predict(da, self.configs['run_type'], eval_type)
        return self._prediction_frames(predictions)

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
        stepshift_model = self._load_model(artifact_name)
        da = self._load_da()
        predictions = stepshift_model.predict(da, self.configs['run_type'])
        return self._prediction_frames(predictions)

    def _evaluate_sweep(self, eval_type: str, model: Any) -> dict[str, list[PredictionFrame]]:
        """Generate evaluation predictions from a model trained in a sweep run."""
        da = self._load_da()
        run_type = self.configs['run_type']
        predictions = model.predict(da, run_type, eval_type)
        return self._prediction_frames(predictions)
