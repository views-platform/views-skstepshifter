import logging
import pickle
from typing import Any

from views_frames import FrameMetadata, PredictionFrame
from views_pipeline_core.files.utils import generate_model_file_name, read_dataframe
from views_pipeline_core.managers.model import ForecastingModelManager, ModelPathManager

from views_skdistributional.infrastructure.frames import prediction_frame_from_xarray
from views_skdistributional.infrastructure.validation import (
    DISTRIBUTIONAL_REGRESSORS,
    validate_config,
)
from views_skdistributional.models.distributional_hurdle_model import SkDistributionalHurdleModel
from views_skdistributional.models.distributional_model import SkDistributionalStepshifterModel
from views_skdistributional.models.stepshifter_hurdle_model import SkStepshifterHurdleModel
from views_skdistributional.models.stepshifter_model import SkStepshifterModel

logger = logging.getLogger(__name__)


class SkDistributionalManager(ForecastingModelManager):
    def __init__(
        self,
        model_path: ModelPathManager,
        wandb_notifications: bool = False,
        use_prediction_store: bool = False,
    ) -> None:
        super().__init__(model_path, wandb_notifications, use_prediction_store)
        if self.configs.get('prediction_format') != 'prediction_frame':
            raise ValueError(
                'views-skdistributional models emit prediction_frames only — set '
                'prediction_format="prediction_frame" (and skip_predictions_delivery) '
                'in config_meta.py; the DataFrame output convention was dropped.'
            )
        self._is_hurdle = self.configs['algorithm'] in {
            'SkStepshifterHurdleModel',
            'SkDistributionalHurdleModel',
        }
        reg_name = self.configs['model_reg'] if self._is_hurdle else self.configs['algorithm']
        self._is_distributional = reg_name in DISTRIBUTIONAL_REGRESSORS

    def _prediction_frames(self, predictions: dict) -> dict:
        """Convert the model's per-target output dict into the platform's
        PredictionFrame contract shape: a list of frames per target for
        evaluation (one per rolling-origin sequence), a single frame per
        target for forecasting.

        The manager's only role at this boundary is provenance — the
        FrameMetadata is stamped from the merged config, which the models
        never see. Sample-axis insertion, identifiers, and construction
        are the util's.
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
                    prediction_frame_from_xarray(da, level=level, metadata=metadata)
                    for da in arrays
                ]
                continue

            frames[target] = prediction_frame_from_xarray(
                arrays,
                level=level,
                metadata=metadata,
            )
        return frames

    def _resolve_parameters(self):
        """Resolve ``config["parameters"]`` into the variant's uniform shape.

        Run-type (single vs sweep) and variant (hurdle vs single-stage)
        both live here, never in the models: a model always receives a
        ``parameters`` dict matching its variant — flat kwargs for the
        single-stage variants, ``{"clf": ..., "reg": ...}`` for the
        hurdles — regardless of how the run delivered the values.

        Single runs carry the declared shape already (no-op). Sweeps
        flatten onto the config (W&B cannot nest dicts): hurdle points
        arrive as ``clf_*`` / ``reg_*``-prefixed keys, single-stage
        points as ``reg_*``-prefixed keys, and this rebuilds the nested
        or flat shape from the prefixes.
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

    def _get_model(self, partitioner_dict: dict):
        """
        Get the model based on the algorithm specified in the config

        Args:
            partitioner_dict: The dictionary of partitioners.

        Returns:
            The model object based on the algorithm specified in the config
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

    def _train_model_artifact(self):
        """
        Train the model and save it as an artifact if not a sweep.

        Returns:
            The trained model object
        """

        validate_config(self.config)

        path_artifacts = self._model_path.artifacts
        self._resolve_parameters()

        run_type = self.configs['run_type']
        df_source = read_dataframe(self._get_cached_data_path())

        partitioner_dict = self._data_loader.partition_dict
        stepshift_model = self._get_model(partitioner_dict)
        stepshift_model.fit(df_source)

        if not self.configs['sweep']:
            model_filename = generate_model_file_name(run_type, file_extension='.pkl')
            stepshift_model.save(path_artifacts / model_filename)
        return stepshift_model

    def _evaluate_model_artifact(
        self, eval_type: str, artifact_name: str
    ) -> dict[str, list[PredictionFrame]]:
        """
        Evaluate the model artifact based on the evaluation type and the artifact name.

        Args:
            eval_type: The evaluation type
            artifact_name: The name of the artifact to evaluate

        Returns:
            Per target, one PredictionFrame per rolling-origin sequence
            (the ADR-042 prediction_frame contract).
        """
        path_artifacts = self._model_path.artifacts
        run_type = self.configs['run_type']

        # if an artifact name is provided through the CLI, use it.
        # Otherwise, get the latest model artifact based on the run type
        if artifact_name:
            logger.info(f'Using (non-default) artifact: {artifact_name}')

            if not artifact_name.endswith('.pkl'):
                artifact_name += '.pkl'
            path_artifact = path_artifacts / artifact_name
        else:
            # use the latest model artifact based on the run type
            path_artifact = self._model_path.get_latest_model_artifact_path(run_type)
            logger.info(
                f'Using latest (default) run type ({run_type}) specific artifact {path_artifact.name}'
            )

        self.configs = {'timestamp': path_artifact.stem[-15:]}

        try:
            with open(path_artifact, 'rb') as f:
                stepshift_model: SkDistributionalStepshifterModel = pickle.load(f)
        except FileNotFoundError:
            logger.exception(f'Model artifact not found at {path_artifact}')
            raise

        return self._prediction_frames(stepshift_model.predict(run_type, eval_type))

    def _forecast_model_artifact(self, artifact_name: str) -> dict[str, PredictionFrame]:
        """
        Forecast using the model artifact.

        Args:
            artifact_name: The name of the artifact to use for forecasting

        Returns:
            One PredictionFrame per target over the full forecast horizon.
        """
        path_artifacts = self._model_path.artifacts
        run_type = self.configs['run_type']

        # if an artifact name is provided through the CLI, use it.
        # Otherwise, get the latest model artifact based on the run type
        if artifact_name:
            logger.info(f'Using (non-default) artifact: {artifact_name}')

            if not artifact_name.endswith('.pkl'):
                artifact_name += '.pkl'
            path_artifact = path_artifacts / artifact_name
        else:
            # use the latest model artifact based on the run type
            path_artifact = self._model_path.get_latest_model_artifact_path(run_type)
            logger.info(
                f'Using latest (default) run type ({run_type}) specific artifact {path_artifact.name}'
            )

        self.configs = {'timestamp': path_artifact.stem[-15:]}

        try:
            with open(path_artifact, 'rb') as f:
                stepshift_model = pickle.load(f)
        except FileNotFoundError:
            logger.exception(f'Model artifact not found at {path_artifact}')
            raise

        return self._prediction_frames(stepshift_model.predict(run_type))

    def _evaluate_sweep(self, eval_type: str, model: Any) -> dict[str, list[PredictionFrame]]:
        run_type = self.configs['run_type']

        return self._prediction_frames(model.predict(run_type, eval_type))
