import logging
import pickle
from typing import Any

from views_frames import FrameMetadata, PredictionFrame
from views_pipeline_core.files.utils import generate_model_file_name, read_dataframe
from views_pipeline_core.managers.model import ForecastingModelManager, ModelPathManager

from views_skstepshifter.infrastructure.frames import prediction_frame_from_xarray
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

    def _train_model_artifact(self) -> SkStepshifterModel:
        """Validate the config, train the model, and save it unless a sweep is running.

        Returns:
            SkStepshifterModel: The fitted model.

        Raises:
            ConfigContractError: If the config violates the package's
                contract.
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
        """Generate evaluation predictions from a model trained in a sweep run."""
        run_type = self.configs['run_type']

        return self._prediction_frames(model.predict(run_type, eval_type))
