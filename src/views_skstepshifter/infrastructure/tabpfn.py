"""Process settings for the TabPFN estimators."""

import os

MODEL_CACHE_SIZE = '2'


def share_tabpfn_models() -> None:
    """Make the TabPFN estimators of a run share one built model per task.

    TabPFN builds a separate copy of its weights, about 0.9 GB, for every
    estimator unless its built-model cache is on. The package fits one
    estimator per step and stage, so without the cache a 36-step hurdle holds
    72 copies in memory and pickles all of them into its artifact. Two cache
    entries cover a hurdle's classifier and regressor, whose fits alternate. A
    ``TABPFN_MODEL_CACHE_SIZE`` the user has already set is kept.
    """
    os.environ.setdefault('TABPFN_MODEL_CACHE_SIZE', MODEL_CACHE_SIZE)
