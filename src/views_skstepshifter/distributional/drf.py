"""Scikit-learn compatible wrapper for the R implementation of distributional random forests.

Adapted from the authors' Python wrapper (https://github.com/lorismichel/drf).
The R package is called through rpy2. Importing this module installs the
R ``drf`` package from CRAN if it is missing.
"""

import logging
import warnings
from collections.abc import Callable

import numpy as np
import pandas as pd
import rpy2.robjects as ro
from rpy2.rinterface_lib.callbacks import logger as rpy2_logger
from rpy2.robjects import numpy2ri, packages, pandas2ri
from rpy2.robjects.conversion import localconverter
from rpy2.robjects.vectors import StrVector
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted, validate_data

# suppress R warnings
rpy2_logger.setLevel(logging.ERROR)

# Combined converter used in the localconverter contexts below: pandas
# DataFrames and numpy arrays on the way to R, R matrices back to numpy
# arrays on the way out (predict relies on base.as_matrix returning
# ndarrays through the context).
_CONVERTER = ro.default_converter + numpy2ri.converter + pandas2ri.converter

# try-except to run the install only if the import fails
try:
    base_r_package = packages.importr('base')
    drf_r_package = packages.importr('drf')
except Exception:  # noqa: BLE001 — deliberate: any import failure routes into the CRAN installer below
    # had to add the package installation here based on the rpy2 documentation
    # this should hopefully only install if not already installed - base r installs a whole boatload of stuff
    utils = packages.importr('utils')
    # select a mirror for R packages
    utils.chooseCRANmirror(ind=1)
    packnames = ('base', 'drf')

    # Selectively install what needs to be installed.
    names_to_install = [x for x in packnames if not packages.isinstalled(x)]
    if len(names_to_install) > 0:
        utils.install_packages(StrVector(names_to_install))

    base_r_package = packages.importr('base')
    drf_r_package = packages.importr('drf')


def w_cov(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    """Compute the weighted covariance of ``x`` and ``y``."""
    mx = np.average(x, weights=w)
    my = np.average(y, weights=w)
    return np.average((x - mx) * (y - my), weights=w)


def w_quantile(
    values: np.ndarray,
    quantiles: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> np.ndarray:
    """Compute quantiles of a weighted set of values.

    Each quantile is the smallest value whose cumulative weight reaches the
    level: the quantile function of the weighted distribution, as the DRF
    and QRF papers define it. It does not interpolate, so it only returns
    values with positive weight, and neither zero-weight values nor the
    order of tied values affect it.

    Args:
        values (np.ndarray): Data values.
        quantiles (np.ndarray): Quantile levels in [0, 1].
        sample_weight (np.ndarray | None): Non-negative weight per value;
            equal weights when omitted.

    Returns:
        np.ndarray: The value at each requested quantile level.

    Raises:
        ValueError: If a level is outside [0, 1] or no value has a positive
            weight.
    """
    values = np.array(values)
    levels = np.array(quantiles)
    if sample_weight is None:
        weights = np.ones(len(values)) 
    else:
        weights = np.array(sample_weight)
    assert np.all(levels >= 0) and np.all(levels <= 1), 'quantiles should be in [0, 1]'

    positive = weights > 0
    if not positive.any():
        raise ValueError('at least one value needs a positive weight')
    values, weights = values[positive], weights[positive]

    sorter = np.argsort(values, kind='stable')
    cumulative = np.cumsum(weights[sorter]) / weights.sum()
    positions = np.searchsorted(cumulative, levels, side='left')
    # rounding can leave the last cumulative weight just below 1
    return values[sorter][np.minimum(positions, len(values) - 1)]


class DistributionalRandomForestRegressor(BaseEstimator):
    """Scikit-learn compatible wrapper for the R distributional random forest (Ćevid et al., 2022).

    The forest assigns each training observation a weight that reflects
    how similar it is to a new row. Predictions are statistics of the
    weighted training targets, such as the mean, quantiles or a weighted
    sample. The parameters match the arguments of the R function, which
    are described in the R documentation
    (https://cran.r-project.org/web/packages/drf/drf.pdf).
    ``random_state`` is passed to R as ``seed``, seeds R's own generator
    before the fit, and seeds sampling.

    Methods:
        fit: Fit the distributional random forest.
        predict: Predict conditional statistics of the target for new rows.
        info: Print the R summary of the fitted forest.
        variable_importance: Return the forest's variable importance,
            computing it if needed.
        _more_tags: Declare multi-output support to scikit-learn.
    """

    # not using the RegressorMixin since the Multioutput functionality and the different output
    # types of calling predict make it hard to define a universal score function
    _estimator_type = 'regressor'

    # added all parameters from R package here individually, so we can hyperparameter tune in sklearn
    def __init__(
        self,
        num_trees=500,
        splitting_rule='FourierMMD',
        num_features=10,
        bandwidth=None,
        response_scaling=False,
        node_scaling=False,
        sample_weights=None,
        sample_fraction=0.5,
        mtry=None,
        min_node_size=15,
        honesty=False,
        honesty_fraction=0.5,
        honesty_prune_leaves=None,
        alpha=0.05,
        imbalance_penalty=0,
        compute_oob_predictions=False,
        num_threads=None,
        compute_variable_importance=False,
        # this is called "seed" in the R function and replaced during fit
        random_state=None,
    ):
        if num_trees < 30:
            raise ValueError(
                'num_trees must be at least 30 for the estimator to be able to run fit. '
                'with fewer trees, drf\'s default ci.group.size (num_trees / 30) '
                'is 0 and R crashes the process.'
            )
        self.num_trees = num_trees
        self.splitting_rule = splitting_rule
        self.num_features = num_features
        self.bandwidth = bandwidth
        self.response_scaling = response_scaling
        self.node_scaling = node_scaling
        self.sample_weights = sample_weights
        self.sample_fraction = sample_fraction
        self.mtry = mtry
        self.min_node_size = min_node_size
        self.honesty = honesty
        self.honesty_fraction = honesty_fraction
        self.honesty_prune_leaves = honesty_prune_leaves
        self.alpha = alpha
        self.imbalance_penalty = imbalance_penalty
        self.compute_oob_predictions = compute_oob_predictions
        self.num_threads = num_threads
        self.compute_variable_importance = compute_variable_importance
        self.random_state = (
            random_state  # replacing "seed" with "random_state" here to be sklearn compatible
        )

    def _more_tags(self) -> dict:
        """Declare multi-output support to scikit-learn."""
        return {'multioutput': True, 'requires_y': True}

    def fit(self, X, y) -> 'DistributionalRandomForestRegressor':
        """Fit the distributional random forest.

        Args:
            X (array-like): Training features.
            y (array-like): One or more training targets.

        Returns:
            DistributionalRandomForestRegressor: The fitted estimator.
        """
        # checks
        X, y = validate_data(self, X, y, multi_output=True)
        if len(y.shape) == 1:  # save target dims as attribut
            self.y_dims_ = 1
        else:
            self.y_dims_ = y.shape[1]

        self.X_ = X
        self.y_ = y

        # use the get_params() functionality so we can easily pass them on (replace "random_state" with "seed" for R)
        params_r = {
            'seed' if key == 'random_state' else key: value
            for key, value in super().get_params().items()
            if value is not None
        }

        # I don't quite get why but this apparently needs to be a dataframe
        # before conversion to R for the drf to work
        with localconverter(_CONVERTER):
            X_r = ro.conversion.py2rpy(pd.DataFrame(X))
            y_r = ro.conversion.py2rpy(pd.DataFrame(y))
        # Capture the fitted forest through the BARE default converter.
        # numpy2ri's rpy2py would deep-convert the whole forest list into a
        # Python NamedList of numpy arrays (hundreds of thousands of small
        # arrays), which predict() then converts back to R element by
        # element on every call — massively expensive. Keeping the object a
        # thin R-side reference makes the pass-through conversion-free.
        with ro.default_converter.context():
            # drf's seed only reaches the forest itself. Above 5,000 rows, the default bandwidth
            # (median heuristic) comes from a subsample drawn with R's own generator, seeded here.
            if self.random_state is not None:
                ro.r['set.seed'](int(self.random_state))
            self.r_fit_object = drf_r_package.drf(X_r, y_r, **params_r)
        self.is_fitted_ = True
        return self

    def info(self) -> None:
        """Print the R summary of the fitted forest."""
        with ro.default_converter.context():
            drf_r_package.print_drf(self.r_fit_object)

    def variable_importance(self):
        """Return the forest's variable importance, computing it if needed."""
        with ro.default_converter.context():
            ro.r('sink("/dev/null")')
        with localconverter(_CONVERTER):
            stored = None
            for name, value in self.r_fit_object.items():
                if name == 'variable_importance':
                    stored = value
                    break
            if stored is None:
                ret = drf_r_package.variableImportance(self.r_fit_object)
            else:
                ret = stored
        with ro.default_converter.context():
            ro.r('sink()')
        return ret

    def predict(
        self,
        X,
        functional: str | list[str] = 'weights',
        transformation: Callable | None = None,
        **predict_kwargs,
    ):
        """Predict conditional statistics of the target for new rows.

        All statistics are computed from the forest's weights over the
        training targets. By default the weights themselves are returned,
        as in the R implementation.

        Args:
            X (array-like): Rows to predict.
            functional (str | list[str]): One or more of ``"weights"``,
                ``"mean"``, ``"sd"``, ``"cov"``, ``"cor"``, ``"quantile"`` and
                ``"sample"``.
            transformation (Callable | None): Function applied to the training
                targets before the functionals are computed; not fully tested.
            **predict_kwargs: ``quantiles`` (list of levels) for
                ``"quantile"``, ``n_samples`` (int) for ``"sample"``.

        Returns:
            np.ndarray | dict[str, np.ndarray]: One array for a single
            functional, otherwise a dict mapping each functional to its array.
        """

        def get_weights(weights, y, **kwargs):
            """Return the forest weights, shape (len(X), len(y_train))."""
            return weights

        def get_mean(weights, y, **kwargs):
            """Return the weighted mean of the training targets, shape (len(X), y dims)."""
            mean = np.zeros((X.shape[0], y.shape[1]))
            y = pd.DataFrame(y)

            for i in range(X.shape[0]):
                mean[i, :] = y.multiply(weights[i, :], axis=0).sum().to_numpy()
            return mean

        def get_sd(weights, y, **kwargs):
            """Return the weighted standard deviation, shape (len(X), y dims)."""
            sd = np.zeros((X.shape[0], y.shape[1]))

            for i in range(X.shape[0]):
                for j in range(y.shape[1]):
                    sd[i, j] = w_cov(y[:, j], y[:, j], weights[i, :]) ** 0.5
            return sd

        def get_cov(weights, y, **kwargs):
            """Return the weighted covariance matrix, shape (len(X), y dims, y dims)."""
            cov = np.zeros((X.shape[0], y.shape[1], y.shape[1]))

            for i in range(X.shape[0]):
                for j in range(y.shape[1]):
                    for k in range(y.shape[1]):
                        cov[i, j, k] = w_cov(y[:, j], y[:, k], weights[i, :])
            return cov

        def get_cor(weights, y, **kwargs):
            """Return the weighted correlation matrix, shape (len(X), y dims, y dims)."""
            cor = np.zeros((X.shape[0], y.shape[1], y.shape[1]))

            for i in range(X.shape[0]):
                for j in range(y.shape[1]):
                    for k in range(y.shape[1]):
                        cov = w_cov(y[:, j], y[:, k], weights[i, :])
                        sd1 = w_cov(y[:, j], y[:, j], weights[i, :]) ** 0.5
                        sd2 = w_cov(y[:, k], y[:, k], weights[i, :]) ** 0.5
                        cor[i, j, k] = cov / (sd1 * sd2)

            return cor

        def get_quantile(weights, y, **kwargs):
            """Return weighted quantiles, shape (len(X), y dims, len(quantiles))."""
            if 'quantiles' in kwargs:
                quantile_list = kwargs['quantiles']
                assert type(quantile_list) is not str
            else:
                warnings.warn(
                    'Quantiles not specified, using default quantiles [0.1, 0.5, 0.9]. '
                    + 'To change this, specify quantiles via argument "quantiles" as array-like '
                    + 'in your call of drf.predict().',
                    Warning,
                )
                quantile_list = [0.1, 0.5, 0.9]
            quantile = np.zeros((X.shape[0], y.shape[1], len(quantile_list)))

            for i in range(X.shape[0]):
                for j in range(y.shape[1]):
                    quantile[i, j, :] = w_quantile(
                        y[:, j], quantile_list, sample_weight=weights[i, :]
                    )

            return quantile

        def get_sample(weights, y, **kwargs):
            """Return training targets sampled by weight, shape (len(X), y dims, n_samples).

            Each call creates a new generator from ``random_state``.
            """
            if 'n_samples' in kwargs:
                n = kwargs['n_samples']
                if type(n) is not int:
                    try:
                        n = int(n)
                    except ValueError:
                        raise ValueError(
                            'n_samples needs to be of type int or coercible into type int'
                        )
            else:
                warnings.warn(
                    'No sample size specified, using default sample size n=100. To change this, specify '
                    + 'sample size via argument "n_samples" in your call of drf.predict().',
                    UserWarning,
                )
                n = 100
            # modified from source for speed reasons, but quite confident its the same
            sample = np.zeros((X.shape[0], y.shape[1], n))
            # seeded from the estimator's random_state (pinned from the config's
            # rng_seed by the models), fresh per call.
            rng = np.random.default_rng(self.random_state)
            idx_array = np.array(range(y.shape[0]))
            for i in range(X.shape[0]):
                p = weights[i, :]
                ids = rng.choice(idx_array, n, p=p)
                sample[i, :, :] = y[ids, :].T

            return sample

        # checks
        X = validate_data(self, X, reset=False)
        check_is_fitted(self, 'is_fitted_')
        X = pd.DataFrame(X)
        with localconverter(_CONVERTER):
            X_r = ro.conversion.py2rpy(X)
            r_output = drf_r_package.predict_drf(self.r_fit_object, X_r)
            weights = base_r_package.as_matrix(r_output[0])
            y_train = base_r_package.as_matrix(r_output[1])

        if transformation is not None:
            y_train = pd.DataFrame(y_train)
            y_train = y_train.apply(transformation).apply(pd.Series)
            y_train = y_train.values

        available_functionals = {
            'weights': get_weights,
            'mean': get_mean,
            'sd': get_sd,
            'cov': get_cov,
            'cor': get_cor,
            'quantile': get_quantile,
            'sample': get_sample,
        }

        if type(functional) is str:
            return available_functionals[functional](weights, y_train, **predict_kwargs)
        else:
            return_dict = dict.fromkeys(functional)
            for f in functional:
                return_dict[f] = available_functionals[f](weights, y_train, **predict_kwargs)
            return return_dict
