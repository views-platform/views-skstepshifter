# Estimator Catalog

An overview of the algorithms available in this package, It includes its config key(s), a brief
description of the principle behind it, and links to its API documentation, the relevant citation,
and any special requirements.

---

## Random Forest

**Config names:** `RandomForestRegressor` (point), `RandomForestClassifier` (classifier)

A random forest averages many decision trees, each trained on a bootstrap sample of the
training rows. At every split, a tree considers only a random subset of the features.
Bootstrapping and feature subsampling make the trees differ from one another, so averaging
them reduces variance, which is the main weakness of a single deep tree. The regressor
returns the trees' average prediction. The classifier returns the share of trees voting
for each class, which the hurdle models use as the event probability.

- API docs: [`RandomForestRegressor`](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html),
  [`RandomForestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html)
- Reference: Breiman (2001), *Random Forests*, Machine Learning 45.
  [doi:10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324)

---

## XGBoost

**Config names:** `XGBRegressor` (point), `XGBClassifier` (classifier)

XGBoost is a gradient-boosted tree ensemble. Trees are added one after another, and each
new tree is fitted to correct the errors of the current ensemble. It does this by following
the gradient of the loss with respect to the current predictions. XGBoost uses both first-
and second-order gradients, and its objective penalises tree complexity and leaf weights.
Combined with shrinkage (the learning rate), this keeps the ensemble from overfitting. The
classifier boosts the log-odds and returns probabilities.

- API docs: [`XGBRegressor`, `XGBClassifier`](https://xgboost.readthedocs.io/en/stable/python/python_api.html)
- Reference: Chen & Guestrin (2016), *XGBoost: A Scalable Tree Boosting System*, KDD.
  [arXiv:1603.02754](https://arxiv.org/abs/1603.02754)

---

## LightGBM

**Config names:** `LGBMRegressor` (point), `LGBMClassifier` (classifier)

LightGBM is gradient boosting built for speed on large tables. It bins feature values into
histograms, so finding the best split is cheap. It grows trees leaf-wise, always splitting
the leaf that most reduces the loss, rather than one full level at a time. This reaches a
given accuracy with fewer splits, but trees need a depth or leaf limit to avoid
overfitting. The principle is otherwise the same as XGBoost: trees added in sequence, each
correcting the errors of the current ensemble.

- API docs: [`LGBMRegressor`](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMRegressor.html),
  [`LGBMClassifier`](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMClassifier.html)
- Reference: Ke et al. (2017), *LightGBM: A Highly Efficient Gradient Boosting Decision
  Tree*, NeurIPS.

---

## Quantile Regression Forest

**Config names:** `RandomForestQuantileRegressor` (distributional)

A quantile regression forest is grown like a random forest, but each leaf keeps all of its
training targets instead of only their mean. To predict for a new row, every training
observation is weighted by how often it shares a leaf with that row across the trees. The
weighted training targets then form an estimate of the row's full conditional
distribution, and any quantile can be read off it. The package takes an evenly spaced grid
of quantiles as the predictive draws.

- API docs: [quantile-forest](https://zillow.github.io/quantile-forest/)
- Reference: Meinshausen (2006), *Quantile Regression Forests*, JMLR 7.
  [jmlr.org/papers/v7/meinshausen06a](https://jmlr.org/papers/v7/meinshausen06a.html)

---

## NGBoost

**Config names:** `NGBoostRegressor` (distributional)

NGBoost (natural gradient boosting) predicts the parameters of a chosen probability
distribution for each row, for example the location and scale of a log-normal. Its
boosting stages fit base learners to the *natural* gradient of a proper scoring rule (CRPS
or the log score) with respect to those parameters. The natural gradient accounts for the
geometry of the distribution family, which keeps learning stable across parameters on
different scales. The result is a full parametric predictive distribution per row, and
draws are sampled from it. The package wraps it as `NGBRegressorWrapper`, so the base
tree's settings can be tuned like the other hyperparameters.

- API docs: [NGBoost](https://stanfordmlgroup.github.io/ngboost/)
- Reference: Duan et al. (2020), *NGBoost: Natural Gradient Boosting for Probabilistic
  Prediction*, ICML. [arXiv:1910.03225](https://arxiv.org/abs/1910.03225)

---

## Distributional Random Forest

**Config names:** `DistributionalRandomForestRegressor` (distributional, requires R)

A distributional random forest changes how the trees split. A quantile regression forest
grows ordinary trees that split to separate child nodes by their mean. A distributional
random forest instead splits to make the *whole distribution* of the target differ as much
as possible between child nodes. It measures that difference with a kernel distance (MMD,
approximated with random Fourier features). Prediction then works like the quantile
regression forest: leaf co-membership weights the training targets, and the weighted
targets form the conditional distribution. Draws are sampled from those weights. The
package calls the R `drf` implementation through `rpy2`.

- API docs: [`drf` on CRAN](https://cran.r-project.org/package=drf),
  [lorismichel/drf](https://github.com/lorismichel/drf)
- Reference: Ćevid, Michel, Näf, Bühlmann & Meinshausen (2022), *Distributional Random
  Forests: Heterogeneity Adjustment and Multivariate Distributional Regression*, JMLR 23.
  [jmlr.org/papers/v23/21-0585](https://jmlr.org/papers/v23/21-0585.html)

---

## TabICL

**Config names:** `TabICLRegressor` (point), `TabICLQuantileRegressor` (distributional),
`TabICLClassifier` (classifier)

TabICL is a tabular foundation model: a transformer pretrained on a very large number of
synthetic tabular datasets. It learns no parameters from the user's data. At prediction
time it reads the training rows as context and predicts the new rows in a single forward
pass, which is called in-context learning. Its pretraining is what lets it infer the
relationship between features and target from the context. The regressor can output a
mean, which `TabICLRegressor` uses, or quantiles, which `TabICLQuantileRegressor` takes
as an evenly spaced grid. The classifier outputs class probabilities.

- API docs: [soda-inria/tabicl](https://github.com/soda-inria/tabicl)
- Reference: Qu et al. (2025), *TabICL: A Tabular Foundation Model for In-Context Learning
  on Large Data*.

---

## TabPFN

**Config names:** `TabPFNRegressor` (point), `TabPFNQuantileRegressor` (distributional),
`TabPFNClassifier` (classifier)

TabPFN is a tabular foundation model like TabICL: a transformer pretrained on synthetic
tabular datasets that reads the training rows as context and predicts the new rows by
in-context learning. The package uses the TabPFN-3.5 checkpoint, which the pinned `tabpfn`
release loads by default. The regressor predicts a distribution over the target. `TabPFNRegressor`
uses its mean, and `TabPFNQuantileRegressor` takes its quantiles as an evenly spaced grid.
The classifier outputs class probabilities.

**Requirements:**

- The `tabpfn` extra: `pip install "views-skstepshifter[tabpfn]"`.
- The model weights are licensed for non-commercial use only. The first download needs a
  [Prior Labs](https://ux.priorlabs.ai) account with the license accepted. On a machine
  without a browser, set `TABPFN_TOKEN` to a token from that account and
  `TABPFN_NO_BROWSER=1`. The weights are cached (`TABPFN_MODEL_CACHE_DIR` sets where), and
  TabPFN works offline afterwards.
- Saved model artifacts contain the weights, because a pickled TabPFN estimator includes
  its model. Each checkpoint is about 0.9 GB. The package sets
  `TABPFN_MODEL_CACHE_SIZE=2` unless it is already set, so all estimators of a run share
  one model per task and an artifact stores each checkpoint once: about 0.9 GB for one
  TabPFN stage, 1.8 GB for a hurdle with TabPFN in both stages, plus each estimator's
  preprocessed training data. Without the cache, every step's estimator would hold its
  own copy, in memory and in the artifact. Keep the value at 2 or more for hurdles: the
  classifier and regressor fits alternate, and a single cache entry makes them evict each
  other. An artifact carries the non-commercial weights, and one fitted on a GPU stores
  them as GPU tensors, so load it on a machine with a GPU.
- A GPU in practice: on CPU, TabPFN refuses more than 5,000 training rows. On GPU the
  checkpoint accepts up to 1,000,000 rows and 20,000 features.
- Don't set `TABPFN_MODEL_VERSION`: it replaces the checkpoint the pinned release loads.

**Zero-inflated preset:** `TabPFNRegressor` and `TabPFNQuantileRegressor` accept
`presets="zero_inflated"` in `parameters`. It models the zeros as a point mass of the
predicted distribution instead of the low tail: positive targets are log-transformed, zeros
sit below them, and predictions in that region decode to exactly 0. Its readout also drops
all predicted mass above the largest training target, so no forecast exceeds the training
maximum. That ceiling matters most with a limited `train_months`. The preset is meant for
single-stage models with `target_transform: identity`:

- With `log1p`, the preset takes the log of an already log-transformed target.
- In hurdles it has no zeros to model, because the regressor is fit on positive rows only;
  the classifier stage already plays that role.

The classifier has no such preset.

- API docs: [PriorLabs/TabPFN](https://github.com/PriorLabs/TabPFN)
- Reference: Jäger et al. (2026), *TabPFN-3.5: Technical Report*.
  [arXiv:2609.17895](https://arxiv.org/abs/2609.17895)
- Weights license: [Prior-Labs/tabpfn_3_5](https://huggingface.co/Prior-Labs/tabpfn_3_5/blob/main/LICENSE)

---

## Dummies

**Config names:** `DummyRegressor` (point), `DummyDistributionalRegressor`
(distributional), `DummyClassifier` (classifier)

The dummies ignore the features entirely and predict from the training targets alone.
They serve as baselines and for fast end-to-end debugging runs. `DummyRegressor` predicts
the training mean. `DummyClassifier` predicts the training share of positives for every
row. `DummyDistributionalRegressor` resamples its draws from the training targets.

- API docs: [`DummyRegressor`](https://scikit-learn.org/stable/modules/generated/sklearn.dummy.DummyRegressor.html),
  [`DummyClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.dummy.DummyClassifier.html)
  (used with `strategy="prior"`). `DummyDistributionalRegressor` is implemented in this
  package (`EmpiricalDummyRegressor` in `src/views_skstepshifter/infrastructure/dummies.py`).
