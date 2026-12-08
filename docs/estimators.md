# Estimator Catalog

An overview of the algorithms available in this package. For each, it gives the config key(s), a brief summary of the principle behind it, links to its API documentation, relevant references, and any special requirements.

---

## Random Forest

Random Forest is an ensemble method based on decision trees using bootstrap aggregation ("bagging"). Each individual tree is trained on a bootstrap sample of the training rows. At every split, a tree considers only a random subset of the features. Averaging across many trees that differ because of these random subsets generalizes better than a single decision tree, which tends to overfit its training data. Predictions are made by averaging the outcome of all trees: their predicted values for regression, their predicted class probabilities for classification.

**Config names:** `SkRandomForestRegressor` (point), `SkRandomForestClassifier` (classifier)

**API docs:** [`RandomForestRegressor`](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html),
 [`RandomForestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html)

**Reference:** Breiman (2001), *Random Forests*, Machine Learning 45, 5–32. https://doi.org/10.1023/A:1010933404324

---

## XGBoost

XGBoost is an implementation of gradient boosted decision trees. "Boosting" refers to an ensembling strategy combining multiple weak estimators sequentially, with each new estimator trained to correct the errors of the current ensemble. Gradient boosting does this by fitting each new tree to the gradient of the loss with respect to the current predictions. XGBoost fits its trees to a regularized objective, using first- and second-order gradients and penalising the number of leaves and the size of leaf weights. Predictions are made by calculating the sum of all individual corrections and a base value.

XGBoost's popularity stems from its ability to run training at scale with competitive performance: candidate splits come from a weighted quantile sketch instead of every possible value, missing and sparse values are handled natively by learning a default direction at each split, and a cache-aware column-block layout lets training run in parallel and on data larger than memory.

**Config names:** `SkXGBRegressor` (point), `SkXGBClassifier` (classifier)

**API docs:** [`XGBRegressor`, `XGBClassifier`](https://xgboost.readthedocs.io/en/stable/python/python_api.html)

**Reference:** Chen & Guestrin (2016), *XGBoost: A Scalable Tree Boosting System*, KDD '16: Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, 785–794. https://arxiv.org/abs/1603.02754

---

## LightGBM

LightGBM is an implementation of gradient boosted decision trees (see [XGBoost](#xgboost)). Like XGBoost, it fits each tree using first- and second-order gradients, finds splits on histograms of binned feature values, and makes predictions by calculating the sum of all individual corrections and a base value. Unlike XGBoost's default, it grows trees leaf-wise, always splitting the leaf that most reduces the loss rather than one full level at a time. This reaches a given accuracy with fewer splits, but trees need a depth or leaf limit to avoid overfitting.

LightGBM specifically introduced two techniques that cut the data each split has to scan, making training much faster at similar accuracy: gradient-based one-side sampling (GOSS) keeps the rows with large gradients, which the current ensemble fits worst, and samples among the rest; exclusive feature bundling (EFB) merges sparse features that are rarely non-zero at the same time.

**Config names:** `SkLGBMRegressor` (point), `SkLGBMClassifier` (classifier)

**API docs:** [`LGBMRegressor`](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMRegressor.html), [`LGBMClassifier`](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMClassifier.html)

**Reference:** Ke et al. (2017), *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*, Advances in Neural Information Processing Systems 30 (NIPS 2017), 3149–3157. https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html

---

## Quantile Regression Forest

A quantile regression forest is a generalization of the [Random Forest](#random-forest) approach designed to estimate the full conditional distribution of the response value. It achieves this by keeping the values of all observations in each leaf in a tree in contrast to Random Forest's mean value. For each prediction, its input data is passed down every tree. To form the predictive distribution, each training observation is weighted by its share of leaves in which the new data point ends, averaged over all trees. Quantiles can be read from this by sorting the observations by ascending target value and adding up their corresponding weights, picking the value at which the sum reaches the quantile's level.

**Config names:** `RandomForestQuantileRegressor` (distributional)

**API docs:** [quantile-forest](https://zillow.github.io/quantile-forest/)

**Reference:** Meinshausen (2006), *Quantile Regression Forests*, Journal of Machine Learning Research 7(35), 983–999. https://jmlr.org/papers/v7/meinshausen06a.html

---

## NGBoost

NGBoost (natural gradient boosting) adapts gradient boosting (see [XGBoost](#xgboost)) to probabilistic regression. Instead of a single value, it estimates full probability distributions for each data point by treating the parameters of a chosen distribution family as targets for a multiparameter boosting algorithm. In NGBoost, optimization of the scorer follows the natural instead of the ordinary gradient. Given that "distance" in distribution parameters does not corresponde appropriately to "distance" in the resulting distributions, same sized ordinary gradient steps can change the predicted distribution very differently, which makes learning unstable. In contrast, the natural gradient measures each step by how much it changes the distribution itself, independent of how its parameters are expressed. NGBoost can be used with any base learner, any family of distributions with continuous parameters, and any proper scoring rule. Following the principles of other boosting algorithms, the parameters of the predicted distributions reflect the sum of all stages' parameter updates and a starting value.

**Config names:** `NGBoostRegressor` (distributional)

**API docs:** [NGBoost](https://stanfordmlgroup.github.io/ngboost/). Custom wrapper enabling tuning of the underlying base estimator and implementing `predict_quantiles()`: `views_skstepshifter.distributional.ngboost.NGBRegressorWrapper`.

**Reference:** Duan et al. (2020), *NGBoost: Natural Gradient Boosting for Probabilistic Prediction*, Proceedings of the 37th International Conference on Machine Learning, PMLR 119, 2690–2700. https://proceedings.mlr.press/v119/duan20a.html

---

## Distributional Random Forest

A distributional random forest is a variation on the [Random Forest](#random-forest) approach. It is adapted to distributional predictions by introducing a new splitting criterion. Standard random forests choose the split that best separates the mean of the target value between the two child nodes, so the trees only follow changes in the mean. A distributional random forest instead chooses the split that makes the distribution of the target value differ most between the child nodes, so the trees also follow changes in spread or shape. It does so via an approximation for the maximum mean discrepancy (MMD), a measure for distance between distributions. Each tree in a distributional random forest is grown on a subsample drawn without replacement instead of Random Forest's bootstrap sample. Predictions are formed as in a [quantile regression forest](#quantile-regression-forest), by weighting the training observations that share end leaves with a new data point. The weighted observations can theoretically estimate any property of the conditional distribution. Because the MMD can compare distributions of several target values at once, the method also works for multivariate targets.

**Config names:** `DistributionalRandomForestRegressor` (distributional)

**Requirements:** A working R installation with the `drf` package, which the package calls through `rpy2`.

**API docs:** [drf on CRAN](https://cran.r-project.org/package=drf). Custom Python wrapper: `views_skstepshifter.distributional.drf.DistributionalRandomForestRegressor`, adapted from [lorismichel/drf](https://github.com/lorismichel/drf).

**Reference:** Ćevid et al. (2022), *Distributional Random Forests: Heterogeneity Adjustment and Multivariate Distributional Regression*, Journal of Machine Learning Research 23, 1–79. https://jmlr.org/papers/v23/21-0585.html

---

## TabPFN

TabPFN-3.5 is a tabular foundation model. Tabular foundation models are based on the idea of Prior-Data Fitted Networks (PFNs), a Bayesian inference approach using deep learning architectures. PFNs use in-context learning: Given a labelled dataset $D$ and a query $x$, the network outputs an approximation of the posterior predictive distribution (PPD) of the query's target ($y$) in a single forward pass. The prior is a distribution over data-generating processes (tasks, $t$), in practice represented through a space of possible input datasets. Training the model repeats sampling a dataset/task from the prior, splitting the sample into an input dataset and masked queries, predicting the masked targets, and updating the weights based on a proper scoring rule. Minimizing the score optimizes for the approximation of the PPD under the prior, which is the integral across all tasks over the probability of the query's target given each task, times the probability of each task given the input dataset: $p(y \mid x, D) = \int_{t} p(y \mid x, t)\, p(t \mid D)$. PFNs are generally implemented using transformer-based architectures.

TabPFN's approach builds the basis for many other tabular foundation models. Its main contribution is a prior in the shape of a generator for randomly constructed structural causal models from which training datasets are drawn. TabPFN also extends the original PFN implementation by not only using cross-row attention, but alternating this with row-wise attention over each individual cell in a row, explicitly targeting the characteristics of tabular data. Since initial implementations were prohibitively expensive for large tables, later versions of TabPFN adopted the row-wise embedding approach of [TabICL](#tabicl). TabPFN predictions represent an ensemble of predictions for several permutations of the input table. For regression, the network outputs a binned probability distribution across many value ranges of the target. `TabPFNRegressor` uses its mean, and `TabPFNQuantileRegressor` reads its quantiles at evenly spaced levels. The classifier outputs class probabilities. The current TabPFN version is trained on classification and regression jointly. While the weights and architecture are public, TabPFN does not publish its synthetic data generator.

**Config names:** `TabPFNRegressor` (point), `TabPFNQuantileRegressor` (distributional),
`TabPFNClassifier` (classifier)

**Requirements:**

- The `tabpfn` extra: `pip install "views-skstepshifter[tabpfn]"`. The current TabPFN v3.5 model is pinned through the pinned tabpfn dependency.
- The model weights are [licensed for non-commercial use only](https://huggingface.co/Prior-Labs/tabpfn_3_5/blob/main/LICENSE). The first download needs a [Prior Labs](https://ux.priorlabs.ai) account with the license accepted. The weights are cached (`TABPFN_MODEL_CACHE_DIR` can be used to change where), and TabPFN works offline afterwards.
- GPU required for reasonable inference time. VRAM is a limiting factor.
- TabPFN constrains the training data up to 1,000,000 rows and 20,000 features by default (5,000 on CPU).

**API docs:** [PriorLabs/TabPFN](https://docs.priorlabs.ai/overview)

**References:**
- Müller et al. (2022), *Transformers Can Do Bayesian Inference*, ICLR 2022. https://arxiv.org/abs/2112.10510
- Hollmann et al. (2025), *Accurate predictions on small data with a tabular foundation model*, Nature 637, 319–326. https://doi.org/10.1038/s41586-024-08328-6
- Jäger et al. (2026), *TabPFN-3.5: Technical Report*. https://arxiv.org/abs/2609.17895

---

## TabICL

TabICLv2 is a PFN-based tabular foundation model like [TabPFN](#tabpfn). To make the application of tabular foundation models to larger datasets feasible, TabICL introduced a two-stage column-then-row attention mechanism: It first compresses every row into a fixed-size row embedding and applies cross-row attention only to these embeddings instead of TabPFN's original alternating cross-row attention with row-wise attention over each individual cell. In addition to various improvements to the architecture and the training process, TabICL also made meaningful updates to the synthetic data generation process, improving training dataset diversity. Like TabPFN, TabICL predictions represent an ensemble of predictions for several versions of the input table with different feature permutations and normalizations. For regression, the network outputs 999 evenly spaced quantiles of the target's distribution. `TabICLRegressor` uses the mean of its predicted quantiles, and `TabICLQuantileRegressor` reads its quantiles at evenly spaced levels. The classifier outputs class probabilities. Classification and regression use separate models. TabICL is fully open-source, including the synthetic data generation.

**Config names:** `TabICLRegressor` (point), `TabICLQuantileRegressor` (distributional),
`TabICLClassifier` (classifier)

**Requirements:**
- GPU required for reasonable inference time. VRAM is a limiting factor (memory can also be offloaded to disk, at the cost of inference speed).

**API docs:** [TabICL](https://tabicl.readthedocs.io/)

**References:**
- Qu et al. (2025), *TabICL: A Tabular Foundation Model for In-Context Learning on Large Data*, ICML 2025. https://arxiv.org/abs/2502.05564
- Qu et al. (2026), *TabICLv2: A Better, Faster, Scalable, and Open Tabular Foundation Model*, ICML 2026. https://arxiv.org/abs/2602.11139


---

## Dummies

Dummy "models" are intended for package logic debugging and testing purposes. They implement very simple heuristics based on the target alone, designed for short runtimes. `DummyRegressor` predicts the training mean. `DummyDistributionalRegressor` resamples its draws from the training targets.`DummyClassifier` predicts the training share of positives for every row. 

**Config names:** `DummyRegressor` (point), `DummyDistributionalRegressor`
(distributional), `DummyClassifier` (classifier)

**API docs:** [`DummyRegressor`](https://scikit-learn.org/stable/modules/generated/sklearn.dummy.DummyRegressor.html), 
[`DummyClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.dummy.DummyClassifier.html) (used with `strategy="prior"`). 
Custom distributional dummy: `views_skstepshifter.infrastructure.dummies.EmpiricalDummyRegressor`.
