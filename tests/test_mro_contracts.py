"""The multiple-inheritance architecture contract for the
distributional hurdle.

``SkDistributionalHurdleModel`` inherits from the point hurdle and
the distributional single-stage; the base order is load-bearing
(reversed bases would silently resolve the *single-stage* fit and
predict). AGENTS.md requires the order to stay pinned by tests — one
structural assertion plus one behavioral test that fails under the
reversed order, rather than a per-method owner map that churns with
renames.
"""

import numpy as np
from views_skstepshifter.models.distributional_hurdle_model import SkDistributionalHurdleModel
from views_skstepshifter.models.distributional_model import SkDistributionalStepshifterModel
from views_skstepshifter.models.stepshifter_hurdle_model import SkStepshifterHurdleModel

from .conftest import TARGET, TRAIN, make_model, train_window


def test_base_order_is_load_bearing():
    """RED (architecture pin): the point hurdle precedes the
    distributional single-stage in the MRO — both define
    ``_fit_by_step``, so the order decides whether the hurdle gets the
    two-stage fit or silently inherits the single-stage one."""
    assert SkDistributionalHurdleModel.__mro__[1:3] == (
        SkStepshifterHurdleModel,
        SkDistributionalStepshifterModel,
    )


def test_distributional_hurdle_behaves_as_a_hurdle(da):
    """GREEN (behavioral MRO pin): the fitted per-step state is a
    (classifier, regressor) pair — the two-stage fit resolved through
    the point hurdle — while the classifier resolves through the
    hurdle catalog and the output carries a draws axis of integer
    draws clipped to zero: the combined behavior a reversed base order
    would silently destroy."""
    model = make_model('dist_hurdle')
    assert type(model) is SkDistributionalHurdleModel
    model.fit(train_window(da))
    per_step = model._models_by_target[TARGET]
    assert set(per_step) == {1, 3}
    for clf, reg in per_step.values():
        assert hasattr(clf, 'predict_proba')
        assert hasattr(reg, 'predict')
    forecast = model.predict(da, TRAIN[1])[TARGET]
    assert forecast.dims == ('month_id', 'country_id', 'draws')
    assert forecast.sizes['draws'] == 5
    values = forecast.values
    assert np.issubdtype(values.dtype, np.integer)
    assert (values >= 0).all()
