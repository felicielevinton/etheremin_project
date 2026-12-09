"""Shared ridge algebra matches sklearn on ordinary, singular and tied searches."""

import unittest
from unittest.mock import patch
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from pseudopopulation_ridge_statistics import _ridge_cv_predict


class RidgeAlphaSearchTests(unittest.TestCase):
    def compare(self, x, y, test, alphas):
        cv = list(KFold(5, shuffle=True, random_state=12).split(x))
        with threadpool_limits(limits=1):
            reference = GridSearchCV(make_pipeline(StandardScaler(), Ridge(solver="cholesky")),
                {"ridge__alpha": list(alphas)}, cv=cv, scoring="neg_mean_absolute_error", n_jobs=1).fit(x, y)
            selected, predicted, errors = _ridge_cv_predict(x, y, test, cv, alphas)
        self.assertEqual(selected, reference.best_params_["ridge__alpha"])
        np.testing.assert_allclose(predicted, reference.predict(test), rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(errors, -reference.cv_results_["mean_test_score"], rtol=1e-9, atol=1e-10)

    def test_population_sized_dual_search_real_signal_and_random_labels(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(96, 823)) * np.geomspace(.01, 100, 823)
        test = rng.normal(size=(24, 823)) * np.geomspace(.01, 100, 823)
        signal = 8+x[:, 0]*100-x[:, 10]*20+rng.normal(size=96)*.2
        for y in [signal, rng.permutation(signal)]:
            self.compare(x, y, test, np.logspace(-3, 5, 9))

    def test_primal_search_rank_deficient_and_constant_neurons(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=(40, 4))
        test = rng.normal(size=(10, 4))
        x = np.column_stack([x, x[:, :2], np.ones(40), np.zeros(40)])
        test = np.column_stack([test, test[:, :2], np.ones(10), np.zeros(10)])
        y = 5+2*x[:, 0]+rng.normal(size=40)*.3
        self.compare(x, y, test, [100., .001, 1., 10.])
        self.compare(x, y, test, [1.])

    def test_tied_alphas_fall_back_to_original_order_and_selection(self):
        rng = np.random.default_rng(9)
        x, test, y = np.zeros((40, 8)), np.zeros((10, 8)), rng.normal(size=40)
        cv = list(KFold(5).split(x))
        with threadpool_limits(limits=1), \
             patch("pseudopopulation_ridge_statistics.GridSearchCV", wraps=GridSearchCV) as reference:
            selected, predicted, _ = _ridge_cv_predict(x, y, test, cv, [100., .001, 1.])
        reference.assert_called_once()
        self.assertEqual(selected, 100.)
        np.testing.assert_allclose(predicted, y.mean())

    def test_scaling_once_per_inner_training_fold_and_once_for_refit(self):
        rng = np.random.default_rng(7)
        x, test = rng.normal(size=(96, 30)), rng.normal(size=(24, 30))
        y = 3*x[:, 0]+rng.normal(size=96)
        cv = list(KFold(5).split(x))
        sizes = []
        fit = StandardScaler.fit
        def capture(scaler, values, y=None, **kwargs):
            sizes.append(len(values))
            return fit(scaler, values, y, **kwargs)
        with threadpool_limits(limits=1), patch.object(StandardScaler, "fit", capture):
            _ridge_cv_predict(x, y, test, cv, np.logspace(-3, 5, 9))
        self.assertEqual(sizes, [len(train) for train, _ in cv]+[96])


if __name__ == "__main__":
    unittest.main()
