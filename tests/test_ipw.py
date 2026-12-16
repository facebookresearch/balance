# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.


from __future__ import (
    absolute_import,
    annotations,
    division,
    print_function,
    unicode_literals,
)

import unittest
import warnings
from typing import Any
from unittest import mock

import balance.testutil
import numpy as np
import pandas as pd
import pytest
from balance import BalanceFrame, SampleFrame, util as balance_util
from balance.sample_class import Sample
from balance.testutil import _SKLEARN_1_4_AVAILABLE
from balance.weighting_methods import ipw as balance_ipw
from balance.weighting_methods.ipw import ipw
from scipy.sparse import csc_matrix, csr_matrix, issparse
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier


def _double_ipw_input_x(frame: pd.DataFrame) -> pd.Series:
    return frame["x"] * 2


class TestIPW(
    balance.testutil.BalanceTestCase,
):
    """Test suite for Inverse Propensity Weighting (IPW) functionality."""

    def test_custom_model_uses_local_rng_and_preserves_caller_state(self) -> None:
        sample = pd.DataFrame({"x": np.arange(8, dtype=float)})
        target = sample.assign(x=sample["x"] + 2)
        weights = pd.Series(np.ones(len(sample)))
        model = RandomForestClassifier(n_estimators=10, min_samples_leaf=2)
        previous_state = np.random.get_state()
        try:
            results = []
            for seed in (5, 22):
                np.random.seed(seed)
                result = balance_ipw.ipw(
                    sample, weights, target, weights, transformations=None, model=model
                )
                results.append(result["weight"])
                np.testing.assert_array_equal(
                    np.random.random_sample(4),
                    np.random.RandomState(seed).random_sample(4),
                )
        finally:
            np.random.set_state(previous_state)

        pd.testing.assert_series_equal(*results)
        self.assertIsNone(model.random_state)

    def test_ipw_transfer_reapplies_transforms_to_the_fitted_input_columns(
        self,
    ) -> None:
        sample = pd.DataFrame(
            {
                "id": [f"s{i}" for i in range(6)],
                "x": np.arange(6, dtype=float),
                "y": np.arange(10, 16, dtype=float),
                "weight": [1.0] * 6,
            },
            index=pd.Index([5, 5, 4, 3, 2, 2], name="row"),
        )
        target = sample.assign(
            id=[f"t{i}" for i in range(6)], weight=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        )
        frame = BalanceFrame(
            sample=SampleFrame.from_frame(
                sample, id_column="id", weight_column="weight"
            ),
            target=SampleFrame.from_frame(
                target, id_column="id", weight_column="weight"
            ),
        )
        holdout = BalanceFrame(
            sample=SampleFrame.from_frame(
                sample.iloc[::-1], id_column="id", weight_column="weight"
            ),
            target=SampleFrame.from_frame(
                target, id_column="id", weight_column="weight"
            ),
        )
        fitted = frame.fit(
            method="ipw",
            variables=["x"],
            transformations={"y": _double_ipw_input_x},
            num_lambdas=1,
            inplace=False,
        )
        fitted_weights = balance_util._assert_type(fitted.weight_series)
        pd.testing.assert_series_equal(
            fitted.predict_weights(data=holdout), fitted_weights.iloc[::-1]
        )
        pd.testing.assert_series_equal(
            holdout.set_fitted_model(fitted, inplace=False).weight_series,
            fitted_weights.iloc[::-1],
        )

        legacy = frame.fit(
            method="ipw", transformations=None, num_lambdas=1, inplace=False
        )
        balance_util._assert_type(legacy.model).pop("variables_before_transformations")
        legacy_weights = balance_util._assert_type(legacy.weight_series)
        pd.testing.assert_series_equal(
            legacy.predict_weights(data=holdout), legacy_weights.iloc[::-1]
        )

    def test_link_transform_handles_midpoint_and_extremes(self) -> None:
        """link_transform should return finite log-odds for probabilities in [0, 1]."""

        transformed = balance_ipw.link_transform(np.array([0.5, 0.0, 1.0]))
        self.assertAlmostEqual(transformed[0], 0.0, places=10)
        self.assertTrue(np.isfinite(transformed[1]))
        self.assertTrue(np.isfinite(transformed[2]))
        self.assertLess(transformed[1], 0)
        self.assertGreater(transformed[2], 0)

    def test_calc_dev_returns_finite_mean_and_sd(self) -> None:
        """calc_dev should run 10-fold CV and return finite deviance summary."""

        rng = np.random.RandomState(42)
        X = rng.normal(size=(40, 2))
        y = np.array([0] * 20 + [1] * 20)
        foldids = np.tile(np.arange(10), 4)
        model_weights = np.ones(40)

        dev_mean, dev_sd = balance_ipw.calc_dev(
            csr_matrix(X),
            y,
            LogisticRegression(random_state=0, max_iter=300),
            model_weights,
            foldids,
        )

        self.assertTrue(np.isfinite(dev_mean))
        self.assertTrue(np.isfinite(dev_sd))
        self.assertGreaterEqual(dev_mean, 0.0)
        self.assertGreaterEqual(dev_sd, 0.0)

    def test_ipw_cv_with_fewer_than_ten_rows(self) -> None:
        sample = pd.DataFrame({"x": [0.0, 1.0, 2.0]})
        target = pd.DataFrame({"x": [1.0, 2.0, 3.0]})

        result = ipw(
            sample,
            pd.Series([1.0, 2.0, 1.0]),
            target,
            pd.Series([1.0, 1.0, 1.0]),
            transformations=None,
            num_lambdas=3,
        )

        self.assertTrue(np.isfinite(result["model"]["perf"]["cv_dev_mean"]))
        self.assertTrue(np.isfinite(result["weight"]).all())
        self.assertAlmostEqual(result["weight"].sum(), 3.0)

    def test_default_model_sets_its_penalty_without_deprecated_parameters(
        self,
    ) -> None:
        # scikit-learn 1.10 deprecated C in favor of alpha = 1 / C and warns on
        # every fit that sets C.
        sample = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0]})
        target = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})
        weights = pd.Series([1.0] * 4)

        with warnings.catch_warnings():
            warnings.filterwarnings("error", category=FutureWarning, module="sklearn")
            result = ipw(
                sample, weights, target, weights, transformations=None, num_lambdas=1
            )

        params = result["model"]["fit"].get_params()
        if params.get("C") == "deprecated":
            alpha = params["alpha"]
        else:
            alpha = 1 / params["C"]
        # glmnet's lambda times the total weight of the 8 rows.
        self.assertAlmostEqual(alpha, 8 * result["model"]["lambda"])

    def test_ipw_uses_strongest_penalty_if_cv_cannot_train_both_classes(self) -> None:
        sample = pd.DataFrame({"x": [0.0, 1.0]})
        target = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
        sample_weights = pd.Series([1.0, 0.0])
        target_weights = pd.Series([1.0, 1.0, 1.0])

        result = ipw(
            sample, sample_weights, target, target_weights, transformations=None
        )
        expected = ipw(
            sample,
            sample_weights,
            target,
            target_weights,
            transformations=None,
            num_lambdas=1,
        )

        self.assertEqual(result["model"]["lambda"], expected["model"]["lambda"])
        self.assertNotIn("cv_dev_mean", result["model"]["perf"])
        pd.testing.assert_series_equal(result["weight"], expected["weight"])

    def test_ipw_cv_includes_minimum_deviance_when_standard_error_is_zero(self) -> None:
        sample = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
        target = pd.DataFrame({"x": [4.0, 5.0, 6.0]})
        weights = pd.Series([1.0, 1.0, 1.0])

        with mock.patch.object(
            balance_ipw, "calc_dev", side_effect=[(2.0, 0.0), (1.0, 0.0)]
        ) as calc_dev:
            result = ipw(
                sample,
                weights,
                target,
                weights,
                transformations=None,
                lambda_max=10.0,
                lambda_min=0.1,
                num_lambdas=2,
            )

        self.assertEqual(calc_dev.call_count, 2)
        self.assertAlmostEqual(result["model"]["lambda"], 0.1)
        self.assertEqual(result["model"]["perf"]["cv_dev_mean"], 1.0)

    def test_regularization_raises_when_no_candidate_meets_the_design_effect(
        self,
    ) -> None:
        covariates = pd.DataFrame({"x": [0.0, 1.0]})
        weights = pd.Series([1.0, 1.0])
        with self.assertRaisesRegex(ValueError, "design effect below max_de=1.0"):
            balance_ipw.choose_regularization(
                [np.zeros(2)],
                np.array([1.0]),
                covariates,
                covariates,
                weights,
                weights,
                balance_classes=False,
                max_de=1.0,
            )

    def test_regularization_retains_the_index_of_each_fitted_model(self) -> None:
        covariates = pd.DataFrame({"x": [0.0, 1.0]})
        weights = pd.Series([1.0, 1.0])
        result = balance_ipw.choose_regularization(
            [None, np.zeros(2)],
            np.array([10.0, 1.0]),
            covariates,
            covariates,
            weights,
            weights,
            balance_classes=False,
            trim_options=(1.0,),
        )
        self.assertEqual(result["best"]["s_index"], 1)
        self.assertEqual(result["perf"]["s"].tolist(), [1.0])

    def test_ipw_weights_order(self) -> None:
        """Test that IPW assigns correct relative weight ordering.

        Tests that identical values in sample and target receive equal weights,
        and that underrepresented values receive higher weights than overrepresented ones.
        """
        # Create sample with duplicate values at positions 0 and 8
        sample = pd.DataFrame({"a": (1, 2, 3, 4, 5, 6, 7, 9, 1)})
        # Target has extra '9' value, making it overrepresented
        target = pd.DataFrame({"a": (1, 2, 3, 4, 5, 6, 7, 9, 9)})

        result = balance_ipw.ipw(
            sample_df=sample,
            sample_weights=pd.Series((1,) * 9),
            target_df=target,
            target_weights=pd.Series((1,) * 9),
            transformations=None,
            max_de=1.5,
        )

        weights = result["weight"].values

        # Identical values should have identical weights
        self.assertEqual(weights[0], weights[8])
        # Underrepresented values should have higher weights than overrepresented ones
        self.assertTrue(weights[0] < weights[1])
        self.assertTrue(weights[0] < weights[7])

    def test_ipw_different_sample_sizes(self) -> None:
        """Test IPW behavior with different sample and target sizes.

        Verifies that IPW can handle datasets of different sizes and produces
        reasonable results. The original test was checking edge cases around
        sample size validation.
        """
        # Create sample and target with different sizes and distributions
        sample_size = 100
        target_size_different = 99

        sample_df = pd.DataFrame(
            {"a": np.random.uniform(0, 1, sample_size), "id": range(0, sample_size)}
        )

        # Target with different size and shifted distribution
        target_df_different_size = pd.DataFrame(
            {
                "a": np.random.uniform(0.5, 1.5, target_size_different),
                "id": range(0, target_size_different),
            }
        )

        sample_weights = pd.Series(np.ones(sample_size))
        target_weights_different = pd.Series(np.ones(target_size_different))

        # This should work without raising an exception
        result = balance_ipw.ipw(
            sample_df=sample_df,
            sample_weights=sample_weights,
            target_df=target_df_different_size,
            target_weights=target_weights_different,
            num_lambdas=1,
        )

        # Verify that we get reasonable weights
        self.assertIsNotNone(result)
        self.assertIn("weight", result)
        self.assertEqual(len(result["weight"]), sample_size)

        # Test with equal sizes but different distributions - should also work
        target_df_same_size = pd.DataFrame(
            {
                "a": np.random.uniform(0.5, 1.5, sample_size),
                "id": range(0, sample_size),
            }
        )
        target_weights_same = pd.Series(np.ones(sample_size))

        result_same_size = balance_ipw.ipw(
            sample_df=sample_df,
            sample_weights=sample_weights,
            target_df=target_df_same_size,
            target_weights=target_weights_same,
            num_lambdas=1,
        )

        # Should also work and produce weights
        self.assertIsNotNone(result_same_size)
        self.assertIn("weight", result_same_size)

    def test_ipw_adjustment_warnings(self) -> None:
        """Test that IPW generates appropriate warnings for problematic adjustments.

        Tests warning generation for:
        1. Identical weights (no adjustment needed)
        2. Low model accuracy (poor propensity model fit)
        """
        sample_size = 100

        # Create sample with identical target (should produce identical weights)
        sample = Sample.from_frame(
            df=pd.DataFrame(
                {
                    # pyrefly: ignore [missing-attribute]
                    "a": np.random.normal(0, 1, sample_size).reshape((sample_size,)),
                    "id": range(0, sample_size),
                }
            ),
            id_column="id",
        )
        sample = sample.set_target(sample)

        # Should warn about identical weights when sample equals target
        self.assertWarnsRegexp(
            "All weights are identical. The estimates will not be adjusted",
            sample.adjust,
            method="ipw",
            balance_classes=False,
        )

        # Should warn about low model accuracy when distributions are too similar
        self.assertWarnsRegexp(
            (
                "The propensity model has low fraction null deviance explained "
                ".*. Results may not be accurate"
            ),
            sample.adjust,
            method="ipw",
            balance_classes=False,
        )

    def test_ipw_na_drop_behavior(self) -> None:
        """Test that IPW correctly handles and warns about dropping NA values.

        Verifies that when na_action="drop" is specified, IPW properly drops
        rows with missing values and warns about the number of dropped rows.
        """
        # Create sample with 2 NaN values at the beginning
        sample = Sample.from_frame(
            pd.DataFrame(
                {
                    "a": np.concatenate(
                        (np.array([np.nan, np.nan]), np.arange(3, 100))
                    ),
                    "id": np.arange(1, 100),
                }
            ),
            id_column="id",
        )

        # Create target with 1 NaN value at the beginning
        target = Sample.from_frame(
            pd.DataFrame(
                {
                    "a": np.concatenate((np.array([np.nan]), np.arange(2, 100))),
                    "id": np.arange(1, 100),
                }
            ),
            id_column="id",
        )

        # Should warn about dropping 2 out of 99 sample rows due to NaN values
        self.assertWarnsRegexp(
            "Dropped 2/99 rows of sample",
            sample.adjust,
            target,
            na_action="drop",
            transformations=None,
        )

    def test_ipw_allows_custom_logistic_regression_model(self) -> None:
        """Users can override LogisticRegression configuration by passing an estimator."""

        sample = pd.DataFrame({"a": (0, 1, 1, 0), "b": (1, 2, 3, 4)})
        target = pd.DataFrame({"a": (1, 0, 0, 1), "b": (4, 3, 2, 1)})

        configured_lr = LogisticRegression(solver="lbfgs", max_iter=500)
        result = balance_ipw.ipw(
            sample_df=sample,
            sample_weights=pd.Series((1,) * len(sample)),
            target_df=target,
            target_weights=pd.Series((1,) * len(target)),
            model=configured_lr,
            max_de=None,
            num_lambdas=1,
        )

        fit = result["model"]["fit"]
        self.assertIsInstance(fit, LogisticRegression)
        self.assertEqual(fit.solver, "lbfgs")
        self.assertEqual(fit.max_iter, 500)

    def test_ipw_supports_custom_sklearn_model(self) -> None:
        """Custom sklearn models (e.g., RandomForest) can drive propensity scores."""

        rng = np.random.RandomState(1234)
        sample = pd.DataFrame(
            {
                "a": rng.normal(0, 1, 80),
                "b": rng.binomial(1, 0.4, 80),
            }
        )
        target = pd.DataFrame(
            {
                "a": rng.normal(0.5, 1.2, 120),
                "b": rng.binomial(1, 0.6, 120),
            }
        )

        rf = RandomForestClassifier(n_estimators=50, max_depth=3, random_state=7)
        result = balance_ipw.ipw(
            sample_df=sample,
            sample_weights=pd.Series(np.ones(len(sample))),
            target_df=target,
            target_weights=pd.Series(np.ones(len(target))),
            model=rf,
            transformations=None,
            num_lambdas=1,
            max_de=1.5,
        )

        self.assertIsInstance(result["model"]["fit"], RandomForestClassifier)
        self.assertEqual(len(result["weight"]), len(sample))
        self.assertTrue(np.isnan(result["model"]["lambda"]))
        self.assertTrue(result["model"]["perf"]["coefs"].empty)
        prop_dev = result["model"]["perf"]["prop_dev_explained"]
        self.assertGreaterEqual(prop_dev, 0.0)
        self.assertLessEqual(prop_dev, 1.0)
        self.assertIsNotNone(result["model"]["regularisation_perf"])

    def test_ipw_supports_custom_model_parameter(self) -> None:
        """The ``model`` parameter accepts sklearn classifiers directly."""

        rng = np.random.RandomState(11)
        sample = pd.DataFrame({"a": rng.normal(size=25), "b": rng.binomial(1, 0.3, 25)})
        target = pd.DataFrame({"a": rng.normal(size=40), "b": rng.binomial(1, 0.6, 40)})

        classifier = RandomForestClassifier(
            n_estimators=10, max_depth=2, random_state=4
        )
        result = balance_ipw.ipw(
            sample_df=sample,
            sample_weights=pd.Series(np.ones(len(sample))),
            target_df=target,
            target_weights=pd.Series(np.ones(len(target))),
            model=classifier,
            transformations=None,
            num_lambdas=1,
            max_de=1.5,
        )

        self.assertIsInstance(result["model"]["fit"], RandomForestClassifier)
        self.assertTrue(np.isnan(result["model"]["lambda"]))
        self.assertEqual(len(result["weight"]), len(sample))

    def test_ipw_use_model_matrix_false_requires_custom_model(self) -> None:
        """use_model_matrix=False is only supported with custom sklearn estimators."""

        sample = pd.DataFrame({"a": (0, 1, 1, 0)})
        target = pd.DataFrame({"a": (1, 0, 0, 1)})

        with self.assertRaisesRegex(ValueError, "use_model_matrix=False"):
            balance_ipw.ipw(
                sample_df=sample,
                sample_weights=pd.Series((1,) * len(sample)),
                target_df=target,
                target_weights=pd.Series((1,) * len(target)),
                transformations=None,
                use_model_matrix=False,
            )

    @pytest.mark.requires_sklearn_1_4
    @unittest.skipUnless(_SKLEARN_1_4_AVAILABLE, "requires sklearn >= 1.4")
    def test_ipw_use_model_matrix_false_preserves_categoricals(self) -> None:
        """Raw-covariate IPW preserves categorical dtype for native sklearn categorical support."""

        sample = pd.DataFrame(
            {
                "age_group": pd.Series(
                    ("young", "adult", None, "young"), dtype="string"
                ),
                "gender": pd.Series(("f", "m", "f", None), dtype="string"),
                "score": (1.0, 2.0, 3.0, 4.0),
            }
        )
        target = pd.DataFrame(
            {
                "age_group": pd.Series(("adult", "senior", "young"), dtype="string"),
                "gender": pd.Series(("m", "f", "m"), dtype="string"),
                "score": (1.5, 2.5, 3.5),
            }
        )

        # Use HistGradientBoostingClassifier with categorical_features="from_dtype"
        # which natively handles pandas Categorical columns (sklearn 1.4+).
        model = HistGradientBoostingClassifier(
            random_state=0, categorical_features="from_dtype"
        )
        result = balance_ipw.ipw(
            sample_df=sample,
            sample_weights=pd.Series(np.ones(len(sample))),
            target_df=target,
            target_weights=pd.Series(np.ones(len(target))),
            model=model,
            transformations=None,
            num_lambdas=1,
            max_de=1.5,
            na_action="add_indicator",
            use_model_matrix=False,
        )

        self.assertIsInstance(result["model"]["fit"], HistGradientBoostingClassifier)
        self.assertEqual(len(result["weight"]), len(sample))

        result_no_indicator = balance_ipw.ipw(
            sample_df=sample.fillna("missing"),
            sample_weights=pd.Series(np.ones(len(sample))),
            target_df=target.fillna("missing"),
            target_weights=pd.Series(np.ones(len(target))),
            model=HistGradientBoostingClassifier(
                random_state=0, categorical_features="from_dtype"
            ),
            transformations=None,
            num_lambdas=1,
            max_de=1.5,
            na_action="drop",
            use_model_matrix=False,
        )

        self.assertIsInstance(
            result_no_indicator["model"]["fit"], HistGradientBoostingClassifier
        )
        self.assertEqual(len(result_no_indicator["weight"]), len(sample))

    def test_ipw_use_model_matrix_false_raises_on_old_sklearn(self) -> None:
        """ValueError is raised when sklearn < 1.4 and categorical columns are present."""
        from unittest.mock import patch

        sample = pd.DataFrame(
            {
                "gender": pd.Series(("f", "m", "f", "m"), dtype="string"),
                "score": (1.0, 2.0, 3.0, 4.0),
            }
        )
        target = pd.DataFrame(
            {
                "gender": pd.Series(("m", "f", "m"), dtype="string"),
                "score": (1.5, 2.5, 3.5),
            }
        )

        model = HistGradientBoostingClassifier(
            random_state=0, categorical_features="from_dtype"
        )

        with patch("sklearn.__version__", "1.3.2"):
            with self.assertRaises(ValueError) as ctx:
                balance_ipw.ipw(
                    sample_df=sample,
                    sample_weights=pd.Series(np.ones(len(sample))),
                    target_df=target,
                    target_weights=pd.Series(np.ones(len(target))),
                    model=model,
                    transformations=None,
                    num_lambdas=1,
                    max_de=1.5,
                    use_model_matrix=False,
                )
            self.assertIn("scikit-learn >= 1.4", str(ctx.exception))
            self.assertIn("1.3.2", str(ctx.exception))

    @pytest.mark.requires_sklearn_1_4
    @unittest.skipUnless(_SKLEARN_1_4_AVAILABLE, "requires sklearn >= 1.4")
    def test_ipw_use_model_matrix_false_no_error_on_new_sklearn(self) -> None:
        """No version error when sklearn >= 1.4 and categorical columns are present."""
        from unittest.mock import patch

        sample = pd.DataFrame(
            {
                "gender": pd.Series(("f", "m", "f", "m"), dtype="string"),
                "score": (1.0, 2.0, 3.0, 4.0),
            }
        )
        target = pd.DataFrame(
            {
                "gender": pd.Series(("m", "f", "m"), dtype="string"),
                "score": (1.5, 2.5, 3.5),
            }
        )

        model = HistGradientBoostingClassifier(
            random_state=0, categorical_features="from_dtype"
        )

        with patch("sklearn.__version__", "1.4.0"):
            result = balance_ipw.ipw(
                sample_df=sample,
                sample_weights=pd.Series(np.ones(len(sample))),
                target_df=target,
                target_weights=pd.Series(np.ones(len(target))),
                model=model,
                transformations=None,
                num_lambdas=1,
                max_de=1.5,
                use_model_matrix=False,
            )
        self.assertEqual(len(result["weight"]), len(sample))
        self.assertIsInstance(result["model"]["fit"], HistGradientBoostingClassifier)

    def test_ipw_use_model_matrix_false_no_error_numeric_only(self) -> None:
        """No version error when all columns are numeric (no categorical columns)."""
        from unittest.mock import patch

        sample = pd.DataFrame({"a": (0, 1, 1, 0), "b": (1.0, 2.0, 3.0, 4.0)})
        target = pd.DataFrame({"a": (1, 0, 0, 1), "b": (4.0, 3.0, 2.0, 1.0)})

        model = RandomForestClassifier(n_estimators=5, random_state=0)

        with patch("sklearn.__version__", "1.2.0"):
            result = balance_ipw.ipw(
                sample_df=sample,
                sample_weights=pd.Series(np.ones(len(sample))),
                target_df=target,
                target_weights=pd.Series(np.ones(len(target))),
                model=model,
                transformations=None,
                num_lambdas=1,
                max_de=1.5,
                use_model_matrix=False,
            )
        self.assertEqual(len(result["weight"]), len(sample))

    def test_ipw_use_model_matrix_false_warns_on_ignored_args(self) -> None:
        """Raw-covariate IPW warns when model-matrix-only args are provided."""

        sample = pd.DataFrame({"a": (0, 1, 1, 0), "b": (1, 2, 3, 4)})
        target = pd.DataFrame({"a": (1, 0, 0, 1), "b": (4, 3, 2, 1)})

        model = RandomForestClassifier(n_estimators=5, random_state=0)
        with self.assertLogs(balance_ipw.logger, level="WARNING") as logs:
            balance_ipw.ipw(
                sample_df=sample,
                sample_weights=pd.Series(np.ones(len(sample))),
                target_df=target,
                target_weights=pd.Series(np.ones(len(target))),
                model=model,
                transformations=None,
                num_lambdas=1,
                max_de=1.5,
                formula="a + b",
                penalty_factor=[1.0],
                one_hot_encoding=True,
                use_model_matrix=False,
            )

        self.assertTrue(
            any("formula" in message for message in logs.output),
            msg=f"Expected formula warning; logs={logs.output}",
        )
        self.assertTrue(
            any("one_hot_encoding" in message for message in logs.output),
            msg=f"Expected one_hot_encoding warning; logs={logs.output}",
        )
        self.assertTrue(
            any("penalty_factor" in message for message in logs.output),
            msg=f"Expected penalty_factor warning; logs={logs.output}",
        )

    def test_ipw_use_model_matrix_false_existing_na_indicators(self) -> None:
        """Raw-covariate IPW handles pre-existing NA indicator columns."""

        df = pd.DataFrame(
            {
                "id": [1, 2, 3, 4],
                "a": [1.0, None, 2.0, 3.0],
                "_is_na_a": [0, 1, 0, 0],
            }
        )
        sample = df.iloc[:2].copy()
        target = df.iloc[2:].copy()
        model = RandomForestClassifier(n_estimators=5, random_state=0)

        result = balance_ipw.ipw(
            sample_df=sample.drop(columns=["id"]),
            sample_weights=pd.Series(np.ones(len(sample)), index=sample.index),
            target_df=target.drop(columns=["id"]),
            target_weights=pd.Series(np.ones(len(target)), index=target.index),
            model=model,
            transformations=None,
            num_lambdas=1,
            max_de=100.0,
            na_action="add_indicator",
            use_model_matrix=False,
        )

        self.assertIsInstance(result["model"]["fit"], RandomForestClassifier)

    def test_ipw_use_model_matrix_false_na_action_drop(self) -> None:
        """Raw-covariate IPW with na_action='drop' removes rows with NaN values."""

        sample = pd.DataFrame(
            {
                "x": [1.0, 2.0, None, 4.0, 5.0],
                "y": [10.0, 20.0, 30.0, None, 50.0],
            }
        )
        target = pd.DataFrame(
            {
                "x": [1.5, 2.5, 3.5, 4.5],
                "y": [15.0, 25.0, 35.0, 45.0],
            }
        )

        model = RandomForestClassifier(n_estimators=10, random_state=0)
        result = balance_ipw.ipw(
            sample_df=sample,
            sample_weights=pd.Series(np.ones(len(sample))),
            target_df=target,
            target_weights=pd.Series(np.ones(len(target))),
            model=model,
            transformations=None,
            num_lambdas=1,
            max_de=1.5,
            na_action="drop",
            use_model_matrix=False,
        )

        self.assertIsInstance(result["model"]["fit"], RandomForestClassifier)
        # Two sample rows contain NaN and should be dropped, leaving 3 weights
        self.assertEqual(len(result["weight"]), 3)

    def test_ipw_supports_dense_only_estimators(self) -> None:
        """Estimators that require dense matrices (e.g., GaussianNB) are supported."""

        rng = np.random.RandomState(42)
        sample = pd.DataFrame({"a": rng.normal(size=40), "b": rng.normal(size=40)})
        target = pd.DataFrame({"a": rng.normal(size=60), "b": rng.normal(size=60)})

        model = GaussianNB()
        result = balance_ipw.ipw(
            sample_df=sample,
            sample_weights=pd.Series(np.ones(len(sample))),
            target_df=target,
            target_weights=pd.Series(np.ones(len(target))),
            model=model,
            transformations=None,
            num_lambdas=1,
            max_de=1.5,
        )

        weights = result["weight"].to_numpy()
        self.assertTrue(np.all(np.isfinite(weights)))
        self.assertIsInstance(result["model"]["fit"], GaussianNB)

    def test_ipw_extreme_probabilities_yield_finite_weights(self) -> None:
        """Models producing 0/1 probabilities result in finite stabilized weights."""

        rng = np.random.RandomState(0)
        sample = pd.DataFrame({"a": rng.binomial(1, 0.5, 50)})
        target = pd.DataFrame({"a": rng.binomial(1, 0.5, 75)})

        tree = DecisionTreeClassifier(random_state=0)
        result = balance_ipw.ipw(
            sample_df=sample,
            sample_weights=pd.Series(np.ones(len(sample))),
            target_df=target,
            target_weights=pd.Series(np.ones(len(target))),
            model=tree,
            transformations=None,
            num_lambdas=1,
            max_de=1.5,
        )

        weights = result["weight"].to_numpy()
        self.assertTrue(np.all(np.isfinite(weights)))

    def test_ipw_requires_predict_proba_for_custom_model(self) -> None:
        """Custom sklearn models without predict_proba are rejected."""

        sample = pd.DataFrame({"a": (0, 1, 1, 0)})
        target = pd.DataFrame({"a": (1, 0, 0, 1)})

        with self.assertRaisesRegex(ValueError, "predict_proba"):
            balance_ipw.ipw(
                sample_df=sample,
                sample_weights=pd.Series((1,) * len(sample)),
                target_df=target,
                target_weights=pd.Series((1,) * len(target)),
                model=LinearSVC(),
                transformations=None,
                num_lambdas=1,
            )

    def test_ipw_rejects_custom_models_with_single_proba_column(self) -> None:
        """Custom models must return probability estimates for both classes."""

        class SingleColumnRF(RandomForestClassifier):
            def predict_proba(self, X: np.ndarray) -> np.ndarray:
                full = super().predict_proba(X)
                return full[:, :1]

        rng = np.random.RandomState(1)
        sample = pd.DataFrame({"a": rng.normal(size=40)})
        target = pd.DataFrame({"a": rng.normal(size=55)})

        with self.assertRaisesRegex(
            ValueError, "probability estimates for both classes"
        ):
            balance_ipw.ipw(
                sample_df=sample,
                sample_weights=pd.Series(np.ones(len(sample))),
                target_df=target,
                target_weights=pd.Series(np.ones(len(target))),
                model=SingleColumnRF(n_estimators=5, random_state=2),
                transformations=None,
                num_lambdas=1,
            )

    def test_ipw_rejects_custom_models_without_binary_classes(self) -> None:
        """Custom models must be trained on labels containing both 0 and 1."""

        class InvalidClassLabelModel(LogisticRegression):
            def fit(self, X: Any, y: Any, sample_weight: Any = None) -> "InvalidClassLabelModel":  # type: ignore[override]
                super().fit(X, y + 2, sample_weight=sample_weight)
                return self

        rng = np.random.RandomState(12)
        sample = pd.DataFrame({"a": rng.normal(size=30)})
        target = pd.DataFrame({"a": rng.normal(size=40)})

        with self.assertRaisesRegex(ValueError, "must be trained on the binary labels"):
            balance_ipw.ipw(
                sample_df=sample,
                sample_weights=pd.Series(np.ones(len(sample))),
                target_df=target,
                target_weights=pd.Series(np.ones(len(target))),
                model=InvalidClassLabelModel(max_iter=50),
                transformations=None,
                num_lambdas=1,
            )

    def test_ipw_target_probability_respects_custom_class_order(self) -> None:
        """Stored target_probability follows class-index lookup for custom models."""

        class ReversedClassOrderLR(LogisticRegression):
            def fit(self, X: Any, y: Any, sample_weight: Any = None) -> "ReversedClassOrderLR":  # type: ignore[override]
                super().fit(X, y, sample_weight=sample_weight)
                self.classes_ = self.classes_[::-1]
                return self

            def predict_proba(self, X: Any) -> np.ndarray:  # type: ignore[override]
                proba = super().predict_proba(X)
                return proba[:, ::-1]

        rng = np.random.RandomState(19)
        sample = pd.DataFrame({"a": rng.normal(size=35)})
        target = pd.DataFrame({"a": rng.normal(size=40)})
        result = balance_ipw.ipw(
            sample_df=sample,
            sample_weights=pd.Series(np.ones(len(sample))),
            target_df=target,
            target_weights=pd.Series(np.ones(len(target))),
            model=ReversedClassOrderLR(max_iter=300),
            transformations=None,
            num_lambdas=1,
            store_fit_matrices=True,
            store_fit_metadata=True,
        )
        model = result["model"]
        fit = model["fit"]
        class_index = list(fit.classes_).index(1)
        expected = fit.predict_proba(model["model_matrix_target"])[:, class_index]
        np.testing.assert_allclose(model["target_probability"], expected)

    def test_ipw_stored_probabilities_match_raw_predict_proba(self) -> None:
        """Stored sample/target probabilities are raw estimator outputs."""
        sample_df = pd.DataFrame({"x": [0.0, 0.1, 0.2, 0.3, 1.0, 1.1, 1.2, 1.3]})
        target_df = pd.DataFrame({"x": [0.05, 0.25, 0.95, 1.15]})
        result = balance_ipw.ipw(
            sample_df=sample_df,
            sample_weights=pd.Series(np.ones(len(sample_df))),
            target_df=target_df,
            target_weights=pd.Series(np.ones(len(target_df))),
            model=DecisionTreeClassifier(max_depth=2, random_state=0),
            transformations=None,
            num_lambdas=1,
            store_fit_matrices=True,
            store_fit_metadata=True,
        )
        model = result["model"]
        fit = model["fit"]
        class_index = list(fit.classes_).index(1)
        expected_sample = fit.predict_proba(model["model_matrix_sample"])[
            :, class_index
        ]
        expected_target = fit.predict_proba(model["model_matrix_target"])[
            :, class_index
        ]

        np.testing.assert_allclose(model["sample_probability"], expected_sample)
        np.testing.assert_allclose(model["target_probability"], expected_target)

    def test_copy_fit_matrix_slice_copies_supported_matrix_types(self) -> None:
        """Fit-matrix persistence copies sparse, dense, and DataFrame slices."""
        sparse_matrix = csr_matrix(np.arange(1, 13, dtype=float).reshape(4, 3))
        sparse_slice = balance_ipw._copy_fit_matrix_slice(sparse_matrix, 0, 2)
        sparse_matrix[0, 0] = 999.0
        self.assertNotEqual(sparse_slice.toarray()[0, 0], sparse_matrix.toarray()[0, 0])

        csc_sparse_matrix = csc_matrix(np.arange(1, 13, dtype=float).reshape(4, 3))
        csc_sparse_slice = balance_ipw._copy_fit_matrix_slice(csc_sparse_matrix, 0, 2)
        self.assertTrue(issparse(csc_sparse_slice))
        csc_sparse_matrix[0, 0] = 999.0
        self.assertNotEqual(
            csc_sparse_slice.toarray()[0, 0], csc_sparse_matrix.toarray()[0, 0]
        )

        dense_matrix = np.arange(12, dtype=float).reshape(4, 3)
        dense_slice = balance_ipw._copy_fit_matrix_slice(dense_matrix, 0, 2)
        dense_matrix[0, 0] = 999.0
        self.assertNotEqual(dense_slice[0, 0], dense_matrix[0, 0])

        frame_matrix = pd.DataFrame(dense_matrix.copy(), columns=["a", "b", "c"])
        frame_slice = balance_ipw._copy_fit_matrix_slice(frame_matrix, 0, 2)
        assert isinstance(frame_slice, pd.DataFrame)
        frame_matrix.iloc[0, 0] = -999.0
        self.assertNotEqual(frame_slice.iloc[0, 0], frame_matrix.iloc[0, 0])

    def test_ipw_stores_fit_time_model_matrices(self) -> None:
        """IPW model output persists fit-time sample/target matrices."""
        rng = np.random.RandomState(27)
        sample_df = pd.DataFrame({"a": rng.normal(size=50), "b": rng.normal(size=50)})
        target_df = pd.DataFrame({"a": rng.normal(size=70), "b": rng.normal(size=70)})
        sample_weights = pd.Series(np.ones(len(sample_df)))
        target_weights = pd.Series(np.ones(len(target_df)))
        result = balance_ipw.ipw(
            sample_df=sample_df,
            sample_weights=sample_weights,
            target_df=target_df,
            target_weights=target_weights,
            num_lambdas=2,
            store_fit_matrices=True,
            store_fit_metadata=True,
        )
        model = result["model"]
        self.assertIn("model_matrix_sample", model)
        self.assertIn("model_matrix_target", model)
        self.assertIn("training_sample_weights", model)
        self.assertIn("training_target_weights", model)
        self.assertNotIn("fit_sample_weights", model)
        self.assertNotIn("fit_target_weights", model)
        self.assertEqual(model["model_matrix_sample"].shape[0], sample_df.shape[0])
        self.assertEqual(model["model_matrix_target"].shape[0], target_df.shape[0])
        self.assertTrue(issparse(model["model_matrix_sample"]))
        self.assertFalse(
            np.shares_memory(
                model["model_matrix_sample"].data,
                model["model_matrix_target"].data,
            )
        )

    def test_ipw_stores_copied_dense_fit_time_model_matrices(self) -> None:
        """Stored dense custom-model matrices are independent copied slices."""
        rng = np.random.RandomState(28)
        sample_df = pd.DataFrame({"a": rng.normal(size=20), "b": rng.normal(size=20)})
        target_df = pd.DataFrame({"a": rng.normal(size=25), "b": rng.normal(size=25)})
        result = balance_ipw.ipw(
            sample_df=sample_df,
            sample_weights=pd.Series(np.ones(len(sample_df))),
            target_df=target_df,
            target_weights=pd.Series(np.ones(len(target_df))),
            model=GaussianNB(),
            transformations=None,
            num_lambdas=1,
            max_de=100.0,
            store_fit_matrices=True,
        )
        model = result["model"]

        self.assertIsInstance(model["model_matrix_sample"], np.ndarray)
        self.assertIsInstance(model["model_matrix_target"], np.ndarray)
        self.assertIsNone(model["model_matrix_sample"].base)
        self.assertIsNone(model["model_matrix_target"].base)

    def test_ipw_stores_copied_dataframe_fit_time_model_matrices(self) -> None:
        """Stored raw-covariate matrices are independent DataFrame copies."""
        rng = np.random.RandomState(29)
        sample_df = pd.DataFrame({"a": rng.normal(size=20), "b": rng.normal(size=20)})
        target_df = pd.DataFrame({"a": rng.normal(size=25), "b": rng.normal(size=25)})
        result = balance_ipw.ipw(
            sample_df=sample_df,
            sample_weights=pd.Series(np.ones(len(sample_df))),
            target_df=target_df,
            target_weights=pd.Series(np.ones(len(target_df))),
            model=RandomForestClassifier(n_estimators=5, random_state=29),
            transformations=None,
            num_lambdas=1,
            max_de=100.0,
            use_model_matrix=False,
            store_fit_matrices=True,
        )
        model = result["model"]

        self.assertIsInstance(model["model_matrix_sample"], pd.DataFrame)
        self.assertIsInstance(model["model_matrix_target"], pd.DataFrame)
        self.assertFalse(
            np.shares_memory(
                model["model_matrix_sample"].to_numpy(),
                model["model_matrix_target"].to_numpy(),
            )
        )

    def test_ipw_stores_resolved_formula_used_for_model_matrix(self) -> None:
        """Stored model formula reflects the effective resolved model_matrix formula."""
        rng = np.random.RandomState(44)
        sample_df = pd.DataFrame({"a": rng.normal(size=20), "b": rng.normal(size=20)})
        target_df = pd.DataFrame({"a": rng.normal(size=25), "b": rng.normal(size=25)})
        result = balance_ipw.ipw(
            sample_df=sample_df,
            sample_weights=pd.Series(np.ones(len(sample_df))),
            target_df=target_df,
            target_weights=pd.Series(np.ones(len(target_df))),
            num_lambdas=2,
            store_fit_matrices=True,
        )
        expected_formula = balance_util.model_matrix(
            sample_df,
            target_df,
            variables=["a", "b"],
            add_na=True,
            return_type="one",
            return_var_type="sparse",
            formula=None,
            one_hot_encoding=False,
        )["formula"]
        self.assertEqual(result["model"]["formula"], expected_formula)

    def test_ipw_stores_indices_with_fit_matrices_only(self) -> None:
        """Stored matrices include matching row indices even without fit metadata."""
        rng = np.random.RandomState(33)
        sample_df = pd.DataFrame({"a": rng.normal(size=12), "b": rng.normal(size=12)})
        target_df = pd.DataFrame({"a": rng.normal(size=15), "b": rng.normal(size=15)})
        result = balance_ipw.ipw(
            sample_df=sample_df,
            sample_weights=pd.Series(np.ones(len(sample_df))),
            target_df=target_df,
            target_weights=pd.Series(np.ones(len(target_df))),
            num_lambdas=2,
            store_fit_matrices=True,
            store_fit_metadata=False,
        )
        model = result["model"]
        self.assertIn("sample_index", model)
        self.assertIn("target_index", model)
        self.assertTrue(model["sample_index"].equals(sample_df.index))
        self.assertTrue(model["target_index"].equals(target_df.index))

    def test_ipw_does_not_store_fit_matrices_by_default(self) -> None:
        """Fit matrices are omitted by default to avoid extra memory use."""
        rng = np.random.RandomState(31)
        sample_df = pd.DataFrame({"a": rng.normal(size=20), "b": rng.normal(size=20)})
        target_df = pd.DataFrame({"a": rng.normal(size=30), "b": rng.normal(size=30)})
        result = balance_ipw.ipw(
            sample_df=sample_df,
            sample_weights=pd.Series(np.ones(len(sample_df))),
            target_df=target_df,
            target_weights=pd.Series(np.ones(len(target_df))),
            num_lambdas=2,
        )
        self.assertNotIn("model_matrix_sample", result["model"])
        self.assertNotIn("model_matrix_target", result["model"])

    def test_ipw_does_not_store_fit_metadata_by_default(self) -> None:
        """Per-row fit metadata is omitted by default to preserve memory."""
        rng = np.random.RandomState(32)
        sample_df = pd.DataFrame({"a": rng.normal(size=20), "b": rng.normal(size=20)})
        target_df = pd.DataFrame({"a": rng.normal(size=30), "b": rng.normal(size=30)})
        result = balance_ipw.ipw(
            sample_df=sample_df,
            sample_weights=pd.Series(np.ones(len(sample_df))),
            target_df=target_df,
            target_weights=pd.Series(np.ones(len(target_df))),
            num_lambdas=2,
        )
        self.assertNotIn("sample_link", result["model"])
        self.assertNotIn("target_probability", result["model"])

    def _cv_path_ipw_inputs(
        self,
    ) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
        rng = np.random.RandomState(0)
        sample_df = pd.DataFrame(
            {"x": rng.normal(0.7, 1, 300), "z": rng.normal(0, 1, 300)}
        )
        target_df = pd.DataFrame(
            {"x": rng.normal(0, 1, 600), "z": rng.normal(0, 1, 600)}
        )
        return (
            sample_df,
            pd.Series(np.ones(len(sample_df))),
            target_df,
            pd.Series(np.ones(len(target_df))),
        )

    def test_ipw_cv_weights_do_not_depend_on_store_fit_metadata(self) -> None:
        """The lambda.1se (cross-validation) path returns the same weights
        whether or not fit metadata is stored."""
        sample_df, sample_weights, target_df, target_weights = (
            self._cv_path_ipw_inputs()
        )
        kwargs: dict[str, Any] = {
            "transformations": None,
            "num_lambdas": 20,
            "max_de": None,
        }
        without_metadata = balance_ipw.ipw(
            sample_df,
            sample_weights,
            target_df,
            target_weights,
            store_fit_metadata=False,
            **kwargs,
        )["weight"]
        with_metadata = balance_ipw.ipw(
            sample_df,
            sample_weights,
            target_df,
            target_weights,
            store_fit_metadata=True,
            **kwargs,
        )["weight"]
        np.testing.assert_allclose(
            with_metadata.to_numpy(), without_metadata.to_numpy(), rtol=1e-10
        )

    def test_ipw_cv_stored_fit_reproduces_returned_weights(self) -> None:
        """On the cross-validation path, the stored estimator is the full-data
        fit whose predictions produced the returned weights."""
        sample_df, sample_weights, target_df, target_weights = (
            self._cv_path_ipw_inputs()
        )
        result = balance_ipw.ipw(
            sample_df,
            sample_weights,
            target_df,
            target_weights,
            transformations=None,
            num_lambdas=20,
            max_de=None,
            store_fit_matrices=True,
        )
        model = result["model"]
        stored_probability = model["fit"].predict_proba(model["model_matrix_sample"])[
            :, 1
        ]
        reconstructed = balance_ipw.weights_from_link(
            balance_ipw.link_transform(stored_probability),
            model["balance_classes"],
            sample_weights,
            target_weights,
            model["weight_trimming_mean_ratio"],
            model["weight_trimming_percentile"],
        )
        np.testing.assert_allclose(
            reconstructed.to_numpy(), result["weight"].to_numpy(), rtol=1e-10
        )

    def test_ipw_percentile_requires_disabling_mean_ratio(self) -> None:
        sample = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})
        target = pd.DataFrame({"x": [2.0, 3.0, 4.0, 5.0]})
        weights = pd.Series([1.0, 1.0, 1.0, 1.0])
        with self.assertRaisesRegex(ValueError, "pass weight_trimming_mean_ratio=None"):
            ipw(
                sample,
                weights,
                target,
                weights,
                transformations=None,
                num_lambdas=1,
                weight_trimming_percentile=0.05,
            )

    def test_ipw_rejects_conflict_before_changing_fit_rng(self) -> None:
        sample = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})
        target = pd.DataFrame({"x": [2.0, 3.0, 4.0, 5.0]})
        weights = pd.Series([1.0, 1.0, 1.0, 1.0])
        original_state = balance_util._assert_type(
            np.random.get_state(legacy=True), tuple
        )
        try:
            np.random.seed(7)
            before = balance_util._assert_type(np.random.get_state(legacy=True), tuple)
            with self.assertRaises(ValueError):
                ipw(
                    sample,
                    weights,
                    target,
                    weights,
                    transformations=None,
                    num_lambdas=1,
                    weight_trimming_percentile=0.05,
                )
            after = balance_util._assert_type(np.random.get_state(legacy=True), tuple)
            # Fitting resets this RNG to random_seed=2020; early validation must not.
            np.testing.assert_array_equal(after[1], before[1])
            self.assertEqual(after[2:], before[2:])
        finally:
            np.random.set_state(original_state)

    def test_ipw_stores_design_matrix_preprocessing_state(self) -> None:
        """The design-matrix builder's ``preprocessing_state`` is kept in the
        model whenever replay artifacts are stored, and omitted otherwise."""
        sample_df, sample_weights, target_df, target_weights = (
            self._cv_path_ipw_inputs()
        )
        state = {"sentinel": "fit-time preprocessing"}
        original_builder = balance_ipw.build_design_matrix

        def builder_with_state(*args: Any, **kwargs: Any) -> dict[str, Any]:
            return {**original_builder(*args, **kwargs), "preprocessing_state": state}

        cases: tuple[tuple[dict[str, Any], bool], ...] = (
            ({"store_fit_metadata": True}, True),
            ({"store_fit_matrices": True}, True),
            ({}, False),
        )
        with mock.patch.object(
            balance_ipw, "build_design_matrix", side_effect=builder_with_state
        ):
            for store_kwargs, expected in cases:
                with self.subTest(**store_kwargs):
                    model = balance_ipw.ipw(
                        sample_df,
                        sample_weights,
                        target_df,
                        target_weights,
                        transformations=None,
                        num_lambdas=2,
                        **store_kwargs,
                    )["model"]
                    if expected:
                        self.assertIs(model["preprocessing_state"], state)
                    else:
                        self.assertNotIn("preprocessing_state", model)

    def test_ipw_warns_when_penalty_factor_with_custom_model(self) -> None:
        """Providing penalty_factor with custom models emits a warning."""

        rng = np.random.RandomState(5)
        sample = pd.DataFrame({"a": rng.normal(size=30)})
        target = pd.DataFrame({"a": rng.normal(size=45)})

        with self.assertLogs(balance_ipw.logger, level="WARNING") as logs:
            balance_ipw.ipw(
                sample_df=sample,
                sample_weights=pd.Series(np.ones(len(sample))),
                target_df=target,
                target_weights=pd.Series(np.ones(len(target))),
                model=RandomForestClassifier(n_estimators=5, random_state=7),
                penalty_factor=[1.0],
                transformations=None,
                num_lambdas=1,
                max_de=1.5,
            )

        self.assertTrue(
            any("penalty_factor is ignored" in message for message in logs.output)
        )

    def test_ipw_rejects_unknown_model_identifier(self) -> None:
        """Non-supported model identifiers raise NotImplementedError."""

        sample = pd.DataFrame({"a": (0, 1)})
        target = pd.DataFrame({"a": (1, 0)})

        with self.assertRaises(NotImplementedError):
            balance_ipw.ipw(
                sample_df=sample,
                sample_weights=pd.Series((1,) * len(sample)),
                target_df=target,
                target_weights=pd.Series((1,) * len(target)),
                model="unsupported-model",
                transformations=None,
                num_lambdas=1,
            )

    def test_model_coefs_handles_linear_and_non_linear_estimators(self) -> None:
        """model_coefs returns coefficients for linear models and empty series otherwise."""

        X = pd.DataFrame({"a": (0, 1, 0, 1), "b": (1, 1, 0, 0)})
        y = np.array((1, 1, 0, 0))
        lr = LogisticRegression().fit(X, y)
        coefs = balance_ipw.model_coefs(lr, feature_names=list(X.columns))["coefs"]
        self.assertListEqual(list(coefs.index), ["intercept", "a", "b"])
        self.assertAlmostEqual(coefs.loc["intercept"], lr.intercept_[0])
        self.assertAlmostEqual(coefs.loc["a"], lr.coef_[0][0])

        rf = RandomForestClassifier(n_estimators=5, random_state=3).fit(X, y)
        rf_coefs = balance_ipw.model_coefs(rf, feature_names=list(X.columns))["coefs"]
        self.assertTrue(rf_coefs.empty)

    def test_weights_from_link_function(self) -> None:
        """Test the weights_from_link function with various scenarios.

        Tests the core weight calculation function that converts logistic
        regression link values to IPW weights, including:
        1. Basic weight calculation
        2. Class balancing behavior
        3. Sample weight scaling
        4. Weight trimming functionality
        """
        # Test basic weight calculation
        link_values = np.array((1, 2, 3)).reshape(3, 1)
        target_weights = (1, 2)

        result_weights = balance_ipw.weights_from_link(
            link_values, False, pd.Series((1, 1, 1)), pd.Series(target_weights)
        )
        expected_weights = np.array((1 / np.exp(1), 1 / np.exp(2), 1 / np.exp(3)))
        expected_weights = (
            expected_weights * np.sum(target_weights) / np.sum(expected_weights)
        )

        self.assertEqual(result_weights, expected_weights)
        self.assertEqual(result_weights.shape, (3,))

        # Test that balance_classes does nothing when classes have same sum weights
        result_balanced = balance_ipw.weights_from_link(
            link_values, True, pd.Series((1, 1, 1)), pd.Series((1, 2))
        )
        self.assertEqual(result_balanced, expected_weights)

        # Test balance_classes with different class weights
        target_weights_unbalanced = (1, 2, 3)
        result_class_balanced = balance_ipw.weights_from_link(
            link_values,
            True,
            pd.Series((1, 1, 1)),
            pd.Series(target_weights_unbalanced),
            keep_sum_of_weights=False,
        )
        # Expected calculation includes log odds adjustment
        expected_class_balanced = np.array(
            (
                1 / np.exp(1 + np.log(1 / 2)),
                1 / np.exp(2 + np.log(1 / 2)),
                1 / np.exp(3 + np.log(1 / 2)),
            )
        )
        expected_class_balanced = (
            expected_class_balanced
            * np.sum(target_weights_unbalanced)
            / np.sum(expected_class_balanced)
        )
        np.testing.assert_allclose(
            result_class_balanced, expected_class_balanced, rtol=1e-14, atol=0.0
        )

        # Test sample weight scaling
        target_weights_scaled = (1, 2)
        result_scaled = balance_ipw.weights_from_link(
            link_values, False, pd.Series((2, 2, 2)), pd.Series(target_weights_scaled)
        )
        expected_scaled = np.array((2 / np.exp(1), 2 / np.exp(2), 2 / np.exp(3)))
        expected_scaled = (
            expected_scaled * np.sum(target_weights_scaled) / np.sum(expected_scaled)
        )
        self.assertEqual(result_scaled, expected_scaled)

        # Test weight trimming functionality
        large_sample_size = 10000
        result_trimmed = balance_ipw.weights_from_link(
            np.random.uniform(0, 1, large_sample_size),
            False,
            pd.Series((1,) * large_sample_size),
            pd.Series((1,)),
            weight_trimming_percentile=0.11,
            keep_sum_of_weights=False,
        )
        # Verify that trimming limits extreme weights
        self.assertTrue(result_trimmed.max() < 0.9)

    def test_ipw_default_model_is_invariant_to_weight_scale(self) -> None:
        rng = np.random.default_rng(0)
        sample = pd.DataFrame({"x": rng.normal(size=60)})
        target = pd.DataFrame({"x": rng.normal(0.5, size=80)})
        sample_weights = pd.Series(rng.uniform(0.5, 2.0, size=60))
        target_weights = pd.Series(rng.uniform(0.5, 2.0, size=80))
        expected = ipw(
            sample,
            sample_weights,
            target,
            target_weights,
            transformations=None,
            num_lambdas=20,
        )["weight"]
        # Powers of two keep the scaled inputs exact, so results should match
        # the unscaled fit to rounding error.
        for scale in (2.0**-700, 2.0**700):
            with self.subTest(scale=scale):
                result = ipw(
                    sample,
                    sample_weights * scale,
                    target,
                    target_weights * scale,
                    transformations=None,
                    num_lambdas=20,
                )["weight"]
                pd.testing.assert_series_equal(
                    result / scale, expected, rtol=1e-12, atol=0.0
                )

    def test_ipw_normalizes_extreme_finite_weights_in_fit_and_prediction(self) -> None:
        index = pd.Index([2, 4])
        target_index = pd.Index([3, 5])
        for sample_scale, target_scale in (
            (1e-200, 1e-200),
            (1e200, 1e200),
            (1e200, 1e-123),
            (1e200, 1e-200),
            (1e-200, 1e200),
        ):
            with self.subTest(sample_scale=sample_scale, target_scale=target_scale):
                expected = pd.Series(
                    [3 * target_scale, 6 * target_scale], index=index, name="weight"
                )
                sample = SampleFrame.from_frame(
                    pd.DataFrame(
                        {
                            "id": ["s1", "s2"],
                            "x": [0.0, 1.0],
                            "weight": [sample_scale, 2 * sample_scale],
                        },
                        index=index,
                    ),
                    id_column="id",
                    weight_column="weight",
                )
                target = SampleFrame.from_frame(
                    pd.DataFrame(
                        {
                            "id": ["t1", "t2"],
                            "x": [0.0, 1.0],
                            "weight": expected.to_numpy(),
                        },
                        index=target_index,
                    ),
                    id_column="id",
                    weight_column="weight",
                )

                fitted = BalanceFrame(sample=sample, target=target).fit(
                    method="ipw", model=DummyClassifier(), transformations=None
                )

                np.testing.assert_allclose(
                    fitted.predict_proba(on="sample"), [0.5, 0.5], rtol=1e-12, atol=0.0
                )
                pd.testing.assert_series_equal(
                    balance_util._assert_type(fitted.weight_series),
                    expected,
                    rtol=1e-12,
                    atol=0.0,
                )
                pd.testing.assert_series_equal(
                    fitted.predict_weights(), expected, rtol=1e-12, atol=0.0
                )

    def test_weights_from_link_scales_before_raw_weights_overflow_or_underflow(
        self,
    ) -> None:
        for sample_scale, link_offset in ((1e300, -36.0), (1e-310, 36.0)):
            for trim_ratio in (None, 1.0):
                with self.subTest(sample_scale=sample_scale, trim_ratio=trim_ratio):
                    sample = pd.Series(
                        [sample_scale, 2 * sample_scale, 0.0],
                        index=[7, 7, 9],
                        name="survey_weight",
                    )
                    link = np.array([link_offset, link_offset + 1.0, link_offset])
                    relative = np.array([1.0, 2 * np.exp(-1.0), 0.0])
                    if trim_ratio is not None:
                        relative = np.minimum(relative, relative.mean() * trim_ratio)
                    expected = pd.Series(
                        9 * relative / relative.sum(),
                        index=sample.index,
                        name=sample.name,
                    )
                    result = balance_ipw.weights_from_link(
                        link,
                        False,
                        sample,
                        pd.Series([3.0, 6.0]),
                        weight_trimming_mean_ratio=trim_ratio,
                    )
                    pd.testing.assert_series_equal(
                        result, expected, rtol=2e-13, atol=0.0
                    )

        # A share smaller than the smallest float can still have a finite
        # nonzero weight when applied to a large target total.
        sample = pd.Series([1e300, 1e-110])
        result = balance_ipw.weights_from_link(
            np.zeros(2), False, sample, pd.Series([1e300])
        )
        pd.testing.assert_series_equal(result, sample, rtol=2e-13, atol=0.0)

    def test_ipw_input_validation(self) -> None:
        """Test that IPW properly validates input parameters and raises appropriate errors.

        Tests validation for:
        1. DataFrame type requirements
        2. Length matching between DataFrames and weight Series
        """
        invalid_input = np.array((1,))

        # Should raise TypeError when non-DataFrame is passed
        self.assertRaisesRegex(
            TypeError,
            "must be a pandas DataFrame",
            balance_ipw.ipw,
            invalid_input,
            invalid_input,
            invalid_input,
            invalid_input,
        )

        # Should raise Exception when DataFrame and weights have different lengths
        sample_df = pd.DataFrame({"a": (1, 2), "id": (1, 2)})
        mismatched_weights = pd.Series((1,))  # Length 1 vs DataFrame length 2

        self.assertRaisesRegex(
            Exception,
            "must be the same length",
            balance_ipw.ipw,
            sample_df,
            mismatched_weights,
            sample_df,
            mismatched_weights,
        )

    def test_ipw_dropna_empty_result(self) -> None:
        """Test IPW error handling when dropping NA values results in empty DataFrame.

        When all rows contain NaN values and na_action="drop" is specified,
        IPW should raise an exception indicating that dropping rows led to an empty result.
        """
        # Create DataFrame where all rows have at least one NaN value
        sample_with_all_na = pd.DataFrame(
            {"a": (1, None), "b": (np.nan, 2), "id": (1, 2)}
        )
        sample_weights = pd.Series((1, 2))

        # Should raise exception when dropping NaN rows results in empty DataFrame
        self.assertRaisesRegex(
            Exception,
            "Dropping rows led to empty",
            balance_ipw.ipw,
            sample_with_all_na,
            sample_weights,
            sample_with_all_na,
            sample_weights,
            na_action="drop",
        )

    def test_ipw_custom_formula(self) -> None:
        """Test IPW with custom formula specification.

        Verifies that IPW correctly interprets and applies custom formulas
        for propensity score modeling, including interaction terms.
        """
        # Create sample and target DataFrames with multiple features
        sample = pd.DataFrame(
            {
                "a": (1, 2, 3, 4, 5, 6, 7, 9, 1),
                "b": (1, 2, 3, 4, 5, 6, 7, 9, 1),
                "c": (1, 2, 3, 4, 5, 6, 7, 9, 1),
            }
        )
        target = pd.DataFrame(
            {
                "a": (1, 2, 3, 4, 5, 6, 7, 9, 9),
                "b": (1, 2, 3, 4, 5, 6, 7, 9, 1),
                "c": (1, 2, 3, 4, 5, 6, 7, 9, 1),
            }
        )

        # Test IPW with interaction term formula "a : b + c"
        # Disable transformations to get simple column names for testing
        result = balance_ipw.ipw(
            sample_df=sample,
            sample_weights=pd.Series((1,) * 9),
            target_df=target,
            target_weights=pd.Series((1,) * 9),
            formula="a : b + c",
            transformations=None,
        )

        # Verify that the formula was correctly parsed into model matrix columns
        expected_columns = ["a:b", "c"]
        self.assertEqual(result["model"]["X_matrix_columns"], expected_columns)

    def _build_mixed_dataframe(self, size: int, is_sample: bool = True) -> pd.DataFrame:
        """Build DataFrame with continuous and categorical features.

        Args:
            size: Number of rows to generate
            is_sample: If True, uses sample distribution; else uses target distribution

        Returns:
            pd.DataFrame: Mixed data type DataFrame with labeled columns
        """
        if is_sample:
            # Sample distribution: continuous feature from 0-10
            continuous_data = np.random.uniform(0, 10, size=size)
        else:
            # Target distribution: continuous feature from 8-18 (shifted)
            continuous_data = np.random.uniform(8, 18, size=size)

        # Combine continuous, numerical, and categorical features
        mixed_df = pd.concat(
            [
                pd.DataFrame(continuous_data, columns=[0]),
                pd.DataFrame(
                    np.random.uniform(0, 1, size=(size, 4)), columns=range(1, 5)
                ),
                pd.DataFrame(
                    np.random.choice(["level1", "level2", "level3"], size=(size, 5)),
                    columns=range(5, 10),
                ),
            ],
            axis=1,
        )

        # Rename columns to be more readable
        mixed_df = mixed_df.rename(columns={i: "abcdefghij"[i] for i in range(0, 10)})
        return mixed_df

    def test_ipw_consistency_with_default_arguments(self) -> None:
        """Test IPW consistency and reproducibility with default parameters.

        This comprehensive test verifies that IPW produces consistent results
        when run with default arguments. It tests the entire IPW pipeline including:
        - Variable selection (choose_variables)
        - Data transformations (apply_transformations)
        - Model matrix creation (model_matrix)
        - Regularization selection (choose_regularization)
        - Weight calculation (weights_from_link)
        - Cross-validation performance (cv_glmnet_performance)

        A failure in this test may indicate issues in any of these components.
        """
        # Create consistent test datasets
        np.random.seed(2021)  # Fixed seed for reproducible results
        sample_size = 200
        target_size = 400

        # Create sample DataFrame with mixed data types
        sample_df: pd.DataFrame = self._build_mixed_dataframe(
            sample_size, is_sample=True
        )
        # Create target DataFrame with different distribution
        target_df: pd.DataFrame = self._build_mixed_dataframe(
            target_size, is_sample=False
        )

        # Generate random weights
        sample_weights = pd.Series(np.random.uniform(0, 1, size=sample_size))
        target_weights = pd.Series(np.random.uniform(0, 1, size=target_size))

        # Run IPW with default arguments
        result = balance_ipw.ipw(
            sample_df, sample_weights, target_df, target_weights, max_de=1.5
        )

        # Verify weight distribution consistency
        weights = result["weight"]

        # Structural checks: correct length, positive, finite, normalized
        self.assertEqual(len(weights), sample_size)
        self.assertTrue((weights > 0).all(), "All weights must be positive")
        self.assertTrue(np.isfinite(weights).all(), "All weights must be finite")
        # Weights should average close to 1 (normalized)
        self.assertAlmostEqual(weights.mean(), 1.0, places=1)

        # Check weight distribution statistics are in expected ranges
        # (tolerances widened to pass across pss2 and pss3 environments)
        self.assertAlmostEqual(weights.mean(), 1.04, delta=0.1)
        self.assertAlmostEqual(weights.std(), 0.73, delta=0.15)
        self.assertGreater(weights.min(), 0)
        self.assertLess(weights.max(), 5.0)

        # Verify model performance metrics
        model = result["model"]

        # Check propensity model performance (wider tolerance for cross-platform)
        prop_dev_explained = model["perf"]["prop_dev_explained"]
        self.assertGreater(prop_dev_explained, 0.1)
        self.assertLess(prop_dev_explained, 0.5)
        self.assertAlmostEqual(prop_dev_explained, 0.27, delta=0.05)

        # Check regularization parameter (wider tolerance for cross-platform)
        lambda_value = model["lambda"]
        self.assertGreater(lambda_value, 0.0)
        self.assertAlmostEqual(lambda_value, 0.56, delta=0.1)

        # Check regularization performance metrics
        best_trim = model["regularisation_perf"]["best"]["trim"]
        self.assertGreater(best_trim, 0)

    def test_compute_deviance_without_labels(self) -> None:
        """Test _compute_deviance computes 2 * log_loss correctly without labels parameter.

        Verifies that the helper function correctly computes deviance as 2 * log_loss
        when no labels parameter is provided.
        """
        # Setup: Create test data with known values
        y = np.array([1, 0, 1, 0, 1])
        pred = np.array([0.9, 0.1, 0.8, 0.2, 0.7])
        model_weights = np.array([1.0, 1.0, 1.0, 1.0, 1.0])

        # Execute: Compute deviance using the helper function
        result = balance_ipw._compute_deviance(y, pred, model_weights)

        # Assert: Verify result equals 2 * log_loss
        expected = 2 * log_loss(y, pred, sample_weight=model_weights)
        self.assertAlmostEqual(result, expected, places=10)
        self.assertIsInstance(result, float)

    def test_compute_deviance_with_labels(self) -> None:
        """Test _compute_deviance computes 2 * log_loss correctly with labels parameter.

        Verifies that the helper function correctly computes deviance when
        explicit labels are provided.
        """
        # Setup: Create test data with known values
        y = np.array([1, 0, 1, 0, 1])
        pred = np.array([0.9, 0.1, 0.8, 0.2, 0.7])
        model_weights = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
        labels = [0, 1]

        # Execute: Compute deviance with labels parameter
        result = balance_ipw._compute_deviance(y, pred, model_weights, labels=labels)

        # Assert: Verify result equals 2 * log_loss with labels
        expected = 2 * log_loss(y, pred, sample_weight=model_weights, labels=labels)
        self.assertAlmostEqual(result, expected, places=10)
        self.assertIsInstance(result, float)

    def test_compute_deviance_with_different_weights(self) -> None:
        """Test _compute_deviance handles non-uniform sample weights correctly.

        Verifies that the deviance calculation properly incorporates
        different sample weights when computing log loss.
        """
        # Setup: Create test data with varying weights
        y = np.array([1, 0, 1, 0, 1])
        pred = np.array([0.9, 0.1, 0.8, 0.2, 0.7])
        model_weights = np.array([1.0, 2.0, 1.5, 0.5, 1.0])

        # Execute: Compute deviance with non-uniform weights
        result = balance_ipw._compute_deviance(y, pred, model_weights)

        # Assert: Verify weighted deviance is computed correctly
        expected = 2 * log_loss(y, pred, sample_weight=model_weights)
        self.assertAlmostEqual(result, expected, places=10)

    def test_compute_proportion_deviance_basic(self) -> None:
        """Test _compute_proportion_deviance computes (1 - dev/null_dev) correctly.

        Verifies basic computation of proportion of deviance explained
        using the formula (1 - dev/null_dev).
        """
        # Setup: Define deviance and null deviance values
        dev = 50.0
        null_dev = 100.0

        # Execute: Compute proportion deviance
        result = balance_ipw._compute_proportion_deviance(dev, null_dev)

        # Assert: Verify result equals 1 - dev/null_dev
        expected = 1 - (50.0 / 100.0)
        self.assertAlmostEqual(result, expected, places=10)
        self.assertEqual(result, 0.5)

    def test_compute_proportion_deviance_perfect_fit(self) -> None:
        """Test _compute_proportion_deviance when dev equals 0 (perfect fit).

        Verifies that when deviance is 0 (perfect model fit),
        the proportion of deviance explained is 1.0.
        """
        # Setup: Perfect fit scenario (dev = 0)
        dev = 0.0
        null_dev = 100.0

        # Execute: Compute proportion deviance for perfect fit
        result = balance_ipw._compute_proportion_deviance(dev, null_dev)

        # Assert: Perfect fit should yield proportion of 1.0
        self.assertEqual(result, 1.0)

    def test_compute_proportion_deviance_no_improvement(self) -> None:
        """Test _compute_proportion_deviance when dev equals null_dev (no improvement).

        Verifies that when model deviance equals null deviance (no improvement
        over null model), the proportion of deviance explained is 0.0.
        """
        # Setup: No improvement scenario (dev = null_dev)
        dev = 100.0
        null_dev = 100.0

        # Execute: Compute proportion deviance for no improvement
        result = balance_ipw._compute_proportion_deviance(dev, null_dev)

        # Assert: No improvement should yield proportion of 0.0
        self.assertAlmostEqual(result, 0.0, places=10)

    def test_compute_proportion_deviance_partial_improvement(self) -> None:
        """Test _compute_proportion_deviance with various partial improvement levels.

        Verifies correct computation of proportion deviance for different
        levels of model improvement over the null model.
        """
        # Setup: Test different improvement levels
        test_cases = [
            (75.0, 100.0, 0.25),  # 25% improvement
            (25.0, 100.0, 0.75),  # 75% improvement
            (90.0, 100.0, 0.10),  # 10% improvement
        ]

        for dev, null_dev, expected in test_cases:
            # Execute: Compute proportion deviance
            result = balance_ipw._compute_proportion_deviance(dev, null_dev)

            # Assert: Verify expected proportion
            self.assertAlmostEqual(result, expected, places=10)


class TestIpwEdgeCases(balance.testutil.BalanceTestCase):
    """Test suite for IPW edge cases and error handling."""

    def test_model_coefs_no_feature_names(self) -> None:
        """Test model_coefs when feature_names is None (line 90).

        Verifies that when feature_names is not provided, model_coefs
        returns a Series with numeric index from np.ravel(coefs).
        """
        # Setup: Create a fitted LogisticRegression model
        X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        y = np.array([0, 0, 1, 1])
        model = LogisticRegression().fit(X, y)

        # Execute: Get coefficients without feature names
        result = balance_ipw.model_coefs(model, feature_names=None)

        # Assert: Verify result is a dict with a 'coefs' key containing a Series
        self.assertIn("coefs", result)
        self.assertIsInstance(result["coefs"], pd.Series)
        # With no feature_names, the index should be numeric
        self.assertTrue(pd.api.types.is_integer_dtype(result["coefs"].index))

    def test_ipw_model_none_default(self) -> None:
        """Test that model=None defaults to sklearn (line 679).

        Verifies that when model parameter is None, IPW uses sklearn
        as the default model implementation.
        """
        # Setup: Create sample and target data
        sample = pd.DataFrame({"a": [1, 2, 3, 4, 5]})
        target = pd.DataFrame({"a": [1, 2, 3, 4, 5]})
        sample_weights = pd.Series([1, 1, 1, 1, 1])
        target_weights = pd.Series([1, 1, 1, 1, 1])

        # Execute: Run IPW with model=None
        result = balance_ipw.ipw(
            sample_df=sample,
            sample_weights=sample_weights,
            target_df=target,
            target_weights=target_weights,
            model=None,
        )

        # Assert: Verify IPW ran successfully
        self.assertIsNotNone(result)
        self.assertIn("weight", result)

    def test_ipw_invalid_model_type(self) -> None:
        """Test that invalid model type raises TypeError (line 683).

        Verifies that passing an unsupported model type raises a
        descriptive TypeError.
        """
        # Setup: Create sample and target data with invalid model type
        sample = pd.DataFrame({"a": [1, 2, 3, 4, 5]})
        target = pd.DataFrame({"a": [1, 2, 3, 4, 5]})
        sample_weights = pd.Series([1, 1, 1, 1, 1])
        target_weights = pd.Series([1, 1, 1, 1, 1])

        # Execute & Assert: Invalid model type should raise TypeError
        # Use keyword argument for model to ensure it goes to the right parameter
        with self.assertRaisesRegex(
            TypeError,
            "model must be 'sklearn', an sklearn classifier implementing predict_proba, or None",
        ):
            balance_ipw.ipw(
                sample,
                sample_weights,
                target,
                target_weights,
                # pyrefly: ignore [bad-argument-type]
                model=123,
            )

    def test_ipw_single_value_sample_indicator(self) -> None:
        """Test that single value sample indicator raises Exception (line 759).

        Verifies that when the sample indicator has only one unique value
        (e.g., all samples, no target), an appropriate exception is raised.
        """
        # Setup: Create empty sample or target to trigger single value indicator
        sample = pd.DataFrame({"a": [1, 2, 3]})
        target = pd.DataFrame({"a": []})  # Empty target
        sample_weights = pd.Series([1, 1, 1])
        target_weights = pd.Series([], dtype=float)

        # Execute & Assert: Single value indicator should raise Exception
        self.assertRaisesRegex(
            Exception,
            "Sample indicator only has value",
            balance_ipw.ipw,
            sample,
            sample_weights,
            target,
            target_weights,
        )


class TestIPWPenaltyFactor(balance.testutil.BalanceTestCase):
    """Test IPW penalty_factor handling (lines 807-813)."""

    def test_ipw_with_penalty_factor(self) -> None:
        """Test IPW with penalty_factor parameter (lines 807-813).

        Verifies that the penalty_factor parameter correctly modifies
        the penalization of different covariates in the model.
        """
        # Setup: Create sample and target data
        np.random.seed(42)
        n = 100
        sample = pd.DataFrame(
            {
                "a": np.random.normal(0, 1, n),
                "b": np.random.normal(0, 1, n),
                "c": np.random.normal(0, 1, n),
            }
        )
        target = pd.DataFrame(
            {
                "a": np.random.normal(0.5, 1, n),
                "b": np.random.normal(-0.5, 1, n),
                "c": np.random.normal(0, 1, n),
            }
        )
        sample_weights = pd.Series([1.0] * n)
        target_weights = pd.Series([1.0] * n)

        # Test with penalty_factor - different penalties for different covariates
        # penalty_factor > 0.1 uses 1/pf, penalty_factor <= 0.1 uses 10
        # Use formula to specify exactly 3 covariates to match penalty_factor length
        penalty_factor = [1.0, 0.5, 0.05]  # Third value triggers the 10 path (line 809)

        result = balance_ipw.ipw(
            sample,
            sample_weights,
            target,
            target_weights,
            transformations=None,
            formula=["a", "b", "c"],
            penalty_factor=penalty_factor,
            num_lambdas=1,
        )

        # Verify result structure
        self.assertIn("weight", result)
        self.assertEqual(len(result["weight"]), n)

    def test_ipw_penalty_factor_with_small_values(self) -> None:
        """Test IPW penalty_factor with values <= 0.1 (lines 808-809).

        When penalty_factor <= 0.1, the code uses 10 as the penalty instead
        of 1/pf to avoid numerical issues with large penalties.
        """
        # Setup: Create sample and target data
        np.random.seed(123)
        n = 50
        sample = pd.DataFrame(
            {
                "x1": np.random.uniform(0, 1, n),
                "x2": np.random.uniform(0, 1, n),
            }
        )
        target = pd.DataFrame(
            {
                "x1": np.random.uniform(0.2, 0.8, n),
                "x2": np.random.uniform(0.2, 0.8, n),
            }
        )
        sample_weights = pd.Series([1.0] * n)
        target_weights = pd.Series([1.0] * n)

        # Test with very small penalty_factor values (all <= 0.1)
        # Use formula to specify exactly 2 covariates to match penalty_factor length
        penalty_factor = [0.01, 0.1]  # Both should use 10 as penalty

        result = balance_ipw.ipw(
            sample,
            sample_weights,
            target,
            target_weights,
            transformations=None,
            formula=["x1", "x2"],
            penalty_factor=penalty_factor,
            num_lambdas=1,
        )

        # Verify result structure
        self.assertIn("weight", result)
        self.assertEqual(len(result["weight"]), n)
        self.assertTrue(all(w > 0 for w in result["weight"]))

    def test_ipw_penalty_factor_mixed_values(self) -> None:
        """Test IPW penalty_factor with mixed values (lines 808-813).

        Tests that the loop correctly applies different penalties for
        different covariates based on their penalty_factor values.
        """
        # Setup: Create sample and target data
        np.random.seed(456)
        n = 50
        sample = pd.DataFrame(
            {
                "x1": np.random.uniform(0, 1, n),
                "x2": np.random.uniform(0, 1, n),
                "x3": np.random.uniform(0, 1, n),
                "x4": np.random.uniform(0, 1, n),
            }
        )
        target = pd.DataFrame(
            {
                "x1": np.random.uniform(0.2, 0.8, n),
                "x2": np.random.uniform(0.2, 0.8, n),
                "x3": np.random.uniform(0.2, 0.8, n),
                "x4": np.random.uniform(0.2, 0.8, n),
            }
        )
        sample_weights = pd.Series([1.0] * n)
        target_weights = pd.Series([1.0] * n)

        # Mixed penalty_factor: some > 0.1 (use 1/pf), some <= 0.1 (use 10)
        # Use formula to specify exactly 4 covariates to match penalty_factor length
        penalty_factor = [2.0, 0.5, 0.1, 0.01]

        result = balance_ipw.ipw(
            sample,
            sample_weights,
            target,
            target_weights,
            transformations=None,
            formula=["x1", "x2", "x3", "x4"],
            penalty_factor=penalty_factor,
            num_lambdas=1,
        )

        # Verify result structure
        self.assertIn("weight", result)
        self.assertEqual(len(result["weight"]), n)
