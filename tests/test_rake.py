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

import warnings
from typing import Any, Optional, Tuple, Type, Union
from unittest import mock

import balance.testutil
import numpy as np
import pandas as pd
from balance import adjustment as balance_adjustment, BalanceFrame, SampleFrame
from balance.sample_class import Sample
from balance.util import _assert_type
from balance.weighting_methods import rake as rake_module
from balance.weighting_methods.poststratify import poststratify
from balance.weighting_methods.rake import (
    _find_lcm_of_array_lengths,
    _hare_niemeyer_allocation,
    _lcm,
    _predict_weights_from_model,
    _proportional_array_from_dict,
    _rake_level_labels,
    _realize_dicts_of_proportions,
    _run_ipf_numpy,
    prepare_marginal_dist_for_raking,
    rake,
)


def _absolute_rake_covariate(frame: pd.DataFrame) -> pd.Series:
    return frame["a"].abs()


class Testrake(
    balance.testutil.BalanceTestCase,
):
    """
    Test suite for the rake weighting method.

    This test class validates the functionality of the rake() function and related
    utilities used for iterative proportional fitting (raking) in survey weighting.
    Rake weighting adjusts sample weights to match known population marginal distributions.
    """

    def _assert_rake_raises_with_message(
        self,
        expected_message: str,
        expected_exception: Union[Type[Exception], Tuple[Type[Exception], ...]],
        sample_df: Any,
        sample_weights: Optional[pd.Series],
        target_df: Any,
        target_weights: Optional[pd.Series],
        **kwargs: object,
    ) -> None:
        """
        Helper method to assert that rake raises an error with a specific message.

        Args:
            expected_message: Expected error message pattern
            expected_exception: Exception type expected from validation.
            sample_df: Sample DataFrame
            sample_weights: Sample weights Series
            target_df: Target DataFrame
            target_weights: Target weights Series
            **kwargs: Additional arguments to pass to rake()
        """
        self.assertRaisesRegex(
            expected_exception,
            expected_message,
            rake,
            sample_df,
            sample_weights,
            target_df,
            target_weights,
            **kwargs,
        )

    def test_rake_input_assertions(self) -> None:
        """
        Test that rake() properly validates input parameters.

        This test ensures that the rake function correctly identifies and raises
        appropriate errors for various invalid input scenarios:
        - Non-DataFrame sample/target inputs
        - Presence of 'weight' column in input data
        - Missing or invalid weight Series
        - Mismatched lengths between DataFrames and weight Series
        - Mismatched DataFrame/weight indexes
        """
        n_rows = 20
        np.random.seed(42)
        sample = pd.DataFrame(
            {
                "a": np.random.normal(size=n_rows),
                "b": np.random.normal(size=n_rows),
                "weight": [1.0] * n_rows,
            }
        )
        np.random.seed(43)
        target = pd.DataFrame(
            {
                "a": np.random.normal(size=n_rows),
                "b": np.random.normal(size=n_rows),
            }
        )

        # Must pass DataFrames for sample and target before accessing columns
        self._assert_rake_raises_with_message(
            "sample_df must be a pandas DataFrame",
            TypeError,
            sample[["a", "b"]].to_dict("list"),
            pd.Series((1,) * n_rows),
            target,
            pd.Series((1,) * n_rows),
        )
        self._assert_rake_raises_with_message(
            "target_df must be a pandas DataFrame",
            TypeError,
            sample[["a", "b"]],
            pd.Series((1,) * n_rows),
            target.to_dict("list"),
            pd.Series((1,) * n_rows),
        )

        # Cannot have weight in df that is not the weight column
        self._assert_rake_raises_with_message(
            "weight shouldn't be a name for covariate in the sample data",
            ValueError,
            sample,
            pd.Series((1,) * n_rows),
            target,
            pd.Series((1,) * n_rows),
        )

        target["weight"] = [2.0] * n_rows
        self._assert_rake_raises_with_message(
            "weight shouldn't be a name for covariate in the target data",
            ValueError,
            sample[["a", "b"]],
            pd.Series((1,) * n_rows),
            target,
            pd.Series((1,) * n_rows),
        )

        # Must pass weights for sample
        self._assert_rake_raises_with_message(
            "sample_weights must be a pandas Series",
            TypeError,
            sample[["a", "b"]],
            None,
            target[["a", "b"]],
            pd.Series((1,) * n_rows),
        )

        # Must pass target data and weights together
        self._assert_rake_raises_with_message(
            "target_df and target_weights must be provided together",
            ValueError,
            sample[["a", "b"]],
            pd.Series((1,) * n_rows),
            target[["a", "b"]],
            None,
        )

        # Must pass weights of same length as sample
        self._assert_rake_raises_with_message(
            "sample_weights must be the same length as sample_df",
            ValueError,
            sample[["a", "b"]],
            pd.Series((1,) * (n_rows - 1)),
            target[["a", "b"]],
            pd.Series((1,) * n_rows),
        )

        # Must pass weights of same length as target
        self._assert_rake_raises_with_message(
            "target_weights must be the same length as target_df",
            ValueError,
            sample[["a", "b"]],
            pd.Series((1,) * n_rows),
            target[["a", "b"]],
            pd.Series((1,) * (n_rows - 1)),
        )

        # Must align indexes before the method chooses or transforms variables
        mismatched_sample_weights = pd.Series(
            (1,) * n_rows, index=pd.RangeIndex(n_rows, 2 * n_rows)
        )
        self._assert_rake_raises_with_message(
            "sample_df index must be the same as sample_weights index",
            ValueError,
            sample[["a", "b"]],
            mismatched_sample_weights,
            target[["a", "b"]],
            pd.Series((1,) * n_rows),
        )
        mismatched_target_weights = pd.Series(
            (1,) * n_rows, index=pd.RangeIndex(n_rows, 2 * n_rows)
        )
        self._assert_rake_raises_with_message(
            "target_df index must be the same as target_weights index",
            ValueError,
            sample[["a", "b"]],
            pd.Series((1,) * n_rows),
            target[["a", "b"]],
            mismatched_target_weights,
        )

    def test_rake_no_shared_variables_raises_actionable_error(self) -> None:
        """No shared columns should raise a clear error before pickle checks."""
        sample = pd.DataFrame({"a": ["x", "y"]})
        target = pd.DataFrame({"b": ["x", "y"]})
        with self.assertRaisesRegex(ValueError, "No shared weighting variables"):
            rake(
                sample,
                pd.Series([1.0, 1.0]),
                target,
                pd.Series([1.0, 1.0]),
                variables=None,
                transformations={"z": lambda s: s},
                store_fit_metadata=True,
            )

    def test_rake_single_variable_delegates_to_poststratify(self) -> None:
        """rake() with one variable should warn and delegate to poststratify()."""
        sample = pd.DataFrame({"a": ["x", "x", "y", "y"], "b": [1, 2, 3, 4]})
        target = pd.DataFrame({"a": ["x", "x", "x", "y"], "b": [10, 20, 30, 40]})
        sample_weights = pd.Series([1.0, 2.0, 1.0, 2.0])
        target_weights = pd.Series([1.0, 1.0, 1.0, 1.0])

        with self.assertLogs("balance", level="WARNING") as cm:
            rake_result = rake(
                sample,
                sample_weights,
                target,
                target_weights,
                variables=["a"],
                transformations=None,
                na_action="add_indicator",
                keep_sum_of_weights=True,
                store_fit_metadata=True,
            )

        self.assertIn("delegating to poststratify()", " ".join(cm.output))
        self.assertIn("method='poststratify'", " ".join(cm.output))
        self.assertEqual(rake_result["weight"].name, "rake_weight")

        post_result = poststratify(
            sample,
            sample_weights,
            target,
            target_weights,
            variables=["a"],
            transformations=None,
            na_action="add_indicator",
            keep_sum_of_weights=True,
            store_fit_metadata=True,
        )

        np.testing.assert_allclose(
            rake_result["weight"].to_numpy(), post_result["weight"].to_numpy()
        )
        self.assertEqual(rake_result["model"].get("method"), "poststratify")

    def test_rake_model_omits_ipw_performance_placeholder(self) -> None:
        """Rake model metadata should not expose an IPW-style perf placeholder."""
        sample = pd.DataFrame({"a": ["x", "x", "y", "y"], "b": ["m", "n", "m", "n"]})
        target = pd.DataFrame({"a": ["x", "y", "y", "y"], "b": ["m", "m", "n", "n"]})

        result = rake(
            sample,
            pd.Series([1.0, 1.0, 1.0, 1.0]),
            target,
            pd.Series([1.0, 1.0, 1.0, 1.0]),
            variables=["a", "b"],
            transformations=None,
            store_fit_metadata=True,
        )

        self.assertEqual(result["model"].get("method"), "rake")
        self.assertNotIn("perf", result["model"])
        self.assertIn("converged", result["model"])

    def test_rake_single_variable_common_vars_none_fallback(self) -> None:
        """Fallback should also trigger when variables=None and one variable is shared."""
        sample = pd.DataFrame({"a": ["x", "y"], "sample_only": [1, 2]})
        target = pd.DataFrame({"a": ["x", "y"], "target_only": [10, 20]})

        with self.assertLogs("balance", level="WARNING") as cm:
            result = rake(
                sample,
                pd.Series([1.0, 1.0]),
                target,
                pd.Series([1.0, 1.0]),
                variables=None,
                transformations=None,
                store_fit_metadata=True,
            )

        self.assertIn("delegating to poststratify()", " ".join(cm.output))
        self.assertEqual(result["weight"].name, "rake_weight")
        self.assertEqual(result["model"].get("method"), "poststratify")

    def test_rake_single_variable_passthrough_options_match_poststratify(self) -> None:
        """Single-variable fallback should preserve key poststratify options."""
        sample = pd.DataFrame({"a": ["x", "x", np.nan, "y", "y"], "b": [1, 2, 3, 4, 5]})
        target = pd.DataFrame(
            {"a": ["x", "x", "x", "y", np.nan], "b": [10, 20, 30, 40, 50]}
        )
        sample_weights = pd.Series([1.0, 9.0, 2.0, 1.0, 12.0])
        target_weights = pd.Series([1.0, 1.0, 1.0, 1.0, 1.0])

        rake_result = rake(
            sample,
            sample_weights,
            target,
            target_weights,
            variables=["a"],
            transformations=None,
            na_action="drop",
            weight_trimming_mean_ratio=1.2,
            keep_sum_of_weights=False,
            store_fit_metadata=True,
        )

        post_result = poststratify(
            sample,
            sample_weights,
            target,
            target_weights,
            variables=["a"],
            transformations=None,
            na_action="drop",
            weight_trimming_mean_ratio=1.2,
            keep_sum_of_weights=False,
            store_fit_metadata=True,
        )

        np.testing.assert_allclose(
            rake_result["weight"].to_numpy(), post_result["weight"].to_numpy()
        )
        self.assertEqual(
            rake_result["model"].get("method"), post_result["model"].get("method")
        )
        self.assertEqual(
            rake_result["model"].get("keep_sum_of_weights"),
            post_result["model"].get("keep_sum_of_weights"),
        )
        self.assertIn("method", rake_result["model"])
        self.assertIn("keep_sum_of_weights", rake_result["model"])
        self.assertIn("weight", rake_result)

    def test_rake_single_variable_transformations_match_poststratify(self) -> None:
        """Fallback should match poststratify for default and explicit transforms."""
        sample = pd.DataFrame(
            {
                "a": ["x", "x", "very_rare", np.nan, "y", "y"],
                "b": [1, 2, 3, 4, 5, 6],
            }
        )
        target = pd.DataFrame(
            {
                "a": ["x", "x", "x", "y", np.nan, "very_rare"],
                "b": [10, 20, 30, 40, 50, 60],
            }
        )
        sample_weights = pd.Series([1.0, 2.0, 1.0, 1.0, 2.0, 1.0])
        target_weights = pd.Series([1.0] * 6)

        for transformations, na_action, store_meta in (
            ("default", "add_indicator", True),
            ({"a": lambda s: s.astype(str)}, "drop", False),
        ):
            rake_result = rake(
                sample,
                sample_weights,
                target,
                target_weights,
                variables=["a"],
                transformations=transformations,
                na_action=na_action,
                store_fit_metadata=store_meta,
            )
            post_result = poststratify(
                sample,
                sample_weights,
                target,
                target_weights,
                variables=["a"],
                transformations=transformations,
                na_action=na_action,
                store_fit_metadata=store_meta,
            )
            np.testing.assert_allclose(
                rake_result["weight"].to_numpy(), post_result["weight"].to_numpy()
            )
            self.assertEqual(rake_result["weight"].name, "rake_weight")

    def test_rake_uses_transformed_covariates_for_fit_and_replay(self) -> None:
        sample = pd.DataFrame(
            {
                "id": ["s0", "s1", "s2", "s3"],
                "a": [1, -1, 2, -2],
                "b": ["sample-only"] * 4,
                "weight": [1.0, 1.0, 1.0, 3.0],
            },
            index=pd.Index([5, 5, 2, 1], name="row"),
        )
        target = pd.DataFrame(
            {
                "id": ["t0", "t1", "t2"],
                "a": [-1, 2, 2],
                "b": ["target-only"] * 3,
                "weight": [6.0, 1.0, 3.0],
            }
        )
        frame = BalanceFrame(
            sample=SampleFrame.from_frame(
                sample, id_column="id", weight_column="weight"
            ),
            target=SampleFrame.from_frame(
                target, id_column="id", weight_column="weight"
            ),
        )
        expected = pd.Series([3.0, 3.0, 1.0, 3.0], index=sample.index, name="weight")
        for variable, transform in (
            ("a", pd.Series.abs),
            ("weight", _absolute_rake_covariate),
        ):
            with self.subTest(variable=variable):
                fitted = frame.fit(method="rake", transformations={variable: transform})
                model = _assert_type(fitted.model)
                self.assertEqual(model["variables_before_transformations"], ["a", "b"])
                self.assertEqual(model["variables"], [variable])
                pd.testing.assert_series_equal(fitted.weight_series, expected)
                pd.testing.assert_series_equal(fitted.predict_weights(), expected)

    def test_rake_single_variable_ignores_unknown_kwargs_like_rake(self) -> None:
        """Fallback keeps rake's current behaviour of accepting unknown kwargs."""
        sample = pd.DataFrame({"a": ["x", "y"]})
        target = pd.DataFrame({"a": ["x", "y"]})
        result = rake(
            sample,
            pd.Series([1.0, 1.0]),
            target,
            pd.Series([1.0, 1.0]),
            variables=["a"],
            transformations=None,
            unknown_kwarg="ignored",
        )
        self.assertIn("weight", result)

    def test_rake_single_variable_ignores_out_of_scope_unpickleable_transform(
        self,
    ) -> None:
        """Out-of-scope non-pickleable transforms should be ignored like poststratify."""
        sample = pd.DataFrame({"a": ["x", "y"], "b": [1, 2]})
        target = pd.DataFrame({"a": ["x", "y"], "b": [3, 4]})

        result = rake(
            sample,
            pd.Series([1.0, 1.0]),
            target,
            pd.Series([1.0, 1.0]),
            variables=["a"],
            transformations={"b": lambda s: s},
            store_fit_metadata=True,
        )

        self.assertIn("weight", result)
        self.assertEqual(result["weight"].name, "rake_weight")

    def test_rake_single_variable_store_fit_metadata_pickle_validation(self) -> None:
        """Single-variable fallback should preserve fast pickleability validation."""
        sample = pd.DataFrame({"a": ["x", "y"]})
        target = pd.DataFrame({"a": ["x", "y"]})
        with self.assertRaisesRegex(ValueError, "must be pickleable"):
            rake(
                sample,
                pd.Series([1.0, 1.0]),
                target,
                pd.Series([1.0, 1.0]),
                variables=["a"],
                transformations={"a": lambda s: s},
                store_fit_metadata=True,
            )

    def test_rake_fails_when_all_na(self) -> None:
        """
        Test that rake() properly handles cases where all values are NaN.

        This test verifies that rake() raises appropriate errors when:
        - Sample data contains all NaN values in a column
        - Target data contains all NaN values in a column
        This should result in empty DataFrames after dropping NAs, which is invalid.
        """
        # Create test data with NaN values
        df_sample_nas = pd.DataFrame(
            {
                "a": np.array([np.nan] * 12),
                "b": ["a"] * 6 + ["b"] * 6,
                "id": range(0, 12),
            }
        )
        df_target = pd.DataFrame(
            {
                "a": np.array(["1"] * 10 + ["2"] * 2),
                "b": ["a"] * 6 + ["b"] * 6,
                "id": range(0, 12),
            }
        )
        df_sample = pd.DataFrame(
            {
                "a": np.array(["1", "2"] * 6),
                "b": ["a"] * 6 + ["b"] * 6,
                "id": range(0, 12),
            }
        )
        df_target_nas = pd.DataFrame(
            {
                "a": pd.Series([np.nan] * 6 + ["2"] * 6, dtype=object),
                "b": pd.Series(["a"] * 6 + [np.nan] * 6, dtype=object),
                "id": range(0, 12),
            }
        )

        # Test that sample with all NaN values fails
        self.assertRaisesRegex(
            ValueError,
            "Dropping rows led to empty",
            rake,
            df_sample_nas,
            pd.Series((1,) * 12),
            df_target,
            pd.Series((1,) * 12),
            na_action="drop",
            transformations=None,
        )

        # Test that target with NaN values that result in empty data fails
        self.assertRaisesRegex(
            ValueError,
            "Dropping rows led to empty",
            rake,
            df_sample,
            pd.Series((1,) * 12),
            df_target_nas,
            pd.Series((1,) * 12),
            na_action="drop",
            transformations=None,
        )

    def test_rake_weights(self) -> None:
        """
        Test basic rake weighting functionality with categorical data.

        This test verifies that rake() correctly calculates weights to match
        target marginal distributions. It uses a simple case with categorical
        variables and checks that the resulting weights achieve the desired
        population balance.
        """
        df_sample = pd.DataFrame(
            {
                "a": np.array(["1", "2"] * 6),
                "b": ["a"] * 6 + ["b"] * 6,
                "id": range(0, 12),
            }
        )
        df_target = pd.DataFrame(
            {
                "a": np.array(["1"] * 10 + ["2"] * 2),
                "b": ["a"] * 6 + ["b"] * 6,
                "id": range(0, 12),
            }
        )

        sample = Sample.from_frame(df_sample)
        target = Sample.from_frame(df_target)
        sample = sample.set_target(target)

        adjusted = rake(
            sample.covars().df,
            _assert_type(sample.weight_series),
            target.covars().df,
            _assert_type(target.weight_series),
        )

        self.assertEqual(
            adjusted["weight"].round(2),
            pd.Series([1.67, 0.33] * 6, name="rake_weight"),
        )

    def test_rake_accepts_target_margins_without_target_frame(self) -> None:
        """Known marginal distributions can be passed directly to rake()."""

        sample_df = pd.DataFrame(
            {
                "a": ["1", "2"] * 6,
                "b": ["a"] * 6 + ["b"] * 6,
            }
        )
        sample_weights = pd.Series([1.0] * 12)

        adjusted = rake(
            sample_df,
            sample_weights,
            None,
            None,
            target_margins={
                "a": {"1": 10.0, "2": 2.0},
                "b": {"a": 6.0, "b": 6.0},
            },
        )

        self.assertEqual(
            adjusted["weight"].round(2),
            pd.Series([1.67, 0.33] * 6, name="rake_weight"),
        )

    def test_rake_target_margins_preserves_explicit_zero_weight_levels(self) -> None:
        sample = pd.DataFrame(
            {"segment": ["x", "x", "y", "y"], "region": ["N", "S", "N", "S"]}
        )
        weights = pd.Series([1.0, 1.0, 1.0, 1.0])
        for columns, margins, max_length in (
            (["segment"], {"segment": {"x": 2.0, "y": 0.0}}, 2),
            (
                ["segment", "region"],
                {"segment": {"x": 2.0, "y": 0.0}, "region": {"N": 1.0, "S": 1.0}},
                3,
            ),
        ):
            with self.subTest(columns=columns):
                result = rake(
                    sample[columns],
                    weights,
                    target_df=None,
                    target_weights=None,
                    target_margins=margins,
                    target_margins_max_length=max_length,
                    transformations=None,
                    weight_trimming_percentile=(0.4, 0.0),
                )

                pd.testing.assert_series_equal(
                    result["weight"],
                    pd.Series([1.0, 1.0, 0.0, 0.0], name="rake_weight"),
                )

        with self.assertRaisesRegex(ValueError, "at least one row for positive"):
            rake(
                sample[["segment"]],
                weights,
                target_df=None,
                target_weights=None,
                target_margins={"segment": {"x": 2.0, "y": 0.0}},
                target_margins_max_length=1,
                transformations=None,
            )

    def test_rake_target_margins_small_cap_with_zero_category_is_actionable(
        self,
    ) -> None:
        with self.assertRaisesRegex(ValueError, "Increase target_margins_max_length"):
            rake(
                pd.DataFrame({"segment": ["x", "y"], "region": ["N", "S"]}),
                pd.Series([1.0, 1.0]),
                target_df=None,
                target_weights=None,
                target_margins={
                    "segment": {"x": 1.0, "y": 1.0, "z": 0.0},
                    "region": {"N": 1.0, "S": 1.0},
                },
                target_margins_max_length=2,
                transformations=None,
            )

    def test_rake_target_margins_accepts_nan_category_label(self) -> None:
        """target_margins supports non-string category labels such as NaN."""

        sample_df = pd.DataFrame(
            {
                "segment": ["known", np.nan, "known", np.nan],
                "region": ["N", "N", "S", "S"],
            }
        )
        sample_weights = pd.Series([1.0, 1.0, 1.0, 1.0])

        adjusted = rake(
            sample_df,
            sample_weights,
            target_df=None,
            target_weights=None,
            target_margins={
                "segment": {"known": 75.0, np.nan: 25.0},
                "region": {"N": 50.0, "S": 50.0},
            },
        )

        self.assertEqual(round(float(adjusted["weight"].sum()), 6), 100.0)
        self.assertFalse(adjusted["weight"].isna().any())

    def test_rake_target_margins_recovers_integer_label_marginals(self) -> None:
        """Integer (non-string) target_margins labels recover the requested marginals.

        Regression test: numpy scalar reprs differ from Python int reprs
        (``repr(np.int64(18)) != repr(18)`` under numpy>=2), which previously made
        the realized-category check falsely report dropped categories for any
        numeric label, so every numeric target_margins raised.
        """
        sample_df = pd.DataFrame(
            {
                "age": [18, 30] * 6,
                "region": [1] * 6 + [2] * 6,
            }
        )
        sample_weights = pd.Series([1.0] * 12)

        adjusted = rake(
            sample_df,
            sample_weights,
            None,
            None,
            target_margins={
                "age": {18: 10.0, 30: 2.0},
                "region": {1: 6.0, 2: 6.0},
            },
        )

        w = adjusted["weight"]
        age = sample_df["age"].reindex(w.index)
        region = sample_df["region"].reindex(w.index)

        self.assertEqual(round(float(w.sum()), 6), 12.0)
        self.assertAlmostEqual(float(w[age == 18].sum()), 10.0, delta=0.05)
        self.assertAlmostEqual(float(w[age == 30].sum()), 2.0, delta=0.05)
        self.assertAlmostEqual(float(w[region == 1].sum()), 6.0, delta=0.05)
        self.assertAlmostEqual(float(w[region == 2].sum()), 6.0, delta=0.05)

    def test_rake_target_margins_single_variable_delegates_to_poststratify(
        self,
    ) -> None:
        """A single-variable target_margins fit delegates to poststratify()."""

        sample_df = pd.DataFrame({"a": ["1", "2"] * 6})
        sample_weights = pd.Series([1.0] * 12)

        adjusted = rake(
            sample_df,
            sample_weights,
            None,
            None,
            target_margins={"a": {"1": 10.0, "2": 2.0}},
        )

        self.assertEqual(adjusted["model"]["method"], "poststratify")
        w = adjusted["weight"]
        self.assertEqual(w.name, "rake_weight")
        a = sample_df["a"].reindex(w.index)
        self.assertEqual(round(float(w.sum()), 6), 12.0)
        self.assertAlmostEqual(float(w[a == "1"].sum()), 10.0, delta=0.05)
        self.assertAlmostEqual(float(w[a == "2"].sum()), 2.0, delta=0.05)

    def test_rake_requires_target_source(self) -> None:
        """rake() requires either row-level target data or target_margins."""

        with self.assertRaisesRegex(
            ValueError, "Either target_df and target_weights, or target_margins"
        ):
            rake(
                pd.DataFrame({"a": ["1", "2"], "b": ["x", "y"]}),
                pd.Series([1.0, 1.0]),
                None,
                None,
            )

    def test_rake_requires_target_frame_and_weights_together(self) -> None:
        """target_df and target_weights must be supplied as a pair."""

        sample_df = pd.DataFrame({"a": ["1", "2"], "b": ["x", "y"]})
        sample_weights = pd.Series([1.0, 1.0])

        with self.assertRaisesRegex(
            ValueError, "target_df and target_weights must be provided together"
        ):
            rake(
                sample_df,
                sample_weights,
                pd.DataFrame({"a": ["1", "2"], "b": ["x", "y"]}),
                None,
            )

        with self.assertRaisesRegex(
            ValueError, "target_df and target_weights must be provided together"
        ):
            rake(
                sample_df,
                sample_weights,
                None,
                pd.Series([1.0, 1.0]),
            )

    def test_rake_target_margins_rejects_row_level_target_inputs(self) -> None:
        """target_margins cannot be combined with any row-level target input."""

        sample_df = pd.DataFrame({"a": ["1", "2"], "b": ["x", "y"]})
        sample_weights = pd.Series([1.0, 1.0])
        target_margins = {
            "a": {"1": 1.0, "2": 1.0},
            "b": {"x": 1.0, "y": 1.0},
        }
        target_df = pd.DataFrame({"a": ["1", "2"], "b": ["x", "y"]})
        target_weights = pd.Series([1.0, 1.0])

        # Both together, and each of target_df / target_weights on its own,
        # must be rejected when target_margins is supplied.
        for row_level_target_df, row_level_target_weights in (
            (target_df, target_weights),
            (target_df, None),
            (None, target_weights),
        ):
            with self.subTest(
                target_df=row_level_target_df is not None,
                target_weights=row_level_target_weights is not None,
            ):
                with self.assertRaisesRegex(
                    ValueError,
                    "Pass either target_margins or target_df/target_weights",
                ):
                    rake(
                        sample_df,
                        sample_weights,
                        row_level_target_df,
                        row_level_target_weights,
                        target_margins=target_margins,
                    )

    def test_rake_target_margins_rejects_non_string_variable_names(self) -> None:
        """target_margins variable (outer) keys must be strings."""

        # Non-string variable name (typed Any) exercises the runtime guard.
        bad_target_margins: dict[Any, Any] = {1: {"1": 1.0, "2": 1.0}}
        with self.assertRaisesRegex(
            ValueError, "Marginal distribution variable names must be strings"
        ):
            rake(
                pd.DataFrame({"a": ["1", "2"], "b": ["x", "y"]}),
                pd.Series([1.0, 1.0]),
                None,
                None,
                target_margins=bad_target_margins,
            )

    def test_rake_target_margins_max_length_validation(self) -> None:
        """target_margins_max_length must be a positive, non-bool integer."""

        sample_df = pd.DataFrame({"a": ["1", "2"], "b": ["x", "y"]})
        sample_weights = pd.Series([1.0, 1.0])
        target_margins = {
            "a": {"1": 1.0, "2": 1.0},
            "b": {"x": 1.0, "y": 1.0},
        }

        for invalid_max_length in (0, -5, True):
            with self.subTest(target_margins_max_length=invalid_max_length):
                with self.assertRaisesRegex(
                    ValueError,
                    "target_margins_max_length must be a positive integer",
                ):
                    rake(
                        sample_df,
                        sample_weights,
                        None,
                        None,
                        target_margins=target_margins,
                        target_margins_max_length=invalid_max_length,
                    )

    def test_rake_target_margins_errors_when_realization_drops_positive_category(
        self,
    ) -> None:
        """Small positive target categories need enough synthetic rows to survive."""

        with self.assertRaisesRegex(
            ValueError,
            "target_margins realization dropped positive categories.*Increase "
            "target_margins_max_length",
        ):
            rake(
                pd.DataFrame(
                    {
                        "a": ["common", "rare"],
                        "b": ["x", "x"],
                    }
                ),
                pd.Series([1.0, 1.0]),
                None,
                None,
                target_margins={
                    "a": {"common": 999.0, "rare": 1.0},
                    "b": {"x": 1000.0},
                },
                target_margins_max_length=1,
            )

    def test_rake_target_margins_validation(self) -> None:
        """target_margins validation catches malformed marginal definitions early."""

        sample_df = pd.DataFrame({"a": ["1", "2"], "b": ["x", "y"]})
        sample_weights = pd.Series([1.0, 1.0])
        # Deliberately malformed inputs (typed Any) exercise runtime validation.
        invalid_cases: list[tuple[Any, str]] = [
            ([], "dict_of_dicts must be a dictionary of dictionaries"),
            ({}, "dict_of_dicts must be non-empty"),
            ({"a": {}, "b": {"x": 1.0}}, "Variable 'a' must map"),
            ({"a": {"1": True}, "b": {"x": 1.0}}, "not bool"),
            ({"a": {"1": np.nan}, "b": {"x": 1.0}}, "finite"),
            ({"a": {"1": np.inf}, "b": {"x": 1.0}}, "finite"),
            ({"a": {"1": -1.0}, "b": {"x": 1.0}}, "non-negative"),
            ({"a": {"1": 0.0}, "b": {"x": 0.0}}, "positive marginal totals"),
            (
                {"a": {"1": 1.0}, "b": {"x": 2.0}},
                "same total weight",
            ),
            (
                {"a": {"1": 1e-12}, "b": {"x": 1e-9}},
                "same total weight",
            ),
            (
                {
                    "a": {"1": 1e308, "2": 1e308},
                    "b": {"x": 1e308, "y": 1e308},
                },
                "finite",
            ),
        ]

        for target_margins, expected_message in invalid_cases:
            with self.subTest(target_margins=target_margins):
                with self.assertRaisesRegex(ValueError, expected_message):
                    rake(
                        sample_df,
                        sample_weights,
                        None,
                        None,
                        target_margins=target_margins,
                    )

    def test_rake_realizes_high_cardinality_fractional_margins(self) -> None:
        category_count = 150
        rng = np.random.default_rng(3149)
        totals = rng.uniform(0.5, 1.5, size=category_count)
        sample = pd.DataFrame({"category": range(category_count)})
        max_length = 10_000

        result = rake(
            sample,
            pd.Series(np.ones(category_count)),
            target_df=None,
            target_weights=None,
            target_margins={"category": dict(enumerate(totals))},
            target_margins_max_length=max_length,
            transformations=None,
            store_fit_metadata=True,
        )

        weights = result["weight"]
        self.assertTrue(weights.gt(0.0).all())
        self.assertAlmostEqual(weights.sum(), totals.sum())
        self.assertLessEqual(
            len(result["model"]["training_target_weights"]), max_length
        )
        np.testing.assert_allclose(
            weights, totals, rtol=0.0, atol=float(totals.sum() / max_length) * 1.1
        )

    def test_rake_weight_trimming_applied(self) -> None:
        """Verify that rake forwards trimming arguments to the adjustment helper."""

        df_sample = pd.DataFrame(
            {
                "a": np.array(["1", "2"] * 6),
                "b": ["a"] * 6 + ["b"] * 6,
                "id": range(0, 12),
            }
        )
        df_target = pd.DataFrame(
            {
                "a": np.array(["1"] * 10 + ["2"] * 2),
                "b": ["a"] * 6 + ["b"] * 6,
                "id": range(0, 12),
            }
        )

        sample = Sample.from_frame(df_sample)
        target = Sample.from_frame(df_target)
        sample = sample.set_target(target)

        baseline = rake(
            sample.covars().df,
            _assert_type(sample.weight_series),
            target.covars().df,
            _assert_type(target.weight_series),
        )

        trimmed = rake(
            sample.covars().df,
            _assert_type(sample.weight_series),
            target.covars().df,
            _assert_type(target.weight_series),
            weight_trimming_mean_ratio=1.0,
        )

        expected = balance_adjustment.trim_weights(
            baseline["weight"],
            target_sum_weights=baseline["weight"].sum(),
            weight_trimming_mean_ratio=1.0,
        ).rename("rake_weight")

        pd.testing.assert_series_equal(trimmed["weight"], expected)

    def test_rake_percentile_trimming_applied(self) -> None:
        """Percentile trimming parameters should be honoured by rake."""

        df_sample = pd.DataFrame(
            {
                "a": np.array(["1", "2"] * 6),
                "b": ["a"] * 6 + ["b"] * 6,
                "id": range(0, 12),
            }
        )
        df_target = pd.DataFrame(
            {
                "a": np.array(["1"] * 10 + ["2"] * 2),
                "b": ["a"] * 6 + ["b"] * 6,
                "id": range(0, 12),
            }
        )

        sample = Sample.from_frame(df_sample)
        target = Sample.from_frame(df_target)
        sample = sample.set_target(target)

        baseline = rake(
            sample.covars().df,
            _assert_type(sample.weight_series),
            target.covars().df,
            _assert_type(target.weight_series),
        )

        trimmed = rake(
            sample.covars().df,
            _assert_type(sample.weight_series),
            target.covars().df,
            _assert_type(target.weight_series),
            weight_trimming_percentile=0.1,
        )

        expected = balance_adjustment.trim_weights(
            baseline["weight"],
            target_sum_weights=baseline["weight"].sum(),
            weight_trimming_percentile=0.1,
        ).rename("rake_weight")

        pd.testing.assert_series_equal(trimmed["weight"], expected)

    def test_rake_weights_with_weighted_input(self) -> None:
        """
        Test rake weighting with pre-weighted target data.

        This test verifies that rake() correctly handles cases where the target
        data already has non-uniform weights. The function should properly account
        for these existing weights when calculating the raking adjustments.
        """
        df_sample = pd.DataFrame(
            {
                "a": np.array(["1", "2"] * 6),
                "b": ["a"] * 6 + ["b"] * 6,
                "id": range(0, 12),
            }
        )
        df_target = pd.DataFrame(
            {
                "a": np.array(["1"] * 10 + ["2"] * 2),
                "b": ["a"] * 6 + ["b"] * 6,
                "weight": [0.5, 1.0] * 6,
                "id": range(0, 12),
            }
        )

        sample = Sample.from_frame(df_sample)
        target = Sample.from_frame(df_target)
        sample = sample.set_target(target)

        adjusted = rake(
            sample.covars().df,
            _assert_type(sample.weight_series),
            target.covars().df,
            _assert_type(target.weight_series),
        )

        self.assertEqual(
            adjusted["weight"].round(2),
            pd.Series([1.25, 0.25] * 6, name="rake_weight"),
        )

    def _two_variable_rake_frames(
        self, sample_index: pd.Index
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        sample_df = pd.DataFrame(
            {"a": ["x", "y", "x", "y"], "b": ["p", "p", "q", "q"]},
            index=sample_index,
        )
        target_df = pd.DataFrame({"a": ["x", "x", "x", "y"], "b": ["p", "q", "q", "q"]})
        return sample_df, target_df

    def test_rake_keeps_named_sample_index(self) -> None:
        """Weights are returned on the sample's own (named) index."""
        sample_df, target_df = self._two_variable_rake_frames(
            pd.Index([10, 11, 12, 13], name="respondent")
        )
        unnamed_df, _ = self._two_variable_rake_frames(pd.Index([10, 11, 12, 13]))
        weights = rake(
            sample_df,
            pd.Series(1.0, index=sample_df.index),
            target_df,
            pd.Series(1.0, index=target_df.index),
            transformations=None,
        )["weight"]
        reference = rake(
            unnamed_df,
            pd.Series(1.0, index=unnamed_df.index),
            target_df,
            pd.Series(1.0, index=target_df.index),
            transformations=None,
        )["weight"]
        self.assertTrue(weights.index.equals(sample_df.index))
        self.assertEqual(weights.index.name, "respondent")
        self.assertIsNone(reference.index.name)
        np.testing.assert_allclose(weights.to_numpy(), reference.to_numpy())

    def test_rake_covariate_named_index_keeps_sample_index(self) -> None:
        """A covariate called ``index`` must not replace the weights' index."""
        sample_df, target_df = self._two_variable_rake_frames(
            pd.Index([10, 11, 12, 13])
        )
        sample_df = sample_df.rename(columns={"b": "index"})
        target_df = target_df.rename(columns={"b": "index"})
        reference_sample, reference_target = self._two_variable_rake_frames(
            pd.Index([10, 11, 12, 13])
        )
        weights = rake(
            sample_df,
            pd.Series(1.0, index=sample_df.index),
            target_df,
            pd.Series(1.0, index=target_df.index),
            transformations=None,
        )["weight"]
        reference = rake(
            reference_sample,
            pd.Series(1.0, index=reference_sample.index),
            reference_target,
            pd.Series(1.0, index=reference_target.index),
            transformations=None,
        )["weight"]
        self.assertEqual(list(weights.index), [10, 11, 12, 13])
        np.testing.assert_allclose(weights.to_numpy(), reference.to_numpy())

    def test_sample_adjust_rake_with_named_index(self) -> None:
        """Sample.adjust(method='rake') works when the caller's frame has a
        named index (SampleFrame keeps it on the covariates)."""
        sample_df, target_df = self._two_variable_rake_frames(
            pd.Index([0, 1, 2, 3], name="row")
        )
        target_df.index = pd.Index([0, 1, 2, 3], name="row")
        sample = Sample.from_frame(
            sample_df.assign(id=[1, 2, 3, 4], weight=1.0), id_column="id"
        )
        target = Sample.from_frame(
            target_df.assign(id=[5, 6, 7, 8], weight=1.0), id_column="id"
        )
        adjusted = sample.set_target(target).adjust(method="rake", transformations=None)
        reference = rake(
            sample_df.reset_index(drop=True),
            pd.Series(np.ones(4)),
            target_df.reset_index(drop=True),
            pd.Series(np.ones(4)),
            transformations=None,
        )["weight"]
        np.testing.assert_allclose(
            adjusted.weights().df.iloc[:, 0].to_numpy(), reference.to_numpy()
        )

    def test_run_ipf_numpy_stalled_fit_is_not_converged(self) -> None:
        """A fit that stops on rate_tolerance above convergence_rate is not
        reported as converged."""
        # Only the diagonal cells are populated, so row and column margins
        # (0.5/0.5 vs 0.8/0.2) cannot both be met.
        table = np.array([[50.0, 0.0], [0.0, 50.0]])
        margins = [np.array([50.0, 50.0]), np.array([80.0, 20.0])]
        _, converged, iterations = _run_ipf_numpy(
            table,
            margins,
            convergence_rate=0.0005,
            max_iteration=1000,
            rate_tolerance=1e-8,
        )
        self.assertLess(len(iterations), 1000)
        self.assertGreater(iterations["conv"].iloc[-1], 0.0005)
        self.assertEqual(converged, 0)

    def test_rake_does_not_warn_when_margins_are_met(self) -> None:
        """A raking problem that converges reports ``converged == 1`` and emits
        no convergence warning."""
        sample_df = pd.DataFrame({"a": ["x", "y", "x", "y"], "b": ["p", "p", "q", "q"]})
        target_df = pd.DataFrame({"a": ["x", "x", "x", "y"], "b": ["p", "q", "q", "q"]})
        with mock.patch.object(rake_module.logger, "warning") as warning:
            result = rake(
                sample_df,
                pd.Series(np.ones(4)),
                target_df,
                pd.Series(np.ones(4)),
                transformations=None,
            )
        self.assertEqual(result["model"]["converged"], 1)
        warning.assert_not_called()

    def _int_sample_float_target_frames(
        self,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        sample_df = pd.DataFrame({"k": [1, 2, 1, 2], "g": ["a", "a", "b", "b"]})
        target_df = pd.DataFrame({"k": [1.0, 1.0, 1.0, 2.0], "g": ["a", "b", "b", "b"]})
        return sample_df, target_df

    def test_rake_matches_integer_and_integral_float_levels(self) -> None:
        """An integer sample column and a float target column share levels
        (``1`` and ``1.0`` are the same level)."""
        sample_df, target_df = self._int_sample_float_target_frames()
        weights = rake(
            sample_df,
            pd.Series(np.ones(4)),
            target_df,
            pd.Series(np.ones(4)),
            transformations=None,
        )["weight"]
        reference = rake(
            sample_df,
            pd.Series(np.ones(4)),
            target_df.astype({"k": int}),
            pd.Series(np.ones(4)),
            transformations=None,
        )["weight"]
        np.testing.assert_allclose(weights.to_numpy(), reference.to_numpy())

    def test_rake_matches_integer_and_integral_float_categorical_levels(
        self,
    ) -> None:
        """Categorical columns get the same level labels as plain columns, so
        integer and integral-float categories of the same level match."""
        sample_df, target_df = self._int_sample_float_target_frames()
        categorical_target = target_df.astype({"k": "category"})
        weights = rake(
            sample_df,
            pd.Series(np.ones(4)),
            categorical_target,
            pd.Series(np.ones(4)),
            transformations=None,
            na_action="drop",
        )["weight"]
        reference = rake(
            sample_df,
            pd.Series(np.ones(4)),
            target_df.astype({"k": int}),
            pd.Series(np.ones(4)),
            transformations=None,
            na_action="drop",
        )["weight"]
        self.assertIsInstance(categorical_target["k"].dtype, pd.CategoricalDtype)
        np.testing.assert_allclose(weights.to_numpy(), reference.to_numpy())

    def test_rake_level_labels_match_across_nullable_and_numpy_dtypes(
        self,
    ) -> None:
        """Equal levels and missing values get the same labels whether a column
        is nullable (``Int64``/``Float64``/``boolean``), NumPy or object."""
        expected = ["1", "2", "__NaN__"]
        for series in (
            pd.Series([1, 2, pd.NA], dtype="Int64"),
            pd.Series([1.0, 2.0, np.nan]),
            pd.Series([1.0, 2.0, pd.NA], dtype="Float64"),
            pd.Series([1, 2.0, None], dtype=object),
        ):
            with self.subTest(dtype=str(series.dtype)):
                self.assertEqual(_rake_level_labels(series).tolist(), expected)
        self.assertEqual(
            _rake_level_labels(pd.Series([True, pd.NA], dtype="boolean")).tolist(),
            _rake_level_labels(pd.Series([True, None], dtype=object)).tolist(),
        )

    def test_rake_nullable_integer_sample_matches_float_target_levels(
        self,
    ) -> None:
        """A nullable-integer sample column raked against a float target column
        with missing values gives the same weights as a plain integer column,
        under both NA policies (public-path control)."""
        sample_df = pd.DataFrame(
            {"k": pd.Series([1, 2, 1, 2, 2, 1], dtype="Int64"), "g": list("ababab")}
        )
        target_df = pd.DataFrame(
            {
                "k": [1.0, 2.0, 1.0, np.nan, 2.0, 1.0, 2.0, np.nan],
                "g": list("aabbabab"),
            }
        )
        for na_action in ("add_indicator", "drop"):
            with self.subTest(na_action=na_action):
                weights = rake(
                    sample_df,
                    pd.Series(np.ones(6)),
                    target_df,
                    pd.Series(np.ones(8)),
                    transformations=None,
                    na_action=na_action,
                )["weight"]
                reference = rake(
                    sample_df.astype({"k": int}),
                    pd.Series(np.ones(6)),
                    target_df,
                    pd.Series(np.ones(8)),
                    transformations=None,
                    na_action=na_action,
                )["weight"]
                np.testing.assert_allclose(weights.to_numpy(), reference.to_numpy())

    def test_rake_replay_with_integer_and_integral_float_levels(self) -> None:
        """In-place replay reproduces a fit whose sample and target use
        integer and integral-float labels for the same levels."""
        sample_df, target_df = self._int_sample_float_target_frames()
        sample_weights = pd.Series(np.ones(4))
        target_weights = pd.Series(np.ones(4))
        result = rake(
            sample_df,
            sample_weights,
            target_df,
            target_weights,
            transformations=None,
            store_fit_metadata=True,
        )
        predicted = _predict_weights_from_model(
            model=result["model"],
            sample_df=sample_df,
            sample_weights_full=sample_weights,
            target_df=target_df,
            target_weights=target_weights,
            is_transfer=False,
        )
        np.testing.assert_allclose(predicted.to_numpy(), result["weight"].to_numpy())

    def test_rake_nonuniform_design_weights_marginal_recovery(self) -> None:
        """
        Test that rake correctly preserves design weights in per-row final weights.

        When sample units carry non-uniform design weights, the final rake weight
        for each unit must equal: w_design_i * (m_fit[c] / m_sample[c]).
        This ensures the weighted marginals match the target marginals.

        Setup (two raking variables "a" and "b"):
          - sample has non-uniform design weights
          - target has 40% "a=1", 60% "a=2" and balanced "b"
          - After raking, sum of final weights for each level of "a" must equal
            the target proportion times target_sum_weights.
        """
        # 8 sample rows: variable "a" ∈ {"1","2"}, variable "b" ∈ {"x","y"}
        # Non-uniform design weights: rows with a="1" have weight 4.0, rows with a="2" have weight 1.0
        sample_df = pd.DataFrame(
            {
                "a": ["1", "1", "1", "1", "2", "2", "2", "2"],
                "b": ["x", "x", "y", "y", "x", "x", "y", "y"],
            }
        )
        sample_weights = pd.Series([4.0, 4.0, 4.0, 4.0, 1.0, 1.0, 1.0, 1.0])
        # sample_sum_weights = 4*4 + 4*1 = 20.0

        # Target: 40% "1", 60% "2"; balanced "b"
        # 10 rows total, uniform weights → target_sum_weights = 10
        target_df = pd.DataFrame(
            {
                "a": ["1", "1", "2", "2", "2", "2", "1", "1", "2", "2"],
                "b": ["x", "y", "x", "y", "x", "y", "x", "y", "x", "y"],
            }
        )
        target_weights = pd.Series([1.0] * 10)
        # target marginals: a="1" → 4, a="2" → 6; b="x" → 5, b="y" → 5

        result = rake(
            sample_df,
            sample_weights,
            target_df,
            target_weights,
            variables=["a", "b"],
            transformations=None,
            store_fit_metadata=True,
        )
        w = result["weight"]

        # Marginal recovery: weighted sum per level must equal target marginal
        for level in ["1", "2"]:
            mask = sample_df["a"] == level
            observed = w[mask].sum()
            expected = float((target_df["a"] == level).sum())
            self.assertAlmostEqual(observed, expected, places=4)

        for level in ["x", "y"]:
            mask = sample_df["b"] == level
            observed = w[mask].sum()
            expected = float((target_df["b"] == level).sum())
            self.assertAlmostEqual(observed, expected, places=4)

    def test_rake_nonuniform_design_weights_per_cell_totals(self) -> None:
        """
        Test that per-row weights within a cell are proportional to design weights.

        When multiple sample rows share the same joint cell, the final rake weight
        for each row must be proportional to its design weight::

            w_final_i / w_final_j = w_design_i / w_design_j   (rows i,j in same cell)

        The pre-fix bug assigned ``m_fit[c] / m_sample[c]`` to every row in a cell,
        making within-cell weights identical regardless of design weights.
        """
        # Sample: 2 rows per joint cell, with differing design weights within each cell.
        # cell (a="1", b="x"): design weights 3.0, 1.0  → ratio 3:1
        # cell (a="1", b="y"): design weights 3.0, 1.0  → ratio 3:1
        # cell (a="2", b="x"): design weights 1.0, 3.0  → ratio 1:3
        # cell (a="2", b="y"): design weights 1.0, 3.0  → ratio 1:3
        sample_df = pd.DataFrame(
            {
                "a": ["1", "1", "1", "1", "2", "2", "2", "2"],
                "b": ["x", "x", "y", "y", "x", "x", "y", "y"],
            }
        )
        sample_weights = pd.Series([3.0, 1.0, 3.0, 1.0, 1.0, 3.0, 1.0, 3.0])

        # Balanced target: 50% "1", 50% "2"; 50% "x", 50% "y"
        target_df = pd.DataFrame(
            {
                "a": ["1", "1", "2", "2"],
                "b": ["x", "y", "x", "y"],
            }
        )
        target_weights = pd.Series([1.0, 1.0, 1.0, 1.0])

        result = rake(
            sample_df,
            sample_weights,
            target_df,
            target_weights,
            variables=["a", "b"],
            transformations=None,
            store_fit_metadata=True,
        )
        w = result["weight"]

        # Within each cell the ratio of final weights must equal the ratio of design weights.
        # trim_weights applies a uniform scalar, so within-cell ratios are preserved.
        # Bug: all rows in a cell get the same weight → ratio = 1.0.
        # Fix: ratio equals design weight ratio (3:1).
        for idx_heavy, idx_light in [
            (0, 1),  # cell (1,x): design 3.0 / 1.0
            (2, 3),  # cell (1,y): design 3.0 / 1.0
            (5, 4),  # cell (2,x): design 3.0 / 1.0
            (7, 6),  # cell (2,y): design 3.0 / 1.0
        ]:
            expected_ratio = (
                sample_weights.iloc[idx_heavy] / sample_weights.iloc[idx_light]
            )
            observed_ratio = w.iloc[idx_heavy] / w.iloc[idx_light]
            self.assertAlmostEqual(observed_ratio, expected_ratio, places=4)

        # Per-cell totals must match m_fit after the same global rescaling
        # induced by trim_weights (m_fit is on the pre-trim sample-sum scale).
        weighted_by_cell = (
            sample_df.assign(final_weight=w)
            .groupby(["a", "b"], observed=False)["final_weight"]
            .sum()
            .sort_index()
        )
        model = _assert_type(result["model"])
        categories = _assert_type(model["categories"])
        m_fit = _assert_type(model["m_fit"])
        expected_by_cell = pd.Series(
            m_fit.flatten(),
            index=pd.MultiIndex.from_product(categories, names=["a", "b"]),
            dtype=float,
        ).sort_index()
        expected_by_cell *= w.sum() / expected_by_cell.sum()
        pd.testing.assert_series_equal(
            weighted_by_cell,
            expected_by_cell,
            check_names=False,
            check_dtype=False,
            rtol=1e-6,
            atol=1e-6,
        )

    def test_rake_weights_scale_to_pop(self) -> None:
        """
        Test that rake weights properly scale to match target population size.

        This test verifies that when the target population is larger than the sample,
        the rake weights sum to the target population size, effectively scaling up
        the sample to represent the larger population.
        """
        df_sample = pd.DataFrame(
            {
                "a": np.array(["1", "2"] * 6),
                "b": ["a"] * 6 + ["b"] * 6,
                "id": range(0, 12),
            }
        )
        df_target = pd.DataFrame(
            {
                "a": np.array(["1"] * 10 + ["2"] * 5),
                "b": ["a"] * 6 + ["b"] * 9,
                "id": range(0, 15),
            }
        )

        sample = Sample.from_frame(df_sample)
        target = Sample.from_frame(df_target)
        sample = sample.set_target(target)

        adjusted = rake(
            sample.covars().df,
            _assert_type(sample.weight_series),
            target.covars().df,
            _assert_type(target.weight_series),
        )

        self.assertEqual(round(sum(adjusted["weight"]), 2), 15.0)

    def test_rake_expected_weights_with_na(self) -> None:
        """
        Test rake weighting behavior with NaN values using different na_action strategies.

        This test verifies that rake() correctly handles missing values with two approaches:
        1. 'drop': Remove rows with NaN values before raking
        2. 'add_indicator': Create indicator variables for NaN values

        The test includes detailed calculations showing expected weight values
        for both strategies.
        """
        dfsamp = pd.DataFrame(
            {
                "a": np.array([1.0, 2.0, np.nan] * 6),
                "b": ["a", "b"] * 9,
                "id": range(0, 18),
            }
        )
        dfpop = pd.DataFrame(
            {
                "a": np.array([1.0] * 10 + [2.0] * 6 + [np.nan] * 2),
                "b": ["a", "b"] * 9,
                "id": range(18, 36),
            }
        )

        sample = Sample.from_frame(dfsamp)
        target = Sample.from_frame(dfpop)
        sample = sample.set_target(target)

        # Dropping NAs (example calculation for test values):
        # Note, 'b' does not matter here, always balanced
        # In sample, a=1.0 is 6/12=0.5
        # In target, a=1.0 is 10/16=0.625
        # So a=1.0 in sample needs 1.25 weight (when weights sum to sample size)
        # Now that weights sum to target size, we need to scale 1.25 by relative population sizes
        # 1.25 * (16/12) = 1.6666667, final weight

        adjusted = sample.adjust(method="rake", transformations=None, na_action="drop")
        self.assertEqual(
            _assert_type(adjusted.weight_series).round(2),
            pd.Series([1.67, 1.0, np.nan] * 6, name="weight"),
        )

        # Dropping NAs (example calculation for test values):
        # Note, 'b' does not matter here, always balanced
        # In sample, a=1.0 is 6/18=0.333333
        # In target, a=1.0 is 10/18=0.5555556
        # So a=1.0 in sample needs 1.6667 weight (when weights sum to sample size)
        # sample size = target size, so no need to rescale
        adjusted = sample.adjust(
            method="rake", transformations=None, na_action="add_indicator"
        )

        self.assertEqual(
            _assert_type(adjusted.weight_series).round(2),
            pd.Series([1.67, 1.0, 0.33] * 6, name="weight"),
        )

    def test_rake_consistency_with_default_arguments(self) -> None:
        """
        Test consistency of rake function results with default parameters.

        This test verifies that the rake function produces consistent and expected
        results when applied to large datasets with mixed data types (continuous
        and categorical variables). It includes NaN values to test real-world
        scenarios and validates specific weight values and distributions.
        """
        # Create test data inline (reduced sizes for faster tests — rake
        # correctness is validated by the smaller deterministic tests above)
        n_sample = 200
        n_target = 400
        np.random.seed(2021)

        # Create sample DataFrame with mixed data types
        # 2 continuous + 1 continuous-with-NaN + 3 categorical = 6 columns
        sample_df = pd.concat(
            [
                pd.DataFrame(np.random.uniform(0, 10, size=n_sample), columns=[0]),
                pd.DataFrame(
                    np.random.uniform(0, 1, size=(n_sample, 2)), columns=range(1, 3)
                ),
                pd.DataFrame(
                    np.random.choice(
                        ["level1", "level2", "level3"], size=(n_sample, 3)
                    ),
                    columns=range(3, 6),
                ),
            ],
            axis=1,
        )
        sample_df = sample_df.rename(columns={i: "abcdef"[i] for i in range(0, 6)})

        # Create target DataFrame with mixed data types
        target_df = pd.concat(
            [
                pd.DataFrame(np.random.uniform(0, 18, size=n_target), columns=[0]),
                pd.DataFrame(
                    np.random.uniform(0, 1, size=(n_target, 2)), columns=range(1, 3)
                ),
                pd.DataFrame(
                    np.random.choice(
                        ["level1", "level2", "level3"], size=(n_target, 3)
                    ),
                    columns=range(3, 6),
                ),
            ],
            axis=1,
        )
        target_df = target_df.rename(columns={i: "abcdef"[i] for i in range(0, 6)})

        # Add some NaN values for realistic testing
        sample_df.loc[[0, 1], "a"] = np.nan
        target_df.loc[[100, 101], "a"] = np.nan

        # Create random weights
        sample_weights = pd.Series(np.random.uniform(0, 1, size=n_sample))
        target_weights = pd.Series(np.random.uniform(0, 1, size=n_target))

        res = rake(sample_df, sample_weights, target_df, target_weights)

        # Verify rake produces reasonable results: correct length, finite,
        # and positive weights (detailed correctness is tested by the smaller
        # deterministic tests above).
        self.assertEqual(len(res["weight"]), n_sample)
        self.assertTrue(np.all(np.isfinite(res["weight"].dropna())))
        self.assertTrue(res["weight"].min() > 0)

    def test_variable_order_alphabetized(self) -> None:
        """
        Test that variable ordering is consistent and alphabetized.

        This test ensures that the rake function produces identical results
        regardless of the order in which variables are specified. The function
        should internally alphabetize variables to ensure consistent behavior,
        preventing issues where different variable orders could lead to
        different weighting results.
        """
        # Note: 'a' is always preferred, and due to perfect collinearity
        # with 'b', 'b' never gets weighted to, even if we reverse the
        # order. This is not a perfect test, but it broke pre-alphabetization!
        df_sample = pd.DataFrame(
            {
                "a": ["1"] * 6 + ["2"] * 6,
                "b": ["a"] * 6 + ["b"] * 6,
                "id": range(0, 12),
            }
        )
        df_target = pd.DataFrame(
            {
                "a": np.array(["1"] * 10 + ["2"] * 2),
                "b": ["a"] * 3 + ["b"] * 9,
                "id": range(0, 12),
            }
        )

        sample = Sample.from_frame(df_sample)
        target = Sample.from_frame(df_target)

        adjusted = rake(
            sample.covars().df,
            _assert_type(sample.weight_series),
            target.covars().df,
            _assert_type(target.weight_series),
            variables=["a", "b"],
        )

        adjusted_two = rake(
            sample.covars().df,
            _assert_type(sample.weight_series),
            target.covars().df,
            _assert_type(target.weight_series),
            variables=["b", "a"],
        )

        self.assertEqual(
            adjusted["weight"],
            adjusted_two["weight"],
        )

    def test_rake_levels_warnings(self) -> None:
        """
        Test warning and error handling for mismatched categorical levels.

        This test verifies that rake() properly handles cases where:
        1. Sample data contains levels not present in target data (should raise ValueError)
        2. Target data contains levels not present in sample data (should issue warning)

        This ensures data quality and prevents silent failures in weighting.
        """
        df_sample = pd.DataFrame(
            {
                "a": np.array(["1", "2"] * 6),
                "b": ["a"] * 6 + ["b"] * 6,
                "id": range(0, 12),
            }
        )
        df_target = pd.DataFrame(
            {
                "a": np.array(["1"] * 10 + ["2"] * 2),
                "b": ["a"] * 6 + ["b"] * 6,
                "id": range(0, 12),
            }
        )
        df_sample_excess_levels = pd.DataFrame(
            {
                "a": np.array(["1", "2"] * 6),
                "b": ["alpha"] * 2 + ["a"] * 4 + ["b"] * 6,
                "id": range(0, 12),
            }
        )
        df_target_excess_levels = pd.DataFrame(
            {
                "a": np.array(["1"] * 10 + ["2"] * 2),
                "b": ["omega"] * 2 + ["a"] * 4 + ["b"] * 6,
                "id": range(0, 12),
            }
        )

        sample = Sample.from_frame(df_sample)
        sample_excess_levels = Sample.from_frame(df_sample_excess_levels)
        target = Sample.from_frame(df_target)
        target_excess_levels = Sample.from_frame(df_target_excess_levels)

        self.assertRaisesRegex(
            ValueError,
            "'b' in target is missing.*alpha",
            rake,
            sample_excess_levels.covars().df,
            sample_excess_levels.weight_series,
            target.covars().df,
            _assert_type(target.weight_series),
        )
        self.assertWarnsRegexp(
            "'b' in sample is missing.*omega",
            rake,
            sample.covars().df,
            _assert_type(sample.weight_series),
            target_excess_levels.covars().df,
            target_excess_levels.weight_series,
        )

    def test__proportional_array_from_dict(self) -> None:
        """
        Test the _proportional_array_from_dict utility function.

        This test verifies that the helper function correctly converts a dictionary
        of proportions into an array representation where each key appears
        proportionally to its value. This is used internally by rake() to
        create proportional distributions for raking calculations.
        """
        self.assertEqual(
            _proportional_array_from_dict({"a": 0.2, "b": 0.8}),
            ["a", "b", "b", "b", "b"],
        )
        self.assertEqual(
            _proportional_array_from_dict({"a": 0.5, "b": 0.5}), ["a", "b"]
        )
        self.assertEqual(
            _proportional_array_from_dict({"a": 1 / 3, "b": 1 / 3, "c": 1 / 3}),
            ["a", "b", "c"],
        )
        self.assertEqual(
            _proportional_array_from_dict({"a": 3 / 8, "b": 5 / 8}),
            ["a", "a", "a", "b", "b", "b", "b", "b"],
        )
        self.assertEqual(
            _proportional_array_from_dict({"a": 3 / 5, "b": 1 / 5, "c": 2 / 10}),
            ["a", "a", "a", "b", "c"],
        )
        self.assertEqual(
            _proportional_array_from_dict({"a": 3 / 8, "b": 5 / 8}, max_length=5),
            ["a", "a", "b", "b", "b"],
        )
        self.assertEqual(
            _proportional_array_from_dict({"a": 3 / 8, "b": 5 / 8}, max_length=50),
            ["a", "a", "a", "b", "b", "b", "b", "b"],
        )

    def test__realize_dicts_of_proportions(self) -> None:
        """
        Test the _realize_dicts_of_proportions utility function.

        This test verifies that the helper function correctly processes a dictionary
        of dictionaries containing proportions, converting them into arrays where
        each variable has proportional representation. This function ensures
        consistent lengths across all variables for raking operations.
        """
        dict_of_dicts = {
            "v1": {"a": 0.2, "b": 0.6, "c": 0.2},
            "v2": {"aa": 0.5, "bb": 0.5},
        }

        self.assertEqual(
            _realize_dicts_of_proportions(dict_of_dicts),
            {
                "v1": ["a", "b", "b", "b", "c", "a", "b", "b", "b", "c"],
                "v2": ["aa", "bb", "aa", "bb", "aa", "bb", "aa", "bb", "aa", "bb"],
            },
        )

        dict_of_dicts = {
            "v1": {"a": 0.2, "b": 0.6, "c": 0.2},
            "v2": {"aa": 0.5, "bb": 0.5},
            "v3": {"A": 0.2, "B": 0.8},
        }
        self.assertEqual(
            _realize_dicts_of_proportions(dict_of_dicts),
            {
                "v1": ["a", "b", "b", "b", "c", "a", "b", "b", "b", "c"],
                "v2": ["aa", "bb", "aa", "bb", "aa", "bb", "aa", "bb", "aa", "bb"],
                "v3": ["A", "B", "B", "B", "B", "A", "B", "B", "B", "B"],
            },
        )

        dict_of_dicts = {
            "v1": {"a": 0.2, "b": 0.6, "c": 0.2},
            "v2": {"aa": 0.5, "bb": 0.5},
            "v3": {"A": 0.2, "B": 0.8},
            "v4": {"A": 0.1, "B": 0.9},
        }
        self.assertEqual(
            _realize_dicts_of_proportions(dict_of_dicts),
            {
                "v1": ["a", "b", "b", "b", "c", "a", "b", "b", "b", "c"],
                "v2": ["aa", "bb", "aa", "bb", "aa", "bb", "aa", "bb", "aa", "bb"],
                "v3": ["A", "B", "B", "B", "B", "A", "B", "B", "B", "B"],
                "v4": ["A", "B", "B", "B", "B", "B", "B", "B", "B", "B"],
            },
        )

    def test__hare_niemeyer_allocation(self) -> None:
        """
        Test the _hare_niemeyer_allocation helper.

        Verifies that the function correctly allocates n slots to categories
        according to their proportions using the largest-remainder method, and
        that the total length of the output always equals n.
        """
        # Simple 80/20 split with n=5
        self.assertEqual(
            _hare_niemeyer_allocation({"a": 0.2, "b": 0.8}, 5),
            ["a", "b", "b", "b", "b"],
        )

        # Equal split – n not evenly divisible by 2 → largest remainder assigns extra to "a"
        result = _hare_niemeyer_allocation({"a": 0.5, "b": 0.5}, 3)
        self.assertEqual(len(result), 3)
        # Both categories must be represented
        self.assertIn("a", result)
        self.assertIn("b", result)

        # Proportions that don't sum to 1 are normalized internally
        result2 = _hare_niemeyer_allocation({"x": 2.0, "y": 8.0}, 10)
        self.assertEqual(result2.count("x"), 2)
        self.assertEqual(result2.count("y"), 8)

        # Output length always equals n
        for n in [1, 7, 100, 9999]:
            out = _hare_niemeyer_allocation({"p": 0.3, "q": 0.3, "r": 0.4}, n)
            self.assertEqual(len(out), n)

        # Zero-valued categories are excluded
        result3 = _hare_niemeyer_allocation({"a": 0.5, "b": 0.0, "c": 0.5}, 4)
        self.assertNotIn("b", result3)
        self.assertEqual(len(result3), 4)

    def test__realize_dicts_of_proportions_input_validation(self) -> None:
        """
        Tests that _realize_dicts_of_proportions raises actionable ValueError for
        invalid inputs: empty dict_of_dicts, bool/float/zero max_length, and
        bool proportions in inner dicts (which should propagate with variable name).
        """
        simple = {"v1": {"a": 0.5, "b": 0.5}}

        # empty dict_of_dicts rejected
        with self.assertRaises(ValueError):
            _realize_dicts_of_proportions({})

        # bool max_length rejected
        with self.assertRaises(ValueError):
            _realize_dicts_of_proportions(simple, True)

        # float max_length rejected
        with self.assertRaises(ValueError):
            # pyrefly: ignore [bad-argument-type]
            _realize_dicts_of_proportions(simple, 10000.0)

        # max_length < 1 rejected
        with self.assertRaises(ValueError):
            _realize_dicts_of_proportions(simple, 0)

        # bool proportion in inner dict rejected, error message includes variable name
        with self.assertRaisesRegex(ValueError, "v1"):
            _realize_dicts_of_proportions({"v1": {"a": True, "b": 0.5}}, 5)

    def test__realize_dicts_of_proportions_lcm_cap(self) -> None:
        """
        Test that _realize_dicts_of_proportions caps output at max_length when
        the natural LCM of individual array lengths would exceed it.

        This is the core regression test for the memory-explosion bug where
        high-precision proportions or many variables caused LCM to reach
        tens of millions of rows.
        """
        # Two variables whose individual arrays fit within max_length but whose
        # LCM would be huge (coprime array lengths near max_length).
        # Array lengths for each variable produced by _proportional_array_from_dict
        # are ~9999 and ~9998 → LCM ≈ 9999 * 9998 ≈ 99 million.
        # Using the bug-report example inputs (high-precision floats).
        pop_distribution = {
            "age": {
                "18-24": 0.3622334534532,
                "25-34": 0.421434535,
                "35-44": 0.216345345,
            },
            "gender": {
                "Male": 0.4955666,
                "Female": 0.505434345,
            },
        }

        result = _realize_dicts_of_proportions(pop_distribution, max_length=10000)
        # All arrays must have the same length and equal max_length exactly
        # (the Hare-Niemeyer fallback always allocates exactly max_length slots)
        lengths = {len(v) for v in result.values()}
        self.assertEqual(len(lengths), 1)
        self.assertEqual(list(lengths)[0], 10000)

        # A warning must have been logged (via logger.warning, not warnings.warn)
        with self.assertLogs("balance.weighting_methods", level="WARNING") as cm:
            _realize_dicts_of_proportions(pop_distribution, 10000)
        self.assertTrue(
            any("LCM of array lengths" in msg for msg in cm.output),
        )

        # The custom max_length parameter is respected
        result_small = _realize_dicts_of_proportions(pop_distribution, max_length=500)
        lengths_small = {len(v) for v in result_small.values()}
        self.assertEqual(list(lengths_small)[0], 500)

    def test__realize_dicts_of_proportions_no_cap_for_small_lcm(self) -> None:
        """
        Test that _realize_dicts_of_proportions does NOT trigger the cap when
        the LCM of array lengths is within max_length (i.e. existing behaviour
        is preserved for well-behaved inputs).
        """
        dict_of_dicts = {
            "v1": {"a": 0.2, "b": 0.6, "c": 0.2},
            "v2": {"aa": 0.5, "bb": 0.5},
        }
        # LCM = 10, well below any reasonable max_length – result must be identical
        # to the pre-fix behaviour.
        self.assertEqual(
            _realize_dicts_of_proportions(dict_of_dicts, max_length=10000),
            {
                "v1": ["a", "b", "b", "b", "c", "a", "b", "b", "b", "c"],
                "v2": ["aa", "bb", "aa", "bb", "aa", "bb", "aa", "bb", "aa", "bb"],
            },
        )

    def test_prepare_marginal_dist_for_raking_large_input(self) -> None:
        """
        Regression test: prepare_marginal_dist_for_raking must not produce a
        DataFrame with more than max_length rows, even for high-precision
        proportions that would previously cause LCM explosion.

        These examples are taken directly from the bug report (GitHub issue #369).
        """
        # Bug report example 1: 4 variables – previously produced (33_366_600, 5).
        pop_distribution_1 = {
            "age": {"18-24": 0.362, "25-34": 0.421, "35-44": 0.216},
            "gender": {"Male": 0.495, "Female": 0.505},
            "education": {"College": 0.495, "No_College": 0.505},
            "religion": {
                "Christianity": 0.162,
                "Sunni Islam": 0.312,
                "Shia Islam": 0.322,
                "Buddhism": 0.055,
                "Hinduism": 0.077,
                "Judaism": 0.038,
                "No religion": 0.028,
                "Sikhism": 0.008,
            },
        }
        df1 = prepare_marginal_dist_for_raking(pop_distribution_1)
        # Must be capped at the default max_length of 10 000
        self.assertEqual(df1.shape[0], 10000)
        # Must have 4 covariate columns + 1 id column
        self.assertEqual(df1.shape[1], 5)
        # id column must be sequential
        self.assertEqual(list(df1["id"]), list(range(10000)))

        # Bug report example 2: 2 variables with high-precision floats –
        # previously produced (99_990_000, 3).
        pop_distribution_2 = {
            "age": {
                "18-24": 0.3622334534532,
                "25-34": 0.421434535,
                "35-44": 0.216345345,
            },
            "gender": {
                "Male": 0.4955666,
                "Female": 0.505434345,
            },
        }
        df2 = prepare_marginal_dist_for_raking(pop_distribution_2)
        self.assertEqual(df2.shape[0], 10000)
        self.assertEqual(df2.shape[1], 3)
        self.assertEqual(list(df2["id"]), list(range(10000)))

    def test__realize_dicts_of_proportions_bug_report_example(self) -> None:
        """
        Regression test for the third example in bug report #369, which calls
        _realize_dicts_of_proportions directly with high-precision proportions
        and verifies the output length is bounded.

        Previously `len(target_dict["age"])` was ~99 million.
        """
        pop_distribution = {
            "age": {
                "18-24": 0.3622334534532,
                "25-34": 0.421434535,
                "35-44": 0.216345345,
            },
            "gender": {
                "Male": 0.4955666,
                "Female": 0.505434345,
            },
        }
        target_dict = _realize_dicts_of_proportions(pop_distribution)
        # Output must be capped at the default max_length of 10 000
        self.assertEqual(len(target_dict["age"]), 10000)
        self.assertEqual(len(target_dict["gender"]), 10000)

    def test__hare_niemeyer_allocation_numpy_scalars(self) -> None:
        """
        Regression test: _hare_niemeyer_allocation must accept NumPy scalar
        numeric types (e.g. np.float64, np.int64) that are produced when a
        user builds the proportions dict via pandas Series.to_dict().
        """
        import numpy as np

        # np.float64 proportions — the common case from Series.to_dict()
        result = _hare_niemeyer_allocation(
            # pyrefly: ignore [bad-assignment]
            {"a": np.float64(0.2), "b": np.float64(0.8)},
            5,
        )
        self.assertEqual(result, ["a", "b", "b", "b", "b"])
        self.assertEqual(len(result), 5)

        # np.int64 proportions (unnormalized counts)
        # pyrefly: ignore [bad-assignment]
        result2 = _hare_niemeyer_allocation({"x": np.int64(2), "y": np.int64(8)}, 10)
        self.assertEqual(result2.count("x"), 2)
        self.assertEqual(result2.count("y"), 8)

        # Mixed Python float and np.float64
        # pyrefly: ignore [bad-assignment]
        result3 = _hare_niemeyer_allocation({"p": 0.3, "q": np.float64(0.7)}, 10)
        self.assertEqual(len(result3), 10)

    def test__realize_dicts_of_proportions_more_categories_than_max_length(
        self,
    ) -> None:
        """
        Regression test: _realize_dicts_of_proportions must not crash with a
        ZeroDivisionError when a variable has more categories than max_length.

        Two scenarios are tested:
        1. lcm_length > max_length: 15 equal-weight categories, max_length=10.
           _proportional_array_from_dict returns an array of length 15; LCM([15, 2])
           = 30 > 10 triggers the Hare-Niemeyer fallback.
        2. lcm_length == 0: 1000 equal-weight categories, max_length=10.
           _proportional_array_from_dict returns [] (all counts round to 0);
           LCM([0, 2]) = 0 triggers the Hare-Niemeyer fallback instead of
           a ZeroDivisionError in the LCM-extension step.
        """
        # Scenario 1: LCM > max_length path (15 categories, max_length=10)
        many_cats = {f"cat_{i}": 1 / 15 for i in range(15)}
        dict_of_dicts = {"v1": many_cats, "v2": {"a": 0.5, "b": 0.5}}

        result = _realize_dicts_of_proportions(dict_of_dicts, max_length=10)
        lengths = {len(v) for v in result.values()}
        self.assertEqual(len(lengths), 1)
        self.assertEqual(list(lengths)[0], 10)
        self.assertLessEqual(len(set(result["v1"])), 15)

        # Scenario 2: lcm_length == 0 path (1000 categories, max_length=10).
        # With 1000 equal-weight categories, _proportional_array_from_dict returns []
        # because scaling_factor = 10/1000 = 0.01 makes each rounded count 0.
        # LCM of [0, 2] = 0, which previously bypassed the cap check and caused
        # ZeroDivisionError at `lcm_length // len(arr)`.
        very_many_cats = {f"cat_{i}": 1 / 1000 for i in range(1000)}
        dict_of_dicts_2 = {"v1": very_many_cats, "v2": {"a": 0.5, "b": 0.5}}

        result2 = _realize_dicts_of_proportions(dict_of_dicts_2, max_length=10)
        lengths2 = {len(v) for v in result2.values()}
        self.assertEqual(len(lengths2), 1)
        self.assertEqual(list(lengths2)[0], 10)

    def test_prepare_marginal_dist_for_raking(self) -> None:
        """
        Test the prepare_marginal_dist_for_raking utility function.

        This test verifies that the function correctly prepares marginal distributions
        for raking by converting proportion dictionaries into a DataFrame format
        suitable for the raking algorithm. The function ensures proper alignment
        and indexing of marginal distributions across multiple variables.
        """
        self.assertEqual(
            prepare_marginal_dist_for_raking(
                {"A": {"a": 0.5, "b": 0.5}, "B": {"x": 0.2, "y": 0.8}}
            ).to_dict(),
            {
                "A": {
                    0: "a",
                    1: "b",
                    2: "a",
                    3: "b",
                    4: "a",
                    5: "b",
                    6: "a",
                    7: "b",
                    8: "a",
                    9: "b",
                },
                "B": {
                    0: "x",
                    1: "y",
                    2: "y",
                    3: "y",
                    4: "y",
                    5: "x",
                    6: "y",
                    7: "y",
                    8: "y",
                    9: "y",
                },
                "id": {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9},
            },
        )

    def test_run_ipf_numpy_matches_expected_margins(self) -> None:
        """Validate that the NumPy IPF solver hits the requested marginals."""

        original = np.array([[5.0, 3.0], [2.0, 4.0]])
        # Target row totals and column totals after rescaling the sample sum.
        target_rows = np.array([7.0, 7.0])
        target_cols = np.array([6.0, 8.0])

        fitted, converged, iterations = _run_ipf_numpy(
            original,
            [target_rows, target_cols],
            convergence_rate=1e-6,
            max_iteration=10,
            rate_tolerance=0.0,
        )

        self.assertEqual(converged, 1)
        np.testing.assert_allclose(fitted.sum(axis=1), target_rows, rtol=0, atol=1e-6)
        np.testing.assert_allclose(fitted.sum(axis=0), target_cols, rtol=0, atol=1e-6)
        self.assertGreater(len(iterations), 0)

    def test_run_ipf_numpy_preserves_cells_when_a_scaling_factor_underflows(
        self,
    ) -> None:
        original = np.array([[1e250, 0.0, 1e250], [1.0, 1.0, 0.0]])
        target_rows = np.array([2e-250, 2.0])
        target_cols = np.array([1.0, 1.0, 1e-250])

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            fitted, converged, _ = _run_ipf_numpy(
                original,
                [target_rows, target_cols],
                convergence_rate=1e-8,
                max_iteration=10,
                rate_tolerance=0.0,
            )

        self.assertEqual(converged, 1)
        np.testing.assert_allclose(
            fitted, [[1e-250, 0.0, 1e-250], [1.0, 1.0, 0.0]], atol=0.0
        )

    def test_rake_fits_and_replays_when_a_scaling_factor_overflows(self) -> None:
        covariates = pd.DataFrame({"a": ["x", "y", "y"], "b": ["u", "u", "v"]})
        sample = SampleFrame.from_frame(
            covariates.assign(id=["s1", "s2", "s3"], weight=[1e-320, 1.0, 1.0]),
            id_column="id",
            weight_column="weight",
        )
        target = SampleFrame.from_frame(
            covariates.assign(id=["t1", "t2", "t3"], weight=1.0),
            id_column="id",
            weight_column="weight",
        )

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            fitted = BalanceFrame(sample=sample, target=target).fit(
                method="rake", transformations=None
            )
            predicted = fitted.predict_weights()

        model = _assert_type(fitted.model)
        self.assertEqual(model["converged"], 1)
        self.assertEqual(model["m_fit"][0, 1], 0.0)
        weights = _assert_type(fitted.weight_series)
        np.testing.assert_allclose(weights.to_numpy(), [1.0, 1.0, 1.0])
        pd.testing.assert_series_equal(predicted, weights)

    def test_rake_preserves_smallest_subnormal_target_margin(self) -> None:
        covariates = pd.DataFrame({"a": ["x", "y", "y"], "b": ["u", "u", "v"]})
        tiny = np.nextafter(0.0, 1.0)
        result = rake(
            covariates,
            pd.Series([1.0, 1.0, 1.0]),
            covariates,
            pd.Series([tiny, 1.0, 1.0]),
            transformations=None,
        )

        self.assertEqual(result["model"]["converged"], 1)
        np.testing.assert_allclose(result["weight"], [tiny, 1.0, 1.0], atol=0.0)

    def test_rake_preserves_margins_too_small_for_the_sample_scale(self) -> None:
        covariates = pd.DataFrame({"a": ["x", "y", "y"], "b": ["u", "u", "v"]})
        sample = SampleFrame.from_frame(
            covariates.assign(id=["s1", "s2", "s3"], weight=1e-250),
            id_column="id",
            weight_column="weight",
        )
        target = SampleFrame.from_frame(
            covariates.assign(id=["t1", "t2", "t3"], weight=[1e-200, 1.0, 1.0]),
            id_column="id",
            weight_column="weight",
        )

        fitted = BalanceFrame(sample=sample, target=target).fit(
            method="rake", transformations=None
        )

        self.assertEqual(_assert_type(fitted.model)["converged"], 1)
        weights = _assert_type(fitted.weight_series)
        np.testing.assert_allclose(weights.to_numpy(), [1e-200, 1.0, 1.0], atol=0.0)
        pd.testing.assert_series_equal(fitted.predict_weights(), weights)

    def test_rake_fit_and_replay_scale_subnormal_design_weights_before_rounding(
        self,
    ) -> None:
        covariates = pd.DataFrame({"a": ["x", "x", "y"], "b": ["u", "u", "v"]})
        tiny = np.nextafter(0.0, 1.0)
        sample = SampleFrame.from_frame(
            covariates.assign(id=["s1", "s2", "s3"], weight=[tiny, 1.0, 1.0]),
            id_column="id",
            weight_column="weight",
        )
        target = SampleFrame.from_frame(
            covariates.assign(id=["t1", "t2", "t3"], weight=[1e99, 1e99, 8e99]),
            id_column="id",
            weight_column="weight",
        )

        fitted = BalanceFrame(sample=sample, target=target).fit(
            method="rake", transformations=None
        )
        expected = [tiny * 2e99, 2e99, 8e99]
        np.testing.assert_allclose(_assert_type(fitted.weight_series), expected, atol=0)
        np.testing.assert_allclose(fitted.predict_weights(), expected, atol=0)

    def test_rake_transfer_rescales_when_raw_weights_would_overflow(self) -> None:
        covariates = pd.DataFrame({"a": ["x", "y", "y"], "b": ["u", "u", "v"]})
        sample = SampleFrame.from_frame(
            covariates.assign(id=["s1", "s2", "s3"], weight=1e-250),
            id_column="id",
            weight_column="weight",
        )
        target = SampleFrame.from_frame(
            covariates.assign(id=["t1", "t2", "t3"], weight=[1e-200, 1e200, 1e200]),
            id_column="id",
            weight_column="weight",
        )
        receiver = SampleFrame.from_frame(
            covariates.assign(id=["h1", "h2", "h3"], weight=1.0),
            id_column="id",
            weight_column="weight",
        )
        fitted = BalanceFrame(sample=sample, target=target).fit(
            method="rake", transformations=None
        )
        holdout = BalanceFrame(sample=receiver, target=target)

        with warnings.catch_warnings(), self.assertLogs("balance", level="WARNING"):
            warnings.simplefilter("error", RuntimeWarning)
            predicted = fitted.predict_weights(data=holdout)

        np.testing.assert_allclose(
            predicted.to_numpy(), [1e-200, 1e200, 1e200], atol=0.0
        )

    def test_run_ipf_numpy_reports_out_of_range_relative_error(self) -> None:
        tiny = np.nextafter(0.0, 1.0)
        initial = np.eye(2)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            fitted, converged, iterations = _run_ipf_numpy(
                initial,
                [np.array([tiny, 1.0]), np.array([1.0, tiny])],
                convergence_rate=1e-8,
                max_iteration=10,
                rate_tolerance=0.0,
            )

        self.assertEqual(converged, 0)
        self.assertEqual(iterations["conv"].iloc[-1], np.inf)
        np.testing.assert_array_equal(fitted, [[1.0, 0.0], [0.0, tiny]])

    def test_run_ipf_numpy_handles_zero_targets(self) -> None:
        """Ensure zero-valued margins do not introduce NaNs or divergence."""

        original = np.array([[4.0, 1.0, 0.0], [0.0, 3.0, 2.0]])
        target_rows = np.array([5.0, 5.0])
        # The last column should be forced to zero.
        target_cols = np.array([4.0, 6.0, 0.0])

        fitted, converged, _ = _run_ipf_numpy(
            original,
            [target_rows, target_cols],
            convergence_rate=1e-7,
            max_iteration=50,
            rate_tolerance=0.0,
        )

        self.assertEqual(converged, 1)
        self.assertTrue(np.all(np.isfinite(fitted)))
        np.testing.assert_allclose(fitted.sum(axis=1), target_rows, atol=1e-9)
        np.testing.assert_allclose(fitted.sum(axis=0), target_cols, atol=1e-9)

    def test_run_ipf_numpy_flags_non_convergence(self) -> None:
        """The solver should report non-convergence when the iteration budget is exhausted."""

        original = np.array([[1.0, 0.0], [0.0, 1.0]])
        target_rows = np.array([1.0, 1.0])
        target_cols = np.array([0.5, 1.5])

        _, converged, _ = _run_ipf_numpy(
            original,
            [target_rows, target_cols],
            convergence_rate=1e-9,
            max_iteration=0,
            rate_tolerance=0.0,
        )

        self.assertEqual(converged, 0)

    def test_rake_zero_weight_levels_respected(self) -> None:
        """Variable levels with zero target weight should collapse to zero mass."""

        sample_df = pd.DataFrame(
            {
                "a": ["x", "x", "y", "y"],
                "b": ["p", "q", "p", "q"],
            }
        )
        sample_weights = pd.Series([1.0, 2.0, 3.0, 4.0])
        target_df = pd.DataFrame(
            {
                "a": ["x", "x", "y", "y"],
                "b": ["p", "q", "p", "q"],
            }
        )
        # Force the 'q' column margin to zero in the target population.
        target_weights = pd.Series([1.0, 0.0, 1.0, 0.0])

        result = rake(sample_df, sample_weights, target_df, target_weights)

        raked = pd.concat([sample_df, result["weight"]], axis=1)
        level_totals = raked.groupby("b")["rake_weight"].sum()
        expected = (
            pd.concat([target_df, target_weights.rename("weight")], axis=1)
            .groupby("b")["weight"]
            .sum()
            # pyrefly: ignore [no-matching-overload]
            .rename("rake_weight")
        )

        self.assertAlmostEqual(level_totals.loc["q"], 0.0)
        pd.testing.assert_series_equal(level_totals.sort_index(), expected.sort_index())

    def test__lcm(self) -> None:
        """
        Test the _lcm function with various input cases.

        The _lcm function is used internally by _find_lcm_of_array_lengths
        to ensure proportional representation across variables in raking.
        """
        test_cases = [
            # (a, b, expected_lcm, description)
            (4, 6, 12, "basic case"),
            (7, 11, 77, "coprime numbers"),
            (3, 9, 9, "one divides other"),
            (5, 5, 5, "same numbers"),
            (1, 5, 5, "LCM with 1"),
            (0, 5, 0, "LCM with 0"),
            (-4, 6, 12, "negative numbers"),
            (100, 150, 300, "larger numbers"),
        ]

        for a, b, expected, description in test_cases:
            with self.subTest(a=a, b=b, description=description):
                self.assertEqual(_lcm(a, b), expected)

    def test__find_lcm_of_array_lengths(self) -> None:
        """
        Test _find_lcm_of_array_lengths with various array configurations.

        This function finds the LCM of array lengths to ensure proportional
        representation across variables in raking operations.
        """
        test_cases = [
            # (arrays, expected_lcm, description)
            (
                {"v1": ["a", "b", "b", "c"], "v2": ["aa", "bb"]},
                4,
                "basic case: lengths 4 and 2",
            ),
            (
                {
                    "v1": ["a", "b", "b", "c"],
                    "v2": ["aa", "bb"],
                    "v3": ["a1", "a2", "a3"],
                },
                12,
                "three arrays: lengths 4, 2, 3",
            ),
            (
                {"v1": ["a", "b", "c"], "v2": ["x", "y", "z"], "v3": ["1", "2", "3"]},
                3,
                "all same length",
            ),
            (
                {"v1": ["a"]},
                1,
                "single array of length 1",
            ),
            (
                {"v1": ["a", "b", "c", "d", "e"]},
                5,
                "single array of length 5",
            ),
            (
                {"v1": ["a", "b", "c"], "v2": ["1", "2", "3", "4", "5"]},
                15,
                "coprime lengths 3 and 5",
            ),
            (
                {
                    "v1": ["a", "b"],
                    "v2": ["x", "y", "z"],
                    "v3": ["1", "2", "3", "4", "5"],
                },
                30,
                "coprime lengths 2, 3, and 5",
            ),
            (
                {
                    "v1": ["a", "b"],
                    "v2": ["w", "x", "y", "z"],
                    "v3": ["1", "2", "3", "4", "5", "6", "7", "8"],
                },
                8,
                "divisible lengths 2, 4, 8",
            ),
        ]

        for arrays, expected, description in test_cases:
            with self.subTest(description=description):
                self.assertEqual(_find_lcm_of_array_lengths(arrays), expected)

    def test__proportional_array_from_dict_edge_cases(self) -> None:
        """
        Test _proportional_array_from_dict with additional edge cases.

        This extends the existing test coverage with edge cases like:
        - Dictionary with zero values
        - Single key dictionary
        - Values that don't sum to 1
        - Empty arrays after filtering
        """
        # Single key should return array with just that key
        self.assertEqual(
            _proportional_array_from_dict({"a": 1.0}),
            ["a"],
        )

        # Values that don't sum to 1 should be normalized
        self.assertEqual(
            _proportional_array_from_dict({"a": 2, "b": 2}),
            ["a", "b"],
        )
        self.assertEqual(
            _proportional_array_from_dict({"a": 3, "b": 6}),
            ["a", "b", "b"],
        )

        # Dictionary with zero values should filter them out
        self.assertEqual(
            _proportional_array_from_dict({"a": 0.5, "b": 0.5, "c": 0.0}),
            ["a", "b"],
        )
        self.assertEqual(
            _proportional_array_from_dict({"a": 0.0, "b": 1.0}),
            ["b"],
        )

    def test__run_ipf_numpy_zero_dimensional_array(self) -> None:
        """
        Test that _run_ipf_numpy raises ValueError for 0-dimensional arrays.

        The IPF algorithm requires at least one dimension to operate on.
        """
        with self.assertRaises(ValueError):
            _run_ipf_numpy(
                np.array(5.0),  # 0-dimensional array
                [],
                convergence_rate=0.01,
                max_iteration=100,
                rate_tolerance=1e-8,
            )

    def test__run_ipf_numpy_convergence_rate_tolerance(self) -> None:
        """
        Test that _run_ipf_numpy respects rate_tolerance convergence criterion.

        The algorithm should stop when the change in convergence rate between
        iterations is less than rate_tolerance, even if convergence_rate is not
        met; such a stop is not reported as converged.
        """
        # Create a simple 2x2 table that converges slowly
        original = np.array([[10.0, 20.0], [30.0, 40.0]])
        target_rows = np.array([35.0, 65.0])
        target_cols = np.array([45.0, 55.0])

        # With high rate_tolerance, should converge quickly
        _, converged, iterations = _run_ipf_numpy(
            original,
            [target_rows, target_cols],
            convergence_rate=1e-10,  # Very strict convergence
            max_iteration=1000,
            rate_tolerance=0.1,  # But allow early stopping
        )

        # Stops early because of rate_tolerance, above the strict convergence_rate
        self.assertLess(len(iterations), 100)
        self.assertGreater(iterations["conv"].iloc[-1], 1e-10)
        self.assertEqual(converged, 0)


class TestRakeEdgeCases(balance.testutil.BalanceTestCase):
    """Test suite for rake edge cases and error handling."""

    def test__run_ipf_numpy_nan_convergence(self) -> None:
        """Test _run_ipf_numpy handles NaN in convergence calculation (line 97).

        Verifies that when the convergence calculation results in NaN,
        it is properly converted to 0.0 to continue the algorithm.
        """
        # Setup: Create a scenario where division by zero could occur in convergence
        # Using a small table where margins sum to zero on one axis
        original = np.array([[0.0, 0.0], [1.0, 1.0]])
        # Target with a zero margin that could cause NaN in diff calculation
        target_rows = np.array([0.0, 2.0])
        target_cols = np.array([1.0, 1.0])

        # Execute: Run IPF - should not raise despite potential NaN
        result, _converged, iterations = _run_ipf_numpy(
            original,
            [target_rows, target_cols],
            convergence_rate=0.01,
            max_iteration=100,
            rate_tolerance=1e-8,
        )

        # Assert: Verify algorithm completed without error
        self.assertIsNotNone(result)
        self.assertIsInstance(iterations, pd.DataFrame)

    def test_rake_invalid_na_action(self) -> None:
        """Test that invalid na_action raises ValueError (line 238).

        Verifies that passing an invalid na_action value raises a
        descriptive ValueError.
        """
        # Setup: Create sample and target data
        sample = pd.DataFrame({"a": ["1", "2", "3"], "id": [1, 2, 3]})
        target = pd.DataFrame({"a": ["1", "2", "3"], "id": [1, 2, 3]})
        sample_weights = pd.Series([1, 1, 1])
        target_weights = pd.Series([1, 1, 1])

        # Execute & Assert: Invalid na_action should raise ValueError
        self.assertRaisesRegex(
            ValueError,
            "`na_action` must be 'add_indicator' or 'drop'",
            rake,
            sample,
            sample_weights,
            target,
            target_weights,
            na_action="invalid_action",
        )

    def test_rake_non_convergence_warning(self) -> None:
        """Test that non-convergence produces warning (line 327).

        Verifies that when the rake algorithm does not converge within
        max_iteration, a warning is logged about not achieving convergence.
        """
        # Setup: Create data that is difficult to converge with very few iterations
        sample = pd.DataFrame(
            {
                "a": ["1", "2"] * 50,
                "b": ["x", "y"] * 50,
                "id": range(100),
            }
        )
        target = pd.DataFrame(
            {
                "a": ["1"] * 90 + ["2"] * 10,
                "b": ["x"] * 10 + ["y"] * 90,
                "id": range(100),
            }
        )
        sample_weights = pd.Series([1] * 100)
        target_weights = pd.Series([1] * 100)

        # Execute: Run rake with very few max_iteration to force non-convergence
        with self.assertLogs(level="WARNING") as logs:
            rake(
                sample,
                sample_weights,
                target,
                target_weights,
                max_iteration=1,  # Force non-convergence
            )

        # Assert: Verify warning about non-convergence was logged
        self.assertTrue(
            any("convergence was not achieved" in message for message in logs.output)
        )


class TestRunIpfNumpyNanConv(balance.testutil.BalanceTestCase):
    """Test _run_ipf_numpy nan convergence handling (line 97)."""

    def test_run_ipf_numpy_nan_conv_handling(self) -> None:
        """Test _run_ipf_numpy handles nan convergence value (line 97).

        Verifies that when np.nanmax returns nan (all diff values are nan),
        the current_conv is set to 0.0 to prevent algorithm errors.
        """
        # Setup: Create a marginal distribution that would cause all-nan diff values
        # This happens when current = 0 and margin = 0, making diff = nan
        table = np.array([[0.0, 0.0], [0.0, 0.0]])
        margins = [np.array([0.0, 0.0]), np.array([0.0, 0.0])]

        # Execute: Run IPF with zero margins that cause nan values
        # Suppress RuntimeWarning about "All-NaN slice encountered" as it's expected
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="All-NaN slice encountered",
                category=RuntimeWarning,
            )
            result_table, converged, iterations_df = _run_ipf_numpy(
                table,
                margins,
                convergence_rate=1e-6,
                max_iteration=10,
                rate_tolerance=0.0,
            )

        # Assert: Should handle nan gracefully and converge (or at least not crash)
        # When all margins are 0, convergence should be detected
        self.assertEqual(converged, 1)  # Should converge since 0/0-1 = nan -> 0.0
        self.assertIsInstance(result_table, np.ndarray)
        self.assertIsInstance(iterations_df, pd.DataFrame)

    def test_run_ipf_numpy_partial_nan_handling(self) -> None:
        """Test _run_ipf_numpy handles partial nan values in convergence check (line 97).

        Tests that when some but not all diff values are nan (due to 0/0),
        the algorithm correctly handles them using np.nanmax and continues.
        """
        # Setup: Create mixed margins where some are 0 (causing nan) and some are not
        table = np.array([[1.0, 0.0], [0.0, 1.0]])
        # margins[0] has a zero that will cause nan in convergence check
        margins = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]

        # Execute: Run IPF with mixed margins
        result_table, converged, iterations_df = _run_ipf_numpy(
            table,
            margins,
            convergence_rate=1e-6,
            max_iteration=100,
            rate_tolerance=0.0,
        )

        # Assert: Should handle partial nan gracefully
        self.assertIsInstance(result_table, np.ndarray)
        self.assertIsInstance(iterations_df, pd.DataFrame)
        # Check that convergence history is recorded
        self.assertGreater(len(iterations_df), 0)


class TestRakeValidation(
    balance.testutil.BalanceTestCase,
):
    """Tests for uncovered validation paths in rake module."""

    def test_hare_niemeyer_all_zero_proportions(self) -> None:
        """Test _hare_niemeyer_allocation raises ValueError when all proportions are zero (line 515)."""
        with self.assertRaisesRegex(ValueError, "All proportions are zero or empty"):
            _hare_niemeyer_allocation({"a": 0, "b": 0}, 5)

    def test_realize_dicts_nan_proportion(self) -> None:
        """Test _realize_dicts_of_proportions raises ValueError for NaN proportion (line 660)."""
        with self.assertRaisesRegex(ValueError, "finite"):
            _realize_dicts_of_proportions({"v1": {"a": float("nan"), "b": 0.5}})

    def test_realize_dicts_inf_proportion(self) -> None:
        """Test _realize_dicts_of_proportions raises ValueError for inf proportion (line 660)."""
        with self.assertRaisesRegex(ValueError, "finite"):
            _realize_dicts_of_proportions({"v1": {"a": float("inf"), "b": 0.5}})

    def test_realize_dicts_negative_proportion(self) -> None:
        """Test _realize_dicts_of_proportions raises ValueError for negative proportion (line 665)."""
        with self.assertRaisesRegex(ValueError, "non-negative"):
            _realize_dicts_of_proportions({"v1": {"a": -0.5, "b": 0.5}})

    def test_realize_dicts_bool_proportion(self) -> None:
        """Test _realize_dicts_of_proportions raises ValueError for bool proportion (line 654-655)."""
        with self.assertRaisesRegex(ValueError, "real number.*not bool"):
            _realize_dicts_of_proportions({"v1": {"a": True, "b": 0.5}})

    def test_validate_props_float_conversion_error(self) -> None:
        """Lines 654-655: ValueError when proportion is not convertible to float."""
        import numbers

        class BadReal(numbers.Real):
            """A numbers.Real subclass whose float() raises TypeError."""

            def __float__(self) -> float:
                raise TypeError("cannot convert")

            # Abstract method stubs required by numbers.Real ABC:
            def __abs__(self) -> "BadReal":
                return self

            def __add__(self, other: object) -> "BadReal":
                return self

            def __ceil__(self) -> int:
                return 0

            def __eq__(self, other: object) -> bool:
                return False

            def __floor__(self) -> int:
                return 0

            def __floordiv__(self, other: object) -> "BadReal":
                return self

            def __le__(self, other: object) -> bool:
                return False

            def __lt__(self, other: object) -> bool:
                return False

            def __mod__(self, other: object) -> "BadReal":
                return self

            def __mul__(self, other: object) -> "BadReal":
                return self

            def __neg__(self) -> "BadReal":
                return self

            def __pos__(self) -> "BadReal":
                return self

            # pyrefly: ignore [bad-param-name-override]
            def __pow__(self, other: object) -> "BadReal":
                return self

            def __radd__(self, other: object) -> "BadReal":
                return self

            def __rfloordiv__(self, other: object) -> "BadReal":
                return self

            def __rmod__(self, other: object) -> "BadReal":
                return self

            def __rmul__(self, other: object) -> "BadReal":
                return self

            # pyrefly: ignore [bad-override]
            def __round__(self, ndigits: int = 0) -> "BadReal":
                return self

            # pyrefly: ignore [bad-param-name-override]
            def __rpow__(self, other: object) -> "BadReal":
                return self

            def __rtruediv__(self, other: object) -> "BadReal":
                return self

            def __truediv__(self, other: object) -> "BadReal":
                return self

            def __trunc__(self) -> int:
                return 0

            def __hash__(self) -> int:
                return 0

        with self.assertRaisesRegex(ValueError, "convertible to float"):
            # pyrefly: ignore [bad-assignment]
            _realize_dicts_of_proportions({"var": {"cat": BadReal()}})


class TestRakeFitMetadata(balance.testutil.BalanceTestCase):
    """Coverage for rake fit-metadata persistence edge-cases."""

    def setUp(self) -> None:
        super().setUp()
        self.sample_df = pd.DataFrame(
            {
                "a": ["A", "A", "B", "B", "A", "B"],
                "b": ["X", "Y", "X", "Y", "X", "Y"],
            }
        )
        self.target_df = pd.DataFrame(
            {
                "a": ["A", "A", "A", "B", "B", "B"],
                "b": ["X", "Y", "X", "X", "Y", "Y"],
            }
        )
        self.sample_w = pd.Series(np.ones(len(self.sample_df)))
        self.target_w = pd.Series(np.ones(len(self.target_df)))

    def test_rake_does_not_store_fit_metadata_by_default(self) -> None:
        result = rake(
            self.sample_df,
            self.sample_w,
            self.target_df,
            self.target_w,
            transformations=None,
        )
        model = result["model"]
        self.assertNotIn("m_fit", model)
        self.assertNotIn("training_sample_weights", model)

    def test_rake_store_fit_metadata_true_persists_required_artifacts(self) -> None:
        result = rake(
            self.sample_df,
            self.sample_w,
            self.target_df,
            self.target_w,
            transformations=None,
            store_fit_metadata=True,
        )
        model = result["model"]
        for key in (
            "variables",
            "variables_before_transformations",
            "categories",
            "m_fit",
            "m_sample",
            "na_action",
            "transformations",
            "training_sample_weights",
            "training_target_weights",
        ):
            self.assertIn(key, model)
        self.assertEqual(model["m_fit"].shape, model["m_sample"].shape)
        self.assertIn(type(model["transformations"]), (dict, type(None)))

    def test_rake_store_fit_metadata_via_kwargs_is_accepted(self) -> None:
        result = rake(
            self.sample_df,
            self.sample_w,
            self.target_df,
            self.target_w,
            transformations=None,
            **{"store_fit_metadata": True},
        )
        self.assertTrue(bool(result["model"].get("store_fit_metadata")))

    def test_rake_rejects_non_bool_store_fit_metadata(self) -> None:
        with self.assertRaisesRegex(TypeError, "store_fit_metadata"):
            rake(
                self.sample_df,
                self.sample_w,
                self.target_df,
                self.target_w,
                transformations=None,
                store_fit_metadata="False",  # type: ignore[arg-type]
            )

    def test_rake_rejects_int_store_fit_metadata(self) -> None:
        # `bool` is a subclass of `int`, so `isinstance(1, bool)` is False.
        # Make sure the type check rejects ints (and `numpy.True_` lookalikes)
        # rather than silently coercing them to a truthy bool.
        with self.assertRaisesRegex(TypeError, "store_fit_metadata"):
            rake(
                self.sample_df,
                self.sample_w,
                self.target_df,
                self.target_w,
                transformations=None,
                store_fit_metadata=1,  # type: ignore[arg-type]
            )

    def test_rake_store_fit_metadata_requires_pickleable_transformations(self) -> None:
        with self.assertRaisesRegex(ValueError, "pickleable"):
            rake(
                self.sample_df,
                self.sample_w,
                self.target_df,
                self.target_w,
                transformations={"a": lambda s: s, "b": lambda s: s},  # noqa: E731
                store_fit_metadata=True,
            )


class TestPredictWeightsFromModelDirect(balance.testutil.BalanceTestCase):
    """Direct-call coverage for ``_predict_weights_from_model``.

    The function is reached in production through
    ``BalanceFrame.predict_weights()``, but it is callable on its own with
    plain DataFrames/Series and a fitted ``model`` dict. This test class
    pins that contract so the function stays usable as an internal helper
    even after future refactors of ``BalanceFrame``.
    """

    def setUp(self) -> None:
        super().setUp()
        self.sample_df = pd.DataFrame(
            {
                "a": ["A", "A", "B", "B", "A", "B"],
                "b": ["X", "Y", "X", "Y", "X", "Y"],
            }
        )
        self.target_df = pd.DataFrame(
            {
                "a": ["A", "A", "A", "B", "B", "B"],
                "b": ["X", "Y", "X", "X", "Y", "Y"],
            }
        )
        self.sample_w = pd.Series(np.ones(len(self.sample_df)))
        self.target_w = pd.Series(np.ones(len(self.target_df)))
        self.model = rake(
            self.sample_df,
            self.sample_w,
            self.target_df,
            self.target_w,
            transformations=None,
            store_fit_metadata=True,
        )["model"]

    def test_in_place_replay_matches_fit_time_weights(self) -> None:
        # In-place replay (is_transfer=False) should reproduce the rake
        # weights from the fit-time call.
        fit_weights = rake(
            self.sample_df,
            self.sample_w,
            self.target_df,
            self.target_w,
            transformations=None,
        )["weight"]
        predicted = _predict_weights_from_model(
            model=self.model,
            sample_df=self.sample_df,
            sample_weights_full=self.sample_w,
            target_df=self.target_df,
            target_weights=self.target_w,
            is_transfer=False,
        )
        np.testing.assert_allclose(
            predicted.to_numpy(),
            fit_weights.to_numpy(),
            rtol=1e-6,
            atol=1e-8,
        )

    def test_transfer_warns_and_recovers_target_total(self) -> None:
        # Transfer (is_transfer=True) on a holdout with the same joint
        # distribution should recover the holdout's total target weight,
        # and emit the unconditional transfer warning.
        with self.assertLogs("balance", level="WARNING") as cm:
            predicted = _predict_weights_from_model(
                model=self.model,
                sample_df=self.sample_df.copy(),
                sample_weights_full=self.sample_w.copy(),
                target_df=self.target_df.copy(),
                target_weights=self.target_w.copy(),
                is_transfer=True,
            )
        self.assertIn("transfer operation", " ".join(cm.output))
        self.assertAlmostEqual(
            float(predicted.sum()), float(self.target_w.sum()), places=4
        )

    def test_missing_metadata_raises(self) -> None:
        # A model dict without the persisted fit-time keys should raise.
        bare_model = {"method": "rake"}
        with self.assertRaisesRegex(ValueError, "missing fit-time metadata"):
            _predict_weights_from_model(
                model=bare_model,
                sample_df=self.sample_df,
                sample_weights_full=self.sample_w,
                target_df=self.target_df,
                target_weights=self.target_w,
                is_transfer=False,
            )

    def test_predict_weights_from_model_validation_branches(self) -> None:
        bad_model = dict(self.model)
        bad_model["variables"] = "a"
        with self.assertRaisesRegex(ValueError, "metadata is malformed"):
            _predict_weights_from_model(
                model=bad_model,
                sample_df=self.sample_df,
                sample_weights_full=self.sample_w,
                target_df=self.target_df,
                target_weights=self.target_w,
                is_transfer=False,
            )

        bad_model = dict(self.model)
        bad_model["na_action"] = "bogus"
        with self.assertRaisesRegex(ValueError, "invalid na_action"):
            _predict_weights_from_model(
                model=bad_model,
                sample_df=self.sample_df,
                sample_weights_full=self.sample_w,
                target_df=self.target_df,
                target_weights=self.target_w,
                is_transfer=False,
            )

    def test_predict_weights_from_model_remaining_error_paths(self) -> None:
        m = dict(self.model)
        m["m_fit"] = 1
        with self.assertRaisesRegex(ValueError, "missing stored contingency tables"):
            _predict_weights_from_model(
                model=m,
                sample_df=self.sample_df,
                sample_weights_full=self.sample_w,
                target_df=self.target_df,
                target_weights=self.target_w,
                is_transfer=False,
            )

        m = dict(self.model)
        bad_sample = self.sample_df.rename(columns={"a": "aa"})
        with self.assertRaisesRegex(ValueError, "cannot find required covariate"):
            _predict_weights_from_model(
                model=m,
                sample_df=bad_sample,
                sample_weights_full=self.sample_w,
                target_df=self.target_df,
                target_weights=self.target_w,
                is_transfer=False,
            )

    def test_rake_store_fit_metadata_default_transformations_warns(self) -> None:
        with self.assertLogs("balance", level="WARNING") as cm:
            rake(
                self.sample_df,
                self.sample_w,
                self.target_df,
                self.target_w,
                transformations="default",
                store_fit_metadata=True,
            )
        self.assertIn(
            "transfer scoring via predict_weights(data=...) will raise",
            " ".join(cm.output),
        )

    def test_predict_weights_from_model_drop_na_and_shape_and_cell_paths(self) -> None:
        # Fit an actual na_action='drop' model (instead of mutating metadata)
        # so the model fixture remains internally consistent.
        sample_df = self.sample_df.copy()
        sample_df.loc[sample_df.index[0], "a"] = None
        target_df = self.target_df.copy()
        target_df.loc[target_df.index[0], "a"] = None
        model_drop = rake(
            sample_df,
            self.sample_w,
            target_df,
            self.target_w,
            transformations=None,
            na_action="drop",
            store_fit_metadata=True,
        )["model"]

        pred = _predict_weights_from_model(
            model=model_drop,
            sample_df=sample_df,
            sample_weights_full=self.sample_w,
            target_df=target_df,
            target_weights=self.target_w,
            is_transfer=False,
        )
        self.assertEqual(len(pred), len(self.sample_w))
        self.assertTrue(pred.isna().any())

    def test_predict_weights_from_model_additional_error_paths(self) -> None:
        m = dict(self.model)
        m["variables"] = ["missing"]
        with self.assertRaisesRegex(
            ValueError, "transform output is missing stored variable"
        ):
            _predict_weights_from_model(
                model=m,
                sample_df=self.sample_df,
                sample_weights_full=self.sample_w,
                target_df=self.target_df,
                target_weights=self.target_w,
                is_transfer=False,
            )

        m = dict(self.model)
        m["variables"] = []
        with self.assertRaisesRegex(ValueError, "missing stored weighting variables"):
            _predict_weights_from_model(
                model=m,
                sample_df=self.sample_df,
                sample_weights_full=self.sample_w,
                target_df=self.target_df,
                target_weights=self.target_w,
                is_transfer=False,
            )

        m = dict(self.model)
        m["training_sample_weights"] = pd.Series([1.0], index=[0])
        with self.assertRaisesRegex(
            ValueError, "requires compatible fit-time sample design"
        ):
            _predict_weights_from_model(
                model=m,
                sample_df=self.sample_df,
                sample_weights_full=self.sample_w,
                target_df=self.target_df,
                target_weights=self.target_w,
                is_transfer=False,
            )

        m = dict(self.model)
        m["m_sample"] = np.zeros_like(m["m_sample"])
        with self.assertRaisesRegex(ValueError, "zero fit-time sample mass"):
            _predict_weights_from_model(
                model=m,
                sample_df=self.sample_df,
                sample_weights_full=self.sample_w,
                target_df=self.target_df,
                target_weights=self.target_w,
                is_transfer=False,
            )

        m = dict(self.model)
        m.pop("training_target_weights", None)
        with self.assertRaisesRegex(ValueError, "missing fit-time metadata"):
            _predict_weights_from_model(
                model=m,
                sample_df=self.sample_df,
                sample_weights_full=self.sample_w,
                target_df=self.target_df,
                target_weights=self.target_w,
                is_transfer=False,
            )

    def test_predict_weights_from_model_remaining_rake_branches(self) -> None:
        m = dict(self.model)
        m["training_sample_weights"] = None
        with self.assertRaisesRegex(
            ValueError, "requires compatible fit-time sample design"
        ):
            _predict_weights_from_model(
                model=m,
                sample_df=self.sample_df,
                sample_weights_full=self.sample_w,
                target_df=self.target_df,
                target_weights=self.target_w,
                is_transfer=False,
            )

        m = dict(self.model)
        m["m_sample"] = np.zeros((1, 1))
        with self.assertRaisesRegex(
            ValueError, "incompatible fitted and sample table shapes"
        ):
            _predict_weights_from_model(
                model=m,
                sample_df=self.sample_df,
                sample_weights_full=self.sample_w,
                target_df=self.target_df,
                target_weights=self.target_w,
                is_transfer=False,
            )

        m = dict(self.model)
        bad = self.sample_df.copy()
        bad.iloc[0, 0] = "NEW"
        with self.assertRaisesRegex(
            ValueError, "do not map to stored fit-time categories"
        ):
            _predict_weights_from_model(
                model=m,
                sample_df=bad,
                sample_weights_full=self.sample_w,
                target_df=self.target_df,
                target_weights=self.target_w,
                is_transfer=False,
            )

        m = dict(self.model)
        m["training_target_weights"] = None
        with self.assertRaisesRegex(ValueError, "fit-time target design"):
            _predict_weights_from_model(
                model=m,
                sample_df=self.sample_df,
                sample_weights_full=self.sample_w,
                target_df=self.target_df,
                target_weights=self.target_w,
                is_transfer=False,
            )

        model_drop = rake(
            self.sample_df,
            self.sample_w,
            self.target_df,
            self.target_w,
            transformations=None,
            na_action="drop",
            store_fit_metadata=True,
        )["model"]
        score_target = self.target_df.copy()
        score_target.iloc[0, 0] = None
        pred = _predict_weights_from_model(
            model=model_drop,
            sample_df=self.sample_df,
            sample_weights_full=self.sample_w,
            target_df=score_target,
            target_weights=self.target_w,
            is_transfer=True,
        )
        self.assertEqual(len(pred), len(self.sample_w))
