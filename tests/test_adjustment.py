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

import balance
import balance.testutil
import numpy as np
import pandas as pd
from balance.adjustment import (
    _apply_weight_ratios,
    _quantile_with_method,
    _validate_limit,
    apply_transformations,
    default_transformations,
    trim_weights,
)
from balance.sample_class import Sample
from balance.util import fct_lump, quantize
from balance.weighting_methods import (
    cbps as balance_cbps,
    ipw as balance_ipw,
    poststratify as balance_poststratify,
)

# Tolerance for floating point comparisons
EPSILON = 0.00001


class TestAdjustment(balance.testutil.BalanceTestCase):
    """
    Test suite for the balance adjustment module functionality.

    This test class validates the core adjustment functions including:
    - Weight trimming operations
    - Data transformations (default and custom)
    - Transformation application across multiple dataframes
    - Adjustment method discovery

    The tests ensure proper handling of edge cases, error conditions,
    and maintain backward compatibility for the balance library's
    adjustment capabilities.
    """

    def test_trim_weights(self) -> None:
        """
        Test weight trimming functionality including no trimming, percentile trimming,
        and mean ratio trimming scenarios.

        Validates that:
        - Weights are properly converted to float64 dtype
        - No trimming preserves original values
        - Percentile and mean ratio trimming work correctly
        - Error conditions are properly handled
        """
        # Test no trimming - verify dtype conversion to float64
        input_weights = pd.Series([0, 1, 2])
        expected_weights = pd.Series([0.0, 1.0, 2.0])

        result_weights = trim_weights(input_weights)
        pd.testing.assert_series_equal(result_weights, expected_weights)
        self.assertEqual(type(result_weights), pd.Series)
        self.assertEqual(result_weights.dtype, np.float64)

        # Test that no trimming parameters preserves original weights
        np.random.seed(42)
        random_weights = np.random.uniform(0, 1, 10000)
        untrimmed_result = trim_weights(
            random_weights,
            weight_trimming_percentile=None,
            weight_trimming_mean_ratio=None,
            keep_sum_of_weights=False,
        )
        self.assertEqual(untrimmed_result, random_weights)

        # Test error handling for invalid input types
        with self.assertRaisesRegex(
            TypeError,
            "weights must be np.array, list, tuple, or pd.Series, are of type:.*",
        ):
            # pyrefly: ignore [bad-argument-type]
            trim_weights("Strings don't get trimmed", weight_trimming_mean_ratio=1)

        list_weights = [0.0, 1.0, 2.0]
        tuple_weights = (0.0, 1.0, 2.0)
        list_result = trim_weights(list_weights, keep_sum_of_weights=False)
        tuple_result = trim_weights(tuple_weights, keep_sum_of_weights=False)
        pd.testing.assert_series_equal(list_result, expected_weights)
        pd.testing.assert_series_equal(tuple_result, expected_weights)

        # Test error when both trimming parameters are provided
        with self.assertRaisesRegex(ValueError, "Only one"):
            trim_weights(np.array([0, 1, 2]), 1, 1)

        # Test weight_trimming_mean_ratio functionality
        np.random.seed(42)
        original_weights = np.random.uniform(0, 1, 10000)
        mean_ratio_result = trim_weights(original_weights, weight_trimming_mean_ratio=1)

        # Mean should be preserved and ratio constraints should be applied
        self.assertAlmostEqual(
            np.mean(original_weights), np.mean(mean_ratio_result), delta=EPSILON
        )
        self.assertAlmostEqual(
            np.mean(original_weights) / np.min(original_weights),
            np.max(mean_ratio_result) / np.min(mean_ratio_result),
            delta=EPSILON,
        )

        # Test weight_trimming_percentile functionality
        np.random.seed(42)
        test_weights = np.random.uniform(0, 1, 10000)

        # Test upper percentile trimming
        upper_trimmed = trim_weights(
            test_weights,
            weight_trimming_percentile=(0, 0.11),
            keep_sum_of_weights=False,
        )
        self.assertTrue(max(upper_trimmed) < 0.9)

        # Test lower percentile trimming
        lower_trimmed = trim_weights(
            test_weights,
            weight_trimming_percentile=(0.11, 0),
            keep_sum_of_weights=False,
        )
        self.assertTrue(min(lower_trimmed) > 0.1)

        # Test both-sided percentile trimming
        both_trimmed = trim_weights(
            test_weights,
            weight_trimming_percentile=(0.11, 0.11),
        )
        self.assertTrue(min(both_trimmed) > 0.1)
        self.assertTrue(max(both_trimmed) < 0.9)

    def test_trim_weights_doc_examples(self) -> None:
        """Docstring examples stay synchronized with implementation results."""

        weights = pd.Series(range(1, 101))

        symmetric_trim = trim_weights(
            weights,
            weight_trimming_percentile=0.01,
            keep_sum_of_weights=False,
        )
        expected_symmetric = pd.Series(range(1, 101)).clip(3, 98).astype(float)
        pd.testing.assert_series_equal(symmetric_trim, expected_symmetric)

        upper_trim = trim_weights(
            weights,
            weight_trimming_percentile=(0.0, 0.05),
            keep_sum_of_weights=False,
        )
        expected_upper = pd.Series(range(1, 101)).clip(upper=94).astype(float)
        pd.testing.assert_series_equal(upper_trim, expected_upper)

    def test_trim_weights_return_type_consistency(self) -> None:
        """
        Test that both weight_trimming_mean_ratio and weight_trimming_percentile
        return pd.Series with dtype=float64 and preserve the index.

        This validates the explicit conversions added to ensure consistent
        return types across all trimming methods.
        """
        # Create test data with custom index
        custom_index = pd.Index([10, 20, 30, 40, 50])
        test_weights = pd.Series([0.5, 1.0, 1.5, 2.0, 2.5], index=custom_index)

        # Test weight_trimming_mean_ratio returns pd.Series with correct dtype and index
        mean_ratio_result = trim_weights(
            test_weights, weight_trimming_mean_ratio=1.5, keep_sum_of_weights=False
        )
        self.assertEqual(type(mean_ratio_result), pd.Series)
        self.assertEqual(mean_ratio_result.dtype, np.float64)
        pd.testing.assert_index_equal(mean_ratio_result.index, custom_index)

        # Test weight_trimming_percentile returns pd.Series with correct dtype and index
        percentile_result = trim_weights(
            test_weights,
            weight_trimming_percentile=(0.1, 0.1),
            keep_sum_of_weights=False,
        )
        self.assertEqual(type(percentile_result), pd.Series)
        self.assertEqual(percentile_result.dtype, np.float64)
        pd.testing.assert_index_equal(percentile_result.index, custom_index)

    def test_trim_weights_target_sum_scaling(self) -> None:
        """Trimming can directly scale to a target sum of weights."""

        weights = pd.Series([1.0, 2.0, 3.0], name="w")

        scaled = trim_weights(weights, target_sum_weights=12.0)

        self.assertAlmostEqual(scaled.sum(), 12.0, delta=EPSILON)
        self.assertEqual(scaled.name, "w")

    def test_trim_weights_preserves_representable_subnormal_output(self) -> None:
        weights = pd.Series(
            [1e308, 2e-16, 0.0], index=[11, 5, 23], name="survey_weight"
        )
        expected = pd.Series(
            [2.0, np.nextafter(0.0, 1.0), 0.0], index=weights.index, name=weights.name
        )

        for keep_sum in (False, True):
            with self.subTest(keep_sum=keep_sum):
                scaled = trim_weights(
                    weights, keep_sum_of_weights=keep_sum, target_sum_weights=2.0
                )
                pd.testing.assert_series_equal(scaled, expected, check_exact=True)

    def test_trim_weights_rescales_to_largest_finite_target(self) -> None:
        largest = np.finfo(np.float64).max
        weights = pd.Series([2.8490014909433037], index=[42], name="survey_weight")

        scaled = trim_weights(
            weights, keep_sum_of_weights=False, target_sum_weights=largest
        )

        expected = pd.Series([largest], index=weights.index, name=weights.name)
        pd.testing.assert_series_equal(scaled, expected, check_exact=True)

    def test_trim_weights_with_finite_rows_and_an_overflowing_sum(self) -> None:
        unchanged = pd.Series([1.6e308, 1.5e308], name="weight")
        pd.testing.assert_series_equal(
            trim_weights(unchanged), unchanged, check_exact=True
        )
        weights = pd.Series([1.6e308, 8e307, 0.0], index=[4, 4, 7], name="weight")
        pd.testing.assert_series_equal(trim_weights(weights), weights, check_exact=True)
        pd.testing.assert_series_equal(
            trim_weights(weights, weight_trimming_mean_ratio=np.float64(3.0)),
            weights,
            check_exact=True,
        )

        for keep_sum, positive_weight in ((False, 8e307), (True, 1.2e308)):
            with self.subTest(keep_sum=keep_sum):
                trimmed = trim_weights(
                    weights,
                    weight_trimming_mean_ratio=1.0,
                    keep_sum_of_weights=keep_sum,
                )
                expected = pd.Series(
                    [positive_weight, positive_weight, 0.0],
                    index=weights.index,
                    name=weights.name,
                )
                pd.testing.assert_series_equal(trimmed, expected, rtol=1e-14, atol=0.0)

    def test_trim_weights_normalizes_an_overflowing_sum_to_a_finite_target(
        self,
    ) -> None:
        largest = np.finfo(np.float64).max
        smallest = np.nextafter(0.0, 1.0)
        weights = pd.Series([largest, largest / 2, 3e-300, 0.0], name="weight")

        for keep_sum in (False, True):
            for target, expected in (
                (largest, [largest * (2 / 3), largest * (1 / 3), 2e-300, 0.0]),
                (1.0, [2 / 3, 1 / 3, 0.0, 0.0]),
                (smallest, [smallest, 0.0, 0.0, 0.0]),
            ):
                with self.subTest(keep_sum=keep_sum, target=target):
                    scaled = trim_weights(
                        weights, keep_sum_of_weights=keep_sum, target_sum_weights=target
                    )
                    pd.testing.assert_series_equal(
                        scaled,
                        pd.Series(expected, name=weights.name),
                        rtol=1e-14,
                        atol=0.0,
                    )

    def test_trim_weights_target_sum_zero_raises(self) -> None:
        """Scaling to a target sum fails when trimmed weights sum to zero."""

        zeros = pd.Series([0.0, 0.0])

        with self.assertRaisesRegex(ValueError, "sum is zero"):
            trim_weights(zeros, keep_sum_of_weights=False, target_sum_weights=1.0)

    def test_default_transformations(self) -> None:
        """
        Test automatic detection of appropriate transformations for different data types.

        Validates that:
        - Numeric columns get quantize transformation
        - Categorical/string columns get fct_lump transformation
        - Works with multiple dataframes
        - Handles boolean and nullable Int64 dtypes correctly
        """
        # Test with multiple dataframes
        multiple_dfs_input = (
            pd.DataFrame({"a": (1, 2), "b": ("a", "b")}),
            pd.DataFrame({"c": (1, 2), "d": ("a", "b")}),
        )
        multiple_result = default_transformations(multiple_dfs_input)
        expected_multiple = {
            "a": quantize,
            "b": fct_lump,
            "c": quantize,
            "d": fct_lump,
        }
        self.assertEqual(multiple_result, expected_multiple)

        # Test with single dataframe
        single_df_input = pd.DataFrame({"a": (1, 2), "b": ("a", "b")})
        single_result = default_transformations([single_df_input])
        expected_single = {
            "a": quantize,
            "b": fct_lump,
        }
        self.assertEqual(single_result, expected_single)

        # Test with boolean and nullable Int64 dtypes
        typed_df_input = pd.DataFrame({"a": (1, 2), "b": (True, False)})
        typed_df_input = typed_df_input.astype(
            dtype={
                "a": "Int64",
                "b": "boolean",
            }
        )
        typed_result = default_transformations([typed_df_input])
        expected_typed = {
            "a": quantize,
            "b": fct_lump,
        }
        self.assertEqual(typed_result, expected_typed)

    def test_default_transformations_pd_int64(self) -> None:
        """
        Test that nullable Int64 dtype is handled the same as regular int64.

        Ensures compatibility between pandas nullable integers and numpy integers
        for transformation detection.
        """
        nullable_int_df = pd.DataFrame({"a": pd.array((1, 2), dtype="Int64")})
        numpy_int_df = nullable_int_df.astype(np.int64)

        nullable_transformations = default_transformations([nullable_int_df])
        numpy_transformations = default_transformations([numpy_int_df])

        self.assertEqual(nullable_transformations, numpy_transformations)

    def test_apply_transformations(self) -> None:
        """Test basic transformations with modifications and additions."""
        source_df = pd.DataFrame({"d": [1, 2, 3], "e": [1, 2, 3]})
        target_df = pd.DataFrame({"d": [4, 5, 6, 7], "e": [1, 2, 3, 4]})
        transformations = {"d": lambda x: x * 2, "f": lambda x: x.d + 1}
        result = apply_transformations((source_df, target_df), transformations)
        expected = (
            pd.DataFrame({"d": [2, 4, 6], "f": [2, 3, 4]}),
            pd.DataFrame({"d": [8, 10, 12, 14], "f": [5, 6, 7, 8]}),
        )
        self.assertEqual(result[0], expected[0], lazy=True)
        self.assertEqual(result[1], expected[1], lazy=True)

    def test_apply_transformations_preserves_exact_integer_values_for_callbacks(
        self,
    ) -> None:
        large = 2**53 + 1
        sample = pd.DataFrame(
            {"key": [large, 3], "value": [1, 2]}, index=pd.Index([5, 5])
        )
        target = pd.DataFrame(
            {"key": [float(large), 3.0], "value": [3.5, 4.5]}, index=pd.Index([5, 6])
        )
        modified_sample, modified_target = apply_transformations(
            (sample, target),
            {
                "key": lambda values: values,
                "label": lambda frame: frame["key"].map(str),
            },
            drop=False,
        )

        self.assertEqual(modified_sample["key"].tolist(), [large, 3])
        self.assertEqual(modified_sample["label"].tolist(), [str(large), "3"])
        self.assertEqual(modified_target["key"].tolist(), [float(large), 3.0])
        self.assertEqual(modified_target["label"].tolist(), [str(float(large)), "3.0"])
        pd.testing.assert_index_equal(modified_sample.index, sample.index, exact=True)
        pd.testing.assert_index_equal(modified_target.index, target.index, exact=True)
        self.assertEqual(modified_sample["value"].dtype, np.dtype(float))
        self.assertEqual(sample["key"].dtype, np.dtype("int64"))

    def test_apply_transformations_preserves_unsafe_promotion_with_missing_rows(
        self,
    ) -> None:
        large = 2**53 + 1
        sample = pd.DataFrame({"key": pd.array([large, pd.NA], dtype="Int64")})
        for target in (
            pd.DataFrame({"key": pd.array([0.5, pd.NA], dtype="Float64")}),
            pd.DataFrame({"other": [0.5, 1.5]}),
        ):
            with self.subTest(target=target):
                modified_sample, modified_target = apply_transformations(
                    (sample, target), {"key": lambda values: values}
                )
                self.assertEqual(int(modified_sample["key"].iloc[0]), large)
                self.assertTrue(pd.isna(modified_sample["key"].iloc[1]))
                self.assertTrue(pd.isna(modified_target["key"].iloc[1]))

    def test_apply_transformations_preserves_integers_mixed_with_complex_values(
        self,
    ) -> None:
        large = 2**53 + 1
        source = pd.DataFrame({"key": [large]})
        target = pd.DataFrame({"key": [1.0 + 2.0j]})

        with self.assertLogs("balance", level="DEBUG") as logs:
            fitted_source, fitted_target = apply_transformations(
                (source, target), {"key": lambda values: values}
            )

        self.assertEqual(fitted_source["key"].tolist(), [large])
        self.assertEqual(fitted_target["key"].tolist(), [1.0 + 2.0j])
        self.assertTrue(
            any("Number of levels of column key:\n2" in entry for entry in logs.output)
        )

    def test_apply_transformations_preserves_integer_categories(self) -> None:
        large = 2**53 + 1
        source = pd.DataFrame({"key": pd.Categorical([large, 3])})
        for target_key in ([float(large), 3.0], pd.Categorical([float(large), 3.0])):
            with self.subTest(target_key=target_key):
                fitted_source, fitted_target = apply_transformations(
                    (source, pd.DataFrame({"key": target_key})),
                    {"key": lambda values: values},
                )
                self.assertEqual(int(fitted_source["key"].iloc[0]), large)
                self.assertEqual(fitted_target["key"].iloc[0], float(large))

    def test_apply_weight_ratios_survives_unrepresentable_intermediate_ratios(
        self,
    ) -> None:
        # Each row is weight * numerator / denominator. In the first two rows
        # numerator / denominator alone is 1e310 (overflows to inf) or 1e-400
        # (underflows to 0), although the final weight is representable.
        weights = np.array([1e-10, 3e200, 2.0, 5.0])
        numerators = np.array([1e300, 1e-200, 3.0, 2.0])
        denominators = np.array([1e-10, 1e200, 0.0, 4.0])
        np.testing.assert_allclose(
            _apply_weight_ratios(weights, numerators, denominators),
            [1e300, 3e-200, 0.0, 2.5],
            rtol=1e-12,
            atol=0,
        )

    def test_apply_transformations_preserves_ordered_interval_categories(self) -> None:
        bins = [0.0, 0.3, 0.6, 1.0]
        source = pd.DataFrame(
            {"key": pd.cut([0.8, np.nan, 0.1], bins)}, index=pd.Index([4, 1, 4])
        )
        target = pd.DataFrame(
            {"key": pd.cut([0.4, 0.1, np.nan], bins)}, index=pd.Index([4, 2, 4])
        )

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            fitted_source, fitted_target = apply_transformations(
                (source, target), {"key": lambda values: values}
            )

        pd.testing.assert_frame_equal(fitted_source, source)
        pd.testing.assert_frame_equal(fitted_target, target)

    def test_default_transformations_preserve_large_integers_below_bin_count(
        self,
    ) -> None:
        large = 2**53 + 1
        sample = pd.DataFrame({"key": [large]})
        target = pd.DataFrame({"key": [float(large)]})

        sample_result, target_result = apply_transformations(
            (sample, target), "default"
        )

        self.assertEqual(int(sample_result["key"].iloc[0]), large)
        self.assertEqual(target_result["key"].iloc[0], float(large))

    def test_default_transformations_bin_large_integers(self) -> None:
        values = 2**60 + 1000 * np.arange(20, dtype="int64") + 1
        sample = pd.DataFrame({"key": values})
        target = pd.DataFrame({"key": values.astype(float)})

        sample_result, target_result = apply_transformations(
            (sample, target), "default"
        )

        self.assertEqual(sample_result["key"].nunique(), 10)
        self.assertEqual(target_result["key"].nunique(), 10)

    def test_apply_transformations_none_transformations(self) -> None:
        """Test that None transformations return dataframes unchanged."""
        source_df = pd.DataFrame({"d": [1, 2, 3], "e": [1, 2, 3]})
        target_df = pd.DataFrame({"d": [4, 5, 6, 7], "e": [1, 2, 3, 4]})
        result = apply_transformations((source_df, target_df), None)
        self.assertEqual(result, (source_df, target_df))

    def test_apply_transformations_only_modifications(self) -> None:
        """Test transformations with only column modifications."""
        source_df = pd.DataFrame({"d": [1, 2, 3], "e": [1, 2, 3]})
        target_df = pd.DataFrame({"d": [4, 5, 6, 7], "e": [1, 2, 3, 4]})
        result = apply_transformations((source_df, target_df), {"d": lambda x: x * 2})
        expected = (
            pd.DataFrame({"d": [2, 4, 6]}),
            pd.DataFrame({"d": [8, 10, 12, 14]}),
        )
        self.assertEqual(result[0], expected[0])
        self.assertEqual(result[1], expected[1])

    def test_apply_transformations_only_additions(self) -> None:
        """Test transformations with only column additions."""
        source_df = pd.DataFrame({"d": [1, 2, 3], "e": [1, 2, 3]})
        target_df = pd.DataFrame({"d": [4, 5, 6, 7], "e": [1, 2, 3, 4]})
        result = apply_transformations((source_df, target_df), {"f": lambda x: x.d + 1})
        expected = (pd.DataFrame({"f": [2, 3, 4]}), pd.DataFrame({"f": [5, 6, 7, 8]}))
        self.assertEqual(result[0], expected[0])
        self.assertEqual(result[1], expected[1])

    def test_apply_transformations_drop_warning(self) -> None:
        """Test that drop warning is properly issued."""
        source_df = pd.DataFrame({"d": [1, 2, 3], "e": [1, 2, 3]})
        target_df = pd.DataFrame({"d": [4, 5, 6, 7], "e": [1, 2, 3, 4]})
        transformations = {"d": lambda x: x * 2, "f": lambda x: x.d + 1}
        self.assertWarnsRegexp(
            r"Dropping the variables: \['e'\]",
            apply_transformations,
            (source_df, target_df),
            transformations,
        )

    def test_apply_transformations_drop_false(self) -> None:
        """Test that drop=False preserves all original columns."""
        source_df = pd.DataFrame({"d": [1, 2, 3], "e": [1, 2, 3]})
        target_df = pd.DataFrame({"d": [4, 5, 6, 7], "e": [1, 2, 3, 4]})
        transformations = {"d": lambda x: x * 2, "f": lambda x: x.d + 1}
        result = apply_transformations(
            (source_df, target_df), transformations, drop=False
        )
        expected = (
            pd.DataFrame({"d": [2, 4, 6], "e": [1, 2, 3], "f": [2, 3, 4]}),
            pd.DataFrame({"d": [8, 10, 12, 14], "e": [1, 2, 3, 4], "f": [5, 6, 7, 8]}),
        )
        self.assertEqual(result[0], expected[0], lazy=True)
        self.assertEqual(result[1], expected[1], lazy=True)

    def test_apply_transformations_three_dataframes(self) -> None:
        """Test that transformations work correctly with three dataframes."""
        source_df = pd.DataFrame({"d": [1, 2, 3], "e": [1, 2, 3]})
        target_df = pd.DataFrame({"d": [4, 5, 6, 7], "e": [1, 2, 3, 4]})
        third_df = pd.DataFrame({"d": [8, 9], "g": [1, 2]})
        transformations = {"d": lambda x: x * 2, "f": lambda x: x.d + 1}

        result = apply_transformations(
            (source_df, target_df, third_df), transformations
        )
        expected = (
            pd.DataFrame({"d": [2, 4, 6], "f": [2, 3, 4]}),
            pd.DataFrame({"d": [8, 10, 12, 14], "f": [5, 6, 7, 8]}),
            pd.DataFrame({"d": [16, 18], "f": [9, 10]}),
        )
        self.assertEqual(result[0], expected[0], lazy=True)
        self.assertEqual(result[1], expected[1], lazy=True)
        self.assertEqual(result[2], expected[2], lazy=True)

    def test_apply_transformations_global_computation(self) -> None:
        """Test that transformations are computed over all dataframes, not individually."""
        source_df = pd.DataFrame({"d": [1, 2, 3], "e": [1, 2, 3]})
        target_df = pd.DataFrame({"d": [4, 5, 6, 7], "e": [1, 2, 3, 4]})
        transformations = {"d": lambda x: x / max(x)}

        result = apply_transformations((source_df, target_df), transformations)
        # Max across both dataframes is 7, so all values are divided by 7
        expected = (
            pd.DataFrame({"d": [1 / 7, 2 / 7, 3 / 7]}),
            pd.DataFrame({"d": [4 / 7, 5 / 7, 6 / 7, 7 / 7]}),
        )
        self.assertEqual(result[0], expected[0])
        self.assertEqual(result[1], expected[1])

    def test_apply_transformations_missing_column_transform(self) -> None:
        """Test transforming a column that exists in only one dataframe."""
        source_df = pd.DataFrame({"d": [1, 2, 3], "e": [1, 2, 3]})
        target_df = pd.DataFrame({"d": [4, 5, 6, 7]})  # missing column 'e'
        transformations = {"e": lambda x: x * 2}
        result = apply_transformations((source_df, target_df), transformations)
        expected = (
            pd.DataFrame({"e": [2.0, 4.0, 6.0]}),
            pd.DataFrame({"e": [np.nan, np.nan, np.nan, np.nan]}),
        )
        self.assertEqual(result[0], expected[0])
        self.assertEqual(result[1], expected[1])

    def test_apply_transformations_missing_column_add(self) -> None:
        """Test adding a column based on a column that exists in only one dataframe."""
        source_df = pd.DataFrame({"d": [1, 2, 3], "e": [1, 2, 3]})
        target_df = pd.DataFrame({"d": [4, 5, 6, 7]})  # missing column 'e'
        transformations = {"f": lambda x: x.e * 2}
        result = apply_transformations((source_df, target_df), transformations)
        expected = (
            pd.DataFrame({"f": [2.0, 4.0, 6.0]}),
            pd.DataFrame({"f": [np.nan, np.nan, np.nan, np.nan]}),
        )
        self.assertEqual(result[0], expected[0])
        self.assertEqual(result[1], expected[1])

    def test_apply_transformations_missing_column_specified(self) -> None:
        """Test transformation of a specified column that's missing in one dataframe."""
        source_df = pd.DataFrame({"d": [1, 2, 3], "e": [0, 0, 0]})
        target_df = pd.DataFrame({"d": [4, 5, 6, 7]})  # missing column 'e'
        transformations = {"e": lambda x: x + 1}
        result = apply_transformations((source_df, target_df), transformations)
        expected = (
            pd.DataFrame({"e": [1.0, 1.0, 1.0]}),
            pd.DataFrame({"e": [np.nan, np.nan, np.nan, np.nan]}),
        )
        self.assertEqual(result[0], expected[0])
        self.assertEqual(result[1], expected[1])

    def test_apply_transformations_index_handling(self) -> None:
        """Test that dataframe indices are properly handled during transformations."""
        source_df = pd.DataFrame({"d": [1, 2, 3]}, index=(5, 6, 7))
        target_df = pd.DataFrame({"d": [4, 5, 6, 7]}, index=(0, 1, 2, 3))
        transformations = {"d": lambda x: x}
        result = apply_transformations((source_df, target_df), transformations)
        expected = (source_df, target_df)
        self.assertEqual(result[0], expected[0])
        self.assertEqual(result[1], expected[1])

    def test_apply_transformations_aligns_reordered_series_and_positional_arrays(
        self,
    ) -> None:
        sample = pd.DataFrame(
            {"score": [80, 10], "count": [1, 2]}, index=pd.Index([6, 6], name="sample")
        )
        target = pd.DataFrame(
            {"score": [50, 25], "count": [3, 4]}, index=pd.Index([6, 2], name="target")
        )

        transformed_sample, transformed_target = apply_transformations(
            (sample, target),
            {
                "score": lambda values: values.sort_values().diff(),
                "count": lambda values: values.to_numpy() * 2,
            },
        )

        pd.testing.assert_frame_equal(
            transformed_sample,
            pd.DataFrame(
                {"score": [30.0, np.nan], "count": [2, 4]}, index=sample.index
            ),
        )
        pd.testing.assert_frame_equal(
            transformed_target,
            pd.DataFrame({"score": [25.0, 15.0], "count": [6, 8]}, index=target.index),
        )

    def test_apply_transformations_keeps_rows_omitted_by_a_series_result(self) -> None:
        sample = pd.DataFrame({"x": [1, 2]}, index=pd.Index([5, 5], name="sample"))
        target = pd.DataFrame({"x": [3]}, index=pd.Index([5], name="target"))

        transformed_sample, transformed_target = apply_transformations(
            (sample, target), {"x": lambda values: values.iloc[[2, 0]].astype(float)}
        )

        pd.testing.assert_frame_equal(
            transformed_sample, pd.DataFrame({"x": [1.0, np.nan]}, index=sample.index)
        )
        pd.testing.assert_frame_equal(
            transformed_target, pd.DataFrame({"x": [3.0]}, index=target.index)
        )

    def test_apply_transformations_index_reset_case(self) -> None:
        """Test specific index handling case that requires reset_index internally."""
        source_df = pd.DataFrame({"a": (0, 0, 0, 0, 0, 0, 0, 0)})
        target_df = pd.DataFrame({"a": (1, 1, 1, 1)})
        result = apply_transformations((source_df, target_df), "default")
        expected = (
            pd.DataFrame({"a": ["(-0.001, 0.7]"] * 8}),
            pd.DataFrame({"a": ["(0.7, 1.0]"] * 4}),
        )
        self.assertEqual(result[0].astype(str), expected[0])
        self.assertEqual(result[1].astype(str), expected[1])

    def test_apply_transformations_default_comprehensive(self) -> None:
        """Test default transformations with comprehensive data."""
        source_df = pd.DataFrame({"d": range(0, 100), "e": ["a"] * 96 + ["b"] * 4})
        target_df = pd.DataFrame({"d": range(0, 100), "e": ["a"] * 96 + ["b"] * 4})
        result_source, result_target = apply_transformations(
            (source_df, target_df), "default"
        )

        # Numeric column should be quantized into 10 bins
        self.assertEqual(result_source["d"].drop_duplicates().values.shape[0], 10)
        self.assertEqual(result_target["d"].drop_duplicates().values.shape[0], 10)

        # Categorical column should be lumped (rare categories combined)
        expected_categories = ("a", "_lumped_other")
        self.assertEqual(
            result_source["e"].drop_duplicates().values, expected_categories
        )
        self.assertEqual(
            result_target["e"].drop_duplicates().values, expected_categories
        )

    def test_invalid_input_to_apply_transformations(self) -> None:
        """Test error handling for invalid inputs to apply_transformations function."""
        # Sample data for testing with mixed data types and weights
        sample_data = Sample.from_frame(
            df=pd.DataFrame(
                {
                    "a": (1, 2, 3, 1),
                    "b": (-42, 8, 2, -42),
                    "o": (7, 8, 9, 10),
                    "c": ("x", "y", "z", "x"),
                    "id": (1, 2, 3, 4),
                    "w": (0.5, 2, 1, 1),
                }
            ),
            id_column="id",
            weight_column="w",
            outcome_columns="o",
        )

        # Test non-existent transformation
        self.assertRaisesRegex(
            NotImplementedError,
            "Unknown transformations",
            apply_transformations,
            (sample_data.df,),
            "foobar",
        )

        # Test non-dataframe input
        self.assertRaisesRegex(
            TypeError,
            "'dfs' must contain DataFrames",
            apply_transformations,
            (sample_data,),
            "foobar",
        )

        # Test non-tuple input
        self.assertRaisesRegex(
            TypeError,
            "'dfs' argument must be a tuple of DataFrames",
            apply_transformations,
            sample_data.df,
            "foobar",
        )

        # Test no transformations/additions
        self.assertRaisesRegex(
            ValueError,
            "No transformations or additions passed",
            apply_transformations,
            (sample_data.df,),
            {},
        )

    def test__find_adjustment_method(self) -> None:
        """
        Test the internal adjustment method discovery function.

        Validates that:
        - Known adjustment methods (ipw, cbps, poststratify) are correctly resolved
        - Unknown methods raise appropriate ValueError
        """
        # Test known adjustment methods
        self.assertTrue(
            balance.adjustment._find_adjustment_method("ipw") is balance_ipw.ipw
        )
        self.assertTrue(
            balance.adjustment._find_adjustment_method("cbps") is balance_cbps.cbps
        )
        self.assertTrue(
            balance.adjustment._find_adjustment_method("poststratify")
            is balance_poststratify.poststratify
        )

        # Test unknown adjustment method
        with self.assertRaisesRegex(ValueError, "Unknown adjustment method*"):
            # pyrefly: ignore [bad-argument-type]
            balance.adjustment._find_adjustment_method("some_other_value")

    def test_validate_limit_none_input(self) -> None:
        """
        Test that _validate_limit returns None when given None input.

        This validates the function's handling of the None sentinel value
        which indicates no limit should be applied.
        """
        # Setup: None limit
        limit = None
        n_weights = 100

        # Execute: validate the limit
        result = _validate_limit(limit, n_weights)

        # Assert: None should be returned unchanged
        self.assertIsNone(result)

    def test_validate_limit_zero_input(self) -> None:
        """
        Test that _validate_limit returns 0.0 when given 0 input.

        This validates the special case handling for zero limits.
        """
        # Setup: zero limit
        limit = 0
        n_weights = 100

        # Execute: validate the limit
        result = _validate_limit(limit, n_weights)

        # Assert: should return 0.0
        self.assertEqual(result, 0.0)
        self.assertEqual(type(result), float)

    def test_validate_limit_finite_value_adjustment(self) -> None:
        """
        Test that _validate_limit properly adjusts finite limits.

        For finite limits between 0 and 1, the function should add a small
        adjustment based on n_weights to ensure proper winsorization behavior.
        """
        # Setup: finite limit between 0 and 1
        limit = 0.1
        n_weights = 100

        # Execute: validate and adjust the limit
        result = _validate_limit(limit, n_weights)

        # Assert: result should be slightly larger than input
        self.assertIsNotNone(result)
        self.assertGreater(result, limit)
        # Extra is min(2.0/100, 0.1/10) = min(0.02, 0.01) = 0.01
        expected = limit + 0.01
        self.assertAlmostEqual(result, expected, delta=EPSILON)

    def test_validate_limit_finite_value_with_small_n_weights(self) -> None:
        """
        Test _validate_limit with small n_weights values.

        When n_weights is small, the adjustment factor should be larger.
        """
        # Setup: finite limit with small n_weights
        limit = 0.1
        n_weights = 10

        # Execute: validate and adjust the limit
        result = _validate_limit(limit, n_weights)

        # Assert: result should have larger adjustment due to small n_weights
        self.assertIsNotNone(result)
        self.assertGreater(result, limit)
        # Extra is min(2.0/10, 0.1/10) = min(0.2, 0.01) = 0.01
        expected = limit + 0.01
        self.assertAlmostEqual(result, expected, delta=EPSILON)

    def test_validate_limit_finite_value_capped_at_one(self) -> None:
        """
        Test that _validate_limit caps adjusted values at 1.0.

        Even if the adjustment would push the limit above 1.0,
        the result should be capped at 1.0.
        """
        # Setup: limit close to 1.0
        limit = 0.99
        n_weights = 100

        # Execute: validate and adjust the limit
        result = _validate_limit(limit, n_weights)

        # Assert: result should be capped at 1.0
        self.assertIsNotNone(result)
        self.assertLessEqual(result, 1.0)
        # Extra is min(2.0/100, 0.99/10) = min(0.02, 0.099) = 0.02
        # 0.99 + 0.02 = 1.01, but should be capped at 1.0
        self.assertEqual(result, 1.0)

    def test_validate_limit_invalid_negative_value(self) -> None:
        """
        Test that _validate_limit raises ValueError for negative limits.

        Percentile limits must be in the range [0, 1], so negative values
        should raise a ValueError.
        """
        # Setup: invalid negative limit
        limit = -0.1
        n_weights = 100

        # Execute and Assert: should raise ValueError
        with self.assertRaisesRegex(
            ValueError, "Percentile limits must be between 0 and 1"
        ):
            _validate_limit(limit, n_weights)

    def test_validate_limit_invalid_greater_than_one(self) -> None:
        """
        Test that _validate_limit raises ValueError for limits > 1.

        Percentile limits must be in the range [0, 1], so values greater than 1
        should raise a ValueError.
        """
        # Setup: invalid limit greater than 1
        limit = 1.5
        n_weights = 100

        # Execute and Assert: should raise ValueError
        with self.assertRaisesRegex(
            ValueError, "Percentile limits must be between 0 and 1"
        ):
            _validate_limit(limit, n_weights)

    def test_validate_limit_non_finite_value(self) -> None:
        """
        Test that _validate_limit returns non-finite values unchanged.

        If a non-finite value (like infinity) is passed, it should be returned
        without adjustment, after basic validation.
        """
        # Setup: non-finite limit (infinity)
        limit = float("inf")
        n_weights = 100

        # Execute: validate the limit
        result = _validate_limit(limit, n_weights)

        # Assert: should return infinity unchanged
        self.assertEqual(result, float("inf"))

    def test_validate_limit_integer_input(self) -> None:
        """
        Test that _validate_limit handles integer inputs correctly.

        The function should accept integer inputs and convert them to float.
        """
        # Setup: integer limit
        limit = 1
        n_weights = 100

        # Execute: validate the limit
        result = _validate_limit(limit, n_weights)

        # Assert: should return float type
        self.assertEqual(type(result), float)
        self.assertEqual(result, 1.0)

    def test_validate_limit_edge_case_n_weights_one(self) -> None:
        """
        Test _validate_limit with n_weights=1.

        With only one weight, the adjustment calculation should handle
        the edge case properly using max(n_weights, 1).
        """
        # Setup: single weight scenario
        limit = 0.5
        n_weights = 1

        # Execute: validate and adjust the limit
        result = _validate_limit(limit, n_weights)

        # Assert: should calculate adjustment correctly
        self.assertIsNotNone(result)
        self.assertGreater(result, limit)
        # Extra is min(2.0/max(1, 1), 0.5/10) = min(2.0, 0.05) = 0.05
        expected = limit + 0.05
        self.assertAlmostEqual(result, expected, delta=EPSILON)

    def test_quantile_with_method_backward_compatibility(self) -> None:
        """
        Test _quantile_with_method's backward compatibility handling.

        This test verifies that the function correctly handles the transition
        between NumPy versions that use 'method' parameter (>=1.22) and those
        that use 'interpolation' parameter (<1.22).
        """
        import unittest.mock as mock

        data = np.array([1, 2, 3, 4, 5])

        # Test 1: Simulate modern NumPy (>= 1.22) where 'method' parameter works
        with mock.patch("numpy.quantile") as mock_quantile:
            mock_quantile.return_value = 3.0
            result = _quantile_with_method(data, 0.5, "linear")

            # Verify it was called with 'method' parameter
            mock_quantile.assert_called_once()
            args, kwargs = mock_quantile.call_args
            self.assertIn("method", kwargs)
            self.assertEqual(kwargs["method"], "linear")
            self.assertEqual(result, 3.0)
            self.assertEqual(type(result), float)

        # Test 2: Simulate old NumPy (< 1.22) where 'method' raises TypeError
        def __quantile_side_effect(*args: object, **kwargs: object) -> float:
            if "method" in kwargs:
                raise TypeError(
                    "quantile() got an unexpected keyword argument 'method'"
                )
            elif "interpolation" in kwargs:
                return 3.0
            else:
                raise ValueError("Neither 'method' nor 'interpolation' provided")

        with mock.patch(
            "numpy.quantile", side_effect=__quantile_side_effect
        ) as mock_quantile:
            result = _quantile_with_method(data, 0.5, "linear")

            # Verify it was called twice: first with 'method' (failed), then with 'interpolation'
            self.assertEqual(mock_quantile.call_count, 2)

            # First call should have 'method'
            first_call_args, first_call_kwargs = mock_quantile.call_args_list[0]
            self.assertIn("method", first_call_kwargs)

            # Second call should have 'interpolation'
            second_call_args, second_call_kwargs = mock_quantile.call_args_list[1]
            self.assertIn("interpolation", second_call_kwargs)
            self.assertEqual(second_call_kwargs["interpolation"], "linear")

            self.assertEqual(result, 3.0)
            self.assertEqual(type(result), float)

    def test_quantile_with_method_dtype_conversion(self) -> None:
        """
        Test that _quantile_with_method converts input to float64 dtype.

        This test verifies the wrapper's data type handling, ensuring that
        input data is converted to float64 before calling np.quantile.
        """
        import unittest.mock as mock

        # Test with integer input
        data_int = np.array([1, 2, 3, 4, 5])

        with mock.patch("numpy.quantile", return_value=3.0) as mock_quantile:
            result = _quantile_with_method(data_int, 0.5, "linear")

            # Verify np.asarray was used to convert to float64
            args, kwargs = mock_quantile.call_args
            array_arg = args[0]
            self.assertIsInstance(array_arg, np.ndarray)
            self.assertEqual(array_arg.dtype, np.float64)
            self.assertEqual(result, 3.0)

    def test_quantile_with_method_return_type(self) -> None:
        """
        Test that _quantile_with_method always returns Python float type.

        This test verifies that the wrapper converts the NumPy scalar result
        to a Python float, which is important for type consistency.
        """
        import unittest.mock as mock

        # Mock np.quantile to return a numpy float64 scalar
        np_scalar = np.float64(3.14159)

        with mock.patch("numpy.quantile", return_value=np_scalar):
            data = np.array([1, 2, 3, 4, 5])
            result = _quantile_with_method(data, 0.5, "linear")

            # Verify the result is a Python float, not a numpy scalar
            self.assertEqual(type(result), float)
            self.assertNotEqual(type(result), np.float64)
            self.assertAlmostEqual(result, 3.14159, delta=EPSILON)

    def test_quantile_with_method_basic_numpy_array(self) -> None:
        """
        Test _quantile_with_method with numpy array input verifies dtype conversion.

        This test ensures the wrapper properly handles numpy array input and
        converts it to float64 dtype as expected.
        """
        import unittest.mock as mock

        # Test with integer numpy array
        data_int = np.array([1, 2, 3, 4, 5], dtype=np.int32)

        with mock.patch("numpy.quantile", return_value=3.0) as mock_quantile:
            result = _quantile_with_method(data_int, 0.5, "linear")

            # Verify the input was converted to float64
            args, kwargs = mock_quantile.call_args
            array_arg = args[0]
            self.assertEqual(array_arg.dtype, np.float64)
            self.assertEqual(type(result), float)
            self.assertEqual(result, 3.0)

    def test_quantile_with_method_basic_pandas_series(self) -> None:
        """
        Test _quantile_with_method with pandas Series input verifies dtype conversion.

        This test ensures the wrapper properly handles pandas Series input and
        converts it to float64 dtype as expected.
        """
        import unittest.mock as mock

        # Test with integer pandas Series
        data_series = pd.Series([1, 2, 3, 4, 5], dtype=np.int64)

        with mock.patch("numpy.quantile", return_value=3.0) as mock_quantile:
            result = _quantile_with_method(data_series, 0.5, "linear")

            # Verify the input was converted to float64 numpy array
            args, kwargs = mock_quantile.call_args
            array_arg = args[0]
            self.assertIsInstance(array_arg, np.ndarray)
            self.assertEqual(array_arg.dtype, np.float64)
            self.assertEqual(type(result), float)
            self.assertEqual(result, 3.0)

    def test_quantile_with_method_integration_with_trim_weights(self) -> None:
        """
        Test _quantile_with_method integration with trim_weights function.

        This test verifies that _quantile_with_method works correctly when
        called from trim_weights with 'higher' and 'lower' methods, which
        are the only methods actually used in production code.

        The trim_weights function performs winsorization (clipping values to
        percentile bounds), not setting values to 0.
        """
        # Test data - using a range similar to the documented examples
        # This ensures predictable winsorization behavior
        weights = pd.Series(range(1, 101))  # 1 to 100

        # Test with weight_trimming_percentile using tuple (lower, upper)
        # This will use 'higher' for lower bound and 'lower' for upper bound
        trimmed = trim_weights(
            weights, weight_trimming_percentile=(0.05, 0.05), keep_sum_of_weights=False
        )

        # Verify that winsorization occurred (some values should be clipped)
        self.assertTrue(any(trimmed != weights))

        # Verify that extreme values were winsorized (clipped to percentile bounds)
        # The max should be less than the original max (100)
        self.assertLess(trimmed.max(), weights.max())

        # Verify no values were set to zero (winsorization clips, doesn't zero)
        self.assertTrue(all(trimmed > 0))

        # Verify the number of weights remains the same
        self.assertEqual(len(trimmed), len(weights))

        # Verify that all trimmed values are within the clipped range
        # No value should exceed the original range after clipping
        self.assertGreaterEqual(trimmed.min(), weights.min())
        self.assertLessEqual(trimmed.max(), weights.max())

        # Test with single percentile (symmetric trimming)
        # Using 0.01 like in the documented example
        trimmed_symmetric = trim_weights(
            weights, weight_trimming_percentile=0.01, keep_sum_of_weights=False
        )

        # Verify trimming occurred via winsorization
        self.assertEqual(len(trimmed_symmetric), len(weights))

        # Verify that extreme values were clipped (not zeroed)
        # With 0.01 percentile on 100 values, both tails should be clipped
        self.assertLess(trimmed_symmetric.max(), weights.max())

        # Verify no values were set to zero (winsorization clips, doesn't zero)
        self.assertTrue(all(trimmed_symmetric > 0))

        # Verify some values were actually modified (clipped to bounds)
        self.assertTrue(any(trimmed_symmetric != weights))

        # Verify that multiple values can be clipped to the same bound
        # This is characteristic of winsorization
        lower_bound_count = (trimmed_symmetric == trimmed_symmetric.min()).sum()
        upper_bound_count = (trimmed_symmetric == trimmed_symmetric.max()).sum()
        # At least one tail should have multiple values clipped to the same bound
        self.assertTrue(lower_bound_count > 1 or upper_bound_count > 1)

    def test_trim_weights_empty_weights(self) -> None:
        """Test that trim_weights handles empty weights correctly (line 228)."""
        empty_weights = pd.Series(dtype=np.float64)
        result = trim_weights(empty_weights)
        expected = pd.Series(dtype=np.float64)
        pd.testing.assert_series_equal(result, expected)

    def test_trim_weights_verbose_with_trimming(self) -> None:
        """Test verbose logging when trimming occurs (lines 245-249)."""
        weights = pd.Series([0.5, 1.0, 10.0, 20.0, 100.0])
        # weight_trimming_mean_ratio=1 means max is capped at mean
        # With verbose=True, should log clipping info at DEBUG level
        import logging

        with self.assertLogs("balance", level=logging.DEBUG) as cm:
            trim_weights(
                weights,
                weight_trimming_mean_ratio=1,
                verbose=True,
                keep_sum_of_weights=False,
            )
        self.assertTrue(
            any("Clipping weights to" in msg for msg in cm.output),
            f"Expected 'Clipping weights to' in logs, got: {cm.output}",
        )

    def test_trim_weights_verbose_no_trimming(self) -> None:
        """Test verbose logging when no trimming is needed (line 249)."""
        weights = pd.Series([1.0, 1.0, 1.0])  # All same, no extreme weights
        # With these uniform weights, mean_ratio trimming won't clip anything
        import logging

        with self.assertLogs("balance", level=logging.DEBUG) as cm:
            trim_weights(
                weights,
                weight_trimming_mean_ratio=10,  # ratio too large to trim
                verbose=True,
                keep_sum_of_weights=False,
            )
        self.assertTrue(
            any("No extreme weights were trimmed" in msg for msg in cm.output),
            f"Expected 'No extreme weights were trimmed' in logs, got: {cm.output}",
        )

    def test_trim_weights_percentile_wrong_length(self) -> None:
        """Test error for weight_trimming_percentile with wrong length (line 261)."""
        weights = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        with self.assertRaisesRegex(
            ValueError,
            "weight_trimming_percentile must be a single value or a length-2",
        ):
            trim_weights(
                weights,
                # pyrefly: ignore [bad-argument-type]
                weight_trimming_percentile=(0.1, 0.2, 0.3),  # 3 values - invalid
                keep_sum_of_weights=False,
            )

    def test_trim_weights_rejects_percentile_limits_summing_to_one(self) -> None:
        """Lower and upper winsorization limits that overlap raise."""
        weights = pd.Series(np.arange(1.0, 101.0))
        for limits in (0.6, 0.5, (0.5, 0.5), (0.3, 0.7)):
            with self.subTest(limits=limits):
                with self.assertRaisesRegex(ValueError, "lower \\+ upper < 1"):
                    trim_weights(
                        weights,
                        weight_trimming_percentile=limits,
                        keep_sum_of_weights=False,
                    )

    def test_trim_weights_single_tail_full_percentile_preserves_contract(self) -> None:
        weights = pd.Series([1.0, 2.0, 4.0], index=[10, 20, 30], name="survey_weight")
        for limits, bound in (((1.0, 0.0), 4.0), ((0.0, 1.0), 1.0)):
            for keep_sum in (False, True):
                with self.subTest(limits=limits, keep_sum=keep_sum):
                    result = trim_weights(
                        weights,
                        weight_trimming_percentile=limits,
                        keep_sum_of_weights=keep_sum,
                    )
                    expected = pd.Series(
                        [float(weights.mean()) if keep_sum else bound] * 3,
                        index=weights.index,
                        name=weights.name,
                    )
                    pd.testing.assert_series_equal(result, expected)
        zero_minimum = pd.Series([0.0, 2.0, 4.0])
        pd.testing.assert_series_equal(
            trim_weights(
                zero_minimum,
                weight_trimming_percentile=(0.0, 1.0),
                keep_sum_of_weights=False,
            ),
            pd.Series([0.0, 0.0, 0.0]),
        )
        with self.assertRaisesRegex(ValueError, "preserve.*sum|weight mass"):
            trim_weights(zero_minimum, weight_trimming_percentile=(0.0, 1.0))
        pd.testing.assert_series_equal(
            weights,
            pd.Series([1.0, 2.0, 4.0], index=[10, 20, 30], name="survey_weight"),
        )

    def test_trim_weights_preserves_zero_mass_without_nan_normalization(self) -> None:
        weights = pd.Series([0.0, 0.0, 0.0], index=[10, 20, 30], name="survey_weight")
        for limits in (None, (1.0, 0.0), (0.0, 1.0), (0.0, 0.1)):
            with self.subTest(limits=limits):
                result = trim_weights(weights, weight_trimming_percentile=limits)
                pd.testing.assert_series_equal(result, weights)
        with self.assertRaisesRegex(ValueError, "sum is zero"):
            trim_weights(weights, target_sum_weights=1.0)

    def test_trim_weights_rejects_crossing_percentile_bounds(self) -> None:
        """Limits whose adjusted quantiles cross (lower bound > upper bound)
        raise instead of returning arbitrarily clipped weights."""
        weights = pd.Series(np.arange(1.0, 101.0))
        with self.assertRaisesRegex(ValueError, "lower bound .* exceeds the upper"):
            trim_weights(
                weights,
                weight_trimming_percentile=0.49,
                keep_sum_of_weights=False,
            )

    def test_trim_weights_percentile_verbose(self) -> None:
        """Test verbose logging for percentile trimming (line 294)."""
        weights = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        import logging

        with self.assertLogs("balance", level=logging.DEBUG) as cm:
            trim_weights(
                weights,
                weight_trimming_percentile=0.1,
                verbose=True,
                keep_sum_of_weights=False,
            )
        self.assertTrue(
            any("Winsorizing weights to" in msg for msg in cm.output),
            f"Expected 'Winsorizing weights to' in logs, got: {cm.output}",
        )


class TestRejectDataDependentTransfer(balance.testutil.BalanceTestCase):
    """Tests for ``adjustment._reject_data_dependent_transfer``.

    The helper is shared by rake and poststratify (and reserved for
    cbps/ipw) to guard ``predict_weights(data=...)`` against silently
    incorrect transfer scoring when the fitted transformations cannot
    be replayed on a different sample.
    """

    def test_default_origin_raises(self) -> None:
        from balance.adjustment import _reject_data_dependent_transfer

        with self.assertRaisesRegex(
            ValueError,
            "Rake predict_weights\\(data=\\.\\.\\.\\) is unsupported for "
            "models fitted with transformations='default'",
        ):
            _reject_data_dependent_transfer("default", method_name="rake")

    def test_dict_with_quantize_raises(self) -> None:
        from balance.adjustment import _reject_data_dependent_transfer

        with self.assertRaisesRegex(
            ValueError,
            "Rake predict_weights\\(data=\\.\\.\\.\\) is unsupported for "
            "models fitted with data-dependent transformations \\(quantize\\)",
        ):
            _reject_data_dependent_transfer({"x": quantize}, method_name="rake")

    def test_dict_with_fct_lump_raises(self) -> None:
        from balance.adjustment import _reject_data_dependent_transfer

        with self.assertRaisesRegex(
            ValueError,
            "Rake predict_weights\\(data=\\.\\.\\.\\) is unsupported for "
            "models fitted with data-dependent transformations \\(fct_lump\\)",
        ):
            _reject_data_dependent_transfer({"x": fct_lump}, method_name="rake")

    def test_dict_with_both_helpers_lists_both_offenders(self) -> None:
        from balance.adjustment import _reject_data_dependent_transfer

        with self.assertRaisesRegex(
            ValueError,
            r"data-dependent transformations \(fct_lump, quantize\)",
        ):
            _reject_data_dependent_transfer(
                {"x": quantize, "y": fct_lump}, method_name="rake"
            )

    def test_dict_with_deterministic_callables_passes(self) -> None:
        from balance.adjustment import _reject_data_dependent_transfer

        def _passthrough(s: pd.Series) -> pd.Series:
            return s

        # Should not raise.
        _reject_data_dependent_transfer({"x": _passthrough}, method_name="rake")

    def test_none_origin_passes(self) -> None:
        from balance.adjustment import _reject_data_dependent_transfer

        # ``transformations=None`` stores None in transformations_origin
        # (no transforms applied at fit time → safe to replay).
        _reject_data_dependent_transfer(None, method_name="rake")

    def test_indirect_partial_data_dependent_helper_raises(self) -> None:
        # functools.partial wrappers around known data-dependent helpers are
        # rejected the same way direct helper references are rejected.
        import functools

        from balance.adjustment import _reject_data_dependent_transfer

        with self.assertRaisesRegex(
            ValueError,
            r"models fitted with data-dependent transformations \(fct_lump\)",
        ):
            _reject_data_dependent_transfer(
                {"x": functools.partial(fct_lump, prop=0.1)},
                method_name="rake",
            )

    def test_partial_quantize_data_dependent_helper_raises(self) -> None:
        import functools

        from balance.adjustment import _reject_data_dependent_transfer

        with self.assertRaisesRegex(
            ValueError,
            r"models fitted with data-dependent transformations \(quantize\)",
        ):
            _reject_data_dependent_transfer(
                {"x": functools.partial(quantize, q=5)},
                method_name="rake",
            )

    def test_partial_data_dependent_helper_raises_for_poststratify(self) -> None:
        import functools

        from balance.adjustment import _reject_data_dependent_transfer

        with self.assertRaisesRegex(
            ValueError,
            "Poststratify predict_weights\\(data=\\.\\.\\.\\) is unsupported",
        ):
            _reject_data_dependent_transfer(
                {"x": functools.partial(fct_lump, prop=0.1)},
                method_name="poststratify",
            )

    def test_nested_partials_are_unwrapped_and_deduplicated(self) -> None:
        import functools

        from balance.adjustment import _reject_data_dependent_transfer

        nested_fct_lump = functools.partial(functools.partial(fct_lump, prop=0.1))
        with self.assertRaisesRegex(
            ValueError,
            r"data-dependent transformations \(fct_lump, quantize\)",
        ):
            _reject_data_dependent_transfer(
                {
                    "x": nested_fct_lump,
                    "y": functools.partial(quantize, q=4),
                    "z": functools.partial(fct_lump, prop=0.2),
                },
                method_name="rake",
            )

    def test_partial_deterministic_callable_passes(self) -> None:
        import functools

        from balance.adjustment import _reject_data_dependent_transfer

        def _prefix(s: pd.Series, prefix: str) -> pd.Series:
            return prefix + s.astype(str)

        _reject_data_dependent_transfer(
            {"x": functools.partial(_prefix, prefix="fit_")},
            method_name="rake",
        )

    def test_method_name_is_interpolated_into_message(self) -> None:
        from balance.adjustment import _reject_data_dependent_transfer

        # rake → "Rake", poststratify → "Poststratify".
        with self.assertRaisesRegex(
            ValueError,
            "Poststratify predict_weights\\(data=\\.\\.\\.\\) is unsupported",
        ):
            _reject_data_dependent_transfer("default", method_name="poststratify")

        with self.assertRaisesRegex(
            ValueError, "re-fit poststratify on the scoring data"
        ):
            _reject_data_dependent_transfer("default", method_name="poststratify")

    def test_dict_without_offenders_passes(self) -> None:
        from balance.adjustment import _reject_data_dependent_transfer

        # Empty dict is a valid "no-op transforms" fit and must pass.
        _reject_data_dependent_transfer({}, method_name="rake")

    def test_effective_overrides_origin_for_offender_check(self) -> None:
        # When the user-supplied dict contains a data-dependent helper
        # for a variable that was filtered out at fit time, the offender
        # check must run against the EFFECTIVE (filtered) dict, not the
        # ORIGINAL one. Otherwise transfer scoring rejects a model for
        # a transformation that was never actually applied.
        from balance.adjustment import _reject_data_dependent_transfer

        # Should not raise: origin has quantize for "unused_var", but
        # effective (filtered) only has the safe callable for "used_var".
        _reject_data_dependent_transfer(
            {"unused_var": quantize, "used_var": str.upper},
            method_name="rake",
            transformations_effective={"used_var": str.upper},
        )

    def test_effective_still_raises_when_in_scope_offender(self) -> None:
        # The complement to the above: when the effective dict actually
        # contains a data-dependent helper, the guard MUST raise.
        from balance.adjustment import _reject_data_dependent_transfer

        with self.assertRaisesRegex(
            ValueError,
            r"data-dependent transformations \(quantize\)",
        ):
            _reject_data_dependent_transfer(
                {"used_var": quantize},
                method_name="rake",
                transformations_effective={"used_var": quantize},
            )

    def test_default_origin_raises_regardless_of_effective(self) -> None:
        # ``transformations='default'`` is the user's literal intent; the
        # guard must reject it even though the effective dict is a
        # resolved (and possibly safe-looking) value.
        from balance.adjustment import _reject_data_dependent_transfer

        with self.assertRaisesRegex(
            ValueError,
            "transformations='default'",
        ):
            _reject_data_dependent_transfer(
                "default",
                method_name="rake",
                transformations_effective={"x": str.upper},
            )

    def test_effective_none_means_empty_not_fallback(self) -> None:
        # When the caller explicitly passes ``transformations_effective=None``,
        # the helper must treat it as "no effective transformations" (no
        # rejection) and MUST NOT fall back to inspecting
        # ``transformations_origin``. Poststratify hits this when every
        # user-supplied transform key is out of scope for the selected
        # variables: ``transformations_to_apply`` collapses to ``None``
        # and gets stored as ``model['transformations']``. Without the
        # explicit-None semantics, the helper would re-inspect the
        # unfiltered ``transformations_origin`` and falsely reject a
        # ``quantize`` that was never applied.
        from balance.adjustment import _reject_data_dependent_transfer

        # Should not raise.
        _reject_data_dependent_transfer(
            {"unused_var": quantize, "another": fct_lump},
            method_name="rake",
            transformations_effective=None,
        )

    def test_omitted_effective_falls_back_to_origin(self) -> None:
        # Distinct from the explicit-None case above: when the caller
        # OMITS ``transformations_effective`` entirely, the helper falls
        # back to inspecting ``transformations_origin``. This keeps the
        # single-arg call site (used by direct unit tests) terse.
        from balance.adjustment import _reject_data_dependent_transfer

        with self.assertRaisesRegex(
            ValueError,
            r"data-dependent transformations \(quantize\)",
        ):
            _reject_data_dependent_transfer({"x": quantize}, method_name="rake")


class TestWarnDefaultTransformationsNotTransferable(balance.testutil.BalanceTestCase):
    def test_logs_method_specific_transfer_guidance(self) -> None:
        from balance.adjustment import _warn_default_transformations_not_transferable

        with self.assertLogs("balance", level="WARNING") as cm:
            _warn_default_transformations_not_transferable("rake")

        output = " ".join(cm.output)
        self.assertIn("rake(store_fit_metadata=True)", output)
        self.assertIn("transformations='default'", output)
        self.assertIn("predict_weights(data=...) will raise", output)
        self.assertIn("deterministic transformations", output)

    def test_strips_method_name_whitespace(self) -> None:
        from balance.adjustment import _warn_default_transformations_not_transferable

        with self.assertLogs("balance", level="WARNING") as cm:
            _warn_default_transformations_not_transferable("  rake  ")

        self.assertIn("rake(store_fit_metadata=True)", " ".join(cm.output))

    def test_rejects_empty_method_name(self) -> None:
        from balance.adjustment import _warn_default_transformations_not_transferable

        with self.assertRaisesRegex(ValueError, "non-empty string"):
            _warn_default_transformations_not_transferable("   ")

    def test_rejects_non_string_method_name(self) -> None:
        from balance.adjustment import _warn_default_transformations_not_transferable

        with self.assertRaisesRegex(TypeError, "must be a string"):
            _warn_default_transformations_not_transferable(123)  # type: ignore[arg-type]
