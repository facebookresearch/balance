# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import unittest
from fractions import Fraction
from unittest import mock

import numpy as np
import pandas as pd
from balance.stats_and_plots import weighted_stats
from balance.stats_and_plots.weighted_stats import (
    ci_of_weighted_mean,
    relative_frequency_table,
    var_of_weighted_mean,
    weighted_mean,
    weighted_sd,
    weighted_var,
)
from balance.stats_and_plots.weights_stats import design_effect, kish_deff_stats


class WeightedMomentOverflowRegressionTest(unittest.TestCase):
    def test_weighted_mean_does_not_overflow_integer_products(self) -> None:
        result = weighted_mean([10**12, 2 * 10**12], [10**7, 10**7])
        self.assertEqual(result.iloc[0], 1.5 * 10**12)

    def test_weighted_mean_does_not_overflow_integer_weight_totals(self) -> None:
        result = weighted_mean([0, 1], [2**62, 2**62])
        self.assertEqual(result.iloc[0], 0.5)

    def test_variances_with_large_nullable_integer_weights(self) -> None:
        values = pd.Series([1, 2, 3, 100], dtype="Int64")
        weights = pd.Series([10**10, 10**10, 10**10, pd.NA], dtype="Int64")
        self.assertAlmostEqual(weighted_var(values, weights).iloc[0], 1.0)
        self.assertAlmostEqual(var_of_weighted_mean(values, weights).iloc[0], 2 / 9)

    def test_exact_moments_preserve_nullable_integer_values(self) -> None:
        for dtype, offset in (("Int64", 2**53), ("UInt64", 2**63)):
            with self.subTest(dtype=dtype):
                values = pd.Series([offset + 1, pd.NA, offset + 3], dtype=dtype)
                self.assertEqual(weighted_mean(values).iloc[0], float(offset + 2))
                self.assertEqual(weighted_var(values).iloc[0], 2.0)
                self.assertEqual(var_of_weighted_mean(values).iloc[0], 0.5)

    def test_exact_moments_accept_skewed_nullable_integer_weights(self) -> None:
        values = pd.Series([0, 1000, 1])
        for dtype, dominant in (("Int64", 10**16 + 1), ("UInt64", 2**63 + 1)):
            with self.subTest(dtype=dtype):
                weights = pd.Series([1, pd.NA, dominant], dtype=dtype)
                expected_mean = float(Fraction(dominant, 1 + dominant))
                expected_var_of_mean = float(
                    Fraction(2 * dominant**2, (1 + dominant) ** 4)
                )
                self.assertEqual(weighted_mean(values, weights).iloc[0], expected_mean)
                self.assertEqual(weighted_var(values, weights).iloc[0], 0.5)
                self.assertEqual(
                    var_of_weighted_mean(values, weights).iloc[0], expected_var_of_mean
                )

    def test_exact_moments_accept_nullable_boolean_values(self) -> None:
        values = pd.Series([False, pd.NA, True], dtype="boolean")
        dominant = 10**16
        weights = [1, 10 * dominant, dominant]
        self.assertEqual(
            weighted_mean(values, weights).iloc[0],
            float(Fraction(dominant, 1 + dominant)),
        )
        self.assertEqual(weighted_var(values, weights).iloc[0], 0.5)
        self.assertEqual(
            var_of_weighted_mean(values, weights).iloc[0],
            float(Fraction(2 * dominant**2, (1 + dominant) ** 4)),
        )

    def test_frequency_table_aggregates_large_integer_weights(self) -> None:
        values = pd.Series(["a", "a", "b"])
        result = relative_frequency_table(values, w=pd.Series([2**62] * 3))
        self.assertEqual(result["prop"].tolist(), [2 / 3, 1 / 3])

    def test_design_effect_is_stable_when_integer_weights_are_scaled(self) -> None:
        weights = pd.Series([0, 50_000, 100_000], dtype=np.int32)
        stats = kish_deff_stats(weights)
        self.assertAlmostEqual(stats.deff, 5 / 3)
        self.assertAlmostEqual(stats.ess, 9 / 5)
        self.assertAlmostEqual(stats.essp, 3 / 5)

    def test_design_effect_is_stable_at_extreme_float_scales(self) -> None:
        for scale in (1e-300, 1e300):
            with self.subTest(scale=scale):
                self.assertAlmostEqual(
                    design_effect([0.0, scale, 2 * scale, np.nan]), 5 / 3
                )

    def test_floating_weight_scale_does_not_change_moments(self) -> None:
        values = pd.DataFrame({"both": [1.0, 8.0, np.nan], "other": [np.nan, 1.0, 8.0]})
        for scale in (1e-300, 1e300):
            with self.subTest(scale=scale):
                weights = [scale, 2 * scale, scale]
                np.testing.assert_allclose(
                    weighted_mean(values, weights), [17 / 3, 10 / 3]
                )
                np.testing.assert_allclose(weighted_var(values, weights), [49 / 2] * 2)
                np.testing.assert_allclose(
                    var_of_weighted_mean(values, weights), [392 / 81] * 2
                )

    def test_moment_weight_scale_uses_each_columns_observed_values(self) -> None:
        values = pd.DataFrame(
            {"partial": [1.0, 2.0, np.nan], "complete": [1.0, 2.0, 3.0]}
        )
        weights = [1e-200, 2e-200, 1.0]

        self.assertAlmostEqual(weighted_mean(values, weights)["partial"], 5 / 3)
        self.assertAlmostEqual(weighted_var(values, weights)["partial"], 0.5)
        self.assertAlmostEqual(weighted_sd(values, weights)["partial"], np.sqrt(0.5))
        self.assertAlmostEqual(var_of_weighted_mean(values, weights)["partial"], 8 / 81)

    def test_nearly_concentrated_weights_preserve_reliability_correction(self) -> None:
        for weights in ([1, 10**16], [1e-200, 1e200]):
            with self.subTest(weights=weights):
                # For two positive weights the variance equals the squared
                # value difference divided by two, for every weight ratio.
                self.assertEqual(weighted_var([1, 2], weights).iloc[0], 0.5)
        dominant = 10**16
        expected = float(Fraction(2 * dominant**2, (1 + dominant) ** 4))
        self.assertEqual(var_of_weighted_mean([1, 2], [1, dominant]).iloc[0], expected)

    def test_large_offsets_preserve_integer_differences_and_duplicate_labels(
        self,
    ) -> None:
        values = pd.DataFrame(
            [
                [2**53 + 1, -(2**63)],
                [2**53 + 2, -(2**63) + 1],
            ],
            columns=["x", "x"],
        )
        self.assertEqual(
            weighted_mean(values).tolist(), [float(2**53 + 2), float(-(2**63))]
        )
        self.assertEqual(weighted_var(values).tolist(), [0.5, 0.5])
        self.assertEqual(var_of_weighted_mean(values).tolist(), [0.125, 0.125])

    def test_large_integer_variance_survives_mixed_float_columns(self) -> None:
        for dtype, offset in (
            ("int64", 2**53),
            ("Int64", 2**53),
            ("uint64", 2**63),
            ("UInt64", 2**63),
        ):
            with self.subTest(dtype=dtype):
                values = pd.DataFrame(
                    {
                        "integer": pd.Series([offset, offset + 1], dtype=dtype),
                        "float": [1.0, 2.0],
                    }
                )
                self.assertEqual(weighted_var(values).tolist(), [0.5, 0.5])
                self.assertEqual(var_of_weighted_mean(values).tolist(), [0.125, 0.125])

    def test_finite_mean_survives_value_sum_overflow(self) -> None:
        values = [1e308, 1e308]
        self.assertEqual(weighted_mean(values, [1, 1]).iloc[0], 1e308)
        self.assertEqual(weighted_var(values, [1, 1]).iloc[0], 0.0)
        self.assertEqual(var_of_weighted_mean(values, [1, 1]).iloc[0], 0.0)

    def test_weighted_mean_preserves_small_terms_when_large_terms_cancel(self) -> None:
        self.assertEqual(weighted_mean([-1e16, 1.0, 1e16]).iloc[0], 1 / 3)
        self.assertEqual(weighted_mean([-1e16, 1.0, 5e15], [1, 1, 2]).iloc[0], 0.25)

    def test_variances_use_unrounded_center_for_adjacent_floats(self) -> None:
        high = np.nextafter(1.0, np.inf)
        delta = high - 1.0
        values = pd.Series([1.0, high, 1000.0], dtype="Float64")
        weights = pd.Series([1.0, 1.0, pd.NA], dtype="Float64")
        self.assertEqual(weighted_var(values, weights).iloc[0], delta**2 / 2)
        self.assertEqual(var_of_weighted_mean(values, weights).iloc[0], delta**2 / 8)

    def test_variance_of_mean_survives_weighted_square_underflow(self) -> None:
        low = 2.0**-253
        high = np.nextafter(low, np.inf)
        expected = (high - low) ** 2 / 8
        self.assertGreater(expected, 0)
        self.assertEqual(
            var_of_weighted_mean([low, high], [low, low]).iloc[0], expected
        )

    def test_variance_of_mean_survives_subnormal_squared_residuals(self) -> None:
        values = [0.0, 0.0, 1.0]
        var_at_unit_scale = var_of_weighted_mean(values, [1.0, 1.0, 3e-92]).iloc[0]
        var_at_small_scale = var_of_weighted_mean(values, [1e-70, 1e-70, 3e-162]).iloc[
            0
        ]
        np.testing.assert_allclose(
            var_at_small_scale, var_at_unit_scale, rtol=1e-14, atol=0
        )

    def test_subnormal_products_can_have_a_representable_mean(self) -> None:
        value = np.nextafter(0.0, 1.0)
        self.assertEqual(weighted_mean([value, value], [0.25, 0.5]).iloc[0], value)

    def test_float32_weights_and_values_use_double_precision_arithmetic(self) -> None:
        values = np.array([2**68, 3 * 2**68], dtype=np.float32)
        weights = pd.Series([2**68, 2**68], dtype="Float32")
        self.assertEqual(weighted_mean(values, weights).iloc[0], float(2**69))
        self.assertEqual(weighted_var(values, weights).iloc[0], float(2**137))
        self.assertEqual(var_of_weighted_mean(values, weights).iloc[0], float(2**135))

    def test_nullable_float32_values_square_residuals_in_double_precision(
        self,
    ) -> None:
        # Squares of float32 residuals overflow above about 1.8e19.
        values = pd.DataFrame(
            {"x": pd.array([2**68, None, 3 * 2**68], dtype="Float32")}
        )
        weights = [1.0, 1.0, 1.0]
        self.assertEqual(weighted_mean(values, weights).iloc[0], float(2**69))
        self.assertEqual(weighted_var(values, weights).iloc[0], float(2**137))
        self.assertEqual(var_of_weighted_mean(values, weights).iloc[0], float(2**135))

    def test_standard_deviation_stays_in_range_when_variance_does_not(self) -> None:
        for scale in (1e200, 1e-200):
            with self.subTest(scale=scale):
                result = weighted_stats.weighted_sd([-scale, scale]).iloc[0]
                self.assertAlmostEqual(result / scale, np.sqrt(2))

    def test_confidence_interval_stays_in_range_when_variance_does_not(self) -> None:
        reference = ci_of_weighted_mean([-1.0, 1.0]).iloc[0]
        self.assertIsInstance(reference[0], np.float64)
        for scale in (1e200, 1e-200):
            with self.subTest(scale=scale):
                interval = ci_of_weighted_mean([-scale, scale]).iloc[0]
                np.testing.assert_allclose(np.asarray(interval) / scale, reference)

    def test_confidence_interval_preserves_a_finite_bound_with_overflowing_margin(
        self,
    ) -> None:
        scaled = [-1.0, 1.75]
        expected_lower, _ = ci_of_weighted_mean(scaled).iloc[0]
        lower, upper = ci_of_weighted_mean([-1e308, 1.75e308]).iloc[0]
        self.assertAlmostEqual(lower / 1e308, expected_lower)
        self.assertTrue(np.isposinf(upper))

    def test_frequency_table_can_normalize_overflowing_group_totals(self) -> None:
        values = pd.Series(["a", "a", "b"])
        result = relative_frequency_table(values, w=pd.Series([1e308] * 3))
        self.assertEqual(result["prop"].tolist(), [2 / 3, 1 / 3])

    def test_frequency_table_ignores_large_weights_for_missing_categories(self) -> None:
        values = pd.Series([None, "a", "b"])
        result = relative_frequency_table(values, w=pd.Series([1e308, 1e-308, 2e-308]))
        np.testing.assert_allclose(result["prop"], [1 / 3, 2 / 3])

    def test_large_integer_values_stay_vectorized(self) -> None:
        # Nanosecond timestamps exceed 2**52 but keep 16 significant digits as
        # floats, so the exact path would only make large frames slower.
        timestamps = [1_700_000_000 * 10**9 + day * 86_400 * 10**9 for day in range(4)]
        values = pd.DataFrame({"ts": pd.Series(timestamps, dtype="int64")})
        weights = [1.0, 2.0, 3.0, 4.0]
        exact_mean = sum(
            Fraction(value) * Fraction(weight)
            for value, weight in zip(timestamps, weights)
        ) / Fraction(sum(weights))
        with mock.patch.object(
            weighted_stats, "_exact_weighted_moment", side_effect=AssertionError
        ):
            result = weighted_mean(values, weights).iloc[0]
            weighted_var(values, weights)
            var_of_weighted_mean(values, weights)
        np.testing.assert_allclose(result, float(exact_mean), rtol=1e-15)

    def test_wide_weight_range_without_a_dominant_weight_stays_vectorized(self) -> None:
        # The weights span many orders of magnitude, but none dominates, so the
        # vectorized formula is accurate and the exact path must not run.
        observations = [1, 2, 3, 4]
        values = pd.DataFrame({"x": [float(value) for value in observations]})
        for weights in ([1e-8, 1.0, 2.0, 3.0], [1e-100, 1.0, 2.0, 3.0]):
            with self.subTest(smallest_weight=weights[0]):
                exact = [Fraction(weight) for weight in weights]
                total = sum(exact)
                mean = sum(Fraction(x) * w for x, w in zip(observations, exact)) / total
                residuals = [Fraction(x) - mean for x in observations]
                variance = (total / (total**2 - sum(w * w for w in exact))) * sum(
                    w * r * r for w, r in zip(exact, residuals)
                )
                variance_of_mean = sum(
                    (w * r) ** 2 for w, r in zip(exact, residuals)
                ) / (total**2)
                with mock.patch.object(
                    weighted_stats, "_exact_weighted_moment", side_effect=AssertionError
                ):
                    result = [
                        weighted_mean(values, weights).iloc[0],
                        weighted_var(values, weights).iloc[0],
                        var_of_weighted_mean(values, weights).iloc[0],
                    ]
                np.testing.assert_allclose(
                    result,
                    [float(mean), float(variance), float(variance_of_mean)],
                    rtol=1e-12,
                )

    def test_variance_of_mean_with_a_heavy_weight_and_a_large_offset(self) -> None:
        # For two points the variance of the mean is
        # 2 * (w1 * w2 * (x2 - x1)) ** 2 / (w1 + w2) ** 4.
        low, high, light, heavy = 1000.0, 1000.0002, 3, 10**7
        gap = Fraction(high) - Fraction(low)
        expected = float(2 * (light * heavy * gap) ** 2 / (light + heavy) ** 4)
        result = var_of_weighted_mean([low, high], [light, heavy]).iloc[0]
        np.testing.assert_allclose(result, expected, rtol=1e-9)
