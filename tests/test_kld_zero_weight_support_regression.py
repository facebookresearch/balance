# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from balance.stats_and_plots.weighted_comparisons_stats import kld


class KLDZeroWeightSupportRegressionTest(unittest.TestCase):
    def test_zero_weight_extreme_does_not_change_distance(self) -> None:
        sample = pd.DataFrame({"x": [2.0, 3.0, 4.0]})
        target = pd.DataFrame({"x": [3.0, 4.0, 5.0]})
        expected = kld(sample, target)["x"]
        extended = pd.DataFrame({"x": [2.0, 3.0, 4.0, -1000.0]})
        self.assertAlmostEqual(kld(extended, target, [1, 1, 1, 0])["x"], expected)

    def test_zero_weight_values_do_not_change_binary_dispatch(self) -> None:
        sample = pd.DataFrame({"x": [0.0, 1.0, 2.0]}, index=[5, 5, 9])
        target = pd.DataFrame({"x": [3.0, 0.0, 1.0]}, index=[7, 7, 8])

        actual = kld(sample, target, [1, 1, 0], [0, 1, 3])
        expected = kld(sample.iloc[:2], target.iloc[1:], [1, 1], [1, 3])
        pd.testing.assert_series_equal(actual, expected)
        self.assertAlmostEqual(actual["x"], np.log(4 / 3) / 2)

    def test_one_contributing_binary_value_per_side_uses_discrete_support(self) -> None:
        sample = pd.DataFrame({"x": [0.0, 2.0]})
        target = pd.DataFrame({"x": [1.0, 3.0]})
        actual = kld(sample, target, [1, 0], [1, 0])
        pd.testing.assert_series_equal(actual, kld(sample.iloc[:1], target.iloc[:1]))

    def test_invalid_observed_weights_are_rejected_before_filtering(self) -> None:
        sample = pd.DataFrame({"x": [0.0, 1.0, 2.0]})
        target = pd.DataFrame({"x": [0.0, 1.0, 3.0]})
        for invalid in (-1.0, np.nan, np.inf):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "finite and non-negative"):
                    kld(sample, target, [1, 1, invalid], [1, 1, 0])

    def test_non_vector_weights_cannot_duplicate_observations(self) -> None:
        sample = pd.DataFrame({"x": [2.0, 3.0, 4.0]})
        target = pd.DataFrame({"x": [2.5, 3.5, 4.5]})
        for weights in (np.ones((len(sample), 2)), np.array(1.0)):
            with self.subTest(weights=weights):
                with self.assertRaisesRegex(ValueError, "weights must be a 1D array"):
                    kld(sample, target, weights)

    def test_continuous_kld_is_invariant_when_weights_sum_above_float_range(
        self,
    ) -> None:
        sample = pd.DataFrame({"x": [2.0, 3.0, 4.0]})
        target = pd.DataFrame({"x": [2.5, 3.5, 4.5]})

        actual = kld(sample, target, [1e308, 1e308, 5e307], [1e308, 5e307, 1e308])
        expected = kld(sample, target, [1, 1, 0.5], [1, 0.5, 1])

        pd.testing.assert_series_equal(actual, expected)

    def test_continuous_kld_rejects_ineffective_mass_without_a_kde_warning(
        self,
    ) -> None:
        sample = pd.DataFrame({"x": [2.0, 3.0, 4.0]})
        target = pd.DataFrame({"x": [2.5, 3.5, 4.5]})

        with self.assertRaisesRegex(ValueError, "no effective variation for KDE"):
            kld(sample, target, [1e308, 1.0, 1.0])
