# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import unittest
from typing import Any

import pandas as pd
from balance import BalanceFrame, SampleFrame
from balance.adjustment import trim_weights
from balance.util import _assert_type


class WeightingZeroSupportTrimmingTest(unittest.TestCase):
    def test_lower_trimming_preserves_zero_target_support_in_fit_and_replay(
        self,
    ) -> None:
        sample = pd.DataFrame(
            {
                "id": ["s0", "s1", "s2"],
                "a": ["a", "a", "b"],
                "b": ["x", "y", "x"],
                "weight": [1.0, 1.0, 1.0],
            },
            index=pd.Index([10, 10, 20]),
        )
        target = sample.assign(id=["t0", "t1", "t2"], weight=[1.0, 1.0, 0.0])
        expected = pd.Series([1.0, 1.0, 0.0], index=sample.index, name="weight")
        cases: list[tuple[str, pd.DataFrame, dict[str, Any]]] = [
            ("rake", target, {}),
            ("poststratify", target.iloc[:2], {"strict_matching": False}),
        ]
        for method, target_df, options in cases:
            with self.subTest(method=method):
                sample_frame = SampleFrame.from_frame(sample)
                target_frame = SampleFrame.from_frame(target_df)
                fitted = BalanceFrame(sample=sample_frame, target=target_frame).fit(
                    method=method,
                    transformations=None,
                    weight_trimming_percentile=(0.1, 0.0),
                    **options,
                )
                pd.testing.assert_series_equal(
                    _assert_type(fitted.weight_series), expected
                )
                pd.testing.assert_series_equal(fitted.predict_weights(), expected)
                holdout = SampleFrame.from_frame(
                    sample.iloc[::-1].assign(id=["h0", "h1", "h2"])
                )
                pd.testing.assert_series_equal(
                    fitted.predict_weights(
                        data=BalanceFrame(sample=holdout, target=target_frame)
                    ),
                    expected.iloc[::-1],
                )

    def test_lower_trimming_keeps_zero_design_weight_rows_at_zero(self) -> None:
        sample = pd.DataFrame(
            {
                "id": ["s0", "s1", "s2", "s3", "s4", "s5"],
                "a": ["a", "a", "a", "b", "b", "b"],
                "b": ["x", "y", "x", "y", "x", "y"],
                "weight": [0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            }
        )
        target = pd.DataFrame(
            {
                "id": ["t0", "t1", "t2", "t3"],
                "a": ["a", "a", "b", "b"],
                "b": ["x", "y", "x", "y"],
                "weight": [1.0, 1.0, 1.0, 1.0],
            }
        )
        for method in ("rake", "poststratify"):
            with self.subTest(method=method):
                fitted = BalanceFrame(
                    sample=SampleFrame.from_frame(sample),
                    target=SampleFrame.from_frame(target),
                ).fit(
                    method=method,
                    transformations=None,
                    weight_trimming_percentile=(0.2, 0.0),
                )
                weights = _assert_type(fitted.weight_series)
                self.assertEqual(weights.iloc[0], 0.0)
                self.assertAlmostEqual(weights.sum(), 4.0)
                self.assertEqual(fitted.predict_weights().iloc[0], 0.0)

    def test_trim_excludes_zero_sample_mass_cells_in_fit_and_replay(self) -> None:
        sample = pd.DataFrame(
            {
                "id": ["s0", "s1", "s2", "s3"],
                "a": ["a", "a", "b", "b"],
                "b": ["x", "y", "x", "y"],
                "weight": [0.0, 2.0, 3.0, 4.0],
            },
            index=pd.Index([10, 10, 20, 30]),
        )
        for method, selected_total in (("rake", 9.0), ("poststratify", 8.0)):
            with self.subTest(method=method):
                target = SampleFrame.from_frame(
                    sample.assign(
                        id=["t0", "t1", "t2", "t3"], weight=[1.0, 1.0, 2.0, 5.0]
                    )
                )
                fitted = BalanceFrame(
                    sample=SampleFrame.from_frame(sample), target=target
                ).fit(
                    method=method,
                    transformations=None,
                    weight_trimming_percentile=0.25,
                )
                weights = _assert_type(fitted.weight_series)
                self.assertEqual(weights.iloc[0], 0.0)
                self.assertAlmostEqual(weights.sum(), selected_total)
                pd.testing.assert_series_equal(fitted.predict_weights(), weights)

                holdout = SampleFrame.from_frame(
                    sample.iloc[::-1].assign(id=["h0", "h1", "h2", "h3"])
                )
                transfer = fitted.predict_weights(
                    data=BalanceFrame(sample=holdout, target=target)
                )
                self.assertEqual(transfer.iloc[-1], 0.0)
                self.assertAlmostEqual(
                    transfer.sum(), _assert_type(target.weight_series).sum()
                )
                pd.testing.assert_index_equal(transfer.index, holdout.df.index)

    def test_small_positive_weights_can_be_fitted_and_replayed(self) -> None:
        sample = pd.DataFrame(
            {
                "id": ["s0", "s1", "s2", "s3"],
                "a": ["a", "a", "b", "b"],
                "b": ["x", "y", "x", "y"],
                "weight": [2e-200, 4e-200, 3e-200, 6e-200],
            }
        )
        expected = pd.Series([3e-200, 9e-200, 1e-200, 3e-200], name="weight")
        for method in ("rake", "poststratify"):
            with self.subTest(method=method):
                target = SampleFrame.from_frame(
                    sample.assign(id=["t0", "t1", "t2", "t3"], weight=expected)
                )
                fitted = BalanceFrame(
                    sample=SampleFrame.from_frame(sample), target=target
                ).fit(method=method, transformations=None)
                pd.testing.assert_series_equal(
                    _assert_type(fitted.weight_series), expected, rtol=1e-12, atol=0.0
                )
                pd.testing.assert_series_equal(
                    fitted.predict_weights(), expected, rtol=1e-12, atol=0.0
                )

    def test_trim_normalizes_subnormal_weight_totals_without_infinite_scaling(
        self,
    ) -> None:
        pd.testing.assert_series_equal(
            trim_weights(pd.Series([0.0, 1e-320, 1e-320]), target_sum_weights=2.0),
            pd.Series([0.0, 1.0, 1.0]),
        )
