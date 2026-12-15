# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import unittest
from typing import Any, cast

import numpy as np
import pandas as pd
from balance import BalanceFrame, SampleFrame
from balance.adjustment import trim_weights
from balance.util import _assert_type
from balance.weighting_methods.ipw import weights_from_link


def _unknown_as_missing(values: pd.Series) -> pd.Series:
    return values.mask(values.eq("unknown"))


def _weighted_frame(frame: pd.DataFrame) -> SampleFrame:
    return SampleFrame.from_frame(frame, id_column="id", weight_column="weight")


class WeightingReplayRegressionTest(unittest.TestCase):
    def test_poststratification_replays_raw_and_transformed_missing_rows(
        self,
    ) -> None:
        sample = pd.DataFrame(
            {
                "id": ["s0", "s1", "s2", "s3", "s4"],
                "x": ["a", "unknown", None, "b", "a"],
                "weight": [2.0, 4.0, 11.0, 1.0, 2.0],
            },
            index=pd.Index([7, 7, 3, 3, 2], name="row"),
        )
        target = sample.assign(
            id=["t0", "t1", "t2", "t3", "t4"], weight=[1.0, 3.0, 10.0, 5.0, 3.0]
        )
        target_frame = _weighted_frame(target)
        expected = pd.Series(
            [2.0, np.nan, np.nan, 5.0, 2.0], index=sample.index, name="weight"
        )
        held_out = BalanceFrame(
            sample=_weighted_frame(sample.iloc[::-1]), target=target_frame
        )
        for method in ("poststratify", "rake"):
            with self.subTest(method=method):
                fitted = BalanceFrame(
                    sample=_weighted_frame(sample), target=target_frame
                ).fit(
                    method=method,
                    transformations={"x": _unknown_as_missing},
                    na_action="drop",
                )
                pd.testing.assert_series_equal(fitted.weight_series, expected)
                pd.testing.assert_series_equal(fitted.predict_weights(), expected)
                np.testing.assert_array_equal(
                    _assert_type(fitted.model)["sample_rows_kept"],
                    [True, False, False, True, True],
                )
                pd.testing.assert_series_equal(
                    fitted.predict_weights(data=held_out), expected.iloc[::-1]
                )
                # Models saved before cell masses were stored replay the same way.
                legacy_model = _assert_type(fitted.model)
                legacy_model.pop("sample_cell_mass", None)
                legacy_model.pop("target_cell_mass", None)
                pd.testing.assert_series_equal(fitted.predict_weights(), expected)

    def test_poststratification_keeps_finite_weights_when_cell_ratios_do_not(
        self,
    ) -> None:
        # Target/design cell ratios of 1e310 (overflow) and 1e-400 (underflow).
        for design, calibrated in (
            ([1e-310, 1.0], [1.0, 1.0]),
            ([1e300, 1e300], [1e-100, 3e-100]),
        ):
            with self.subTest(design=design):
                sample = pd.DataFrame(
                    {"id": ["s0", "s1"], "x": ["a", "b"], "weight": design},
                    index=pd.Index([7, 7], name="row"),
                )
                target_frame = _weighted_frame(
                    sample.assign(id=["t0", "t1"], weight=calibrated)
                )
                fitted = BalanceFrame(
                    sample=_weighted_frame(sample), target=target_frame
                ).fit(method="poststratify", transformations=None)
                expected = pd.Series(calibrated, index=sample.index, name="weight")
                pd.testing.assert_series_equal(
                    fitted.weight_series, expected, rtol=1e-12, atol=0
                )
                pd.testing.assert_series_equal(
                    fitted.predict_weights(), expected, rtol=1e-12, atol=0
                )
                held_out = BalanceFrame(
                    sample=_weighted_frame(sample.iloc[::-1]), target=target_frame
                )
                pd.testing.assert_series_equal(
                    fitted.predict_weights(data=held_out),
                    expected.iloc[::-1],
                    rtol=1e-12,
                    atol=0,
                )

    def test_rake_replays_finite_weights_at_extreme_fit_time_cell_ratios(
        self,
    ) -> None:
        sample = pd.DataFrame(
            {
                "id": ["s0", "s1", "s2", "s3"],
                "a": ["a", "a", "b", "b"],
                "b": ["x", "y", "x", "y"],
                "weight": [1e-320, 1e-200, 1e-200, 1.0],
            },
            index=pd.Index([7, 7, 2, 1], name="row"),
        )
        target_frame = _weighted_frame(
            sample.assign(id=["t0", "t1", "t2", "t3"], weight=[0.16, 0.64, 0.04, 0.16])
        )
        fitted = BalanceFrame(sample=_weighted_frame(sample), target=target_frame).fit(
            method="rake", transformations=None
        )
        weights = _assert_type(fitted.weight_series)
        # In the first cell, fitted mass / design mass is about 0.2 / 1e-320,
        # which overflows to infinity although the row's weight is 0.2.
        np.testing.assert_allclose(weights.sum(), 1.0, rtol=1e-6)
        np.testing.assert_allclose(weights.iloc[0], 0.2, rtol=1e-6)
        self.assertTrue((weights > 0).all())
        pd.testing.assert_series_equal(fitted.predict_weights(), weights)
        held_out = BalanceFrame(
            sample=_weighted_frame(sample.iloc[::-1]), target=target_frame
        )
        pd.testing.assert_series_equal(
            fitted.predict_weights(data=held_out), weights.iloc[::-1]
        )

    def test_propensity_fit_and_scoring_keep_zero_design_weights(self) -> None:
        sample = pd.DataFrame(
            {
                "id": [f"s{i}" for i in range(6)],
                "age": range(6),
                "weight": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            },
            index=pd.Index([10, 10, 6, 4, 3, 7], name="row"),
        )
        target_frame = _weighted_frame(
            sample.assign(
                id=[f"t{i}" for i in range(6)], weight=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
            )
        )
        holdout = _weighted_frame(sample.iloc[::-1])
        for method in ("ipw", "cbps"):
            with self.subTest(method=method):
                fitted = BalanceFrame(
                    sample=_weighted_frame(sample), target=target_frame
                ).fit(
                    method=method,
                    transformations=None,
                    weight_trimming_mean_ratio=None,
                    weight_trimming_percentile=(0.1, 0.0),
                    **cast(
                        dict[str, Any], {"num_lambdas": 1} if method == "ipw" else {}
                    ),
                )
                weights = _assert_type(fitted.weight_series)
                self.assertEqual(weights.iloc[0], 0.0)
                self.assertAlmostEqual(weights.sum(), 21.0)
                self.assertTrue((weights.iloc[1:] > 0.0).all())
                pd.testing.assert_index_equal(weights.index, sample.index)
                pd.testing.assert_series_equal(fitted.predict_weights(), weights)

                transferred = fitted.predict_weights(
                    data=BalanceFrame(sample=holdout, target=target_frame)
                )
                self.assertEqual(transferred.iloc[-1], 0.0)
                self.assertAlmostEqual(transferred.sum(), 21.0)
                pd.testing.assert_index_equal(transferred.index, holdout.df.index)

    def test_ipw_trim_uses_only_rows_with_design_mass(self) -> None:
        sample_weights = pd.Series(
            [0.0, 1.0, 2.0, 3.0], index=pd.Index([5, 5, 2, 1]), name="design"
        )
        # Only the rows with design weight set the lower bound: 1 is raised to 2
        # and the zero row stays at 0. The kept total is then scaled to 6.
        expected = pd.Series(
            [0.0, 12 / 7, 12 / 7, 18 / 7],
            index=sample_weights.index,
            name=sample_weights.name,
        )
        for zero_row_link in (0.0, -1000.0):
            with self.subTest(zero_row_link=zero_row_link):
                actual = weights_from_link(
                    np.array([zero_row_link, 0.0, 0.0, 0.0]),
                    False,
                    sample_weights,
                    pd.Series([6.0]),
                    weight_trimming_percentile=(0.1, 0.0),
                )
                pd.testing.assert_series_equal(actual, expected)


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
