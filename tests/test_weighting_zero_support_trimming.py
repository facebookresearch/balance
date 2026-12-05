# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import unittest
from typing import Any

import numpy as np
import pandas as pd
import pytest
from balance import BalanceFrame, SampleFrame
from balance.adjustment import trim_weights
from balance.util import _assert_type
from balance.weighting_methods.ipw import weights_from_link


def _unknown_as_missing(values: pd.Series) -> pd.Series:
    return values.mask(values.eq("unknown"))


@pytest.mark.parametrize("method", ["poststratify", "rake"])
def test_poststratification_replays_raw_and_transformed_missing_rows(
    method: str,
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
    target_frame = SampleFrame.from_frame(
        target, id_column="id", weight_column="weight"
    )
    fitted = BalanceFrame(
        sample=SampleFrame.from_frame(sample, id_column="id", weight_column="weight"),
        target=target_frame,
    ).fit(method=method, transformations={"x": _unknown_as_missing}, na_action="drop")
    expected = pd.Series(
        [2.0, np.nan, np.nan, 5.0, 2.0], index=sample.index, name="weight"
    )
    pd.testing.assert_series_equal(fitted.weight_series, expected)
    pd.testing.assert_series_equal(fitted.predict_weights(), expected)
    np.testing.assert_array_equal(
        _assert_type(fitted.model)["sample_rows_kept"], [True, False, False, True, True]
    )
    held_out = SampleFrame.from_frame(
        sample.iloc[::-1], id_column="id", weight_column="weight"
    )
    pd.testing.assert_series_equal(
        fitted.predict_weights(data=BalanceFrame(sample=held_out, target=target_frame)),
        expected.iloc[::-1],
    )
    legacy_model = _assert_type(fitted.model)
    legacy_model.pop("sample_cell_mass")
    legacy_model.pop("target_cell_mass")
    pd.testing.assert_series_equal(fitted.predict_weights(), expected)


@pytest.mark.parametrize(
    ("design", "calibrated"),
    [([1e-310, 1.0], [1.0, 1.0]), ([1e300, 1e300], [1e-100, 3e-100])],
)
def test_poststratification_keeps_finite_weights_when_cell_ratios_do_not(
    design: list[float], calibrated: list[float]
) -> None:
    sample = pd.DataFrame(
        {"id": ["s0", "s1"], "x": ["a", "b"], "weight": design},
        index=pd.Index([7, 7], name="row"),
    )
    target = sample.assign(id=["t0", "t1"], weight=calibrated)
    target_frame = SampleFrame.from_frame(
        target, id_column="id", weight_column="weight"
    )
    fitted = BalanceFrame(
        sample=SampleFrame.from_frame(sample, id_column="id", weight_column="weight"),
        target=target_frame,
    ).fit(method="poststratify", transformations=None)
    expected = pd.Series(calibrated, index=sample.index, name="weight")
    pd.testing.assert_series_equal(fitted.weight_series, expected, rtol=1e-12, atol=0)
    pd.testing.assert_series_equal(
        fitted.predict_weights(), expected, rtol=1e-12, atol=0
    )
    held_out = SampleFrame.from_frame(
        sample.iloc[::-1], id_column="id", weight_column="weight"
    )
    pd.testing.assert_series_equal(
        fitted.predict_weights(data=BalanceFrame(sample=held_out, target=target_frame)),
        expected.iloc[::-1],
        rtol=1e-12,
        atol=0,
    )


def test_rake_replays_finite_weights_at_extreme_fit_time_cell_ratios() -> None:
    sample = pd.DataFrame(
        {
            "id": ["s0", "s1", "s2", "s3"],
            "a": ["a", "a", "b", "b"],
            "b": ["x", "y", "x", "y"],
            "weight": [1e-320, 1e-200, 1e-200, 1.0],
        },
        index=pd.Index([7, 7, 2, 1], name="row"),
    )
    target = sample.assign(id=["t0", "t1", "t2", "t3"], weight=[0.16, 0.64, 0.04, 0.16])
    target_frame = SampleFrame.from_frame(
        target, id_column="id", weight_column="weight"
    )
    fitted = BalanceFrame(
        sample=SampleFrame.from_frame(sample, id_column="id", weight_column="weight"),
        target=target_frame,
    ).fit(method="rake", transformations=None)
    weights = _assert_type(fitted.weight_series)
    assert weights.sum() == pytest.approx(1.0)
    assert weights.iloc[0] == pytest.approx(0.2)
    assert (weights > 0).all()
    pd.testing.assert_series_equal(fitted.predict_weights(), weights)
    held_out = SampleFrame.from_frame(
        sample.iloc[::-1], id_column="id", weight_column="weight"
    )
    pd.testing.assert_series_equal(
        fitted.predict_weights(data=BalanceFrame(sample=held_out, target=target_frame)),
        weights.iloc[::-1],
    )


@pytest.mark.parametrize("method", ["ipw", "cbps"])
def test_propensity_fit_and_scoring_keep_zero_design_weights(method: str) -> None:
    sample = pd.DataFrame(
        {
            "id": [f"s{i}" for i in range(6)],
            "age": range(6),
            "weight": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
        },
        index=pd.Index([10, 10, 6, 4, 3, 7], name="row"),
    )
    target = sample.assign(
        id=[f"t{i}" for i in range(6)], weight=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    )
    target_frame = SampleFrame.from_frame(
        target, id_column="id", weight_column="weight"
    )
    fitted = BalanceFrame(
        sample=SampleFrame.from_frame(sample, id_column="id", weight_column="weight"),
        target=target_frame,
    ).fit(
        method=method,
        transformations=None,
        weight_trimming_mean_ratio=None,
        weight_trimming_percentile=(0.1, 0.0),
        **({"num_lambdas": 1} if method == "ipw" else {}),
    )
    weights = _assert_type(fitted.weight_series)
    assert weights.iloc[0] == 0.0
    assert weights.sum() == pytest.approx(21.0)
    assert (weights.iloc[1:] > 0.0).all()
    pd.testing.assert_index_equal(weights.index, sample.index)
    pd.testing.assert_series_equal(fitted.predict_weights(), weights)

    holdout = SampleFrame.from_frame(
        sample.iloc[::-1], id_column="id", weight_column="weight"
    )
    transferred = fitted.predict_weights(
        data=BalanceFrame(sample=holdout, target=target_frame)
    )
    assert transferred.iloc[-1] == 0.0
    assert transferred.sum() == pytest.approx(21.0)
    pd.testing.assert_index_equal(transferred.index, holdout.df.index)


@pytest.mark.parametrize("zero_row_link", [0.0, -1000.0])
def test_ipw_trim_uses_only_rows_with_design_mass(zero_row_link: float) -> None:
    sample_weights = pd.Series([0.0, 1.0, 2.0, 3.0], index=[5, 5, 2, 1], name="design")
    actual = weights_from_link(
        np.array([zero_row_link, 0.0, 0.0, 0.0]),
        False,
        sample_weights,
        pd.Series([6.0]),
        weight_trimming_percentile=(0.1, 0.0),
    )
    expected = pd.Series(
        [0.0, 12 / 7, 12 / 7, 18 / 7],
        index=sample_weights.index,
        name=sample_weights.name,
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
