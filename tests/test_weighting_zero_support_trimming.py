# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import pandas as pd
import pytest
from balance import BalanceFrame, SampleFrame
from balance.adjustment import trim_weights


@pytest.mark.parametrize(
    "method, selected_total", [("rake", 9.0), ("poststratify", 8.0)]
)
def test_trim_excludes_zero_sample_mass_cells_in_fit_and_replay(
    method: str, selected_total: float
) -> None:
    sample = pd.DataFrame(
        {
            "id": ["s0", "s1", "s2", "s3"],
            "a": ["a", "a", "b", "b"],
            "b": ["x", "y", "x", "y"],
            "weight": [0.0, 2.0, 3.0, 4.0],
        },
        index=[10, 10, 20, 30],
    )
    target = SampleFrame.from_frame(
        sample.assign(id=["t0", "t1", "t2", "t3"], weight=[1.0, 1.0, 2.0, 5.0])
    )
    fitted = BalanceFrame(sample=SampleFrame.from_frame(sample), target=target).fit(
        method=method, transformations=None, weight_trimming_percentile=0.25
    )
    weights = fitted.weight_series
    assert weights is not None
    assert weights.iloc[0] == 0.0
    assert weights.sum() == pytest.approx(selected_total)
    pd.testing.assert_series_equal(fitted.predict_weights(), weights)

    holdout = SampleFrame.from_frame(
        sample.iloc[::-1].assign(id=["h0", "h1", "h2", "h3"])
    )
    transfer = fitted.predict_weights(data=BalanceFrame(sample=holdout, target=target))
    assert transfer.iloc[-1] == 0.0
    assert transfer.sum() == pytest.approx(target.weight_series.sum())
    pd.testing.assert_index_equal(transfer.index, holdout.df.index)


@pytest.mark.parametrize("method", ["rake", "poststratify"])
def test_small_positive_weights_can_be_fitted_and_replayed(method: str) -> None:
    sample = pd.DataFrame(
        {
            "id": ["s0", "s1", "s2", "s3"],
            "a": ["a", "a", "b", "b"],
            "b": ["x", "y", "x", "y"],
            "weight": [2e-200, 4e-200, 3e-200, 6e-200],
        }
    )
    expected = pd.Series([3e-200, 9e-200, 1e-200, 3e-200], name="weight")
    target = SampleFrame.from_frame(
        sample.assign(id=["t0", "t1", "t2", "t3"], weight=expected)
    )
    fitted = BalanceFrame(sample=SampleFrame.from_frame(sample), target=target).fit(
        method=method, transformations=None
    )
    pd.testing.assert_series_equal(fitted.weight_series, expected, rtol=1e-12, atol=0.0)
    pd.testing.assert_series_equal(
        fitted.predict_weights(), expected, rtol=1e-12, atol=0.0
    )


def test_trim_normalizes_subnormal_weight_totals_without_infinite_scaling() -> None:
    pd.testing.assert_series_equal(
        trim_weights(pd.Series([0.0, 1e-320, 1e-320]), target_sum_weights=2.0),
        pd.Series([0.0, 1.0, 1.0]),
    )
