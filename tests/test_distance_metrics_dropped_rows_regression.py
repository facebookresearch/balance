# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from typing import Any

import balance.testutil
import numpy as np
import pandas as pd
from balance import Sample
from balance.stats_and_plots import weighted_comparisons_stats


def _frame(n: int, seed: int, n_missing: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "id": np.arange(n).astype(str),
            "x": rng.normal(size=n),
            "g": rng.choice(["a", "b"], n),
        }
    )
    # Dropped rows keep their observed "g", so only the missing weight can
    # keep them out of the comparison of that column.
    df.loc[df.index < n_missing, "x"] = np.nan
    df.loc[df.index < n_missing, "g"] = "a"
    return df


class TestDistanceMetricsWithDroppedRows(balance.testutil.BalanceTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.sample_df = _frame(100, 1, n_missing=10)
        # A complete target keeps the reference free of missing-value encoding.
        self.target_df = _frame(100, 2, n_missing=0)
        sample = Sample.from_frame(self.sample_df)
        target = Sample.from_frame(self.target_df)
        self.adjusted = sample.set_target(target).adjust(method="ipw", na_action="drop")

    def _expected(self, metric: str, **kwargs: Any) -> pd.Series:
        weights = self.adjusted.weight_series
        kept = weights.notna()
        self.assertEqual(int((~kept).sum()), 10)
        return getattr(weighted_comparisons_stats, metric)(
            self.sample_df.loc[kept.to_numpy(), ["x", "g"]].reset_index(drop=True),
            self.target_df[["x", "g"]],
            weights[kept].to_numpy(),
            np.ones(len(self.target_df)),
            **kwargs,
        )

    def test_metrics_leave_out_dropped_rows(self) -> None:
        covars = self.adjusted.covars()
        result = covars.kld(on_linked_samples=False).loc["covars"]
        expected = self._expected("kld")
        for column in ["x", "g"]:
            np.testing.assert_allclose(result[column], expected[column])

        sample_g = self.sample_df["g"][self.adjusted.weight_series.notna().to_numpy()]
        weights = self.adjusted.weight_series.dropna().to_numpy()
        gap = abs(
            np.average(sample_g.to_numpy() == "a", weights=weights)
            - (self.target_df["g"] == "a").mean()
        )
        for metric in ["emd", "ks"]:
            with self.subTest(metric=metric):
                result = getattr(covars, metric)(on_linked_samples=False)
                np.testing.assert_allclose(result.loc["covars", "g"], gap)
        with self.subTest(metric="cvmd"):
            result = covars.cvmd(on_linked_samples=False).loc["covars"]
            self.assertTrue(np.isfinite(result).all())

    def test_formula_kld_leaves_out_dropped_rows(self) -> None:
        result = self.adjusted.covars(formula="g").kld(on_linked_samples=False)
        expected = self._expected("kld")
        # The formula path one-hot encodes "g" and drops nothing else.
        np.testing.assert_allclose(result.loc["covars", "g[a]"], expected["g"])

    def test_summary_and_linked_samples(self) -> None:
        self.assertIn("Covar mean KLD", self.adjusted.summary())
        covars = self.adjusted.covars()
        for metric in ["kld", "emd", "cvmd", "ks"]:
            with self.subTest(metric=metric):
                linked = getattr(covars, metric)(aggregate_by_main_covar=True)
                single = getattr(covars, metric)(
                    on_linked_samples=False, aggregate_by_main_covar=True
                )
                np.testing.assert_allclose(linked.loc["self"], single.loc["covars"])
