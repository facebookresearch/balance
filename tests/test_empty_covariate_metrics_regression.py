# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from balance.stats_and_plots.weighted_comparisons_stats import asmd, cvmd, emd, kld, ks


class EmptyCovariateMetricsRegressionTest(unittest.TestCase):
    def test_empty_and_indicator_only_covariates_have_undefined_means(self) -> None:
        frames = (
            pd.DataFrame(),
            pd.DataFrame(index=pd.Index([0, 1])),
            pd.DataFrame({"_is_na_x": [0, 1]}),
        )
        for metric in (asmd, cvmd, emd, kld, ks):
            expected = pd.Series({f"mean({metric.__name__})": np.nan})
            for frame in frames:
                for aggregate in (False, True):
                    with self.subTest(
                        metric=metric.__name__, shape=frame.shape, aggregate=aggregate
                    ):
                        result = metric(frame, frame, aggregate_by_main_covar=aggregate)
                        pd.testing.assert_series_equal(result, expected)
