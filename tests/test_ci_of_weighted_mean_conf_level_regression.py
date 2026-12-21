# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from balance.outcome_models.outcome_model import bootstrap_outcome_estimate
from balance.stats_and_plots.weighted_stats import ci_of_weighted_mean


class CiOfWeightedMeanConfLevelRegressionTest(unittest.TestCase):
    def test_conf_level_outside_zero_one_raises(self) -> None:
        values = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        weights = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        for conf_level in (95, 1.5, 1.0, 0.0, -0.2, np.nan):
            with self.subTest(conf_level=conf_level):
                with self.assertRaisesRegex(ValueError, "conf_level"):
                    ci_of_weighted_mean(values, weights, conf_level=conf_level)

    def test_bootstrap_conf_level_outside_zero_one_raises(self) -> None:
        covars = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})
        for conf_level in (95, 1.5, 1.0, 0.0, -0.2, np.nan):
            with self.subTest(conf_level=conf_level):
                with self.assertRaisesRegex(ValueError, "conf_level"):
                    bootstrap_outcome_estimate(
                        covars,
                        pd.DataFrame({"y": [1.0, 2.0, 3.0, 5.0]}),
                        None,
                        covars,
                        None,
                        fit_kwargs={},
                        n_bootstrap=2,
                        conf_level=conf_level,
                    )

    def test_valid_conf_level_unchanged(self) -> None:
        self.assertEqual(
            ci_of_weighted_mean(
                pd.Series((1, 2, 3, 4)), conf_level=0.95, round_ndigits=3
            ).to_list(),
            [(1.404, 3.596)],
        )


if __name__ == "__main__":
    unittest.main()
