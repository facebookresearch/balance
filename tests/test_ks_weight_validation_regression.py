# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from balance.stats_and_plots.weighted_comparisons_stats import ks


class KSWeightValidationRegressionTest(unittest.TestCase):
    def test_rejects_invalid_weights_for_numeric_and_categorical_covariates(
        self,
    ) -> None:
        for values in ([2.0, 3.0, 4.0], ["a", "b", "c"]):
            frame = pd.DataFrame({"x": values})
            for weights in (
                [-10, 2, 9],
                [np.nan, 1, 1],
                [np.inf, 1, 1],
                [0, 0, 0],
                [1e308, 1e308, 1e308],
            ):
                for side in ("sample", "target"):
                    with self.subTest(values=values, weights=weights, side=side):
                        with self.assertRaisesRegex(ValueError, f"KS {side} weights"):
                            ks(
                                frame,
                                frame,
                                sample_weights=(
                                    np.array(weights, dtype=float)
                                    if side == "sample"
                                    else None
                                ),
                                target_weights=(
                                    np.array(weights, dtype=float)
                                    if side == "target"
                                    else None
                                ),
                            )

    def test_omits_weights_for_missing_observations(self) -> None:
        for values in ([2.0, 3.0, 4.0, np.nan], ["a", "b", "c", None]):
            with self.subTest(values=values):
                frame = pd.DataFrame({"x": values})
                result = ks(frame, frame, [0, 1, 2, np.nan], [0, 10, 20, np.inf])
                self.assertEqual(result["x"], 0.0)
                self.assertEqual(result["mean(ks)"], 0.0)
