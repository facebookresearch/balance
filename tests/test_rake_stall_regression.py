# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import unittest
from itertools import product

import numpy as np
import pandas as pd
from balance import BalanceFrame, SampleFrame
from balance.util import _assert_type
from balance.weighting_methods.rake import rake


class StalledRakeFitTest(unittest.TestCase):
    def test_target_only_levels_do_not_distort_other_margins(self) -> None:
        sample = pd.DataFrame(product("AB", "xy", "uv"), columns=["a", "b", "c"])
        sample.index = pd.Index([10, 10, 5, 4, 3, 3, 2, 1], name="row")
        sample["id"] = [f"s{i}" for i in range(len(sample))]
        cell_weights = {
            ("A", "u"): 10.0,
            ("A", "v"): 1.0,
            ("B", "u"): 2.0,
            ("B", "v"): 9.0,
        }
        sample["weight"] = [
            cell_weights[a, c] for a, c in zip(sample["a"], sample["c"])
        ]

        target = pd.DataFrame(product("AB", "xyz", "uv"), columns=["a", "b", "c"])
        target["id"] = [f"t{i}" for i in range(len(target))]
        target_a = {"A": 60.0, "B": 40.0}
        target_b = {"x": 0.25, "y": 0.25, "z": 0.5}
        target_c = {"u": 0.4, "v": 0.6}
        target["weight"] = [
            target_a[a] * target_b[b] * target_c[c]
            for a, b, c in zip(target["a"], target["b"], target["c"])
        ]

        frame = BalanceFrame(
            sample=SampleFrame.from_frame(
                sample, id_column="id", weight_column="weight"
            ),
            target=SampleFrame.from_frame(
                target, id_column="id", weight_column="weight"
            ),
        )
        fitted = frame.fit(
            method="rake",
            transformations=None,
            convergence_rate=1e-9,
            rate_tolerance=1e-12,
        )
        self.assertEqual(_assert_type(fitted.model)["converged"], 1)
        weights = _assert_type(fitted.weight_series)
        for column, expected in (("a", [60, 40]), ("b", [50, 50]), ("c", [40, 60])):
            np.testing.assert_allclose(
                weights.groupby(sample[column]).sum(), expected, rtol=1e-8
            )
        self.assertAlmostEqual(weights.sum(), 100.0)
        pd.testing.assert_index_equal(weights.index, sample.index)
        pd.testing.assert_series_equal(fitted.predict_weights(), weights)

    def test_target_mass_only_on_unsupported_levels_raises(self) -> None:
        sample = pd.DataFrame({"a": ["x", "y"], "b": ["p", "q"]})
        target = pd.DataFrame({"a": ["x", "y", "z"], "b": ["p", "q", "p"]})
        with self.assertRaisesRegex(
            ValueError, "positive target weight on levels of 'a'"
        ):
            rake(
                sample,
                pd.Series([1.0, 1.0]),
                target,
                pd.Series([0.0, 0.0, 1.0]),
                transformations=None,
            )

    def test_unattainable_margins_warn_and_do_not_converge(self) -> None:
        sample = pd.DataFrame({"a": ["x", "y"], "b": ["p", "q"]})
        target = pd.DataFrame({"a": ["x"] * 5 + ["y"] * 5, "b": ["p"] * 8 + ["q"] * 2})
        with self.assertLogs("balance", level="WARNING"):
            result = rake(
                sample,
                pd.Series([1.0, 1.0]),
                target,
                pd.Series([1.0] * 10),
                transformations=None,
                convergence_rate=0.0005,
                max_iteration=20,
                rate_tolerance=1e-8,
            )
        self.assertEqual(result["model"]["converged"], 0)
        self.assertAlmostEqual(result["model"]["iterations"]["conv"].iloc[-1], 0.6)
        self.assertLess(len(result["model"]["iterations"]), 20)
        weights = result["weight"].to_numpy()
        self.assertAlmostEqual(weights[0] / weights.sum(), 0.8)
