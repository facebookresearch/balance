# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import unittest
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from balance.stats_and_plots.weighted_comparisons_plots import plot_qq, plotly_plot_qq
from balance.stats_and_plots.weighted_stats import weighted_quantile
from balance.util import _assert_type


class QuantileZeroWeightRegressionTest(unittest.TestCase):
    def test_nondefault_value_index_and_array_weights_are_positional(self) -> None:
        values = pd.Series([1.0, 2.0, 3.0], index=[10, 11, 12])
        self.assertEqual(
            weighted_quantile(values, [0.5], np.array([1.0, 0.0, 1.0])).iloc[0, 0], 2.0
        )

    def test_scalar_quantiles_with_and_without_positive_mass(self) -> None:
        for weights, expected in (
            ([1.0, 1.0, 1.0], 2.0),
            ([0.0] * 3, np.nan),
            ([np.nan] * 3, np.nan),
        ):
            with self.subTest(weights=weights), warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                result = weighted_quantile([1.0, 2.0, 3.0], 0.5, weights)
                self.assertEqual(result.shape, (1, 1))
                self.assertEqual(result.index.tolist(), [0.5])
                if np.isnan(expected):
                    self.assertTrue(np.isnan(result.iloc[0, 0]))
                else:
                    self.assertEqual(result.iloc[0, 0], expected)

    def test_undefined_quantiles_preserve_frame_shape(self) -> None:
        for weights in ([0.0, 0.0, 0.0], [np.nan, np.nan, np.nan]):
            with self.subTest(weights=weights):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", UserWarning)
                    result = weighted_quantile(
                        pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [4.0, 5.0, 6.0]}),
                        [0.25, 0.5],
                        weights,
                    )
                self.assertEqual(result.shape, (2, 2))
                self.assertEqual(result.index.tolist(), [0.25, 0.5])
                self.assertEqual(result.columns.tolist(), ["col1", "col2"])
                self.assertTrue(np.asarray(result.isna(), dtype=bool).all())
                self.assertTrue(
                    any(issubclass(w.category, UserWarning) for w in caught)
                )

    def test_no_positive_weights_skips_numeric_conversion(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = weighted_quantile([1.0 + 1.0j, 2.0 + 2.0j], 0.5, [0.0, 0.0])

        self.assertEqual([warning.category for warning in caught], [UserWarning])
        self.assertTrue(np.isnan(result.iloc[0, 0]))

    def test_weight_scaling_preserves_quantiles_and_midpoints(self) -> None:
        values = pd.DataFrame(
            {"a": [1.0, 2.0, 3.0, 4.0], "b": [10.0, np.nan, 20.0, 30.0]}
        )
        weights = np.array([3.0, 1.0, 1.0, 3.0])
        quantiles = [0.0, 0.2, 0.375, 0.5, 0.625, 0.75, 1.0]
        expected = pd.DataFrame(
            {
                "col1": [1.0, 1.0, 1.5, 2.5, 3.5, 4.0, 4.0],
                "col2": [10.0, 10.0, 10.0, 20.0, 30.0, 30.0, 30.0],
            },
            index=pd.Index(quantiles, name="p"),
        )
        for scale in (1.0, 0.1, 1e-300, 5e307):
            with self.subTest(scale=scale):
                pd.testing.assert_frame_equal(
                    weighted_quantile(values, quantiles, weights * scale), expected
                )

    def test_endpoint_quantiles_include_tiny_positive_weights(self) -> None:
        np.testing.assert_array_equal(
            weighted_quantile([-3.0, 0.0, 9.0], [0.0, 0.5, 1.0], [1e-300, 1.0, 1e-300])[
                "col1"
            ],
            [-3.0, 0.0, 9.0],
        )

    def test_invalid_quantile_probabilities_raise_value_error(self) -> None:
        for quantiles in ([-0.1], [1.1], [np.nan], [np.inf], [[0.0, 1.0]]):
            with self.subTest(quantiles=quantiles):
                with self.assertRaisesRegex(ValueError, "finite probabilities"):
                    weighted_quantile([1.0, 2.0], quantiles, [1.0, 1.0])

    def test_infinite_weights_only_invalidate_columns_where_observed(self) -> None:
        values = pd.DataFrame(
            {
                "a": [9.0, 2.0, 6.0],
                "b": [np.nan, 10.0, 14.0],
                "c": [9.0, np.nan, np.nan],
            }
        )
        quantiles = [0.0, 0.5, 1.0]
        expected = pd.DataFrame(
            {"col1": [np.nan] * 3, "col2": [10.0, 12.0, 14.0], "col3": [np.nan] * 3},
            index=pd.Index(quantiles, name="p"),
        )
        weights = [np.inf, 1.0, 1.0]
        pd.testing.assert_frame_equal(
            weighted_quantile(values, quantiles, weights), expected
        )
        pd.testing.assert_frame_equal(
            weighted_quantile(values, quantiles, weights, inf_rm=True),
            expected.assign(col1=[2.0, 4.0, 6.0]),
        )

    def test_missing_values_without_positive_weights_are_undefined_per_column(
        self,
    ) -> None:
        values = pd.DataFrame(
            {
                "all_missing": pd.array([pd.NA] * 4, dtype="Float64"),
                "first": [1.0, 100.0, 200.0, 5.0],
                "no_overlap": [np.nan, 8.0, 9.0, np.nan],
                "second": pd.array([4, pd.NA, 900, 8], dtype="Int64"),
            },
            index=pd.Index([10, 10, 20, 30]),
        )
        weights = pd.Series([1.0, pd.NA, 0.0, 1.0], dtype="Float64")
        quantiles = [1.0, 0.5, 0.5, 0.0]
        expected = pd.DataFrame(
            {
                "col1": [np.nan] * 4,
                "col2": [5.0, 3.0, 3.0, 1.0],
                "col3": [np.nan] * 4,
                "col4": [8.0, 6.0, 6.0, 4.0],
            },
            index=pd.Index(quantiles, name="p"),
        )

        pd.testing.assert_frame_equal(
            weighted_quantile(values, quantiles, weights), expected
        )
        pd.testing.assert_frame_equal(
            weighted_quantile(values["all_missing"], quantiles, weights),
            expected[["col1"]],
        )

    def test_qq_plots_accept_undefined_sample_quantiles(self) -> None:
        target = pd.DataFrame({"x": [1.0, 2.0, 3.0], "weight": [1.0, 1.0, 1.0]})
        for values, weights in (
            ([1.0, 2.0, 3.0], [0.0] * 3),
            ([1.0, 2.0, 3.0], [np.nan] * 3),
            ([np.nan] * 3, [1.0] * 3),
        ):
            with (
                self.subTest(values=values, weights=weights),
                warnings.catch_warnings(),
            ):
                warnings.simplefilter("ignore", UserWarning)
                sample = pd.DataFrame({"x": values, "weight": weights})
                figures = _assert_type(
                    plotly_plot_qq(
                        {"self": sample, "target": target},
                        ["x"],
                        plot_it=False,
                        return_dict_of_figures=True,
                    ),
                    dict,
                )
                self.assertTrue(
                    np.isnan(np.asarray(figures["x"].data[0].y, dtype=float)).all()
                )
                figure, axis = plt.subplots()
                try:
                    plot_qq(
                        [
                            {"df": sample, "weight": sample["weight"]},
                            {"df": target, "weight": target["weight"]},
                        ],
                        ["self", "target"],
                        "x",
                        axis=axis,
                    )
                    self.assertEqual(
                        sum(
                            len(collection.get_offsets())
                            for collection in axis.collections
                        ),
                        0,
                    )
                finally:
                    plt.close(figure)

    def test_ignores_noncontributing_intermediate_values(self) -> None:
        self.assertEqual(
            weighted_quantile([0.0, 100.0, 200.0], [0.5], [1.0, 0.0, 1.0]).iloc[0, 0],
            100.0,
        )
        self.assertEqual(
            weighted_quantile(
                [1.0, 2.0, 3.0], [0.5], [1.0, np.inf, 1.0], inf_rm=True
            ).iloc[0, 0],
            2.0,
        )
