# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import unittest

import pandas as pd
from balance import Sample
from balance.stats_and_plots.weighted_comparisons_plots import (
    plot_dist,
    plotly_plot_dist,
)
from balance.util import _assert_type


class PlotlyWeightDispatchRegressionTest(unittest.TestCase):
    def test_unweighted_dispatch_ignores_supplied_weights(self) -> None:
        frame = pd.DataFrame({"group": ["a", "b"]})
        result = plot_dist(
            [{"df": frame, "weight": pd.Series([9.0, 1.0])}],
            names=["self"],
            weighted=False,
            plot_it=False,
            return_dict_of_figures=True,
        )
        self.assertEqual(
            list(_assert_type(result, dict)["group"].data[0].y), [0.5, 0.5]
        )
        result = plotly_plot_dist(
            {"self": frame.assign(weight=[9.0, 1.0])},
            weighted=False,
            plot_it=False,
            return_dict_of_figures=True,
        )
        self.assertEqual(
            list(_assert_type(result, dict)["group"].data[0].y), [0.5, 0.5]
        )

    def test_none_weights_mean_uniform_weights(self) -> None:
        result = plot_dist(
            [{"df": pd.DataFrame({"group": ["a", "b"]}), "weight": None}],
            names=["self"],
            plot_it=False,
            return_dict_of_figures=True,
        )
        self.assertEqual(
            list(_assert_type(result, dict)["group"].data[0].y), [0.5, 0.5]
        )

    def test_covariate_named_weight_uses_the_active_survey_weights(self) -> None:
        sample = Sample.from_frame(
            pd.DataFrame(
                {"id": ["s1", "s2"], "weight": ["a", "b"], "design_w": [9.0, 1.0]},
                index=[20, 10],
            ),
            id_column="id",
            weight_column="design_w",
        )
        target = Sample.from_frame(
            pd.DataFrame(
                {"id": ["t1", "t2"], "weight": ["a", "b"], "target_w": [1.0, 3.0]},
                index=[30, 40],
            ),
            id_column="id",
            weight_column="target_w",
        )
        covars = sample.set_target(target).covars()
        for weighted, expected in (
            (True, [[0.9, 0.1], [0.25, 0.75]]),
            (False, [[0.5, 0.5], [0.5, 0.5]]),
        ):
            with self.subTest(weighted=weighted):
                figures = _assert_type(
                    covars.plot(
                        weighted=weighted, plot_it=False, return_dict_of_figures=True
                    ),
                    dict,
                )

                self.assertEqual(list(figures), ["weight"])
                self.assertEqual(
                    [list(trace.x) for trace in figures["weight"].data],
                    [["a", "b"], ["a", "b"]],
                )
                self.assertEqual(
                    [list(trace.y) for trace in figures["weight"].data], expected
                )

    def test_qq_aligns_separate_survey_weights_by_row_label(self) -> None:
        frame = pd.DataFrame({"weight": [0.0, 1.0, 2.0]}, index=[20, 10, 30])
        figures = _assert_type(
            plot_dist(
                [
                    {
                        "df": frame,
                        "weight": pd.Series([1.0, 1.0, 8.0], index=[30, 10, 20]),
                    },
                    {
                        "df": frame,
                        "weight": pd.Series([8.0, 1.0, 1.0], index=[30, 10, 20]),
                    },
                ],
                names=["self", "target"],
                variables=["weight"],
                numeric_n_values_threshold=0,
                dist_type="qq",
                plot_it=False,
                return_dict_of_figures=True,
            ),
            dict,
        )

        trace = figures["weight"].data[0]
        self.assertEqual(trace.x[500], 2.0)
        self.assertEqual(trace.y[500], 0.0)

    def test_plotly_can_plot_the_active_weight_column_itself(self) -> None:
        sample = Sample.from_frame(
            pd.DataFrame({"id": ["1", "2", "3"], "weight": [1.0, 2.0, 4.0]}),
            id_column="id",
            weight_column="weight",
        )
        figures = _assert_type(
            sample.weights().plot(
                library="plotly", plot_it=False, return_dict_of_figures=True
            ),
            dict,
        )

        self.assertEqual(list(figures), ["weight"])
        self.assertEqual(figures["weight"].data[0].type, "scatter")

    def test_direct_plotly_helper_still_recognizes_embedded_weights(self) -> None:
        result = plotly_plot_dist(
            {"self": pd.DataFrame({"group": ["a", "b"], "weight": [9.0, 1.0]})},
            plot_it=False,
            return_dict_of_figures=True,
        )

        figures = _assert_type(result, dict)
        self.assertEqual(list(figures), ["group"])
        self.assertEqual(list(figures["group"].data[0].y), [0.9, 0.1])
