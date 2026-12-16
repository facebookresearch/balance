# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from balance import Sample
from balance.stats_and_plots.weighted_comparisons_plots import (
    DataFrameWithWeight,
    plot_dist,
    plot_hist_kde,
)
from balance.util import _assert_type


@pytest.mark.parametrize("weighted", [True, False])
def test_seaborn_ecdf_preserves_covariates_named_after_plot_columns(
    weighted: bool,
) -> None:
    values = np.arange(100.0, 120.0)
    weights = np.arange(1.0, 21.0)
    columns = ["_w", "weight", "dataset", "value"]
    frame = pd.DataFrame({column: values for column in columns})
    frame["id"] = [f"row-{i}" for i in range(len(frame))]
    frame["design"] = weights
    sample = Sample.from_frame(frame, id_column="id", weight_column="design")
    cumulative = weights.cumsum() / weights.sum() if weighted else np.arange(1, 21) / 20

    axes = _assert_type(
        sample.covars().plot(
            library="seaborn",
            variables=columns,
            dist_type="ecdf",
            weighted=weighted,
            return_axes=True,
        ),
        list,
    )
    try:
        assert len(axes) == len(columns)
        for column, axis in zip(columns, axes):
            assert axis.get_xlabel() == column
            assert axis.get_title() == f"distribution plot of covar '{column}'"
            (line,) = axis.get_lines()
            np.testing.assert_array_equal(line.get_xdata(), np.r_[-np.inf, values])
            np.testing.assert_allclose(line.get_ydata(), np.r_[0.0, cumulative])
    finally:
        for axis in axes:
            plt.close(axis.figure)


@pytest.mark.parametrize("weighted", [True, False])
def test_plotly_bars_use_design_weights_for_a_covariate_named_weight(
    weighted: bool,
) -> None:
    sample = Sample.from_frame(
        pd.DataFrame(
            {"id": ["a", "b"], "weight": ["light", "heavy"], "design": [1, 3]}
        ),
        id_column="id",
        weight_column="design",
    )
    figures = _assert_type(
        sample.covars().plot(
            library="plotly",
            variables=["weight"],
            weighted=weighted,
            plot_it=False,
            return_dict_of_figures=True,
        ),
        dict,
    )

    assert set(figures) == {"weight"}
    figure = figures["weight"]
    (trace,) = figure.data
    assert dict(zip(trace.x, trace.y)) == {
        "light": 0.25 if weighted else 0.5,
        "heavy": 0.75 if weighted else 0.5,
    }
    assert figure.layout.xaxis.title.text == "weight"


def test_seaborn_histogram_preserves_a_custom_axis_label() -> None:
    figure, axis = plt.subplots()
    try:
        axis.set_xlabel("Survey score")
        plot_hist_kde(
            [{"df": pd.DataFrame({"dataset": [100.0, 101.0, 102.0]}), "weight": None}],
            ["sample"],
            "dataset",
            axis=axis,
        )

        assert axis.get_xlabel() == "Survey score"
        assert min(bar.get_x() for bar in axis.patches) == 100.0
    finally:
        plt.close(figure)


@pytest.mark.parametrize("weighted", [True, False])
def test_seaborn_ecdf_accepts_optional_or_ignored_weights(weighted: bool) -> None:
    frame = pd.DataFrame({"value": [1.0, 2.0, 3.0]}, index=[7, 7, 9])
    dataset: DataFrameWithWeight = {"df": frame}
    if not weighted:
        dataset["weight"] = pd.Series([1.0, 2.0, 3.0], index=[7, 9, 7])

    (axis,) = _assert_type(
        plot_dist(
            [dataset],
            library="seaborn",
            dist_type="ecdf",
            numeric_n_values_threshold=0,
            weighted=weighted,
            return_axes=True,
        ),
        list,
    )
    try:
        (line,) = axis.get_lines()
        np.testing.assert_allclose(line.get_ydata(), np.arange(4) / 3)
    finally:
        plt.close(axis.figure)


@pytest.mark.parametrize("weights", [[1.0, 3.0], np.array([1.0, 3.0])])
def test_plotly_bars_keep_unlabeled_weights_in_row_order(weights: Any) -> None:
    result = plot_dist(
        [
            {
                "df": pd.DataFrame({"group": ["first", "second"]}, index=[10, 20]),
                "weight": weights,
            }
        ],
        names=["self"],
        plot_it=False,
        return_dict_of_figures=True,
    )

    (trace,) = _assert_type(result, dict)["group"].data
    assert dict(zip(trace.x, trace.y)) == {"first": 0.25, "second": 0.75}


def test_plotly_qq_aligns_separate_weights_by_index() -> None:
    sample = pd.DataFrame({"weight": [10.0, 20.0, 30.0]}, index=[7, 8, 9])
    target = pd.DataFrame({"weight": [1.0, 2.0, 3.0]})
    result = plot_dist(
        [
            {"df": sample, "weight": pd.Series([8.0, 1, 1], index=[9, 7, 8])},
            {"df": target, "weight": None},
        ],
        names=["self", "target"],
        variables=["weight"],
        numeric_n_values_threshold=0,
        dist_type="qq",
        plot_it=False,
        return_dict_of_figures=True,
    )

    points, reference = _assert_type(result, dict)["weight"].data
    assert points.x[500] == reference.x[500] == reference.y[500] == 2.0
    assert points.y[500] == 30.0


@pytest.mark.parametrize(
    ("target_values", "target_weights"),
    [
        ([3.0] * 4, None),
        ([np.nan] * 4, None),
        ([1.0, 2.0, 3.0, 4.0], [0.0] * 4),
        ([1.0, 2.0, 3.0, 4.0], [1.0, 0.0, 0.0, 0.0]),
        ([np.nan, 2.0, 3.0, 4.0], [1.0, 1.0, 0.0, np.nan]),
        ([1.0, 2.0, 3.0, 4.0], [1e308, 1.0, 1.0, 1.0]),
    ],
)
def test_plotly_kde_omits_datasets_without_a_density_curve(
    target_values: list[float], target_weights: list[float] | None
) -> None:
    existing_figure = plt.figure()
    try:
        existing_figures = plt.get_fignums()
        result = plot_dist(
            [
                {
                    "df": pd.DataFrame({"value": np.arange(20.0)}),
                    "weight": pd.Series(np.arange(1.0, 21.0)),
                },
                {
                    "df": pd.DataFrame({"value": target_values}),
                    "weight": (
                        None if target_weights is None else pd.Series(target_weights)
                    ),
                },
            ],
            names=["self", "target"],
            plot_it=False,
            return_dict_of_figures=True,
        )

        assert plt.get_fignums() == existing_figures
        (sample_trace,) = _assert_type(result, dict)["value"].data
        assert sample_trace.name == "sample"
        assert np.isfinite(sample_trace.x).all()
        assert np.isfinite(sample_trace.y).all()
        assert max(sample_trace.y) > 0
    finally:
        plt.close(existing_figure)


def test_plotly_kde_uses_only_finite_values_with_finite_positive_weights() -> None:
    figure = _assert_type(
        plot_dist(
            [
                {
                    "df": pd.DataFrame(
                        {"weight": [1.0, 2.0, 3.0, 1e6, np.nan, np.inf]}
                    ),
                    "weight": pd.Series([1e308, 1e308, 1e308, 0.0, 1.0, 1.0]),
                },
                {"df": pd.DataFrame({"weight": [1.0, 2.0, 3.0]}), "weight": None},
            ],
            names=["self", "target"],
            numeric_n_values_threshold=0,
            plot_it=False,
            return_dict_of_figures=True,
        ),
        dict,
    )["weight"]

    sample_trace, target_trace = figure.data
    assert len(sample_trace.x) > 0
    np.testing.assert_array_equal(sample_trace.x, target_trace.x)
    np.testing.assert_array_equal(sample_trace.y, target_trace.y)


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_plotly_kde_rescales_finite_values_with_extreme_magnitudes(
    scale: float,
) -> None:
    values = np.arange(1.0, 4.0)
    weights = pd.Series([1.0, 2.0, 3.0])
    result = plot_dist(
        [
            {"df": pd.DataFrame({"value": values * scale}), "weight": weights},
            {"df": pd.DataFrame({"value": values}), "weight": weights},
        ],
        names=["self", "target"],
        numeric_n_values_threshold=0,
        plot_it=False,
        return_dict_of_figures=True,
    )

    rescaled, reference = _assert_type(result, dict)["value"].data
    np.testing.assert_allclose(np.asarray(rescaled.x) / scale, reference.x)
    np.testing.assert_allclose(np.asarray(rescaled.y) * scale, reference.y)
