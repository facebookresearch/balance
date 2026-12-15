# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.


from __future__ import annotations

import importlib
import math
import unittest
import warnings
from typing import Any, cast
from unittest import mock

import balance.testutil
import numpy as np
import pandas as pd
from balance.sample_class import Sample
from balance.stats_and_plots import weighted_comparisons_stats
from balance.util import _assert_type


def _can_import(module_name: str) -> bool:
    try:
        importlib.import_module(module_name)
        return True
    except ImportError:
        return False


HAS_SEABORN = _can_import("seaborn")
HAS_PLOTLY = _can_import("plotly")


class TestBalance_weights_stats(
    balance.testutil.BalanceTestCase,
):
    def test__check_weights_are_valid(self) -> None:
        """Test validation of weight arrays for statistical calculations.

        Verifies that _check_weights_are_valid correctly validates different
        weight input formats (list, numpy array, pandas Series/DataFrame)
        and raises appropriate errors for invalid inputs like negative weights
        or non-numeric values.
        """
        from balance.stats_and_plots.weights_stats import _check_weights_are_valid

        w = [np.inf, 1, 2, 1.0, 0]

        # Test various valid input formats
        self.assertEqual(_check_weights_are_valid(w), None)
        self.assertEqual(_check_weights_are_valid(np.array(w)), None)
        self.assertEqual(_check_weights_are_valid(pd.Series(w)), None)
        self.assertEqual(_check_weights_are_valid(pd.DataFrame(w)), None)
        self.assertEqual(_check_weights_are_valid(pd.DataFrame({"a": w})), None)
        self.assertEqual(
            _check_weights_are_valid(pd.DataFrame({"a": w, "b": [str(x) for x in w]})),
            None,
        )  # checking only the first column

        # Test invalid weight types
        with self.assertRaisesRegex(TypeError, "weights \\(w\\) must be a number.*"):
            _check_weights_are_valid([str(x) for x in w])

        with self.assertRaisesRegex(TypeError, "weights \\(w\\) must be a number.*"):
            invalid_w = ["a", "b"]
            _check_weights_are_valid(invalid_w)

        # Test invalid weight values (negative)
        with self.assertRaisesRegex(
            ValueError, "weights \\(w\\) must all be non-negative values."
        ):
            negative_w = [-1, 0, 1]
            _check_weights_are_valid(negative_w)

        # Test invalid weights (all zeros) when positive weights are required
        with self.assertRaisesRegex(
            ValueError, "weights \\(w\\) must include at least one positive value."
        ):
            zero_w = [0, 0, 0]
            _check_weights_are_valid(zero_w, require_positive=True)

        with self.assertRaisesRegex(ValueError, "must contain only finite values"):
            _check_weights_are_valid([1.0, np.inf], require_finite=True)
        with self.assertRaisesRegex(ValueError, "must contain only finite values"):
            _check_weights_are_valid([1.0, np.nan], require_finite=True)
        with self.assertRaisesRegex(ValueError, "must all be strictly positive"):
            _check_weights_are_valid([1.0, 0.0], require_strictly_positive=True)

        # Zeros are allowed when positive weights are not required, but the
        # canonical seam now warns so the silent-NaN failure mode of
        # downstream weighted statistics (descriptive_stats -> asmd, etc.) is
        # surfaced to the caller.
        with self.assertWarnsRegex(UserWarning, "All weights are zero"):
            self.assertEqual(_check_weights_are_valid([0, 0, 0]), None)

        # Empty weights are rejected with an explicit empty error. (The
        # previous TypeError "must be a number" only fired because pandas
        # used to default ``pd.Series([])`` to object dtype; the explicit
        # check now keeps the contract stable across pandas versions.)
        with self.assertRaisesRegex(ValueError, "weights \\(w\\) must be non-empty."):
            _check_weights_are_valid([], require_positive=True)

        # All-NaN weights should fail when positive weights are required
        with self.assertRaisesRegex(
            ValueError, "weights \\(w\\) must include at least one positive value."
        ):
            _check_weights_are_valid([np.nan, np.nan], require_positive=True)

        # DataFrame with no columns should fail fast with a clear error
        with self.assertRaisesRegex(
            TypeError, "weights \\(w\\) DataFrame must include at least one column."
        ):
            _check_weights_are_valid(pd.DataFrame(index=pd.Index([0, 1])))

        # Validation should always use first DataFrame column, even if later columns are valid
        with self.assertRaisesRegex(TypeError, "weights \\(w\\) must be a number.*"):
            _check_weights_are_valid(
                pd.DataFrame(
                    {
                        "bad_first": ["a", "b", "c"],
                        "good_second": [1.0, 2.0, 3.0],
                    }
                )
            )

    def test_design_effect(self) -> None:
        """Test calculation of design effect for weighted samples.

        Design effect measures the loss of precision due to weighting.
        Tests with equal weights (design effect = 1) and unequal weights
        to verify correct calculation and return type.
        """
        from balance.stats_and_plots.weights_stats import design_effect

        self.assertEqual(design_effect(pd.Series((1, 1, 1, 1))), 1)
        self.assertEqual(
            design_effect(pd.Series((0, 1, 2, 3))),
            1.555_555_555_555_555_6,
        )
        self.assertEqual(type(design_effect(pd.Series((0, 1, 2, 3)))), np.float64)

        with self.assertRaisesRegex(
            ValueError, "weights \\(w\\) must include at least one positive value."
        ):
            design_effect(pd.Series((0, 0, 0)))

    def test_kish_deff_stats(self) -> None:
        """Bundled Kish diagnostic returns deff/ess/essp from one Deff pass.

        For uniform weights the Kish identities are exactly:
        ``deff == 1.0``, ``ess == n``, ``essp == 1.0`` -- which is also
        what ``BalanceFrame._design_effect_diagnostics`` returns for the
        same weights, so the bundle stays in sync with the BalanceFrame
        route.
        """
        from balance.stats_and_plots.weights_stats import kish_deff_stats, KishStats

        stats = kish_deff_stats(pd.Series((1, 1, 1, 1)))
        self.assertIsInstance(stats, KishStats)
        self.assertEqual(stats.deff, 1.0)
        self.assertEqual(stats.ess, 4.0)
        self.assertEqual(stats.essp, 1.0)

        # Non-degenerate weights: deff > 1, ess < n, essp < 1.
        stats_skewed = kish_deff_stats(pd.Series((0, 1, 2, 3)))
        self.assertAlmostEqual(stats_skewed.deff, 1.555_555_555_555_555_6)
        self.assertAlmostEqual(stats_skewed.ess, 4 / 1.555_555_555_555_555_6)
        self.assertAlmostEqual(stats_skewed.essp, 1 / 1.555_555_555_555_555_6)

        # All-zero weights raise (require_positive=True path of design_effect).
        with self.assertRaisesRegex(
            ValueError, "weights \\(w\\) must include at least one positive value."
        ):
            kish_deff_stats(pd.Series((0, 0, 0)))

    def test_kish_ess(self) -> None:
        """Singleton Kish ESS matches ``n / Deff``."""
        from balance.stats_and_plots.weights_stats import kish_ess

        self.assertEqual(kish_ess(pd.Series((1, 1, 1, 1))), 4.0)
        self.assertAlmostEqual(
            kish_ess(pd.Series((0, 1, 2, 3))), 4 / 1.555_555_555_555_555_6
        )

    def test_kish_essp(self) -> None:
        """Singleton Kish ESSP matches ``1 / Deff`` and lies in ``[0, 1]``."""
        from balance.stats_and_plots.weights_stats import kish_essp

        self.assertEqual(kish_essp(pd.Series((1, 1, 1, 1))), 1.0)
        self.assertAlmostEqual(
            kish_essp(pd.Series((0, 1, 2, 3))), 1 / 1.555_555_555_555_555_6
        )

    def test_love_plot_returns_axes_with_before_and_after(self) -> None:
        """``love_plot`` returns an Axes and plots two scatter series.

        With both ``before`` and ``after`` the canonical before-vs-after
        view draws two scatter collections plus the positive threshold
        reference line (the imbalance metric is non-negative by
        construction, so only ``+threshold`` is drawn).
        """
        import matplotlib.pyplot as plt
        from balance.stats_and_plots.love_plot import love_plot

        before = pd.Series({"age": 0.42, "income": 0.31})
        after = pd.Series({"age": 0.05, "income": 0.08})
        ax = love_plot(before, after, library="seaborn")
        self.assertIsNotNone(ax)
        # Connector collection + two scatter collections (Unweighted, Weighted).
        self.assertEqual(len(ax.collections), 3)
        plt.close("all")

    def test_love_plot_with_after_none_is_single_series(self) -> None:
        """Pre-adjust diagnostic: ``love_plot(before)`` is a 1-series scatter.

        Mirrors the ``asmd()`` rather than ``asmd_improvement()`` framing —
        when no "after" exists, plot only the current series.
        """
        import matplotlib.pyplot as plt
        from balance.stats_and_plots.love_plot import love_plot

        before = pd.Series({"age": 0.42, "income": 0.31})
        ax = love_plot(before, after=None, library="seaborn")
        self.assertIsNotNone(ax)
        # Single scatter collection rather than the two-series view.
        self.assertEqual(len(ax.collections), 1)
        plt.close("all")

    def test_love_plot_negative_threshold_raises(self) -> None:
        """Negative threshold rejected — ASMD is non-negative by construction."""
        from balance.stats_and_plots.love_plot import love_plot

        before = pd.Series({"age": 0.42})
        after = pd.Series({"age": 0.05})
        with self.assertRaisesRegex(ValueError, "threshold must be non-negative"):
            love_plot(before, after, threshold=-0.1)

    def test_love_plot_no_common_covariates_raises(self) -> None:
        """Mismatched indices with empty intersection are an error.

        Falling back to an empty plot would silently mislead the caller; we
        require at least one shared covariate.
        """
        from balance.stats_and_plots.love_plot import love_plot

        before = pd.Series({"age": 0.42})
        after = pd.Series({"income": 0.05})
        with self.assertRaisesRegex(ValueError, "before and after share no covariates"):
            love_plot(before, after)

    def test_love_plot_xlabel_and_legend_match_metric(self) -> None:
        """Custom ``xlabel`` is used for both the x-axis and the single-series legend.

        Verifies the metric-agnostic behaviour: a caller passing KLD values
        gets ``"KLD"`` on the x-axis and ``"KLD"`` in the legend, not the
        default ``"ASMD"``. Critical for the dispatch-by-metric path on
        ``BalanceDFCovars.love_plot(metric=...)``.
        """
        import matplotlib.pyplot as plt
        from balance.stats_and_plots.love_plot import love_plot

        before = pd.Series({"age": 0.42, "income": 0.31})
        ax = love_plot(before, after=None, xlabel="KLD", library="seaborn")
        self.assertEqual(ax.get_xlabel(), "KLD")
        legend = _assert_type(ax.get_legend())
        legend_labels: list[str] = [t.get_text() for t in legend.get_texts()]
        self.assertIn("KLD", legend_labels)
        plt.close("all")

    def test_love_plot_threshold_none_skips_reference_line(self) -> None:
        """Passing ``threshold=None`` draws no vertical reference line.

        The cobalt 0.1 cutoff is ASMD-specific; metrics like KLD / EMD
        have no canonical default and should not get a misleading line.
        """
        import matplotlib.pyplot as plt
        from balance.stats_and_plots.love_plot import love_plot

        before = pd.Series({"age": 0.42, "income": 0.31})
        after = pd.Series({"age": 0.05, "income": 0.08})
        ax_no_line = love_plot(before, after, library="seaborn", threshold=None)
        ax_with_line = love_plot(
            pd.Series({"age": 0.42, "income": 0.31}),
            pd.Series({"age": 0.05, "income": 0.08}),
            library="seaborn",
            threshold=0.1,
        )
        # ``axvline`` adds a Line2D entry to ``ax.lines``; the
        # ``threshold=None`` branch must skip that addition.
        self.assertEqual(
            len(ax_with_line.lines) - len(ax_no_line.lines),
            1,
            "threshold=None should draw exactly one fewer line than threshold=0.1",
        )
        plt.close("all")

    def test_love_plot_drops_any_mean_summary_row(self) -> None:
        """``mean(<metric>)`` summary rows for any metric are dropped.

        Generalised from the ASMD-only check: KLD / EMD / CVMD / KS each
        emit a ``mean(<metric>)`` summary row in the same convention, and
        the regex-based drop must catch all of them so the scatter
        ordering isn't distorted by the summary aggregate.
        """
        import matplotlib.pyplot as plt
        from balance.stats_and_plots.love_plot import love_plot

        before = pd.Series({"age": 0.42, "income": 0.31, "mean(kld)": 0.365})
        after = pd.Series({"age": 0.05, "income": 0.08, "mean(kld)": 0.065})
        ax = love_plot(before, after, library="seaborn", xlabel="KLD")
        labels: list[str] = [t.get_text() for t in ax.get_yticklabels()]
        self.assertNotIn("mean(kld)", labels)
        plt.close("all")

    def test_love_plot_plotly_and_ascii_outputs(self) -> None:
        """``love_plot`` supports Plotly figures and ASCII text output."""
        import plotly.graph_objects as go
        from balance.stats_and_plots.love_plot import love_plot

        before = pd.Series({"age": 0.42, "income": 0.31})
        after = pd.Series({"age": 0.05, "income": 0.08})

        fig = love_plot(before, after, library="plotly", line=True, title="Love")
        self.assertIsInstance(fig, go.Figure)
        self.assertEqual(fig.layout.xaxis.title.text, "ASMD")
        self.assertEqual(fig.layout.title.text, "Love")
        self.assertEqual(fig.layout.width, 900)
        self.assertGreaterEqual(len(fig.data), 3)
        self.assertEqual(len(fig.layout.shapes), 1)

        ascii_plot = love_plot(before, after, library="balance", order_by="before")
        self.assertIsInstance(ascii_plot, str)
        self.assertIn("Love plot (ASMD)", ascii_plot)
        self.assertIn("Unweighted", ascii_plot)
        self.assertIn("Weighted", ascii_plot)
        self.assertIn("<----- improved", ascii_plot)
        ascii_plot.encode("ascii")
        self.assertLess(ascii_plot.index("age"), ascii_plot.index("income"))

        long_label_ascii = love_plot(pd.Series({"x" * 60: 0.1}), library="balance")
        self.assertIn("x" * 40, long_label_ascii)

    def test_love_plot_ascii_threshold_guide_marks_only_threshold(self) -> None:
        """ASCII threshold guide should not label the origin as a threshold."""
        from balance.stats_and_plots.love_plot import _ascii_axis, _ascii_position

        self.assertEqual(_ascii_position(0.1, 10.0, width=50), 1)

        _axis_labels, threshold_guide = _ascii_axis(10, 0.5, 0.1)
        self.assertFalse(threshold_guide.startswith("|"))
        self.assertEqual(threshold_guide.count("|"), 1)

        _axis_labels, small_threshold_guide = _ascii_axis(50, 10.0, 0.1)
        self.assertFalse(small_threshold_guide.startswith("|"))
        self.assertEqual(small_threshold_guide.count("|"), 1)

        _axis_labels, zero_threshold_guide = _ascii_axis(10, 0.5, 0.0)
        self.assertTrue(zero_threshold_guide.startswith("|"))
        self.assertEqual(zero_threshold_guide.count("|"), 1)

        narrow_axis_labels, narrow_threshold_guide = _ascii_axis(1, 0.5, 0.1)
        self.assertLessEqual(len(narrow_axis_labels), 2)
        self.assertLessEqual(len(narrow_threshold_guide), 2)

    def test_love_plot_ascii_threshold_remains_visible_in_data_rows(self) -> None:
        """ASCII threshold markers remain visible on connectors and data markers."""
        from balance.stats_and_plots.love_plot import _ascii_change_plot, love_plot

        connector_intersection = _ascii_change_plot(
            0.8, 0.2, axis_max=1.0, width=10, threshold=0.5, line=True
        )
        self.assertIn("!", connector_intersection)

        marker_intersection = _ascii_change_plot(
            0.5, 0.2, axis_max=1.0, width=10, threshold=0.5, line=True
        )
        self.assertIn("!", marker_intersection)

        single_series = love_plot(
            pd.Series({"x": 0.1}), library="balance", threshold=0.1, bar_width=10
        )
        self.assertIn("!", single_series)
        self.assertIn("! = threshold overlap", single_series)
        single_series.encode("ascii")

    def test_love_plot_line_false_disables_connectors(self) -> None:
        """``line=False`` disables connector marks across graphical and ASCII output."""
        import matplotlib.pyplot as plt
        from balance.stats_and_plots.love_plot import love_plot

        before = pd.Series({"age": 0.42, "income": 0.31})
        after = pd.Series({"age": 0.05, "income": 0.40})

        fig = love_plot(before, after, library="plotly", line=False)
        self.assertEqual(len(fig.data), 2)

        ax = love_plot(before, after, library="seaborn", line=False)
        # Two scatter collections only; the connector LineCollection is absent.
        self.assertEqual(len(ax.collections), 2)
        plt.close("all")

        ascii_plot = love_plot(
            before, after, library="balance", line=False, threshold=None, bar_width=6
        )
        self.assertIn("(improved)", ascii_plot)
        self.assertIn("(worse)", ascii_plot)
        self.assertIn("Legend: o = unweighted", ascii_plot)
        self.assertNotIn("<----- improved", ascii_plot)
        self.assertNotIn("-----> worse", ascii_plot)
        self.assertNotIn("| = threshold", ascii_plot)
        ascii_plot.encode("ascii")

    def test_love_plot_matplotlib_connectors_use_single_collection(self) -> None:
        """Matplotlib connector lines use a vectorized collection, not one Line2D per row."""
        import matplotlib.pyplot as plt
        from balance.stats_and_plots.love_plot import love_plot
        from matplotlib.collections import LineCollection

        before = pd.Series({f"covar_{i}": float(i) / 10 for i in range(1, 6)})
        after = before / 2
        ax = love_plot(before, after, library="seaborn", line=True, threshold=None)

        self.assertEqual(len(ax.lines), 0)
        self.assertTrue(
            any(isinstance(collection, LineCollection) for collection in ax.collections)
        )
        plt.close("all")

    def test_love_plot_alphabetical_order_handles_mixed_label_types(self) -> None:
        """Alphabetical ordering uses string labels, so mixed index types are robust."""
        from balance.stats_and_plots.love_plot import love_plot

        before = pd.Series([0.1, 0.2, 0.3], index=[1, "age", "2"])
        ascii_plot = love_plot(before, library="balance", order_by="alphabetical")

        self.assertLess(ascii_plot.index("1"), ascii_plot.index("2"))
        self.assertLess(ascii_plot.index("2"), ascii_plot.index("age"))

    def test_love_plot_order_by_after(self) -> None:
        """Covariates can be sorted by weighted/after imbalance."""
        import matplotlib.pyplot as plt
        from balance.stats_and_plots.love_plot import love_plot

        before = pd.Series({"age": 0.42, "income": 0.31})
        after = pd.Series({"age": 0.05, "income": 0.20})
        ax = love_plot(before, after, library="seaborn", order_by="after")
        labels: list[str] = [t.get_text() for t in ax.get_yticklabels()]
        self.assertEqual(labels, ["age", "income"])
        plt.close("all")

    def test_love_plot_order_by_diff_is_signed(self) -> None:
        """``order_by="diff"`` uses signed ``after - before`` (improvement at bottom)."""
        import matplotlib.pyplot as plt
        from balance.stats_and_plots.love_plot import love_plot

        # ``age`` improves (-0.37); ``income`` worsens (+0.09). With signed
        # diff and ascending sort, the most-improved (age) is at y=0
        # (bottom) and the worsened covariate (income) is at the top.
        before = pd.Series({"age": 0.42, "income": 0.31})
        after = pd.Series({"age": 0.05, "income": 0.40})
        ax = love_plot(before, after, library="seaborn", order_by="diff")
        labels: list[str] = [t.get_text() for t in ax.get_yticklabels()]
        self.assertEqual(labels, ["age", "income"])
        plt.close("all")

    def test_love_plot_max_is_no_longer_accepted(self) -> None:
        """``order_by="max"`` was removed in favour of signed ``"diff"``."""
        from balance.stats_and_plots.love_plot import love_plot

        before = pd.Series({"age": 0.42, "income": 0.31})
        after = pd.Series({"age": 0.05, "income": 0.20})
        with self.assertRaisesRegex(ValueError, "order_by must be one of"):
            love_plot(before, after, order_by="max")  # pyre-ignore[6]

    def test_love_plot_plotly_uses_numeric_y_with_explicit_tick_labels(self) -> None:
        """Plotly backend must use numeric y positions with ticktext labels.

        A categorical y-axis would collapse distinct index values that
        stringify to the same text (e.g. ``1`` and ``"1"``), overlapping
        markers and connector lines. Numeric positions + ticktext keep
        the rows distinct even when their string forms collide.
        """
        from balance.stats_and_plots.love_plot import love_plot

        # Two distinct index values that stringify to the same text.
        before = pd.Series([0.1, 0.2], index=[1, "1"])
        after = pd.Series([0.05, 0.15], index=[1, "1"])
        fig = love_plot(before, after, library="plotly")

        marker_traces = [trace for trace in fig.data if trace.mode == "markers"]
        self.assertEqual(len(marker_traces), 2)
        for trace in marker_traces:
            y_values = list(trace.y)
            self.assertEqual(
                y_values,
                [0, 1],
                "Plotly love plot should place each row at a distinct numeric "
                "y position rather than relying on a categorical y-axis.",
            )

        yaxis = fig.layout.yaxis
        self.assertEqual(yaxis.tickmode, "array")
        self.assertEqual(list(yaxis.tickvals), [0, 1])
        self.assertEqual(list(yaxis.ticktext), ["1", "1"])

    def test_love_plot_plotly_show_tolerates_missing_nbformat(self) -> None:
        """``show=True`` must not crash when Plotly's mime renderer can't import nbformat."""
        from unittest.mock import patch

        from balance.stats_and_plots.love_plot import love_plot

        before = pd.Series({"age": 0.42, "income": 0.31})
        after = pd.Series({"age": 0.05, "income": 0.08})

        nbformat_error = ValueError(
            "Mime type rendering requires nbformat>=4.2.0 but it is not installed"
        )
        with patch(
            "plotly.graph_objects.Figure.show", side_effect=nbformat_error
        ) as mock_show:
            with self.assertLogs(
                "balance.stats_and_plots", level="WARNING"
            ) as captured:
                fig = love_plot(before, after, library="plotly", show=True)

        mock_show.assert_called_once()
        self.assertIsNotNone(fig)
        self.assertTrue(
            any("notebook mime rendering unavailable" in msg for msg in captured.output)
        )

    def test_love_plot_plotly_show_reraises_unexpected_value_errors(self) -> None:
        """Non-nbformat ValueErrors from ``fig.show`` must still propagate."""
        from unittest.mock import patch

        from balance.stats_and_plots.love_plot import love_plot

        before = pd.Series({"age": 0.42, "income": 0.31})
        after = pd.Series({"age": 0.05, "income": 0.08})

        with patch(
            "plotly.graph_objects.Figure.show",
            side_effect=ValueError("something else went wrong"),
        ):
            with self.assertRaisesRegex(ValueError, "something else went wrong"):
                love_plot(before, after, library="plotly", show=True)

    def test_love_plot_rejects_unknown_library(self) -> None:
        """``library`` outside the supported set raises ``ValueError``."""
        from balance.stats_and_plots.love_plot import love_plot

        before = pd.Series({"age": 0.42, "income": 0.31})
        after = pd.Series({"age": 0.05, "income": 0.08})
        with self.assertRaisesRegex(ValueError, "library must be one of"):
            love_plot(before, after, library="bogus")  # pyre-ignore[6]

    def test_love_plot_rejects_unknown_order_by(self) -> None:
        """``order_by`` outside the supported set raises ``ValueError``."""
        from balance.stats_and_plots.love_plot import love_plot

        before = pd.Series({"age": 0.42, "income": 0.31})
        after = pd.Series({"age": 0.05, "income": 0.08})
        with self.assertRaisesRegex(ValueError, "order_by must be one of"):
            love_plot(before, after, order_by="bogus")  # pyre-ignore[6]

    def test_love_plot_rejects_non_positive_bar_width(self) -> None:
        """``bar_width`` must be a positive integer."""
        from balance.stats_and_plots.love_plot import love_plot

        before = pd.Series({"age": 0.42, "income": 0.31})
        after = pd.Series({"age": 0.05, "income": 0.08})
        with self.assertRaisesRegex(ValueError, "bar_width must be a positive integer"):
            love_plot(before, after, library="balance", bar_width=0)

    def test_love_plot_rejects_non_finite_metric(self) -> None:
        """Non-finite (``inf``/``-inf``) metric values raise ``ValueError``."""
        from balance.stats_and_plots.love_plot import love_plot

        with self.assertRaisesRegex(ValueError, "non-finite imbalance values"):
            love_plot(pd.Series({"age": float("inf")}), after=None)

    def test_love_plot_rejects_non_numeric_metric(self) -> None:
        """Non-numeric (e.g. string) metric values raise ``ValueError``."""
        from balance.stats_and_plots.love_plot import love_plot

        with self.assertRaisesRegex(ValueError, "numeric imbalance metric values"):
            love_plot(pd.Series({"age": "not numeric"}), after=None)

    def test_love_plot_rejects_duplicate_covariate_labels(self) -> None:
        """Duplicate covariate labels raise ``ValueError``."""
        from balance.stats_and_plots.love_plot import love_plot

        with self.assertRaisesRegex(ValueError, "duplicate covariate labels"):
            love_plot(pd.Series([0.1, 0.2], index=["age", "age"]), after=None)

    def test_love_plot_rejects_ax_with_non_seaborn_library(self) -> None:
        """``ax`` is only valid with ``library="seaborn"``."""
        import matplotlib.pyplot as plt
        from balance.stats_and_plots.love_plot import love_plot

        before = pd.Series({"age": 0.42, "income": 0.31})
        after = pd.Series({"age": 0.05, "income": 0.08})
        _, ax = plt.subplots()
        with self.assertRaisesRegex(ValueError, "ax can only be used"):
            love_plot(before, after, library="plotly", ax=ax)
        plt.close("all")

    def test_love_plot_uses_existing_axes(self) -> None:
        """Passing ``ax=...`` draws into the supplied Axes (no new figure)."""
        import matplotlib.pyplot as plt
        from balance.stats_and_plots.love_plot import love_plot

        before = pd.Series({"age": 0.42, "income": 0.31})
        after = pd.Series({"age": 0.05, "income": 0.08})
        fig, ax = plt.subplots()
        returned = love_plot(before, after, library="seaborn", ax=ax)
        self.assertIs(returned, ax)
        plt.close("all")

    def test_love_plot_drops_mean_asmd_summary_row(self) -> None:
        """The conventional ``mean(asmd)`` summary row is dropped before plotting.

        Otherwise it would show up as just another covariate dot, distorting
        the per-covariate scatter ordering.
        """
        import matplotlib.pyplot as plt
        from balance.stats_and_plots.love_plot import love_plot

        before = pd.Series({"age": 0.42, "income": 0.31, "mean(asmd)": 0.365})
        after = pd.Series({"age": 0.05, "income": 0.08, "mean(asmd)": 0.065})
        ax = love_plot(before, after, library="seaborn")
        # Y-axis tick labels are the covariate names; ``mean(asmd)`` should
        # not appear among them.
        labels = [t.get_text() for t in ax.get_yticklabels()]
        self.assertNotIn("mean(asmd)", labels)
        plt.close("all")

    def test_check_weights_warns_on_all_zero(self) -> None:
        """``_check_weights_series_are_valid(require_positive=False)`` warns on all-zero.

        The warning replaces the previous silent-NaN failure mode: weighted
        statistics over an all-zero weight vector silently produce NaN/inf
        (``sum(w*x)/sum(w) = 0/0``). Existing callers that already pass
        ``require_positive=True`` (e.g. ``design_effect``) keep their
        historical ``ValueError`` -- only the lenient seam emits a
        ``UserWarning`` instead.
        """
        from balance.stats_and_plots.weights_stats import (
            _check_weights_series_are_valid,
        )

        # Lenient seam: warn but do not raise.
        with self.assertWarnsRegex(UserWarning, "All weights are zero"):
            self.assertEqual(
                _check_weights_series_are_valid(pd.Series((0, 0, 0))), None
            )

        # Strict seam (require_positive=True): raise as before.
        with self.assertRaisesRegex(
            ValueError, "weights \\(w\\) must include at least one positive value."
        ):
            _check_weights_series_are_valid(pd.Series((0, 0, 0)), require_positive=True)

        # Mixed-sign rejection (negative entry) still wins over the all-zero
        # path -- no warning is emitted because validation aborts earlier.
        with self.assertRaisesRegex(
            ValueError, "weights \\(w\\) must all be non-negative values."
        ):
            _check_weights_series_are_valid(pd.Series((-1, 0, 0)))

        # All-NaN inputs warn with a NaN-specific message rather than the
        # generic "All weights are zero" wording (the latter would be
        # misleading for a vector that contains no zeros at all).
        with self.assertWarnsRegex(UserWarning, "weight entries are NaN"):
            self.assertEqual(
                _check_weights_series_are_valid(pd.Series([np.nan, np.nan])), None
            )

        # Nullable-dtype safety: ``pd.NA`` in a ``Float64`` series previously
        # crashed the validator with ``TypeError: boolean value of NA is
        # ambiguous`` because the negative / positive checks routed through
        # Python's built-in ``any()``. The new pandas ``.any()`` reduction
        # treats ``NA`` as ``False`` (skipna semantics) and the validator
        # falls into the same all-NaN warning path as ``np.nan`` floats.
        with self.assertWarnsRegex(UserWarning, "weight entries are NaN"):
            self.assertEqual(
                _check_weights_series_are_valid(
                    pd.Series([pd.NA, pd.NA], dtype="Float64")
                ),
                None,
            )

    def test_nonparametric_skew(self) -> None:
        """Test calculation of nonparametric skewness measure.

        Tests skewness calculation for various distributions including
        symmetric (skew = 0), single values, and right-skewed distributions
        to verify correct nonparametric skewness computation.
        """
        from balance.stats_and_plots.weights_stats import nonparametric_skew

        self.assertEqual(nonparametric_skew(pd.Series((1, 1, 1, 1))), 0)
        self.assertEqual(nonparametric_skew(pd.Series((1))), 0)
        self.assertEqual(nonparametric_skew(pd.Series((1, 2, 3, 4))), 0)
        self.assertEqual(nonparametric_skew(pd.Series((1, 1, 1, 2))), 0.5)

    def test_prop_above_and_below(self) -> None:
        """Test calculation of proportions above and below thresholds.

        Tests the prop_above_and_below function with default thresholds,
        custom thresholds, and different return formats to ensure correct
        proportion calculations and proper handling of edge cases.
        """
        from balance.stats_and_plots.weights_stats import prop_above_and_below

        # Test with identical values
        result1 = prop_above_and_below(pd.Series((1, 1, 1, 1)))
        self.assertIsNotNone(result1)
        result1 = _assert_type(result1, pd.Series)  # Type narrowing for pyre
        self.assertEqual(
            result1.astype(int).to_list(),
            [0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
        )

        # Test with varying values
        result2 = prop_above_and_below(pd.Series((1, 2, 3, 4)))
        self.assertIsNotNone(result2)
        result2 = _assert_type(result2, pd.Series)  # Type narrowing for pyre
        self.assertEqual(
            result2.to_list(),
            [0.0, 0.0, 0.0, 0.25, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0],
        )

        # Test custom thresholds
        result = prop_above_and_below(
            pd.Series((1, 2, 3, 4)), below=(0.1, 0.5), above=(2, 3)
        )
        self.assertIsNotNone(result)
        result = _assert_type(result, pd.Series)  # Type narrowing for pyre
        self.assertEqual(result.to_list(), [0.0, 0.25, 0.0, 0.0])
        self.assertEqual(
            result.index.to_list(),
            ["prop(w < 0.1)", "prop(w < 0.5)", "prop(w >= 2)", "prop(w >= 3)"],
        )

        # Test with None parameters
        self.assertEqual(
            prop_above_and_below(pd.Series((1, 2, 3, 4)), above=None, below=None), None
        )

        # Test with only below=None
        result_only_above = prop_above_and_below(
            pd.Series((1, 2, 3, 4)), above=(1, 2), below=None
        )
        self.assertIsNotNone(result_only_above)
        result_only_above = _assert_type(result_only_above, pd.Series)
        # Should only have above values, no below values
        self.assertEqual(len(result_only_above), 2)
        self.assertTrue(
            all(
                "above" in str(idx) or "prop(w >=" in idx
                for idx in result_only_above.index
            )
        )

        # Test with only above=None
        result_only_below = prop_above_and_below(
            pd.Series((1, 2, 3, 4)), above=None, below=(0.5, 1)
        )
        self.assertIsNotNone(result_only_below)
        result_only_below = _assert_type(result_only_below, pd.Series)
        # Should only have below values, no above values
        self.assertEqual(len(result_only_below), 2)
        self.assertTrue(
            all(
                "below" in str(idx) or "prop(w <" in idx
                for idx in result_only_below.index
            )
        )

        # Test return_as_series = False
        result_dict = prop_above_and_below(
            pd.Series((1, 2, 3, 4)), return_as_series=False
        )
        self.assertIsNotNone(result_dict)
        result_dict = _assert_type(result_dict)
        expected = {
            "below": [0.0, 0.0, 0.0, 0.25, 0.5],
            "above": [0.5, 0.0, 0.0, 0.0, 0.0],
        }
        below_series = _assert_type(result_dict["below"], pd.Series)
        above_series = _assert_type(result_dict["above"], pd.Series)
        self.assertEqual(
            {"below": below_series.to_list(), "above": above_series.to_list()}, expected
        )

    def test_prop_above_and_below_edge_cases(self) -> None:
        """Cover edge combinations for thresholds and return formats."""
        from balance.stats_and_plots.weights_stats import prop_above_and_below

        weights = pd.Series((1.0, 2.0, 3.0, 4.0))

        # Empty threshold iterables should return an empty Series in series mode.
        result_empty = prop_above_and_below(weights, below=(), above=())
        self.assertIsNotNone(result_empty)
        result_empty = _assert_type(result_empty, pd.Series)
        self.assertEqual(result_empty.to_list(), [])
        self.assertEqual(result_empty.index.to_list(), [])

        # Empty iterables are distinct from omitted groups in dict mode.
        result_dict_empty = prop_above_and_below(
            weights,
            below=(),
            above=(),
            return_as_series=False,
        )
        self.assertIsNotNone(result_dict_empty)
        result_dict_empty = _assert_type(result_dict_empty)
        below_empty = _assert_type(result_dict_empty["below"], pd.Series)
        above_empty = _assert_type(result_dict_empty["above"], pd.Series)
        self.assertEqual(below_empty.to_list(), [])
        self.assertEqual(above_empty.to_list(), [])

        # Dict mode should preserve None for omitted threshold groups.
        result_dict_only_above = prop_above_and_below(
            weights,
            below=None,
            above=(1, 2),
            return_as_series=False,
        )
        self.assertIsNotNone(result_dict_only_above)
        result_dict_only_above = _assert_type(result_dict_only_above)
        self.assertIsNone(result_dict_only_above["below"])
        above_only = _assert_type(result_dict_only_above["above"], pd.Series)
        self.assertEqual(
            above_only.index.to_list(),
            ["prop(w >= 1)", "prop(w >= 2)"],
        )

        result_dict_only_below = prop_above_and_below(
            weights,
            below=(0.5, 1),
            above=None,
            return_as_series=False,
        )
        self.assertIsNotNone(result_dict_only_below)
        result_dict_only_below = _assert_type(result_dict_only_below)
        below_only = _assert_type(result_dict_only_below["below"], pd.Series)
        self.assertEqual(
            below_only.index.to_list(),
            ["prop(w < 0.5)", "prop(w < 1)"],
        )
        self.assertIsNone(result_dict_only_below["above"])

        # If both groups are omitted, function should return None in all modes.
        self.assertIsNone(
            prop_above_and_below(
                weights,
                below=None,
                above=None,
                return_as_series=False,
            )
        )

    def test_weights_diagnostics_accept_list_and_ndarray_input(self) -> None:
        """Ensure diagnostics are equivalent across list/ndarray/Series inputs."""
        from balance.stats_and_plots.weights_stats import (
            design_effect,
            nonparametric_skew,
            prop_above_and_below,
            weighted_median_breakdown_point,
        )

        w_list = [1.0, 2.0, 3.0, 4.0]
        w_array = np.array(w_list)
        w_series = pd.Series(w_list)

        self.assertEqual(design_effect(w_list), design_effect(w_series))
        self.assertEqual(design_effect(w_array), design_effect(w_series))
        self.assertEqual(nonparametric_skew(w_list), nonparametric_skew(w_series))
        self.assertEqual(nonparametric_skew(w_array), nonparametric_skew(w_series))
        self.assertEqual(
            weighted_median_breakdown_point(w_list),
            weighted_median_breakdown_point(w_series),
        )
        self.assertEqual(
            weighted_median_breakdown_point(w_array),
            weighted_median_breakdown_point(w_series),
        )

        list_prop = prop_above_and_below(w_list)
        array_prop = prop_above_and_below(w_array)
        series_prop = prop_above_and_below(w_series)
        self.assertIsNotNone(list_prop)
        self.assertIsNotNone(array_prop)
        self.assertIsNotNone(series_prop)
        pd.testing.assert_series_equal(
            _assert_type(list_prop, pd.Series), _assert_type(series_prop, pd.Series)
        )
        pd.testing.assert_series_equal(
            _assert_type(array_prop, pd.Series), _assert_type(series_prop, pd.Series)
        )

    def test_weights_diagnostics_dataframe_first_column_errors(self) -> None:
        """Ensure diagnostics consistently evaluate the first DataFrame column only."""
        from balance.stats_and_plots.weights_stats import (
            design_effect,
            nonparametric_skew,
            prop_above_and_below,
            weighted_median_breakdown_point,
        )

        bad_first_col_df = pd.DataFrame(
            {
                "bad_first": ["a", "b", "c"],
                "good_second": [1.0, 2.0, 3.0],
            }
        )

        for fn in (
            design_effect,
            nonparametric_skew,
            prop_above_and_below,
            weighted_median_breakdown_point,
        ):
            with self.assertRaisesRegex(
                TypeError, "weights \\(w\\) must be a number.*"
            ):
                fn(bad_first_col_df)

        empty_df = pd.DataFrame(index=pd.Index([0, 1]))
        for fn in (
            design_effect,
            nonparametric_skew,
            prop_above_and_below,
            weighted_median_breakdown_point,
        ):
            with self.assertRaisesRegex(
                TypeError,
                "weights \\(w\\) DataFrame must include at least one column.",
            ):
                fn(empty_df)

    def test_weights_diagnostics_accept_dataframe_input(self) -> None:
        """Ensure weight diagnostics consume DataFrame input via first column."""
        from balance.stats_and_plots.weights_stats import (
            design_effect,
            nonparametric_skew,
            prop_above_and_below,
            weighted_median_breakdown_point,
        )

        w_series = pd.Series((1.0, 2.0, 3.0, 4.0), name="weights")
        w_df = pd.DataFrame(
            {
                "weights": w_series,
                # This second column should be ignored by diagnostic helpers.
                "other": (100.0, 100.0, 100.0, 100.0),
            }
        )

        self.assertEqual(design_effect(w_df), design_effect(w_series))
        self.assertEqual(nonparametric_skew(w_df), nonparametric_skew(w_series))
        self.assertEqual(
            weighted_median_breakdown_point(w_df),
            weighted_median_breakdown_point(w_series),
        )

        df_prop = prop_above_and_below(w_df)
        series_prop = prop_above_and_below(w_series)
        self.assertIsNotNone(df_prop)
        self.assertIsNotNone(series_prop)
        pd.testing.assert_series_equal(
            _assert_type(df_prop, pd.Series),
            _assert_type(series_prop, pd.Series),
        )


class TestImpactOfWeightsOnOutcome(
    balance.testutil.BalanceTestCase,
):
    def test_weights_impact_on_outcome_ss(self) -> None:
        from balance.stats_and_plots.impact_of_weights_on_outcome import (
            weights_impact_on_outcome_ss,
        )

        y = pd.Series([1.0, 2.0, 3.0, 4.0])
        w0 = pd.Series([1.0, 1.0, 1.0, 1.0])
        w1 = pd.Series([1.0, 2.0, 1.0, 2.0])

        result = weights_impact_on_outcome_ss(y, w0, w1, method="t_test")
        self.assertAlmostEqual(result["mean_yw0"], 2.5)
        self.assertAlmostEqual(result["mean_yw1"], 8 / 3)
        self.assertAlmostEqual(result["mean_diff"], 1 / 6)
        self.assertLess(result["diff_ci_lower"], result["mean_diff"])
        self.assertGreater(result["diff_ci_upper"], result["mean_diff"])

    def test_weights_impact_on_outcome_ss_length_mismatch(self) -> None:
        from balance.stats_and_plots.impact_of_weights_on_outcome import (
            weights_impact_on_outcome_ss,
        )

        with self.assertRaisesRegex(
            ValueError, "Outcome and weights must have the same number of observations."
        ):
            weights_impact_on_outcome_ss([1.0, 2.0], [1.0], [1.0, 1.0])

    def test_weights_impact_matches_outcomes_and_weights_by_position(self) -> None:
        from balance.stats_and_plots.impact_of_weights_on_outcome import (
            weights_impact_on_outcome_ss,
        )

        outcome = pd.Series([1.0, pd.NA, 3.0, 4.0], index=[5, 5, 8, 8], dtype="Float64")
        baseline = pd.Series(
            [1.0, 2.0, pd.NA, 1.0], index=[3, 1, 2, 0], dtype="Float64"
        )
        alternative = np.array([1.0, 1.0, 1.0, 2.0])

        result = weights_impact_on_outcome_ss(outcome, baseline, alternative)

        self.assertEqual(result["n"], 2)
        self.assertAlmostEqual(result["mean_yw0"], 2.5)
        self.assertAlmostEqual(result["mean_yw1"], 3.0)

    def test_weights_impact_drops_invalid_outcome_with_duplicate_index(self) -> None:
        from balance.stats_and_plots.impact_of_weights_on_outcome import (
            weights_impact_on_outcome_ss,
        )

        index = [1, 1, 3]
        outcome = pd.Series(["1", "bad", "4"], index=index)
        baseline = pd.Series([1.0, 10.0, 1.0], index=index)
        alternative = pd.Series([1.0, 50.0, 2.0], index=index)

        result = weights_impact_on_outcome_ss(outcome, baseline, alternative)

        self.assertEqual(result["n"], 2)
        self.assertAlmostEqual(result["mean_yw0"], 2.5)
        self.assertAlmostEqual(result["mean_yw1"], 3.0)

    def test_weights_impact_requires_positive_retained_weights(self) -> None:
        from balance.stats_and_plots.impact_of_weights_on_outcome import (
            weights_impact_on_outcome_ss,
        )

        with self.assertRaisesRegex(ValueError, "positive weight.*retained"):
            weights_impact_on_outcome_ss(
                [np.nan, 1.0, 2.0], [1.0, 1.0, 1.0], [1.0, 0.0, 0.0]
            )

    def test_weights_impact_normalizes_large_finite_weights(self) -> None:
        from balance.stats_and_plots.impact_of_weights_on_outcome import (
            weights_impact_on_outcome_ss,
        )

        result = weights_impact_on_outcome_ss(
            [1.0, 2.0, 3.0], [1e308, 1e308, 1e308], [1e308, 5e307, 1e308]
        )

        self.assertAlmostEqual(result["mean_yw0"], 2.0)
        self.assertAlmostEqual(result["mean_yw1"], 2.0)

    def test_weights_impact_preserves_subnormal_weights_after_dropping_rows(
        self,
    ) -> None:
        from balance.stats_and_plots.impact_of_weights_on_outcome import (
            weights_impact_on_outcome_ss,
        )

        smallest_weight = np.nextafter(0.0, 1.0)
        outcome = pd.Series([0.0, pd.NA, 1e308, 7.0], dtype="Float64")
        result = weights_impact_on_outcome_ss(
            outcome, [2.0, 1e308, smallest_weight, np.nan], [2.0, 3.0, 0.0, 1.0]
        )

        expected_mean = smallest_weight * 1e308 / 2.0
        self.assertEqual(result["n"], 2)
        np.testing.assert_allclose(
            result[["mean_yw0", "mean_yw1", "mean_diff", "t_stat", "p_value"]],
            [expected_mean, 0.0, -expected_mean, -1.0, 0.5],
            atol=0,
        )

    def test_weights_impact_preserves_small_weights_when_the_raw_sum_overflows(
        self,
    ) -> None:
        from balance.stats_and_plots.impact_of_weights_on_outcome import (
            weights_impact_on_outcome_ss,
        )

        largest_weight = 1.2e308
        smallest_weight = np.nextafter(0.0, 1.0)
        small_weight = (largest_weight * (2.0 / 3.0)) * smallest_weight
        result = weights_impact_on_outcome_ss(
            [0.0, 0.0, 1e308], [largest_weight, largest_weight, small_weight], [1, 1, 0]
        )

        expected_mean = smallest_weight * 1e308 / 3.0
        np.testing.assert_allclose(
            result[["mean_yw0", "mean_yw1", "mean_diff", "t_stat"]],
            [expected_mean, 0.0, -expected_mean, -1.0],
            atol=0,
        )

    def test_weights_impact_normalizes_weights_with_subnormal_mean(self) -> None:
        from balance.stats_and_plots.impact_of_weights_on_outcome import (
            weights_impact_on_outcome_ss,
        )

        smallest_weight = np.nextafter(0.0, 1.0)
        result = weights_impact_on_outcome_ss(
            [10, 20, 30], [smallest_weight, 0, 0], [0, smallest_weight, smallest_weight]
        )

        np.testing.assert_allclose(
            result[["mean_yw0", "mean_yw1", "mean_diff", "t_stat", "p_value"]],
            [10.0, 25.0, 15.0, 3 / np.sqrt(21), 1 - np.sqrt(3 / 17)],
        )

    def test_weights_impact_keeps_t_test_for_small_outcome_units(self) -> None:
        from balance.stats_and_plots.impact_of_weights_on_outcome import (
            weights_impact_on_outcome_ss,
        )

        for scale in (1e-10, np.nextafter(0.0, 1.0)):
            with self.subTest(scale=scale):
                result = weights_impact_on_outcome_ss(
                    np.array([1, 2, 3, 4]) * scale, [1, 1, 1, 1], [1, 2, 1, 2]
                )
                np.testing.assert_allclose(
                    result[["t_stat", "p_value"]],
                    [0.3216337604513383, 0.7688373103144641],
                )

        result = weights_impact_on_outcome_ss(
            [1e-10, 2e-10, 3e-10, 4e-10], [1, 1, 1, 1], [1, 2, 1, 2]
        )
        # Paired differences in units of 1e-10 are [-1, 2, -3, 4] / 3.
        expected_difference = 1e-10 / 6
        margin = 3.1824463052837086 * np.sqrt(29 / 108) * 1e-10
        np.testing.assert_allclose(
            result[["mean_diff", "diff_ci_lower", "diff_ci_upper"]],
            [
                expected_difference,
                expected_difference - margin,
                expected_difference + margin,
            ],
            atol=0,
        )

    def test_weights_impact_keeps_means_finite_for_large_outcomes(self) -> None:
        from balance.stats_and_plots.impact_of_weights_on_outcome import (
            weights_impact_on_outcome_ss,
        )

        result = weights_impact_on_outcome_ss([1e308, 1e308], [1, 1], [1, 1])

        np.testing.assert_array_equal(result[["mean_yw0", "mean_yw1"]], [1e308, 1e308])
        np.testing.assert_array_equal(
            result[["mean_diff", "diff_ci_lower", "diff_ci_upper"]], [0.0, 0.0, 0.0]
        )

    def test_weights_impact_keeps_small_differences_with_a_large_outcome(self) -> None:
        from balance.stats_and_plots.impact_of_weights_on_outcome import (
            weights_impact_on_outcome_ss,
        )

        result = weights_impact_on_outcome_ss([1e300, 1, 2], [1, 1, 1], [1, 0.5, 1.5])

        # The paired differences are 0, -0.5, and 1.
        np.testing.assert_allclose(
            result[["mean_diff", "t_stat", "p_value"]],
            [1 / 6, 1 / np.sqrt(7), 1 - 1 / np.sqrt(15)],
        )

    def test_weights_impact_keeps_small_mean_after_large_differences_cancel(
        self,
    ) -> None:
        from balance.stats_and_plots.impact_of_weights_on_outcome import (
            weights_impact_on_outcome_ss,
        )

        alternative = np.array([1.5, 0.5, 1.5, 0.5])
        for exponent in (400, 900):
            large = 2.0**exponent
            outcomes = np.array([large, large, 2.0**-400, 0.0])
            for order in ([0, 1, 2, 3], [0, 2, 1, 3]):
                with self.subTest(exponent=exponent, order=order):
                    result = weights_impact_on_outcome_ss(
                        outcomes[order], np.ones(4), alternative[order]
                    )

                    # The two large terms cancel, leaving 2**-401 divided by 4.
                    self.assertEqual(result["mean_diff"], 2.0**-403)

    def test_weights_impact_keeps_a_subnormal_t_statistic(self) -> None:
        from balance.stats_and_plots.impact_of_weights_on_outcome import (
            weights_impact_on_outcome_ss,
        )

        large = 2.0**900
        result = weights_impact_on_outcome_ss(
            [large, large, 2.0**-173, 0.0],
            [1.0] * 4,
            [1.5, 0.5, 1.5, 0.5],
            conf_level=1e-17,
        )

        self.assertEqual(result["mean_diff"], 2.0**-176)
        self.assertEqual(result["t_stat"], np.nextafter(0.0, 1.0))
        self.assertLessEqual(result["diff_ci_lower"], result["mean_diff"])
        self.assertGreaterEqual(result["diff_ci_upper"], result["mean_diff"])

    def test_weights_impact_preserves_small_outcomes_with_positive_weight(self) -> None:
        from balance.stats_and_plots.impact_of_weights_on_outcome import (
            weights_impact_on_outcome_ss,
        )

        result = weights_impact_on_outcome_ss([1e308, 1e-100], [0, 1], [0, 1])

        np.testing.assert_array_equal(
            result[["mean_yw0", "mean_yw1"]], [1e-100, 1e-100]
        )

    def test_weights_impact_treats_proportional_weights_as_unchanged(self) -> None:
        from balance.stats_and_plots.impact_of_weights_on_outcome import (
            weights_impact_on_outcome_ss,
        )

        outcome = np.random.default_rng(0).normal(10, 2, 1000)
        result = weights_impact_on_outcome_ss(
            outcome, np.ones(1000), np.full(1000, 0.1)
        )

        self.assertTrue(result[["t_stat", "p_value"]].isna().all())
        self.assertEqual(result["diff_ci_lower"], result["diff_ci_upper"])

    def test_weights_impact_collapses_interval_for_constant_difference(self) -> None:
        from balance.stats_and_plots.impact_of_weights_on_outcome import (
            weights_impact_on_outcome_ss,
        )

        result = weights_impact_on_outcome_ss([1, -1], [1, 1], [1.5, 0.5])

        np.testing.assert_array_equal(
            result[["mean_diff", "diff_ci_lower", "diff_ci_upper"]], [0.5, 0.5, 0.5]
        )
        self.assertTrue(result[["t_stat", "p_value"]].isna().all())

    def test_weights_impact_on_outcome_ss_invalid_method(self) -> None:
        from balance.stats_and_plots.impact_of_weights_on_outcome import (
            weights_impact_on_outcome_ss,
        )

        with self.assertRaisesRegex(ValueError, "Unsupported method"):
            weights_impact_on_outcome_ss(
                [1.0, 2.0], [1.0, 1.0], [1.0, 1.0], method="bad"
            )

    def test_weights_impact_on_outcome_ss_invalid_conf_level(self) -> None:
        from balance.stats_and_plots.impact_of_weights_on_outcome import (
            weights_impact_on_outcome_ss,
        )

        for confidence in (0.0, 1.0, float("nan")):
            with self.subTest(confidence=confidence):
                with self.assertRaisesRegex(
                    ValueError, "conf_level must be between 0 and 1."
                ):
                    weights_impact_on_outcome_ss(
                        [1.0, 2.0], [1.0, 1.0], [1.0, 1.0], conf_level=confidence
                    )

    def test_weights_impact_finite_interval_for_confidence_close_to_one(self) -> None:
        from balance.stats_and_plots.impact_of_weights_on_outcome import (
            weights_impact_on_outcome_ss,
        )

        result = weights_impact_on_outcome_ss(
            [1, 2, 3, 4], [1, 1, 1, 1], [1, 2, 1, 2], conf_level=np.nextafter(1.0, 0.0)
        )

        self.assertTrue(np.isfinite(result[["diff_ci_lower", "diff_ci_upper"]]).all())

    def test_weights_impact_on_outcome_ss_requires_finite_values(self) -> None:
        from balance.stats_and_plots.impact_of_weights_on_outcome import (
            weights_impact_on_outcome_ss,
        )

        with self.assertRaisesRegex(
            ValueError, "Outcome and weights must contain at least one finite value."
        ):
            weights_impact_on_outcome_ss([float("inf")], [float("inf")], [float("inf")])

    def test_weights_impact_on_outcome_ss_single_observation(self) -> None:
        from balance.stats_and_plots.impact_of_weights_on_outcome import (
            weights_impact_on_outcome_ss,
        )

        result = weights_impact_on_outcome_ss([1.0], [1.0], [2.0])
        self.assertTrue(np.isnan(result["diff_ci_lower"]))
        self.assertTrue(np.isnan(result["diff_ci_upper"]))

    def test_weights_impact_on_outcome_ss_scalar_invariance(self) -> None:
        from balance.stats_and_plots.impact_of_weights_on_outcome import (
            weights_impact_on_outcome_ss,
        )

        y = pd.Series([1.0, 2.0, 3.0, 4.0])
        w0 = pd.Series([1.0, 1.0, 1.0, 1.0])
        w1 = pd.Series([1.0, 2.0, 1.0, 2.0])

        result_base = weights_impact_on_outcome_ss(y, w0, w1, method="t_test")
        result_scaled = weights_impact_on_outcome_ss(
            y, w0 * 5, w1 * 10, method="t_test"
        )

        self.assertAlmostEqual(result_base["mean_yw0"], result_scaled["mean_yw0"])
        self.assertAlmostEqual(result_base["mean_yw1"], result_scaled["mean_yw1"])
        self.assertAlmostEqual(result_base["mean_diff"], result_scaled["mean_diff"])
        self.assertAlmostEqual(
            result_base["diff_ci_lower"], result_scaled["diff_ci_lower"]
        )
        self.assertAlmostEqual(
            result_base["diff_ci_upper"], result_scaled["diff_ci_upper"]
        )

    def test_compare_adjusted_weighted_outcome_ss(self) -> None:
        from balance.stats_and_plots.impact_of_weights_on_outcome import (
            compare_adjusted_weighted_outcome_ss,
        )

        sample = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": [1, 2, 3],
                    "x": [0.1, 0.2, 0.3],
                    "weight": [1.0, 1.0, 1.0],
                    "outcome": [1.0, 2.0, 3.0],
                }
            ),
            id_column="id",
            weight_column="weight",
            outcome_columns=("outcome",),
        )
        target = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": [4, 5, 6],
                    "x": [0.1, 0.2, 0.3],
                    "weight": [1.0, 1.0, 1.0],
                    "outcome": [1.0, 2.0, 3.0],
                }
            ),
            id_column="id",
            weight_column="weight",
            outcome_columns=("outcome",),
        )
        adjusted0 = sample.set_target(target).adjust(method="null")
        adjusted1 = sample.set_target(target).adjust(method="null")

        impact = compare_adjusted_weighted_outcome_ss(adjusted0, adjusted1)
        self.assertIn("mean_diff", impact.columns)
        self.assertEqual(list(impact.index), ["outcome"])

    def test_compare_adjusted_weighted_outcome_ss_invalid_inputs(self) -> None:
        from balance.stats_and_plots.impact_of_weights_on_outcome import (
            compare_adjusted_weighted_outcome_ss,
        )

        with self.assertRaisesRegex(
            ValueError, "compare_adjusted_weighted_outcome_ss expects Sample inputs."
        ):
            compare_adjusted_weighted_outcome_ss("nope", "nope")  # type: ignore[arg-type]

    def test_compare_adjusted_weighted_outcome_ss_missing_outcomes(self) -> None:
        from balance.stats_and_plots.impact_of_weights_on_outcome import (
            compare_adjusted_weighted_outcome_ss,
        )

        sample = Sample.from_frame(
            pd.DataFrame({"id": [1, 2], "x": [0.1, 0.2], "weight": [1.0, 1.0]}),
            id_column="id",
            weight_column="weight",
            standardize_types=False,
        )
        target = Sample.from_frame(
            pd.DataFrame({"id": [1, 2], "x": [0.1, 0.2], "weight": [1.0, 1.0]}),
            id_column="id",
            weight_column="weight",
            standardize_types=False,
        )
        adjusted0 = sample.set_target(target).adjust(method="null")
        adjusted1 = sample.set_target(target).adjust(method="null")

        with self.assertRaisesRegex(ValueError, "Both Samples must include outcomes."):
            compare_adjusted_weighted_outcome_ss(adjusted0, adjusted1)

    def test_compare_adjusted_weighted_outcome_ss_mismatched_outcomes(self) -> None:
        from balance.stats_and_plots.impact_of_weights_on_outcome import (
            compare_adjusted_weighted_outcome_ss,
        )

        sample = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": [1, 2],
                    "x": [0.1, 0.2],
                    "weight": [1.0, 1.0],
                    "outcome": [1.0, 2.0],
                }
            ),
            id_column="id",
            weight_column="weight",
            outcome_columns=("outcome",),
            standardize_types=False,
        )
        target = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": [1, 2],
                    "x": [0.1, 0.2],
                    "weight": [1.0, 1.0],
                    "outcome": [1.0, 2.0],
                }
            ),
            id_column="id",
            weight_column="weight",
            outcome_columns=("outcome",),
            standardize_types=False,
        )
        sample_alt = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": [1, 2],
                    "x": [0.1, 0.2],
                    "weight": [1.0, 1.0],
                    "outcome_alt": [1.0, 2.0],
                }
            ),
            id_column="id",
            weight_column="weight",
            outcome_columns=("outcome_alt",),
            standardize_types=False,
        )
        target_alt = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": [1, 2],
                    "x": [0.1, 0.2],
                    "weight": [1.0, 1.0],
                    "outcome_alt": [1.0, 2.0],
                }
            ),
            id_column="id",
            weight_column="weight",
            outcome_columns=("outcome_alt",),
            standardize_types=False,
        )
        adjusted0 = sample.set_target(target).adjust(method="null")
        adjusted1 = sample_alt.set_target(target_alt).adjust(method="null")

        with self.assertRaisesRegex(
            ValueError, "Outcome columns must match between adjusted Samples."
        ):
            compare_adjusted_weighted_outcome_ss(adjusted0, adjusted1)

    def test_compare_adjusted_weighted_outcome_ss_duplicate_ids(self) -> None:
        from balance.stats_and_plots.impact_of_weights_on_outcome import (
            compare_adjusted_weighted_outcome_ss,
        )

        sample = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": [1, 1],
                    "x": [0.1, 0.2],
                    "weight": [1.0, 1.0],
                    "outcome": [1.0, 2.0],
                }
            ),
            id_column="id",
            weight_column="weight",
            outcome_columns=("outcome",),
            check_id_uniqueness=False,
            standardize_types=False,
        )
        target = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": [1, 1],
                    "x": [0.1, 0.2],
                    "weight": [1.0, 1.0],
                    "outcome": [1.0, 2.0],
                }
            ),
            id_column="id",
            weight_column="weight",
            outcome_columns=("outcome",),
            check_id_uniqueness=False,
            standardize_types=False,
        )
        adjusted0 = sample.set_target(target).adjust(method="null")
        adjusted1 = sample.set_target(target).adjust(method="null")

        with self.assertRaisesRegex(
            ValueError, "Samples must have unique ids to compare outcomes."
        ):
            compare_adjusted_weighted_outcome_ss(adjusted0, adjusted1)

    def test_compare_adjusted_weighted_outcome_ss_no_common_ids(self) -> None:
        from balance.stats_and_plots.impact_of_weights_on_outcome import (
            compare_adjusted_weighted_outcome_ss,
        )

        sample_a = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": [1, 2],
                    "x": [0.1, 0.2],
                    "weight": [1.0, 1.0],
                    "outcome": [1.0, 2.0],
                }
            ),
            id_column="id",
            weight_column="weight",
            outcome_columns=("outcome",),
            standardize_types=False,
        )
        target_a = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": [1, 2],
                    "x": [0.1, 0.2],
                    "weight": [1.0, 1.0],
                    "outcome": [1.0, 2.0],
                }
            ),
            id_column="id",
            weight_column="weight",
            outcome_columns=("outcome",),
            standardize_types=False,
        )
        sample_b = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": [3, 4],
                    "x": [0.1, 0.2],
                    "weight": [1.0, 1.0],
                    "outcome": [1.0, 2.0],
                }
            ),
            id_column="id",
            weight_column="weight",
            outcome_columns=("outcome",),
            standardize_types=False,
        )
        target_b = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": [3, 4],
                    "x": [0.1, 0.2],
                    "weight": [1.0, 1.0],
                    "outcome": [1.0, 2.0],
                }
            ),
            id_column="id",
            weight_column="weight",
            outcome_columns=("outcome",),
            standardize_types=False,
        )
        adjusted0 = sample_a.set_target(target_a).adjust(method="null")
        adjusted1 = sample_b.set_target(target_b).adjust(method="null")

        with self.assertRaisesRegex(ValueError, "Samples do not share any common ids."):
            compare_adjusted_weighted_outcome_ss(adjusted0, adjusted1)

    def test_compare_adjusted_weighted_outcome_ss_outcome_mismatch(self) -> None:
        from balance.stats_and_plots.impact_of_weights_on_outcome import (
            compare_adjusted_weighted_outcome_ss,
        )

        sample_a = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": [1, 2],
                    "x": [0.1, 0.2],
                    "weight": [1.0, 1.0],
                    "outcome": [1.0, 2.0],
                }
            ),
            id_column="id",
            weight_column="weight",
            outcome_columns=("outcome",),
            standardize_types=False,
        )
        target_a = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": [1, 2],
                    "x": [0.1, 0.2],
                    "weight": [1.0, 1.0],
                    "outcome": [1.0, 2.0],
                }
            ),
            id_column="id",
            weight_column="weight",
            outcome_columns=("outcome",),
            standardize_types=False,
        )
        sample_b = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": [1, 2],
                    "x": [0.1, 0.2],
                    "weight": [1.0, 1.0],
                    "outcome": [10.0, 20.0],
                }
            ),
            id_column="id",
            weight_column="weight",
            outcome_columns=("outcome",),
            standardize_types=False,
        )
        target_b = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": [1, 2],
                    "x": [0.1, 0.2],
                    "weight": [1.0, 1.0],
                    "outcome": [10.0, 20.0],
                }
            ),
            id_column="id",
            weight_column="weight",
            outcome_columns=("outcome",),
            standardize_types=False,
        )
        adjusted0 = sample_a.set_target(target_a).adjust(method="null")
        adjusted1 = sample_b.set_target(target_b).adjust(method="null")

        with self.assertRaisesRegex(
            ValueError, "Outcome values differ between adjusted Samples for common ids."
        ):
            compare_adjusted_weighted_outcome_ss(adjusted0, adjusted1)

    def test_compare_adjusted_weighted_outcome_ss_missing_weights(self) -> None:
        from balance.stats_and_plots.impact_of_weights_on_outcome import (
            compare_adjusted_weighted_outcome_ss,
        )

        sample = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": [1, 2],
                    "x": [0.1, 0.2],
                    "weight": [1.0, 1.0],
                    "outcome": [1.0, 2.0],
                }
            ),
            id_column="id",
            weight_column="weight",
            outcome_columns=("outcome",),
            standardize_types=False,
        )
        target = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": [1, 2],
                    "x": [0.1, 0.2],
                    "weight": [1.0, 1.0],
                    "outcome": [1.0, 2.0],
                }
            ),
            id_column="id",
            weight_column="weight",
            outcome_columns=("outcome",),
            standardize_types=False,
        )
        adjusted0 = sample.set_target(target).adjust(method="null")
        adjusted1 = sample.set_target(target).adjust(method="null")
        adjusted1.set_weights(pd.Series([np.nan, np.nan], index=adjusted1.df.index))

        with self.assertRaisesRegex(
            ValueError,
            "Samples do not share any common ids with non-missing weights in adjusted1.",
        ):
            compare_adjusted_weighted_outcome_ss(adjusted0, adjusted1)

    def test_validate_adjusted_samples_not_adjusted(self) -> None:
        from balance.stats_and_plots.impact_of_weights_on_outcome import (
            _validate_adjusted_samples,
        )

        sample = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": [1, 2],
                    "x": [0.1, 0.2],
                    "weight": [1.0, 1.0],
                    "outcome": [1.0, 2.0],
                }
            ),
            id_column="id",
            weight_column="weight",
            outcome_columns=("outcome",),
            standardize_types=False,
        )
        target = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": [3, 4],
                    "x": [0.1, 0.2],
                    "weight": [1.0, 1.0],
                    "outcome": [1.0, 2.0],
                }
            ),
            id_column="id",
            weight_column="weight",
            outcome_columns=("outcome",),
            standardize_types=False,
        )
        adjusted = sample.set_target(target).adjust(method="null")

        with self.assertRaisesRegex(ValueError, r"is not adjusted\. Use \.adjust\(\)"):
            _validate_adjusted_samples(sample, adjusted)

        with self.assertRaisesRegex(ValueError, r"is not adjusted\. Use \.adjust\(\)"):
            _validate_adjusted_samples(adjusted, sample)

    def test_validate_adjusted_samples_success(self) -> None:
        from balance.stats_and_plots.impact_of_weights_on_outcome import (
            _validate_adjusted_samples,
        )

        sample = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": [1, 2],
                    "x": [0.1, 0.2],
                    "weight": [1.0, 1.0],
                    "outcome": [1.0, 2.0],
                }
            ),
            id_column="id",
            weight_column="weight",
            outcome_columns=("outcome",),
            standardize_types=False,
        )
        target = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": [3, 4],
                    "x": [0.1, 0.2],
                    "weight": [1.0, 1.0],
                    "outcome": [1.0, 2.0],
                }
            ),
            id_column="id",
            weight_column="weight",
            outcome_columns=("outcome",),
            standardize_types=False,
        )
        adjusted0 = sample.set_target(target).adjust(method="null")
        adjusted1 = sample.set_target(target).adjust(method="null")

        y0, y1 = _validate_adjusted_samples(adjusted0, adjusted1)
        self.assertIsInstance(y0, pd.DataFrame)
        self.assertIsInstance(y1, pd.DataFrame)
        self.assertEqual(list(y0.columns), list(y1.columns))
        self.assertIn("outcome", y0.columns)

    def test_align_samples_by_id_success(self) -> None:
        from balance.stats_and_plots.impact_of_weights_on_outcome import (
            _align_samples_by_id,
            _validate_adjusted_samples,
        )

        sample = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": [1, 2, 3],
                    "x": [0.1, 0.2, 0.3],
                    "weight": [1.0, 1.0, 1.0],
                    "outcome": [1.0, 2.0, 3.0],
                }
            ),
            id_column="id",
            weight_column="weight",
            outcome_columns=("outcome",),
            standardize_types=False,
        )
        target = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": [4, 5, 6],
                    "x": [0.1, 0.2, 0.3],
                    "weight": [1.0, 1.0, 1.0],
                    "outcome": [1.0, 2.0, 3.0],
                }
            ),
            id_column="id",
            weight_column="weight",
            outcome_columns=("outcome",),
            standardize_types=False,
        )
        adjusted0 = sample.set_target(target).adjust(method="null")
        adjusted1 = sample.set_target(target).adjust(method="null")
        adjusted1.set_weights(pd.Series([2.0, 3.0, 4.0], index=adjusted1.df.index))

        y0, y1 = _validate_adjusted_samples(adjusted0, adjusted1)
        y_aligned, w0, w1 = _align_samples_by_id(adjusted0, adjusted1, y0, y1)

        self.assertEqual(len(y_aligned), 3)
        self.assertEqual(len(w0), 3)
        self.assertEqual(len(w1), 3)
        np.testing.assert_array_equal(w1, [2.0, 3.0, 4.0])

    def test_align_samples_by_id_partial_overlap(self) -> None:
        from balance.stats_and_plots.impact_of_weights_on_outcome import (
            _align_samples_by_id,
            _validate_adjusted_samples,
        )

        sample_a = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": [1, 2, 3],
                    "x": [0.1, 0.2, 0.3],
                    "weight": [1.0, 1.0, 1.0],
                    "outcome": [1.0, 2.0, 3.0],
                }
            ),
            id_column="id",
            weight_column="weight",
            outcome_columns=("outcome",),
            standardize_types=False,
        )
        target_a = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": [10, 11, 12],
                    "x": [0.1, 0.2, 0.3],
                    "weight": [1.0, 1.0, 1.0],
                    "outcome": [1.0, 2.0, 3.0],
                }
            ),
            id_column="id",
            weight_column="weight",
            outcome_columns=("outcome",),
            standardize_types=False,
        )
        sample_b = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": [2, 3, 4],
                    "x": [0.2, 0.3, 0.4],
                    "weight": [1.0, 1.0, 1.0],
                    "outcome": [2.0, 3.0, 4.0],
                }
            ),
            id_column="id",
            weight_column="weight",
            outcome_columns=("outcome",),
            standardize_types=False,
        )
        target_b = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": [20, 21, 22],
                    "x": [0.2, 0.3, 0.4],
                    "weight": [1.0, 1.0, 1.0],
                    "outcome": [2.0, 3.0, 4.0],
                }
            ),
            id_column="id",
            weight_column="weight",
            outcome_columns=("outcome",),
            standardize_types=False,
        )
        adjusted0 = sample_a.set_target(target_a).adjust(method="null")
        adjusted1 = sample_b.set_target(target_b).adjust(method="null")

        y0, y1 = _validate_adjusted_samples(adjusted0, adjusted1)
        y_aligned, w0, w1 = _align_samples_by_id(adjusted0, adjusted1, y0, y1)

        self.assertEqual(len(y_aligned), 2)
        self.assertEqual(list(y_aligned.index), ["2", "3"])

    def test_align_samples_by_id_with_some_missing_weights(self) -> None:
        from balance.stats_and_plots.impact_of_weights_on_outcome import (
            _align_samples_by_id,
            _validate_adjusted_samples,
        )

        sample = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": [1, 2, 3],
                    "x": [0.1, 0.2, 0.3],
                    "weight": [1.0, 1.0, 1.0],
                    "outcome": [1.0, 2.0, 3.0],
                }
            ),
            id_column="id",
            weight_column="weight",
            outcome_columns=("outcome",),
            standardize_types=False,
        )
        target = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": [4, 5, 6],
                    "x": [0.1, 0.2, 0.3],
                    "weight": [1.0, 1.0, 1.0],
                    "outcome": [1.0, 2.0, 3.0],
                }
            ),
            id_column="id",
            weight_column="weight",
            outcome_columns=("outcome",),
            standardize_types=False,
        )
        adjusted0 = sample.set_target(target).adjust(method="null")
        adjusted1 = sample.set_target(target).adjust(method="null")
        adjusted1.set_weights(pd.Series([np.nan, 2.0, 3.0], index=adjusted1.df.index))

        y0, y1 = _validate_adjusted_samples(adjusted0, adjusted1)
        y_aligned, w0, w1 = _align_samples_by_id(adjusted0, adjusted1, y0, y1)

        self.assertEqual(len(y_aligned), 2)
        self.assertEqual(len(w0), 2)
        self.assertEqual(len(w1), 2)
        np.testing.assert_array_equal(w1, [2.0, 3.0])

    def test_weighted_median_breakdown_point(self) -> None:
        """Test calculation of weighted median breakdown point.

        Tests the weighted median breakdown point calculation which measures
        the robustness of the weighted median. Tests with equal and unequal
        weights to verify correct breakdown point calculations.
        """
        import pandas as pd
        from balance.stats_and_plots.weights_stats import (
            weighted_median_breakdown_point,
        )

        self.assertEqual(weighted_median_breakdown_point(pd.Series((1, 1, 1, 1))), 0.5)
        self.assertEqual(weighted_median_breakdown_point(pd.Series((2, 2, 2, 2))), 0.5)
        self.assertEqual(
            weighted_median_breakdown_point(pd.Series((1, 1, 1, 10))), 0.25
        )
        self.assertEqual(
            weighted_median_breakdown_point(pd.Series((1, 1, 1, 1, 10))), 0.2
        )

    def test_weighted_median_breakdown_point_returns_np_float64(self) -> None:
        """Ensure weighted_median_breakdown_point consistently returns np.float64."""
        from balance.stats_and_plots.weights_stats import (
            weighted_median_breakdown_point,
        )

        result_regular = weighted_median_breakdown_point(pd.Series([1, 1, 1, 10]))
        result_majority = weighted_median_breakdown_point(pd.Series([60, 20, 20]))

        self.assertIsInstance(result_regular, np.float64)
        self.assertIsInstance(result_majority, np.float64)

    def test_design_effect_with_two_values(self) -> None:
        """Test design effect with two weight values.

        Tests the simplest non-trivial case with two different weights.
        """
        from balance.stats_and_plots.weights_stats import design_effect

        result = design_effect(pd.Series([1, 3]))
        # E[W^2] = ((1^2 + 3^2) / 2) = 5
        # E[W]^2 = ((1 + 3) / 2)^2 = 4
        # Deff = 5 / 4 = 1.25
        self.assertEqual(result, 1.25)

    def test_nonparametric_skew_with_two_elements(self) -> None:
        """Test nonparametric skew with two elements.

        Tests the simplest non-trivial case with two different weights.
        """
        from balance.stats_and_plots.weights_stats import nonparametric_skew

        # For [1, 3]: mean=2, median=2, so skew should be 0
        self.assertEqual(nonparametric_skew(pd.Series([1, 3])), 0.0)

        # For [1, 2]: mean=1.5, median=1.5, so skew should be 0
        self.assertEqual(nonparametric_skew(pd.Series([1, 2])), 0.0)

    def test_nonparametric_skew_with_left_skewed_distribution(self) -> None:
        """Test nonparametric skew with left-skewed (negative) distribution.

        Verifies that left-skewed distributions produce negative skew values.
        For left skew with positive weights, we need mean < median.
        """
        from balance.stats_and_plots.weights_stats import nonparametric_skew

        # Left-skewed: one small value, rest larger values
        # [1, 10, 10, 10] -> mean = 31/4 = 7.75, median = 10, skew = (7.75-10)/std < 0
        result = nonparametric_skew(pd.Series([1, 10, 10, 10]))
        self.assertLess(result, 0)

    def test_nonparametric_skew_with_large_positive_skew(self) -> None:
        """Test nonparametric skew with highly right-skewed distribution.

        Verifies calculation with extreme right skew.
        """
        from balance.stats_and_plots.weights_stats import nonparametric_skew

        # Extreme right skew: many small values, one very large
        result = nonparametric_skew(pd.Series([1, 1, 1, 1, 1, 100]))
        # Result should be positive for right-skewed distribution
        self.assertGreater(result, 0)

    def test_weighted_median_breakdown_point_with_two_weights(self) -> None:
        """Test breakdown point with two equal weights.

        With two equal weights [1,1], normalized is [0.5, 0.5].
        Cumsum of sorted: [0.5, 1.0]. Count <= 0.5 is 1, so 1/2 = 0.5.
        """
        from balance.stats_and_plots.weights_stats import (
            weighted_median_breakdown_point,
        )

        result = weighted_median_breakdown_point(pd.Series([1, 1]))
        self.assertEqual(result, 0.5)

    def test_weighted_median_breakdown_point_with_one_weight_above_50_percent(
        self,
    ) -> None:
        """Test breakdown point when one weight exceeds 50%.

        When single weight is > 50% of total, breakdown point is 1/n.
        """
        from balance.stats_and_plots.weights_stats import (
            weighted_median_breakdown_point,
        )

        # One weight has 60% of total
        result = weighted_median_breakdown_point(pd.Series([60, 20, 20]))
        # 60/(60+20+20) = 60/100 = 0.6 > 0.5, so need 1 observation = 1/3
        self.assertAlmostEqual(result, 1 / 3, places=10)

    def test_weighted_median_breakdown_point_with_all_zeros_except_one(self) -> None:
        """Test breakdown point when only one weight is non-zero.

        When only one weight is non-zero, it has 100% of weight.
        """
        from balance.stats_and_plots.weights_stats import (
            weighted_median_breakdown_point,
        )

        result = weighted_median_breakdown_point(pd.Series([0, 0, 0, 10]))
        # Single non-zero weight has 100% > 50%, need 1 obs out of 4
        self.assertEqual(result, 0.25)

    def test_weighted_median_breakdown_point_with_gradual_distribution(self) -> None:
        """Test breakdown point with gradually increasing weights.

        Verifies calculation with a more complex weight distribution.
        """
        from balance.stats_and_plots.weights_stats import (
            weighted_median_breakdown_point,
        )

        # Weights: [10, 8, 6, 4, 2], total = 30
        # Normalized: [1/3, 4/15, 1/5, 2/15, 1/15]
        # Sorted desc cumsum: [1/3≈0.33, 0.6, 0.8, 0.93, 1.0]
        # The first two rows reach 60% of the total weight, so 2/5 are needed.
        result = weighted_median_breakdown_point(pd.Series([10, 8, 6, 4, 2]))
        self.assertEqual(result, 0.4)


class TestBalance_weighted_stats(
    balance.testutil.BalanceTestCase,
):
    def test__prepare_weighted_stat_args(self) -> None:
        """Test preparation of arguments for weighted statistical functions.

        Tests the _prepare_weighted_stat_args function which standardizes
        input formats for weighted statistics, handles different data types,
        manages infinite values, and validates input consistency.
        """
        from balance.stats_and_plots.weighted_stats import _prepare_weighted_stat_args

        v, w = [-1, 0, 1, np.inf], [np.inf, 1, 2, 1.0]
        v2, w2 = _prepare_weighted_stat_args(v, w, False)
        # assert the new types:
        self.assertEqual(type(v2), pd.DataFrame)
        self.assertEqual(type(w2), pd.Series)

        v, w = pd.Series([-1, 0, 1, np.inf]), pd.Series([np.inf, 1, 2, 1.0])
        v2, w2 = _prepare_weighted_stat_args(v, w, False)
        # assert the new types:
        self.assertEqual(type(v2), pd.DataFrame)
        self.assertEqual(type(w2), pd.Series)
        # check the values are the same:
        self.assertEqual(v.to_list(), v2[0].to_list())
        self.assertEqual(w.to_list(), w2.to_list())
        # Do we have any inf or nan?
        self.assertTrue(any(np.isinf(v2[0])))
        self.assertTrue(any(np.isinf(w2)))
        self.assertTrue(not any(np.isnan(v2[0])))
        self.assertTrue(not any(np.isnan(w2)))

        # Checking how it works when inf_rm = True
        v2, w2 = _prepare_weighted_stat_args(v, w, True)
        # assert the new types:
        self.assertEqual(type(v2), pd.DataFrame)
        self.assertEqual(type(w2), pd.Series)
        # check the values are the NOT same (because the Inf was turned to nan):
        self.assertNotEqual(v.to_list(), v2[0].to_list())
        self.assertNotEqual(w.to_list(), w2.to_list())
        # Do we have any inf or nan?
        self.assertTrue(not any(np.isinf(v2[0])))
        self.assertTrue(not any(np.isinf(w2)))
        self.assertTrue(any(np.isnan(v2[0])))
        self.assertTrue(any(np.isnan(w2)))

        # Check that it catches wrong input types
        with self.assertRaises(TypeError):
            v, w = pd.Series([1, 2]), "wrong_type"  # type: ignore[assignment]
            v2, w2 = _prepare_weighted_stat_args(v, w)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            v, w = pd.Series([1, 2]), (1, 2)  # type: ignore[assignment]
            v2, w2 = _prepare_weighted_stat_args(v, w)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            v, w = (1, 2), pd.Series([1, 2])
            v2, w2 = _prepare_weighted_stat_args(v, w)
        with self.assertRaises(ValueError):
            v, w = pd.Series([1, 2, 3]), pd.Series([1, 2])
            v2, w2 = _prepare_weighted_stat_args(v, w)
        with self.assertRaises(TypeError):
            v, w = pd.Series(["a", "b"]), pd.Series([1, 2])
            v2, w2 = _prepare_weighted_stat_args(v, w)

        # check other input types for v and w
        # np.array
        v, w = np.array([-1, 0, 1, np.inf]), np.array([np.inf, 1, 2, 1.0])
        v2, w2 = _prepare_weighted_stat_args(v, w, False)
        # assert the new types:
        self.assertEqual(type(v2), pd.DataFrame)
        self.assertEqual(type(w2), pd.Series)
        # pd.DataFrame
        v, w = pd.DataFrame([-1, 0, 1, np.inf]), np.array([np.inf, 1, 2, 1.0])
        v2, w2 = _prepare_weighted_stat_args(v, w, False)
        # assert the new types:
        self.assertEqual(type(v2), pd.DataFrame)
        self.assertEqual(type(w2), pd.Series)
        # np.array (replacing np.matrix)
        v, w = (
            np.array([-1, 0, 1, np.inf]).reshape(-1, 1),
            np.array([np.inf, 1, 2, 1.0]),
        )
        v2, w2 = _prepare_weighted_stat_args(v, w, False)
        # assert the new types:
        self.assertEqual(type(v2), pd.DataFrame)
        self.assertEqual(type(w2), pd.Series)

        # Dealing with w=None
        v, w = pd.Series([-1, 0, 1, np.inf]), None
        v2, w2 = _prepare_weighted_stat_args(v, w, False)
        self.assertEqual(type(v2), pd.DataFrame)
        self.assertEqual(type(w2), pd.Series)
        self.assertEqual(w2, pd.Series([1.0, 1.0, 1.0, 1.0]))
        self.assertEqual(len(w2), 4)
        # Verify defaults:
        self.assertEqual(
            _prepare_weighted_stat_args(v, None, False)[0],
            _prepare_weighted_stat_args(v)[0],
        )

        with self.assertRaises(ValueError):
            v, w = pd.Series([-1, 0, 1, np.inf]), pd.Series([np.inf, 1, -2, 1.0])
            v2, w2 = _prepare_weighted_stat_args(v, w)

    def test_weighted_mean(self) -> None:
        """Test calculation of weighted mean for various input types.

        Tests weighted mean calculation with different input formats,
        handling of infinite values, None/NaN values, and validates
        proper weight application and index handling.
        """
        from balance.stats_and_plots.weighted_stats import weighted_mean

        # No weights
        self.assertEqual(weighted_mean(pd.Series([-1, 0, 1, 2])), pd.Series(0.5))
        self.assertEqual(weighted_mean(pd.Series([-1, None, 1, 2])), pd.Series(2 / 3))

        # No weights, with one inf value
        self.assertEqual(
            weighted_mean(pd.Series([-1, np.inf, 1, 2])),
            pd.Series(np.inf),
        )
        self.assertEqual(
            weighted_mean(pd.Series([-1, np.inf, 1, 2]), inf_rm=True),
            pd.Series(2 / 3),
        )

        # Inf value in weights
        self.assertTrue(
            all(
                np.isnan(
                    weighted_mean(
                        pd.Series([-1, 2, 1, 2]), w=pd.Series([1, np.inf, 1, 1])
                    )
                )
            )
        )
        self.assertEqual(
            weighted_mean(
                pd.Series([-1, 2, 1, 2]), w=pd.Series([1, np.inf, 1, 1]), inf_rm=True
            ),
            pd.Series(2 / 3),
        )

        # With weights
        self.assertEqual(
            weighted_mean(pd.Series([-1, 2, 1, 2]), w=pd.Series([1, 2, 3, 4])),
            pd.Series(1.4),
        )

        self.assertEqual(
            weighted_mean(pd.Series([-1, 2, 1, 2]), w=pd.Series([1, None, 1, 1])),
            pd.Series(2 / 3),
        )

        # Missing values and their weights are omitted from this column.
        self.assertEqual(
            weighted_mean(pd.Series([-1, None, 1, 2]), w=pd.Series([1, 0, 1, 1])),
            pd.Series(2 / 3),
        )
        self.assertEqual(
            weighted_mean(pd.Series([-1, np.nan, 1, 2]), w=pd.Series([1, 0, 1, 1])),
            pd.Series(2 / 3),
        )
        self.assertEqual(
            weighted_mean(pd.Series([-1, None, 1, 2]), w=pd.Series([1, 1, 1, 1])),
            pd.Series(2 / 3),
        )
        # An omitted observation is not an imputed zero.
        self.assertEqual(
            weighted_mean(pd.Series([-1, None, 1, 2]), w=pd.Series([1, 1, 1, 1])),
            weighted_mean(pd.Series([-1, 1, 2]), w=pd.Series([1, 1, 1])),
        )

        # pd.DataFrame v
        d = pd.DataFrame([(-1, 2, 1, 2), (1, 2, 3, 4)]).transpose()
        pd.testing.assert_series_equal(weighted_mean(d), pd.Series((1, 2.5)))
        pd.testing.assert_series_equal(
            weighted_mean(d, w=pd.Series((1, 2, 3, 4))),
            pd.Series((1.4, 3)),
        )

        # np.array v (replacing np.matrix)
        d = np.array([(-1, 2, 1, 2), (1, 2, 3, 4)]).transpose()
        pd.testing.assert_series_equal(weighted_mean(d), pd.Series((1, 2.5)))
        pd.testing.assert_series_equal(
            weighted_mean(d, w=pd.Series((1, 2, 3, 4))),
            pd.Series((1.4, 3)),
        )

        #  Test input validation
        with self.assertRaisesRegex(TypeError, "must be numeric"):
            weighted_mean(pd.Series(["a", "b"]))
        with self.assertRaisesRegex(TypeError, "must be numeric"):
            weighted_mean(pd.DataFrame({"a": [1, 2], "b": ["a", "b"]}))

        with self.assertRaisesRegex(ValueError, "must have same number of rows"):
            weighted_mean(pd.Series([1, 2]), pd.Series([1, 2, 3]))
        with self.assertRaisesRegex(ValueError, "must have same number of rows"):
            weighted_mean(pd.DataFrame({"a": [1, 2]}), pd.Series([1]))

        # Make sure that index is ignored
        self.assertEqual(
            weighted_mean(
                pd.Series([-1, 2, 1, 2], index=(0, 1, 2, 3)),
                w=pd.Series([1, 2, 3, 4], index=(5, 6, 7, 8)),
                inf_rm=True,
            ),
            pd.Series((-1 * 1 + 2 * 2 + 1 * 3 + 2 * 4) / (1 + 2 + 3 + 4)),
        )

        self.assertEqual(
            weighted_mean(
                pd.Series([-1, 2, 1, 2], index=(0, 1, 2, 3)),
                w=pd.Series([1, 2, 3, 4], index=(0, 6, 7, 8)),
                inf_rm=True,
            ),
            pd.Series((-1 * 1 + 2 * 2 + 1 * 3 + 2 * 4) / (1 + 2 + 3 + 4)),
        )

    def test_var_of_weighted_mean(self) -> None:
        """Test calculation of variance of weighted mean.

        Tests the variance calculation of weighted means with and without
        weights to verify correct statistical computations and R compatibility.
        """
        from balance.stats_and_plots.weighted_stats import var_of_weighted_mean

        # Test no weights assigned
        #  In R: sum((1:4 - mean(1:4))^2 / 4) / (4)
        #  [1] 0.3125
        self.assertEqual(
            var_of_weighted_mean(pd.Series((1, 2, 3, 4))), pd.Series(0.3125)
        )

        #  For a reproducible R example, see: https://gist.github.com/talgalili/b92cd8cdcbfc287e331a8f27db265c00
        self.assertEqual(
            var_of_weighted_mean(pd.Series((1, 2, 3, 4)), pd.Series((1, 2, 3, 4))),
            pd.Series(0.24),
        )

    def test_ci_of_weighted_mean(self) -> None:
        """Test calculation of confidence intervals for weighted means.

        Tests confidence interval calculations for weighted means with
        different confidence levels and validates proper interval bounds
        for various input data types.
        """
        from balance.stats_and_plots.weighted_stats import ci_of_weighted_mean

        self.assertEqual(
            ci_of_weighted_mean(pd.Series((1, 2, 3, 4)), round_ndigits=3).to_list(),
            [(1.404, 3.596)],
        )

        self.assertEqual(
            ci_of_weighted_mean(
                pd.Series((1, 2, 3, 4)), pd.Series((1, 2, 3, 4)), round_ndigits=3
            ).to_list(),
            [(2.04, 3.96)],
        )

        df = pd.DataFrame({"a": [1, 2, 3, 4], "b": [1, 1, 1, 1]})
        w = pd.Series((1, 2, 3, 4))
        self.assertEqual(
            ci_of_weighted_mean(df, w, conf_level=0.99, round_ndigits=3).to_dict(),
            {"a": (1.738, 4.262), "b": (1.0, 1.0)},
        )

    def test_weighted_var(self) -> None:
        """Test calculation of weighted variance.

        Tests weighted variance calculations with and without weights
        to verify correct statistical computations and R compatibility.
        """
        from balance.stats_and_plots.weighted_stats import weighted_var

        #  > var(c(1, 2, 3, 4))
        #  [1] 1.66667
        self.assertEqual(weighted_var(pd.Series((1, 2, 3, 4))), pd.Series(5 / 3))

        #  > SDMTools::wt.var(c(1, 2), c(1, 2))
        #  [1] 0.5
        self.assertEqual(
            weighted_var(pd.Series((1, 2)), pd.Series((1, 2))), pd.Series(0.5)
        )

    def test_weighted_sd(self) -> None:
        """Test calculation of weighted standard deviation.

        Tests weighted standard deviation calculations with various inputs
        and validates against manual calculations and R compatibility.
        """
        from balance.stats_and_plots.weighted_stats import weighted_sd

        #  > sd(c(1, 2, 3, 4))
        #  [1] 1.290994
        self.assertEqual(weighted_sd(pd.Series((1, 2, 3, 4))), pd.Series(1.290_994))

        #  > SDMTools::wt.sd(c(1, 2), c(1, 2))
        #  [1] 0.7071068
        self.assertEqual(
            weighted_sd(pd.Series((1, 2)), pd.Series((1, 2))),
            pd.Series(0.707_106_8),
        )

        x = [1, 2, 3, 4]
        x2 = pd.Series(x)
        manual_std = np.sqrt(np.sum((x2 - x2.mean()) ** 2) / (len(x) - 1))
        self.assertEqual(round(weighted_sd(x)[0], 5), round(manual_std, 5))

    def test_weighted_quantile(self) -> None:
        """Test calculation of weighted quantiles.

        Tests weighted quantile calculations with various input formats
        (pandas DataFrame, numpy matrix, numpy array) and validates
        against R's weighted quantile calculations.
        """
        from balance.stats_and_plots.weighted_stats import weighted_quantile

        self.assertEqual(
            weighted_quantile(np.arange(1, 100, 1), [0.5]).values,
            np.array(((50,),)),
        )

        # In R: reldist::wtd.quantile(c(1, 2, 3), q=c(0.5, 0.75), weight=c(1, 1, 2))
        self.assertEqual(
            weighted_quantile(np.array([1, 2, 3]), [0.5, 0.75]).values,
            np.array(((2,), (3,))),
        )

        self.assertEqual(
            weighted_quantile(np.array([1, 2, 3]), [0.5], np.array([1, 1, 2])).values,
            np.percentile([1, 2, 3, 3], 50),
        )

        # verify it indeed works with pd.DataFrame input
        # no weights
        self.assertEqual(
            weighted_quantile(
                pd.DataFrame([[1, 2, 3, 4], [1, 1, 1, 1]]).transpose(),
                [0.25, 0.5],
            ).values,
            np.array([[1.5, 1.0], [2.5, 1.0]]),
        )
        # with weights
        self.assertEqual(
            weighted_quantile(
                pd.DataFrame([[1, 2, 3, 4], [1, 1, 1, 1]]).transpose(),
                [0.25, 0.5],
                w=pd.Series([1, 1, 0, 0]),
            ).values,
            np.array([[1.0, 1.0], [1.5, 1.0]]),
        )
        self.assertEqual(
            weighted_quantile(
                pd.DataFrame([[1, 2, 3, 4], [1, 1, 1, 1]]).transpose(),
                [0.25, 0.5],
                w=pd.Series([1, 100, 1, 1]),
            ).values,
            np.array([[2.0, 1.0], [2.0, 1.0]]),
        )

        # verify it indeed works with np.array input (replacing np.matrix)
        # Note: np.matrix tests were removed due to NumPy deprecation warnings:
        # "the matrix subclass is not the recommended way to represent matrices"
        # no weights
        self.assertEqual(
            weighted_quantile(
                np.array([[1, 2, 3, 4], [1, 1, 1, 1]]).transpose(),
                [0.25, 0.5],
            ).values,
            np.array([[1.5, 1.0], [2.5, 1.0]]),
        )
        # with weights
        self.assertEqual(
            weighted_quantile(
                np.array([[1, 2, 3, 4], [1, 1, 1, 1]]).transpose(),
                [0.25, 0.5],
                w=pd.Series([1, 1, 0, 0]),
            ).values,
            np.array([[1.0, 1.0], [1.5, 1.0]]),
        )
        self.assertEqual(
            weighted_quantile(
                np.array([[1, 2, 3, 4], [1, 1, 1, 1]]).transpose(),
                [0.25, 0.5],
                w=pd.Series([1, 100, 1, 1]),
            ).values,
            np.array([[2.0, 1.0], [2.0, 1.0]]),
        )

    def test_descriptive_stats(self) -> None:
        """Test calculation of descriptive statistics with weights.

        Tests the descriptive_stats function with various statistics
        (mean, std, var_of_mean, std_mean, ci_of_mean) and validates
        consistency with individual weighted statistic functions.
        """
        from balance.stats_and_plots.weighted_stats import (
            descriptive_stats,
            weighted_mean,
            weighted_sd,
        )
        from statsmodels.stats.weightstats import DescrStatsW

        x = pd.Series([-1, 0, 1, 2])
        self.assertEqual(
            descriptive_stats(pd.DataFrame(x), stat="mean"),
            weighted_mean(x).to_frame().T,
        )
        self.assertEqual(
            descriptive_stats(pd.DataFrame(x), stat="std"), weighted_sd(x).to_frame().T
        )

        x = [1, 2, 3, 4]
        self.assertEqual(
            descriptive_stats(pd.DataFrame(x), stat="var_of_mean").to_dict(),
            {0: {0: 0.3125}},
        )

        # with weights
        x, w = pd.Series([-1, 2, 1, 2]), pd.Series([1, 2, 3, 4])
        self.assertEqual(
            descriptive_stats(pd.DataFrame(x), w, stat="mean"),
            weighted_mean(x, w).to_frame().T,
        )
        self.assertEqual(
            descriptive_stats(pd.DataFrame(x), w, stat="std"),
            weighted_sd(x, w).to_frame().T,
        )
        # show that with/without weights gives different results
        self.assertNotEqual(
            descriptive_stats(pd.DataFrame(x), stat="mean").iloc[0, 0],
            descriptive_stats(pd.DataFrame(x), w, stat="mean").iloc[0, 0],
        )
        self.assertNotEqual(
            descriptive_stats(pd.DataFrame(x), stat="std").iloc[0, 0],
            descriptive_stats(pd.DataFrame(x), w, stat="std").iloc[0, 0],
        )
        # shows that descriptive_stats can calculate std_mean and that it's smaller than std (as expected.)
        self.assertGreater(
            # std > std_mean
            descriptive_stats(pd.DataFrame(x), w, stat="std").iloc[0, 0],
            descriptive_stats(pd.DataFrame(x), w, stat="std_mean").iloc[0, 0],
        )

        x = [1, 2, 3, 4]
        x2 = pd.Series(x)
        tmp_sd = np.sqrt(np.sum((x2 - x2.mean()) ** 2) / (len(x) - 1))
        tmp_se = tmp_sd / np.sqrt(len(x))
        self.assertEqual(
            round(descriptive_stats(pd.DataFrame(x), stat="std_mean").iloc[0, 0], 5),
            round(tmp_se, 5),
        )

        # verify DescrStatsW can deal with None weights
        self.assertEqual(
            DescrStatsW([1, 2, 3], weights=[1, 1, 1]).mean,
            DescrStatsW([1, 2, 3], weights=None).mean,
        )
        self.assertEqual(
            DescrStatsW([1, 2, 3], weights=None).mean,
            2.0,
        )

        x, w = [1, 2, 3, 4], [1, 2, 3, 4]
        self.assertEqual(
            descriptive_stats(pd.DataFrame(x), w, stat="var_of_mean").to_dict(),
            {0: {0: 0.24}},
        )
        self.assertEqual(
            descriptive_stats(
                pd.DataFrame(x), w, stat="ci_of_mean", conf_level=0.99, round_ndigits=3
            ).to_dict(),
            {0: {0: (1.738, 4.262)}},
        )

        df = pd.DataFrame({"num": [1, 2, 3], "group": ["a", "b", "a"]})
        stats_num_only = descriptive_stats(df, stat="mean", formula="num")
        self.assertEqual(list(stats_num_only.columns), ["num"])
        self.assertEqual(stats_num_only.iloc[0, 0], np.mean([1, 2, 3]))

        stats_group_only = descriptive_stats(df, stat="mean", formula="group")
        self.assertNotIn("num", stats_group_only.columns)
        self.assertTrue(
            all(column.startswith("group") for column in stats_group_only.columns)
        )

        numeric_df = pd.DataFrame({"a": [1, 2, 3], "b": [3, 4, 5]})
        stats_single_col = descriptive_stats(numeric_df, stat="mean", formula="a")
        self.assertEqual(list(stats_single_col.columns), ["a"])
        self.assertEqual(stats_single_col.iloc[0, 0], np.mean([1, 2, 3]))

        stats_multi_formula = descriptive_stats(
            df, stat="mean", formula=["num", "group"]
        )
        self.assertIn("num", stats_multi_formula.columns)
        self.assertTrue(
            any(column.startswith("group") for column in stats_multi_formula.columns)
        )

        stats_complex = descriptive_stats(df, stat="mean", formula="num + group")
        self.assertTrue(
            all(
                column in stats_complex.columns
                for column in ("group[a]", "group[b]", "num")
            )
        )

        stats_interactions = descriptive_stats(
            df, stat="mean", formula="num + group + num:group"
        )
        self.assertTrue(
            all(
                column in stats_interactions.columns
                for column in ("num", "group[a]", "group[b]")
            )
        )
        self.assertTrue(
            all(column in stats_interactions.columns for column in ("num:group[T.b]",))
        )

        stats_default_formula = descriptive_stats(df, stat="mean")
        self.assertTrue(
            all(
                column in stats_default_formula.columns
                for column in ("group[a]", "group[b]", "num")
            )
        )

    def test_weighted_r2_example_snippet(self) -> None:
        """Assert the Example snippet from the docstring / diff summary."""
        from balance.stats_and_plots.weighted_stats import weighted_r2

        result = weighted_r2(
            pd.Series([1.0, 2.0, 3.0]),
            pd.Series([1.1, 1.9, 3.2]),
            w=pd.Series([1.0, 1.0, 2.0]),
        )
        # ~0.96 -- hand-computed: ybar_w = 2.25, SS_res = 0.10, SS_tot = 2.75,
        # R2 = 1 - 0.10 / 2.75 = 0.9636363636363636
        self.assertAlmostEqual(result, 0.9636363636363636, places=10)

        # The unweighted docstring example: ybar = 2.0, SS_res = 0.06, SS_tot = 2.0,
        # R2 = 1 - 0.06 / 2.0 = 0.97
        unweighted = weighted_r2(pd.Series([1.0, 2.0, 3.0]), pd.Series([1.1, 1.9, 3.2]))
        self.assertAlmostEqual(unweighted, 0.97, places=10)

    def test_weighted_r2_hand_computed_weighted_value(self) -> None:
        """Weighted R2 matches an independent hand-computed value."""
        from balance.stats_and_plots.weighted_stats import weighted_r2

        y_true = pd.Series([2.0, 4.0, 6.0, 8.0])
        y_pred = pd.Series([2.5, 3.5, 6.5, 7.5])
        w = pd.Series([1.0, 2.0, 3.0, 4.0])
        # ybar_w = (1*2 + 2*4 + 3*6 + 4*8) / 10 = 60 / 10 = 6.0
        # SS_res = 1*0.25 + 2*0.25 + 3*0.25 + 4*0.25 = 2.5
        # SS_tot = 1*16 + 2*4 + 3*0 + 4*4 = 16 + 8 + 0 + 16 = 40
        # R2 = 1 - 2.5 / 40 = 0.9375
        self.assertAlmostEqual(weighted_r2(y_true, y_pred, w=w), 0.9375, places=10)

    def test_weighted_r2_unweighted_matches_sklearn(self) -> None:
        """Unweighted (w=None) and uniform-weight calls equal sklearn.metrics.r2_score."""
        from balance.stats_and_plots.weighted_stats import weighted_r2
        from sklearn.metrics import r2_score

        y_true = [3.0, -0.5, 2.0, 7.0, 4.2]
        y_pred = [2.5, 0.0, 2.1, 7.8, 3.9]
        expected = r2_score(y_true, y_pred)

        self.assertAlmostEqual(
            weighted_r2(pd.Series(y_true), pd.Series(y_pred)), expected, places=12
        )
        # Uniform (non-1.0) weights must also reduce to the unweighted score.
        self.assertAlmostEqual(
            weighted_r2(pd.Series(y_true), pd.Series(y_pred), w=pd.Series([2.0] * 5)),
            expected,
            places=12,
        )

    def test_weighted_r2_weighted_matches_sklearn(self) -> None:
        """Weighted call equals sklearn.metrics.r2_score with sample_weight."""
        from balance.stats_and_plots.weighted_stats import weighted_r2
        from sklearn.metrics import r2_score

        y_true = [3.0, -0.5, 2.0, 7.0, 4.2]
        y_pred = [2.5, 0.0, 2.1, 7.8, 3.9]
        w = [1.0, 2.0, 3.0, 1.0, 2.0]
        self.assertAlmostEqual(
            weighted_r2(pd.Series(y_true), pd.Series(y_pred), w=pd.Series(w)),
            r2_score(y_true, y_pred, sample_weight=w),
            places=12,
        )

    def test_weighted_r2_perfect_prediction_is_one(self) -> None:
        """Perfect predictions give an R2 of exactly 1.0."""
        from balance.stats_and_plots.weighted_stats import weighted_r2

        y = pd.Series([1.0, 2.0, 3.0, 4.0])
        self.assertEqual(weighted_r2(y, y, w=pd.Series([1.0, 1.0, 2.0, 3.0])), 1.0)

    def test_weighted_r2_degenerate_ss_tot_zero(self) -> None:
        """Constant y_true (SS_tot == 0) matches sklearn: 1.0 if perfect else 0.0."""
        from balance.stats_and_plots.weighted_stats import weighted_r2

        # Perfect prediction of a constant target -> 1.0
        self.assertEqual(
            weighted_r2(pd.Series([5.0, 5.0, 5.0]), pd.Series([5.0, 5.0, 5.0])), 1.0
        )
        # Imperfect prediction of a constant target -> 0.0
        self.assertEqual(
            weighted_r2(pd.Series([5.0, 5.0, 5.0]), pd.Series([4.0, 5.0, 6.0])), 0.0
        )

    def test_weighted_r2_constant_fractional_target(self) -> None:
        from balance.stats_and_plots.weighted_stats import weighted_r2

        observed = [0.1, 0.1, 0.1]
        predicted = [0.2, 0.1, 0.1]
        for weights in (None, [0.1, 0.3, 0.7]):
            with self.subTest(weights=weights):
                self.assertEqual(weighted_r2(observed, predicted, w=weights), 0.0)

    def test_weighted_r2_constant_only_on_positive_weight_rows(self) -> None:
        from balance.stats_and_plots.weighted_stats import weighted_r2

        observed = [1e200, 0.1, 0.1, 0.1]
        weights = [0.0, 0.1, 0.3, 0.7]
        self.assertEqual(weighted_r2(observed, [-1e200, 0.1, 0.1, 0.1], w=weights), 1.0)
        self.assertEqual(weighted_r2(observed, [-1e200, 0.1, 0.2, 0.1], w=weights), 0.0)

    def test_weighted_r2_all_zero_weights_returns_nan(self) -> None:
        from balance.stats_and_plots.weighted_stats import weighted_r2

        with self.assertWarnsRegex(UserWarning, "All weights are zero"):
            self.assertTrue(np.isnan(weighted_r2([0.1, 0.1], [0.1, 0.1], w=[0, 0])))

    def test_weighted_r2_extreme_values_and_weights(self) -> None:
        from balance.stats_and_plots.weighted_stats import weighted_r2

        for outcome_scale, weight_scale in (
            (1e200, 1.0),
            (1e-200, 1.0),
            (1.0, 1e308),
            (1e-200, 1e200),
        ):
            with self.subTest(outcome_scale=outcome_scale, weight_scale=weight_scale):
                observed = [outcome_scale, 2 * outcome_scale, 3 * outcome_scale]
                predicted = [outcome_scale, 2 * outcome_scale, 2 * outcome_scale]
                self.assertAlmostEqual(
                    weighted_r2(observed, predicted, w=[weight_scale] * 3),
                    0.5,
                    places=14,
                )

    def test_weighted_r2_distinguishes_adjacent_targets(self) -> None:
        from balance.stats_and_plots.weighted_stats import weighted_r2

        lower, upper = 1.0, float(np.nextafter(1.0, 2.0))
        self.assertEqual(weighted_r2([lower, upper], [upper, lower]), -3.0)

    def test_weighted_r2_preserves_large_integer_targets_and_predictions(self) -> None:
        from balance.stats_and_plots.weighted_stats import weighted_r2

        lower = 2**53
        for observed, predicted in (
            ([lower, lower + 1], [lower + 1, lower]),
            (np.array([lower, lower + 1]), np.array([lower + 1, lower])),
            (
                pd.Series([2**63, 2**63 + 1, pd.NA], dtype="UInt64"),
                pd.Series([2**63 + 1, 2**63, pd.NA], dtype="UInt64"),
            ),
        ):
            with self.subTest(input_type=type(observed)):
                self.assertEqual(weighted_r2(observed, predicted), -3.0)

    def test_weighted_r2_drops_pandas_na_and_accepts_numeric_strings(self) -> None:
        from balance.stats_and_plots.weighted_stats import weighted_r2

        for observed, predicted, weights in (
            (
                ["1", pd.NA, "2", "10", "5"],
                ["1", "99", "1", "30", pd.NA],
                ["1", "1", "3", pd.NA, "1"],
            ),
            (
                pd.Series([1, pd.NA, 2, 10, 5], dtype="Int64"),
                pd.Series([1, 99, 1, 30, pd.NA], dtype="Float32"),
                pd.Series([1, 1, 3, pd.NA, 1], dtype="Float64"),
            ),
        ):
            with self.subTest(input_type=type(observed)):
                self.assertEqual(weighted_r2(observed, predicted, w=weights), -3.0)

    def test_weighted_r2_large_integers_skip_exact_arithmetic(self) -> None:
        from balance.stats_and_plots import weighted_stats

        # Floats round 2**60 + k to a multiple of 256, so the outcomes look
        # constant. Relative to 2**60 they are 0, 1, 2, 3 and each prediction
        # misses by 1, so R² = 1 - 4000 / 5000 = 0.2.
        observed = 2**60 + np.tile(np.arange(4), 1000)
        predicted = observed + np.tile([1, -1], 2000)
        with mock.patch.object(
            weighted_stats,
            "_exact_weighted_r2",
            side_effect=AssertionError("per-row exact arithmetic"),
            create=True,
        ):
            for name, convert in (
                ("array", np.asarray),
                ("list", lambda values: values.tolist()),
                ("Series", pd.Series),
            ):
                with self.subTest(input_type=name):
                    result = weighted_stats.weighted_r2(
                        convert(observed), convert(predicted)
                    )
                    self.assertAlmostEqual(result, 0.2, places=15)

    def test_weighted_r2_ignores_underflow_from_a_tiny_weight(self) -> None:
        from balance.stats_and_plots import weighted_stats

        # The first row's weighted terms underflow but are negligible, so the
        # score matches the remaining 1999 consecutive outcomes: each misses
        # by 0.5, and R² = 1 - 3 / (1999**2 - 1).
        observed = np.arange(1.0, 2001.0)
        predicted = observed + np.tile([0.5, -0.5], 1000)
        weights = np.ones(2000)
        weights[0] = 1e-310
        with mock.patch.object(
            weighted_stats,
            "_exact_weighted_r2",
            side_effect=AssertionError("per-row exact arithmetic"),
            create=True,
        ):
            result = weighted_stats.weighted_r2(observed, predicted, weights)
        self.assertAlmostEqual(result, 1 - 3 / (1999**2 - 1), places=15)

    def test_weighted_r2_large_predictions_skip_exact_arithmetic(self) -> None:
        from balance.stats_and_plots import weighted_stats

        # Predictions near 1e-10 dwarf outcomes near 1e-160. The sums of squares
        # are 5e-320 (total) and 4e-20 (residual), so R² = 1 - 8e299.
        observed = 1e-160 * np.arange(4.0)
        predicted = observed + 1e-10 * np.array([1.0, -1.0, 1.0, -1.0])
        with mock.patch.object(
            weighted_stats,
            "_exact_weighted_r2",
            side_effect=AssertionError("per-row exact arithmetic"),
            create=True,
        ):
            result = weighted_stats.weighted_r2(observed, predicted)
            unbounded = weighted_stats.weighted_r2(
                observed, np.array([1.0, -1.0, 1.0, -1.0])
            )
        self.assertAlmostEqual(result / -8e299, 1.0, places=10)
        self.assertEqual(unbounded, -math.inf)

    def test_weighted_r2_exact_when_scaled_sums_underflow(self) -> None:
        from balance.stats_and_plots.weighted_stats import weighted_r2

        # The far row has the smallest positive weight, 2**-1074, yet it
        # dominates both sums (about 4.9e76 each). The rows at 0 and 1 add
        # 0.5 to the total sum of squares, so R² is about 0.5 / 4.9e76.
        result = weighted_r2(
            [0.0, 1.0, 1e200], [0.0, 1.0, 0.0], w=[1.0, 1.0, 2.0**-1074]
        )
        expected = 0.5 / (2.0**-1074 * 1e200 * 1e200)
        self.assertAlmostEqual(result / expected, 1.0, places=12)

    def test_weighted_r2_drops_mutual_nas(self) -> None:
        """NaN / inf rows in any input are dropped before the computation."""
        from balance.stats_and_plots.weighted_stats import weighted_r2

        y_true = pd.Series([1.0, 2.0, 3.0])
        y_pred = pd.Series([1.1, 1.9, 3.2])
        w = pd.Series([1.0, 1.0, 2.0])
        expected = weighted_r2(y_true, y_pred, w=w)

        # Appending rows that are NaN / inf in one of the inputs must not change
        # the result once those rows are removed.
        y_true_ext = pd.Series([1.0, 2.0, 3.0, np.nan, 10.0])
        y_pred_ext = pd.Series([1.1, 1.9, 3.2, 5.0, np.inf])
        w_ext = pd.Series([1.0, 1.0, 2.0, 1.0, 1.0])
        self.assertAlmostEqual(
            weighted_r2(y_true_ext, y_pred_ext, w=w_ext), expected, places=12
        )

    def test_weighted_r2_all_rows_dropped_returns_nan(self) -> None:
        """If every row is NaN/inf in some input, R² is undefined -> NaN."""
        from balance.stats_and_plots.weighted_stats import weighted_r2

        # y_true all NaN -> rm_mutual_nas drops every row -> empty -> NaN
        # (not 1.0, which the SS_tot == 0 branch would otherwise return).
        result = weighted_r2(
            pd.Series([np.nan, np.nan]),
            pd.Series([1.0, 2.0]),
            w=pd.Series([1.0, 1.0]),
        )
        self.assertTrue(np.isnan(result))


class TestBalance_weighted_comparisons_stats(
    balance.testutil.BalanceTestCase,
):
    def test_r_indicator_matches_expected_formula(self) -> None:
        """r_indicator should follow Eq. 2.2.2 on concatenated propensities."""
        sample_p = np.array([0.1, 0.2, 0.3])
        target_p = np.array([0.2, 0.4])

        result = weighted_comparisons_stats.r_indicator(sample_p, target_p)
        combined = np.concatenate((sample_p, target_p))
        expected = np.float64(1 - 2 * np.sqrt(np.var(combined, ddof=1)))

        self.assertAlmostEqual(result, expected)
        self.assertIsInstance(result, np.float64)

    def test_r_indicator_blog_v0_20_0_example(self) -> None:
        """Mirrors the "r_indicator for representativeness" snippet from the
        v0.20.0 blog post (``website/blog/2026/04/26/balance-0-20-0.md``)."""
        sample_p = [0.2, 0.4, 0.6, 0.8]
        target_p = [0.3, 0.5, 0.7, 0.9]
        result = weighted_comparisons_stats.r_indicator(sample_p, target_p)
        self.assertEqual(round(float(result), 6), 0.510102)

    def test_r_indicator_constant_propensities(self) -> None:
        """r_indicator should be 1.0 when all propensities are identical."""
        result = weighted_comparisons_stats.r_indicator([0.5, 0.5], [0.5, 0.5])
        self.assertEqual(result, np.float64(1.0))

    def test_r_indicator_accepts_single_column_inputs(self) -> None:
        """r_indicator should accept single-column 2D inputs."""
        sample_p = np.array([[0.1], [0.2]])
        target_p = pd.DataFrame({"p": [0.3, 0.4]})

        result = weighted_comparisons_stats.r_indicator(sample_p, target_p)
        expected = np.float64(1 - 2 * np.sqrt(np.var([0.1, 0.2, 0.3, 0.4], ddof=1)))
        self.assertAlmostEqual(result, expected)

    def test_r_indicator_handles_extreme_but_valid_propensities(self) -> None:
        """r_indicator should remain stable for propensity values at 0 and 1."""
        sample_p = np.array([0.0, 0.0, 1.0])
        target_p = np.array([1.0, 1.0, 0.0])

        result = weighted_comparisons_stats.r_indicator(sample_p, target_p)
        combined = np.concatenate((sample_p, target_p))
        expected = np.float64(np.clip(1 - 2 * np.sqrt(np.var(combined, ddof=1)), 0, 1))

        self.assertAlmostEqual(result, expected)

    def test_r_indicator_clips_small_sample_boundary_case(self) -> None:
        """r_indicator should stay within [0, 1] for the n=2 boundary case."""
        result = weighted_comparisons_stats.r_indicator([0.0], [1.0])

        self.assertEqual(result, np.float64(0.0))

    def test_r_indicator_rejects_too_few_values(self) -> None:
        """r_indicator requires at least two combined propensity values."""
        with self.assertRaisesRegex(
            ValueError,
            "requires at least two propensity values",
        ):
            weighted_comparisons_stats.r_indicator([], [0.25])

    def test_r_indicator_rejects_non_finite_values(self) -> None:
        """r_indicator should reject NaN/Inf propensity values."""
        with self.assertRaisesRegex(ValueError, "all propensity values to be finite"):
            weighted_comparisons_stats.r_indicator([0.1, np.nan], [0.2])

        with self.assertRaisesRegex(ValueError, "all propensity values to be finite"):
            weighted_comparisons_stats.r_indicator([0.1], [np.inf, 0.2])

    def test_r_indicator_rejects_non_numeric_values(self) -> None:
        """r_indicator should reject values that cannot be converted to numeric."""
        with self.assertRaisesRegex(
            ValueError, "all sample_p propensity values to be numeric"
        ):
            weighted_comparisons_stats.r_indicator(["bad", 0.2], [0.3])

        with self.assertRaisesRegex(
            ValueError, "all target_p propensity values to be numeric"
        ):
            weighted_comparisons_stats.r_indicator([0.1, 0.2], ["bad"])

    def test_r_indicator_rejects_multi_column_inputs(self) -> None:
        """r_indicator should reject genuinely multi-dimensional inputs."""
        with self.assertRaisesRegex(
            ValueError,
            "sample_p to be one-dimensional or single-column",
        ):
            weighted_comparisons_stats.r_indicator(
                pd.DataFrame({"a": [0.1, 0.2], "b": [0.3, 0.4]}),
                [0.5, 0.6],
            )

        with self.assertRaisesRegex(
            ValueError,
            "target_p to be one-dimensional or single-column",
        ):
            weighted_comparisons_stats.r_indicator(
                [0.1, 0.2],
                np.array([[0.3, 0.4], [0.5, 0.6]]),
            )

        with self.assertRaisesRegex(
            ValueError,
            "target_p to be one-dimensional or single-column",
        ):
            weighted_comparisons_stats.r_indicator(
                [0.1, 0.2],
                np.array([[0.3, 0.4]]),
            )

    def test_r_indicator_rejects_values_outside_unit_interval(self) -> None:
        """r_indicator should reject invalid propensity values outside [0, 1]."""
        with self.assertRaisesRegex(ValueError, r"within the \[0, 1\] range"):
            weighted_comparisons_stats.r_indicator([-0.1, 0.2], [0.3])

        with self.assertRaisesRegex(ValueError, r"within the \[0, 1\] range"):
            weighted_comparisons_stats.r_indicator([0.1], [1.2, 0.8])

    def test_outcome_variance_ratio(self) -> None:
        """Test calculation of outcome variance ratios between datasets.

        Tests the outcome_variance_ratio function which compares variance
        ratios between sample and target datasets. Uses reproducible random
        data to verify that identical datasets produce variance ratio of 1.0.
        """
        from balance.stats_and_plots.weighted_comparisons_stats import (
            outcome_variance_ratio,
        )

        # Create reproducible test data
        np.random.seed(876324)
        test_data = pd.DataFrame(np.random.rand(1000, 11))
        test_data["id"] = range(0, test_data.shape[0])
        test_data = test_data.rename(
            columns={i: "abcdefghijk"[i] for i in range(0, 11)}
        )

        self.assertEqual(
            outcome_variance_ratio(test_data[["j", "k"]], test_data[["j", "k"]]),
            pd.Series([1.0, 1.0], index=["j", "k"]),
        )

    def test__weights_per_covars_names(self) -> None:
        """Test calculation of weights per covariate names.

        Tests the _weights_per_covars_names function which assigns weights
        to covariates based on their names, handling categorical variables
        with multiple levels appropriately.
        """
        from balance.stats_and_plots.weighted_comparisons_stats import (
            _weights_per_covars_names,
        )

        asmd_df = pd.DataFrame(
            {
                "age": 0.5,
                "education[T.high_school]": 1,
                "education[T. bachelor]": 1,
                "education[T. masters]": 1,
                "education[T. phd]": 1,
            },
            index=("self",),
        )

        outcome = _weights_per_covars_names(asmd_df.columns.values.tolist()).to_dict()
        # We expect a df with 2 columns: weight and main_covar_names.
        expected = {
            "weight": {
                "age": 1.0,
                "education[T.high_school]": 0.25,
                "education[T. bachelor]": 0.25,
                "education[T. masters]": 0.25,
                "education[T. phd]": 0.25,
            },
            "main_covar_names": {
                "age": "age",
                "education[T.high_school]": "education",
                "education[T. bachelor]": "education",
                "education[T. masters]": "education",
                "education[T. phd]": "education",
            },
        }

        self.assertEqual(outcome, expected)

    def test_asmd_uses_standard_deviation_instead_of_overflowing_variance(self) -> None:
        for scale in (1e200, 1e-200):
            sample = pd.DataFrame({"x": [0.0, 2 * scale]})
            target = pd.DataFrame({"x": [-scale, scale]})
            for std_type in ("target", "pooled"):
                with self.subTest(scale=scale, std_type=std_type):
                    result = weighted_comparisons_stats.asmd(
                        sample, target, std_type=std_type
                    )
                    self.assertAlmostEqual(result["x"], 1 / np.sqrt(2))

    def test_asmd_is_finite_when_subtracting_means_would_overflow(self) -> None:
        sample = pd.DataFrame({"x": [1e308, 1.5e308]})
        target = pd.DataFrame({"x": [-1e308, -1.5e308]})
        for std_type in ("sample", "target", "pooled"):
            with self.subTest(std_type=std_type):
                result = weighted_comparisons_stats.asmd(
                    sample, target, std_type=std_type
                )
                self.assertAlmostEqual(result["x"], 5 * np.sqrt(2))

    def test_asmd(self) -> None:
        """Test calculation of Absolute Standardized Mean Differences (ASMD).

        Tests the asmd function which calculates standardized mean differences
        between sample and target groups, handling various input validation,
        different standardization types, and categorical variables.
        """
        from balance.stats_and_plots.weighted_comparisons_stats import asmd

        with self.assertRaisesRegex(ValueError, "sample_df must be pd.DataFrame, is*"):
            # Using wild card since it will return:
            # "sample_df must be pd.DataFrame, is* <class 'pandas.core.series.Series'>"
            asmd(
                pd.Series((0, 1, 2, 3)),  # type: ignore[arg-type]
                pd.Series((0, 1, 2, 3)),  # type: ignore[arg-type]
                pd.Series((0, 1, 2, 3)),
                pd.Series((0, 1, 2, 3)),
            )

        with self.assertRaisesRegex(ValueError, "target_df must be pd.DataFrame, is*"):
            asmd(
                pd.DataFrame({"a": (0, 1, 2, 3)}),
                pd.Series((0, 1, 2, 3)),  # type: ignore[arg-type]
                pd.Series((0, 1, 2, 3)),
                pd.Series((0, 1, 2, 3)),
            )

        # If column names are different, it will only calculate asmd for
        # the overlapping columns. The rest will be np.nan.
        # The mean(asmd) will be calculated while treating the nan values as 0s.
        self.assertEqual(
            np.isnan(
                asmd(
                    pd.DataFrame({"a": (1, 2), "b": (-1, 12)}),
                    pd.DataFrame({"a": (3, 4), "c": (5, 6)}),
                )
            ).tolist(),
            [False, True, True, False],
        )

        with self.assertRaisesRegex(ValueError, "Unknown std_type"):
            asmd(
                pd.DataFrame({"a": (1, 2), "b": (-1, 12)}),
                pd.DataFrame({"a": (3, 4), "c": (5, 6)}),
                std_type=cast(Any, "magic variance type that doesn't exist"),
            )

        # TODO: (p2) add comparison to the following numbers
        # Benchmark for the numbers:
        # ---------------------------
        #  Test data from R cobalt package:
        #  cobalt::bal.tab(
        #    data.frame(a=c(1, 2, 3, 4), b=c(-1, 12, 0, 42)),
        #    treat=c(1, 1, 0, 0),
        #    weights=c(1, 2, 1, 2),
        #    s.d.denom='control',
        #    method='weighting'
        #  )
        # Output:
        # Balance Measures
        #      Type Diff.Adj
        # a Contin.  -2.8284
        # b Contin.  -0.6847

        # Effective sample sizes
        #            Control Treated
        # Unadjusted     2.      2.
        # Adjusted       1.8     1.8

        # show the default "target" calculation is working as expected
        a1 = pd.Series((1, 2))
        b1 = pd.Series((-1, 1))
        a2 = pd.Series((3, 4))
        b2 = pd.Series((-2, 2))
        w1 = pd.Series((1, 1))
        w2 = w1
        r = asmd(
            pd.DataFrame({"a": a1, "b": b1}),
            pd.DataFrame({"a": a2, "b": b2}),
            w1,
            w2,
        ).to_dict()
        exp_a = np.abs(a1.mean() - a2.mean()) / a2.std()
        exp_b = np.abs(b1.mean() - b2.mean()) / b2.std()
        self.assertEqual((r["a"], r["b"]), (exp_a, exp_b))
        # show that the default is weights equal 1.
        r_no_weights = asmd(
            pd.DataFrame({"a": a1, "b": b1}),
            pd.DataFrame({"a": a2, "b": b2}),
        ).to_dict()
        self.assertEqual(r, r_no_weights)
        # demonstrate that weights effect the outcome (use 0 weights.)
        a1 = pd.Series((1, 2, 100))
        b1 = pd.Series((-1, 1, 100))
        a2 = pd.Series((3, 4, 100))
        b2 = pd.Series((-2, 2, 100))
        w1 = pd.Series((1, 1, 0))
        w2 = w1
        r_with_0_3rd_weight = asmd(
            pd.DataFrame({"a": a1, "b": b1}),
            pd.DataFrame({"a": a2, "b": b2}),
            w1,
            w2,
        ).to_dict()
        self.assertEqual(r, r_with_0_3rd_weight)

        # Not passing weights is the same as weights of all 1s
        r = asmd(
            pd.DataFrame({"a": (1, 2), "b": (-1, 12)}),
            pd.DataFrame({"a": (3, 4), "b": (0, 42)}),
            pd.Series((1, 2)),
            pd.Series((1, 2)),
        )
        e_asmd = pd.Series(
            (2.828_427_1, 0.684_658_9, (2.828_427_1 + 0.684_658_9) / 2),
            index=("a", "b", "mean(asmd)"),
        )
        self.assertEqual(r, e_asmd)
        self.assertEqual(type(r), pd.Series)

        r = asmd(
            pd.DataFrame({"a": (1, 2), "b": (-1, 12)}),
            pd.DataFrame({"a": (3, 4), "b": (0, 42)}),
            pd.Series((1, 2)),
            pd.Series((1, 2)),
        )
        e_asmd = pd.Series(
            (2.828_427_1, 0.684_658_9, (2.828_427_1 + 0.684_658_9) / 2),
            index=("a", "b", "mean(asmd)"),
        )
        self.assertEqual(r, e_asmd)

        # Test different std_types
        args = (
            pd.DataFrame({"a": (1, 2), "b": (-1, 12)}),
            pd.DataFrame({"a": (3, 4), "b": (0, 42)}),
            pd.Series((1, 2)),
            pd.Series((1, 2)),
        )

        r = asmd(*args, std_type="target")
        self.assertEqual(r, e_asmd)

        # TODO: this should be called : test consistency of asmd
        r = asmd(*args, std_type="sample")
        e_asmd_sample = pd.Series(
            (
                2.828_427_124_746_189_4,
                2.211_975_059_096_379,
                (2.828_427_124_746_189_4 + 2.211_975_059_096_379) / 2,
            ),
            index=("a", "b", "mean(asmd)"),
        )
        self.assertEqual(r, e_asmd_sample)

        r = asmd(*args, std_type="pooled")
        e_asmd_pooled = pd.Series(
            (2.828_427_1, 0.924_959_4, (2.828_427_1 + 0.924_959_4) / 2),
            index=("a", "b", "mean(asmd)"),
        )
        self.assertEqual(r, e_asmd_pooled)

        #  Test with categoricals
        #  Categorical variable has missing value in one df
        r = asmd(
            pd.DataFrame({"c": ("x", "y", "x", "x"), "a": (5, 6, 7, 8)}),
            pd.DataFrame({"c": ("x", "y", "x", "z"), "a": (1, 2, 3, 4)}),
            pd.Series((1, 2, 3, 4)),
            pd.Series((1, 1, 1, 1)),
        )
        e_asmd = pd.Series(
            (
                3.485_685_011_586_675_3,
                0.519_615_242_270_663_2,
                0.099_999_999_999_999_98,
                np.nan,
                (
                    3.485_685_011_586_675_3
                    + 0.519_615_242_270_663_2 * (1 / 3)
                    + 0.099_999_999_999_999_98 * (1 / 3)
                )
                / (1 + 2 / 3),
            ),
            index=("a", "c[x]", "c[y]", "c[z]", "mean(asmd)"),
        )
        self.assertEqual(r, e_asmd)

        # Check that using aggregate_by_main_covar works
        a1 = pd.Series((1, 2))
        b1_A = pd.Series((1, 3))
        b1_B = pd.Series((-1, -3))
        a2 = pd.Series((3, 4))
        b2_A = pd.Series((2, 3))
        b2_B = pd.Series((-2, -3))
        w1 = pd.Series((1, 1))
        w2 = w1

        r1 = asmd(
            pd.DataFrame({"a": a1, "b[A]": b1_A, "b[B]": b1_B}),
            pd.DataFrame({"a": a2, "b[A]": b2_A, "b[B]": b2_B}),
            w1,
            w2,
        ).to_list()

        r2 = asmd(
            pd.DataFrame({"a": a1, "b[A]": b1_A, "b[B]": b1_B}),
            pd.DataFrame({"a": a2, "b[A]": b2_A, "b[B]": b2_B}),
            w1,
            w2,
            "target",
            True,
        ).to_list()

        self.assertEqual(np.round(r1, 5).tolist(), [2.82843, 0.70711, 0.70711, 1.76777])
        self.assertEqual(np.round(r2, 5).tolist(), [2.82843, 0.70711, 1.76777])

    def test__aggregate_statistic_by_main_covar(self) -> None:
        """Test aggregation of statistics values by main covariate.

        Tests the _aggregate_statistic_by_main_covar function which groups
        statistic values by their main covariate names (e.g., combining
        categorical levels) and calculates appropriate aggregations.
        """
        from balance.stats_and_plots.weighted_comparisons_stats import (
            _aggregate_statistic_by_main_covar,
        )

        # toy example
        asmd_series = pd.Series(
            {
                "age": 0.5,
                "education[T.high_school]": 1,
                "education[T. bachelor]": 2,
                "education[T. masters]": 3,
                "education[T. phd]": 4,
            }
        )

        outcome = _aggregate_statistic_by_main_covar(asmd_series).to_dict()
        expected = {"age": 0.5, "education": 2.5}

        self.assertEqual(outcome, expected)

    def test_asmd_improvement(self) -> None:
        """Test calculation of ASMD improvement ratios.

        Tests the asmd_improvement function which measures the improvement
        in balance between unadjusted and adjusted samples by comparing
        ASMD values before and after weighting adjustments.
        """
        from balance.stats_and_plots.weighted_comparisons_stats import asmd_improvement

        r = asmd_improvement(
            pd.DataFrame({"a": (5, 6, 7, 8)}),
            pd.DataFrame({"a": (5, 6, 7, 8)}),
            pd.DataFrame({"a": (1, 2, 3, 4)}),
            pd.Series((1, 1, 1, 1)),
            pd.Series((2, 2, 2, 2)),
            pd.Series((1, 1, 1, 1)),
        )
        self.assertEqual(r, 0)
        self.assertEqual(type(r), np.float64)

        r = asmd_improvement(
            pd.DataFrame({"a": (5, 6, 7, 8)}),
            pd.DataFrame({"a": (1, 2, 3, 4)}),
            pd.DataFrame({"a": (1, 2, 3, 4)}),
            pd.Series((1, 1, 1, 1)),
            pd.Series((1, 1, 1, 1)),
            pd.Series((1, 1, 1, 1)),
        )
        self.assertEqual(r, 1)
        self.assertEqual(type(r), np.float64)

        r = asmd_improvement(
            pd.DataFrame({"a": (3, 4)}),
            pd.DataFrame({"a": (2, 3)}),
            pd.DataFrame({"a": (1, 2)}),
            pd.Series((1, 1)),
            pd.Series((1, 1)),
            pd.Series((1, 1)),
        )
        self.assertEqual(r, 0.5)
        self.assertEqual(type(r), np.float64)


class TestBalance_general_stats(
    balance.testutil.BalanceTestCase,
):
    def test_relative_response_rates(self) -> None:
        """Test calculation of relative response rates across columns.

        Tests the relative_response_rates function which calculates response
        rates for each column in a dataset, handling missing values and
        comparing against target datasets when provided.
        """
        from balance.stats_and_plots.general_stats import relative_response_rates

        df = pd.DataFrame(
            {"o1": (7, 8, 9, 10), "o2": (7, 8, 9, np.nan), "id": (1, 2, 3, 4)}
        )

        self.assertEqual(
            relative_response_rates(df).to_dict(),
            {
                "o1": {"n": 4.0, "%": 100.0},
                "o2": {"n": 3.0, "%": 75.0},
                "id": {"n": 4.0, "%": 100.0},
            },
        )

        df_target = pd.concat([df, df])
        self.assertEqual(
            relative_response_rates(df, df_target).to_dict(),
            {
                "o1": {"n": 4.0, "%": 50.0},
                "o2": {"n": 3.0, "%": 50.0},
                "id": {"n": 4.0, "%": 50.0},
            },
        )

        # verify behavior when per_column is set to False
        self.assertEqual(
            relative_response_rates(df, df_target, per_column=False).round(3).to_dict(),
            {
                "o1": {"n": 4.0, "%": 66.667},
                "o2": {"n": 3.0, "%": 50.0},
                "id": {"n": 4.0, "%": 66.667},
            },
        )

        with self.assertRaisesRegex(
            ValueError, "df and df_target must have the exact same columns*"
        ):
            relative_response_rates(df, df_target.iloc[:, 0:1], per_column=True)

    def test_relative_response_rates_edge_cases(self) -> None:
        """Test relative_response_rates with edge cases like empty and all-NaN DataFrames.

        This consolidated test validates the function's behavior with edge cases that
        represent real-world scenarios where data might be completely missing or empty.
        """
        from balance.stats_and_plots.general_stats import relative_response_rates

        # Test case 1: Empty DataFrame
        df_empty = pd.DataFrame({"a": [], "b": []})
        result_empty = relative_response_rates(df_empty)

        self.assertEqual(result_empty.shape, (2, 2))
        self.assertEqual(result_empty.loc["n", "a"], 0.0)
        self.assertEqual(result_empty.loc["n", "b"], 0.0)
        # When dividing by 0, we get NaN
        self.assertTrue(pd.isna(result_empty.loc["%", "a"]))
        self.assertTrue(pd.isna(result_empty.loc["%", "b"]))

        # Test case 2: All NaN values
        df_all_nan = pd.DataFrame(
            {"a": [np.nan, np.nan, np.nan], "b": [np.nan, np.nan, np.nan]}
        )
        result_nan = relative_response_rates(df_all_nan)

        self.assertEqual(result_nan.loc["n", "a"], 0.0)
        self.assertEqual(result_nan.loc["n", "b"], 0.0)
        self.assertEqual(result_nan.loc["%", "a"], 0.0)
        self.assertEqual(result_nan.loc["%", "b"], 0.0)

    def test_relative_response_rates_validation_errors(self) -> None:
        """Test validation logic that protects against invalid inputs.

        This consolidated test ensures the function properly validates inputs
        and raises appropriate errors when constraints are violated, which is
        crucial for data integrity in statistical analysis.
        """
        from balance.stats_and_plots.general_stats import relative_response_rates

        # Test case 1: More non-null values in df than df_target
        df_more_values = pd.DataFrame({"a": [1, 2, 3, 4], "b": [5, 6, 7, 8]})
        df_target_fewer = pd.DataFrame(
            {"a": [1, 2, np.nan, np.nan], "b": [5, np.nan, np.nan, np.nan]}
        )

        with self.assertRaisesRegex(
            ValueError,
            "The number of \\(notnull\\) rows in df MUST be smaller or equal*",
        ):
            relative_response_rates(df_more_values, df_target_fewer, per_column=True)

        # Test case 2: Different columns between df and df_target
        df_abc = pd.DataFrame({"a": [1, 2], "b": [3, 4], "c": [5, 6]})
        df_target_ab = pd.DataFrame({"a": [1, 2], "b": [3, 4]})

        with self.assertRaisesRegex(
            ValueError, "df and df_target must have the exact same columns*"
        ):
            relative_response_rates(df_abc, df_target_ab, per_column=True)

        # Test case 3: per_column=False with no complete rows in target
        df_complete = pd.DataFrame({"a": [1], "b": [2]})
        # df_target has no complete rows (each row has at least one NaN)
        df_target_incomplete = pd.DataFrame({"a": [1, np.nan], "b": [np.nan, 2]})

        with self.assertRaisesRegex(
            ValueError,
            "The number of \\(notnull\\) rows in df MUST be smaller or equal*",
        ):
            relative_response_rates(df_complete, df_target_incomplete, per_column=False)

    def test_relative_response_rates_per_column_false_valid_case(self) -> None:
        """Test relative_response_rates with per_column=False and valid complete rows.

        Verifies correct calculation when comparing to total complete rows in target.
        """
        from balance.stats_and_plots.general_stats import relative_response_rates

        # df_target has 2 complete rows
        df_target = pd.DataFrame({"a": [1, 2, np.nan, 4], "b": [5, 6, 7, np.nan]})
        # df has 1 row with both values
        df = pd.DataFrame({"a": [1], "b": [5]})

        result = relative_response_rates(df, df_target, per_column=False)

        # df_target has 2 complete rows (first two)
        # df has 1 complete observation per column
        # So for column "a": 1/2 = 50%, for column "b": 1/2 = 50%
        self.assertEqual(result.loc["n", "a"], 1.0)
        self.assertEqual(result.loc["%", "a"], 50.0)
        self.assertEqual(result.loc["n", "b"], 1.0)
        self.assertEqual(result.loc["%", "b"], 50.0)


class TestKLDivergence(balance.testutil.BalanceTestCase):
    def test_discrete_normalization_and_value(self) -> None:
        from balance.stats_and_plots.weighted_comparisons_stats import (
            _kl_divergence_discrete,
        )

        p = np.array([2.0, 2.0])
        q = np.array([1.0, 3.0])
        expected = 0.5 * np.log(0.5 / 0.25) + 0.5 * np.log(0.5 / 0.75)

        self.assertAlmostEqual(_kl_divergence_discrete(p, q), expected, places=6)

    def test_discrete_kld_keeps_rare_positive_probabilities(self) -> None:
        categories = pd.DataFrame({"x": ["popular", "rare"]})
        sample_rare, target_rare = 1e-12, 1e-13
        expected = (
            math.log1p(target_rare)
            - math.log1p(sample_rare)
            + sample_rare / (1 + sample_rare) * math.log(sample_rare / target_rare)
        )
        result = weighted_comparisons_stats.kld(
            categories, categories, [1, sample_rare], [1, target_rare]
        )
        np.testing.assert_allclose(result.tolist(), [expected, expected], rtol=1e-12)

    def test_discrete_kld_smooths_sample_support_missing_from_target(self) -> None:
        sample = pd.DataFrame({"x": ["a"]})
        target = pd.DataFrame({"x": ["b"]})
        expected = math.log1p(1e-12) - math.log(1e-12)
        result = weighted_comparisons_stats.kld(sample, target)
        np.testing.assert_allclose(result.tolist(), [expected, expected], rtol=1e-15)

    def test_discrete_kld_is_invariant_to_large_weight_scaling(self) -> None:
        sample = pd.DataFrame({"x": ["a", "a", "b"]})
        target = pd.DataFrame({"x": ["a", "b"]})
        result = weighted_comparisons_stats.kld(
            sample, target, [1e308] * 3, [1e308] * 2
        )
        expected = weighted_comparisons_stats.kld(sample, target)
        pd.testing.assert_series_equal(result, expected)

    def test_discrete_kld_validates_weights_before_aggregation(self) -> None:
        sample = pd.DataFrame({"x": ["a", "a", "b"]})
        target = pd.DataFrame({"x": ["a", "b"]})
        for invalid_weight in (-1.0, np.nan, np.inf):
            with self.subTest(invalid_weight=invalid_weight):
                with self.assertRaisesRegex(ValueError, "finite and non-negative"):
                    weighted_comparisons_stats.kld(
                        sample, target, [invalid_weight, 2.0, 1.0]
                    )

    def test_discrete_invalid_inputs(self) -> None:
        from balance.stats_and_plots.weighted_comparisons_stats import (
            _kl_divergence_discrete,
        )

        cases = (
            ((np.array([[0.1, 0.9]]), np.array([0.5, 0.5])), "1D arrays"),
            ((np.array([]), np.array([])), "must not be empty"),
            ((np.array([0.5]), np.array([0.5, 0.5])), "same length"),
            (
                (np.array([-0.1, 1.1]), np.array([0.5, 0.5])),
                "must not contain negative",
            ),
            (
                (np.array([np.nan, 1.0]), np.array([0.5, 0.5])),
                "NaN or infinite",
            ),
            ((np.array([0.0, 0.0]), np.array([0.5, 0.5])), "must not sum to zero"),
        )

        for (p, q), msg in cases:
            with self.subTest(msg=msg):
                with self.assertRaisesRegex(ValueError, msg):
                    _kl_divergence_discrete(p, q)

    def test_continuous_invalid_inputs(self) -> None:
        from balance.stats_and_plots.weighted_comparisons_stats import (
            _kl_divergence_continuous_quad,
        )

        with self.assertRaisesRegex(ValueError, "p_samples must be a 1D array"):
            _kl_divergence_continuous_quad(np.array([[1.0, 2.0]]), np.array([1.0, 2.0]))

        with self.assertRaisesRegex(ValueError, "q_samples must not be empty"):
            _kl_divergence_continuous_quad(np.array([1.0, 2.0]), np.array([]))

        with self.assertRaisesRegex(
            ValueError, "p_samples must contain at least two samples"
        ):
            _kl_divergence_continuous_quad(np.array([1.0]), np.array([1.0, 2.0]))

        with self.assertRaisesRegex(ValueError, "weights must match"):
            _kl_divergence_continuous_quad(
                np.array([1.0, 2.0]),
                np.array([1.0, 2.0]),
                p_weights=np.array([1.0, 2.0, 3.0]),
            )

        with self.assertRaisesRegex(ValueError, "weights must sum to a positive value"):
            _kl_divergence_continuous_quad(
                np.array([1.0, 2.0]),
                np.array([1.0, 2.0]),
                p_weights=np.array([0.0, 0.0]),
            )

        with self.assertRaisesRegex(ValueError, "weights must be non-negative"):
            _kl_divergence_continuous_quad(
                np.array([1.0, 2.0]),
                np.array([1.0, 2.0]),
                q_weights=np.array([-1.0, 2.0]),
            )

    def test_continuous_matches_identical_distribution(self) -> None:
        from balance.stats_and_plots.weighted_comparisons_stats import (
            _kl_divergence_continuous_quad,
        )

        x = np.linspace(-1, 1, 20)
        weights = np.linspace(1, 2, 20)

        kld = _kl_divergence_continuous_quad(
            x,
            x,
            p_weights=weights,
            q_weights=weights,
        )

        self.assertLess(kld, 1e-6)

    def test_kld_requires_positive_weight_mass(self) -> None:
        from balance.stats_and_plots import weighted_comparisons_stats

        df = pd.DataFrame({"cat": ["a", "a", "b"]})
        zero_weights = np.zeros(df.shape[0])

        with self.assertRaisesRegex(ValueError, "must sum to a positive value"):
            weighted_comparisons_stats.kld(df, df, zero_weights, zero_weights)

    def test_kld_with_categorical_data_basic(self) -> None:
        """Test KLD calculation with basic categorical data.

        This test verifies KLD calculation with known expected values
        for categorical distributions.
        """
        import math

        from balance.stats_and_plots import weighted_comparisons_stats

        # Create test case with known distribution
        # P(A)=0.5, P(B)=0.25, P(C)=0.25 in sample
        # P(A)=0.25, P(B)=0.5, P(C)=0.25 in target
        sample_df = pd.DataFrame(
            {
                "category": ["A", "A", "B", "C"],
            }
        )
        target_df = pd.DataFrame(
            {
                "category": ["A", "B", "B", "C"],
            }
        )

        kld_result = weighted_comparisons_stats.kld(sample_df, target_df)

        # Verify result structure
        self.assertIn("category", kld_result.index)
        self.assertIn("mean(kld)", kld_result.index)

        # Calculate expected KLD manually
        # KLD = 0.5 * log(0.5/0.25) + 0.25 * log(0.25/0.5) + 0.25 * log(0.25/0.25)
        #     = 0.5 * log(2) + 0.25 * log(0.5) + 0.25 * 0
        #     = 0.5 * 0.693 + 0.25 * (-0.693) + 0
        #     ≈ 0.173
        expected_kld = 0.5 * math.log(2) + 0.25 * math.log(0.5)

        # Verify KLD is positive and reasonably close to expected
        self.assertGreater(kld_result["category"], 0)
        # Allow some tolerance for numerical computation
        self.assertAlmostEqual(kld_result["category"], abs(expected_kld), places=2)

    def test_kld_warns_on_column_mismatch(self) -> None:
        from balance.stats_and_plots import weighted_comparisons_stats

        sample_df = pd.DataFrame({"category": ["A", "B", "C"]})
        target_df = pd.DataFrame({"group": ["A", "B", "C"]})

        with self.assertLogs(
            weighted_comparisons_stats.logger, level="WARNING"
        ) as logs:
            weighted_comparisons_stats.kld(sample_df, target_df)

        self.assertTrue(
            any("must have the same column names" in message for message in logs.output)
        )

    def test_kld_with_numeric_continuous_data(self) -> None:
        """Test KLD calculation with continuous numeric data.

        Tests that continuous distributions are properly handled using
        kernel density estimation and numerical integration.
        """
        from balance.stats_and_plots import weighted_comparisons_stats

        np.random.seed(42)
        sample_df = pd.DataFrame(
            {
                "age": np.random.normal(30, 5, 50),
                "income": np.random.normal(50000, 10000, 50),
            }
        )
        target_df = pd.DataFrame(
            {
                "age": np.random.normal(35, 5, 50),
                "income": np.random.normal(55000, 10000, 50),
            }
        )

        kld_result = weighted_comparisons_stats.kld(sample_df, target_df)

        # Verify result structure
        self.assertIn("age", kld_result.index)
        self.assertIn("income", kld_result.index)
        self.assertIn("mean(kld)", kld_result.index)

        # Verify all values are non-negative
        self.assertTrue(all(kld_result >= 0))

        # Different distributions should have positive KLD
        self.assertGreater(kld_result["age"], 0)
        self.assertGreater(kld_result["income"], 0)

    def test_kld_with_various_data_types(self) -> None:
        """Test KLD calculation with various data types using parameterized approach.

        Tests multiple data type scenarios with meaningful assertions about
        KLD calculation correctness.
        """
        from balance.stats_and_plots import weighted_comparisons_stats

        # Test cases with different data types
        test_cases = [
            {
                "name": "binary_columns",
                "sample_data": {"binary": [0, 0, 1, 1]},
                "target_data": {"binary": [0, 1, 1, 1]},
                "expected_behavior": "positive_kld",  # Different distributions
            },
            {
                "name": "boolean_columns",
                "sample_data": {"is_active": [True, True, False, False]},
                "target_data": {"is_active": [True, False, False, False]},
                "expected_behavior": "positive_kld",  # Different distributions
            },
            {
                "name": "object_dtype_categorical",
                "sample_data": {
                    "country": pd.Series(["US", "UK", "DE", "FR"], dtype=object)
                },
                "target_data": {
                    "country": pd.Series(["US", "US", "UK", "FR"], dtype=object)
                },
                "expected_behavior": "positive_kld",  # Different distributions
            },
            {
                "name": "pandas_categorical",
                "sample_data": {"size": pd.Categorical(["S", "M", "L", "M"])},
                "target_data": {"size": pd.Categorical(["S", "S", "M", "L"])},
                "expected_behavior": "positive_kld",  # Different distributions
            },
            {
                "name": "identical_distributions",
                "sample_data": {"value": [1, 1, 2, 2]},
                "target_data": {"value": [1, 1, 2, 2]},
                "expected_behavior": "zero_kld",  # Identical distributions
            },
        ]

        for test_case in test_cases:
            with self.subTest(test_case=test_case["name"]):
                sample_df = pd.DataFrame(test_case["sample_data"])
                target_df = pd.DataFrame(test_case["target_data"])

                kld_result = weighted_comparisons_stats.kld(sample_df, target_df)

                # Verify structure
                sample_data = test_case["sample_data"]
                assert isinstance(sample_data, dict)  # Type narrowing for mypy
                col_name = list(sample_data.keys())[0]
                # For pandas categorical, the column name might be encoded differently
                if test_case["name"] == "pandas_categorical":
                    self.assertTrue(any("size" in str(idx) for idx in kld_result.index))
                else:
                    self.assertIn(col_name, kld_result.index)
                self.assertIn("mean(kld)", kld_result.index)

                # Verify expected behavior
                if test_case["expected_behavior"] == "zero_kld":
                    # For identical distributions, KLD should be very close to zero
                    kld_value = kld_result.get(col_name, kld_result.iloc[0])
                    self.assertLess(
                        kld_value,
                        1e-5,
                        f"KLD should be near zero for identical distributions in {test_case['name']}",
                    )
                elif test_case["expected_behavior"] == "positive_kld":
                    # For different distributions, KLD should be positive
                    kld_value = kld_result.get(col_name, kld_result.iloc[0])
                    self.assertGreater(
                        kld_value,
                        0,
                        f"KLD should be positive for different distributions in {test_case['name']}",
                    )

    def test_kld_with_weights(self) -> None:
        """Test KLD calculation with weighted samples.

        Verifies that sample and target weights are properly incorporated
        into the KLD calculation and produce predictable effects.
        """
        from balance.stats_and_plots import weighted_comparisons_stats

        sample_df = pd.DataFrame(
            {
                "category": ["A", "A", "B", "C"],
            }
        )
        target_df = pd.DataFrame(
            {
                "category": ["A", "B", "B", "C"],
            }
        )

        # Test 1: Weights that make distributions more similar
        # Weight A more heavily in sample to match target's A proportion
        sample_weights_similar = np.array([0.5, 0.5, 2.0, 2.0])  # Makes P(A)≈0.2
        target_weights_uniform = np.array([1.0, 1.0, 1.0, 1.0])

        # Test 2: Weights that make distributions more different
        sample_weights_different = np.array([2.0, 2.0, 0.5, 0.5])  # Makes P(A)≈0.67

        kld_similar = weighted_comparisons_stats.kld(
            sample_df, target_df, sample_weights_similar, target_weights_uniform
        )
        kld_different = weighted_comparisons_stats.kld(
            sample_df, target_df, sample_weights_different, target_weights_uniform
        )
        kld_unweighted = weighted_comparisons_stats.kld(sample_df, target_df)

        # Weights that make distributions more similar should reduce KLD
        self.assertLess(kld_similar["category"], kld_unweighted["category"])

        # Weights that make distributions more different should increase KLD
        self.assertGreater(kld_different["category"], kld_unweighted["category"])

        # The different-weighted KLD should be larger than similar-weighted
        self.assertGreater(kld_different["category"], kld_similar["category"])

    def test_kld_with_aggregate_by_main_covar(self) -> None:
        """Test KLD calculation with aggregate_by_main_covar option.

        Tests that categorical variables with multiple levels are properly
        aggregated into a single KLD value per covariate.
        """
        from balance.stats_and_plots import weighted_comparisons_stats

        sample_df = pd.DataFrame(
            {
                "age": [25, 30, 35, 40],
                "education[T.high_school]": [1, 0, 0, 0],
                "education[T.bachelor]": [0, 1, 0, 0],
                "education[T.masters]": [0, 0, 1, 1],
            }
        )
        target_df = pd.DataFrame(
            {
                "age": [28, 32, 36, 42],
                "education[T.high_school]": [0, 1, 0, 0],
                "education[T.bachelor]": [1, 0, 0, 0],
                "education[T.masters]": [0, 0, 1, 1],
            }
        )

        kld_aggregated = weighted_comparisons_stats.kld(
            sample_df, target_df, aggregate_by_main_covar=True
        )

        # Should have aggregated education levels
        self.assertIn("age", kld_aggregated.index)
        self.assertIn("education", kld_aggregated.index)
        self.assertIn("mean(kld)", kld_aggregated.index)

        # Should NOT have individual education levels
        self.assertNotIn("education[T.high_school]", kld_aggregated.index)
        self.assertNotIn("education[T.bachelor]", kld_aggregated.index)
        self.assertNotIn("education[T.masters]", kld_aggregated.index)

    def test_emd_with_aggregate_by_main_covar(self) -> None:
        sample_df = pd.DataFrame(
            {
                "age": [25, 30, 35, 40],
                "education[T.high_school]": [1, 0, 0, 0],
                "education[T.bachelor]": [0, 1, 0, 0],
                "education[T.masters]": [0, 0, 1, 1],
            }
        )
        target_df = pd.DataFrame(
            {
                "age": [28, 32, 36, 42],
                "education[T.high_school]": [0, 1, 0, 0],
                "education[T.bachelor]": [1, 0, 0, 0],
                "education[T.masters]": [0, 0, 1, 1],
            }
        )

        emd_aggregated = weighted_comparisons_stats.emd(
            sample_df, target_df, aggregate_by_main_covar=True
        )

        self.assertIn("age", emd_aggregated.index)
        self.assertIn("education", emd_aggregated.index)
        self.assertIn("mean(emd)", emd_aggregated.index)
        self.assertNotIn("education[T.high_school]", emd_aggregated.index)
        self.assertNotIn("education[T.bachelor]", emd_aggregated.index)
        self.assertNotIn("education[T.masters]", emd_aggregated.index)

    def test_cvmd_with_aggregate_by_main_covar(self) -> None:
        sample_df = pd.DataFrame(
            {
                "age": [25, 30, 35, 40],
                "education[T.high_school]": [1, 0, 0, 0],
                "education[T.bachelor]": [0, 1, 0, 0],
                "education[T.masters]": [0, 0, 1, 1],
            }
        )
        target_df = pd.DataFrame(
            {
                "age": [28, 32, 36, 42],
                "education[T.high_school]": [0, 1, 0, 0],
                "education[T.bachelor]": [1, 0, 0, 0],
                "education[T.masters]": [0, 0, 1, 1],
            }
        )

        cvmd_aggregated = weighted_comparisons_stats.cvmd(
            sample_df, target_df, aggregate_by_main_covar=True
        )

        self.assertIn("age", cvmd_aggregated.index)
        self.assertIn("education", cvmd_aggregated.index)
        self.assertIn("mean(cvmd)", cvmd_aggregated.index)
        self.assertNotIn("education[T.high_school]", cvmd_aggregated.index)
        self.assertNotIn("education[T.bachelor]", cvmd_aggregated.index)
        self.assertNotIn("education[T.masters]", cvmd_aggregated.index)

    def test_ks_with_aggregate_by_main_covar(self) -> None:
        sample_df = pd.DataFrame(
            {
                "age": [25, 30, 35, 40],
                "education[T.high_school]": [1, 0, 0, 0],
                "education[T.bachelor]": [0, 1, 0, 0],
                "education[T.masters]": [0, 0, 1, 1],
            }
        )
        target_df = pd.DataFrame(
            {
                "age": [28, 32, 36, 42],
                "education[T.high_school]": [0, 1, 0, 0],
                "education[T.bachelor]": [1, 0, 0, 0],
                "education[T.masters]": [0, 0, 1, 1],
            }
        )

        ks_aggregated = weighted_comparisons_stats.ks(
            sample_df, target_df, aggregate_by_main_covar=True
        )

        self.assertIn("age", ks_aggregated.index)
        self.assertIn("education", ks_aggregated.index)
        self.assertIn("mean(ks)", ks_aggregated.index)
        self.assertNotIn("education[T.high_school]", ks_aggregated.index)
        self.assertNotIn("education[T.bachelor]", ks_aggregated.index)
        self.assertNotIn("education[T.masters]", ks_aggregated.index)

    def test_kld_validation_errors(self) -> None:
        """Test KLD function raises appropriate errors for invalid inputs.

        Verifies that kld properly validates input DataFrame types and
        raises descriptive errors for invalid arguments.
        """
        from typing import Any

        from balance.stats_and_plots import weighted_comparisons_stats

        valid_df = pd.DataFrame({"a": [1, 2, 3]})
        invalid_series: Any = pd.Series(
            [1, 2, 3]
        )  # Use Any to allow testing invalid types

        # Test invalid sample_df type
        with self.assertRaisesRegex(ValueError, "sample_df must be pd.DataFrame"):
            weighted_comparisons_stats.kld(
                invalid_series,
                valid_df,
            )

        # Test invalid target_df type
        with self.assertRaisesRegex(ValueError, "target_df must be pd.DataFrame"):
            weighted_comparisons_stats.kld(
                valid_df,
                invalid_series,
            )

    def test_kld_with_na_indicator_columns(self) -> None:
        """Test KLD handling of NA indicator columns.

        Verifies that columns starting with '_is_na_' are properly excluded
        from the KLD calculation as specified in the function documentation.
        """
        from balance.stats_and_plots import weighted_comparisons_stats

        sample_df = pd.DataFrame(
            {
                "value": [1, 2, 3, 4],
                "_is_na_value": [0, 0, 1, 0],
            }
        )
        target_df = pd.DataFrame(
            {
                "value": [2, 3, 4, 5],
                "_is_na_value": [0, 1, 0, 0],
            }
        )

        kld_result = weighted_comparisons_stats.kld(sample_df, target_df)

        # _is_na_ columns should be excluded
        self.assertNotIn("_is_na_value", kld_result.index)
        self.assertIn("value", kld_result.index)
        self.assertIn("mean(kld)", kld_result.index)

    def test_kld_identical_distributions(self) -> None:
        """Test KLD with identical sample and target distributions.

        When distributions are identical, KLD should be zero or very close
        to zero for all columns.
        """
        from balance.stats_and_plots import weighted_comparisons_stats

        df = pd.DataFrame(
            {
                "category": ["A", "A", "B", "C"],
                "numeric": [1.0, 2.0, 3.0, 4.0],
            }
        )

        kld_result = weighted_comparisons_stats.kld(df, df)

        # All KLD values should be very close to zero
        for col in ["category", "numeric"]:
            self.assertLess(kld_result[col], 1e-5)

        # Mean should also be close to zero
        self.assertLess(kld_result["mean(kld)"], 1e-5)

    def test_kld_with_known_values(self) -> None:
        """Test KLD calculation against manually calculated expected values.

        Uses simple distributions where KLD can be calculated by hand
        to verify the implementation correctness.
        """
        import math

        from balance.stats_and_plots import weighted_comparisons_stats

        # Test case 1: Binary distribution with known KLD
        # P = [0.75, 0.25], Q = [0.5, 0.5]
        # KLD = 0.75*log(0.75/0.5) + 0.25*log(0.25/0.5) = 0.75*log(1.5) + 0.25*log(0.5)
        sample_df = pd.DataFrame({"binary": [0, 0, 0, 1]})  # 75% 0s, 25% 1s
        target_df = pd.DataFrame({"binary": [0, 0, 1, 1]})  # 50% 0s, 50% 1s

        kld_result = weighted_comparisons_stats.kld(sample_df, target_df)

        expected_kld = 0.75 * math.log(0.75 / 0.5) + 0.25 * math.log(0.25 / 0.5)
        self.assertAlmostEqual(kld_result["binary"], expected_kld, places=3)

        # Test case 2: Three category distribution
        # P = [0.5, 0.25, 0.25], Q = [0.33, 0.33, 0.34]
        sample_df2 = pd.DataFrame({"cat": ["A", "A", "B", "C"]})
        target_df2 = pd.DataFrame({"cat": ["A", "B", "C", "C"]})  # Close to uniform

        kld_result2 = weighted_comparisons_stats.kld(sample_df2, target_df2)

        # KLD should be positive for different distributions
        self.assertGreater(kld_result2["cat"], 0)
        # For this specific case, KLD should be relatively small (< 0.5) since distributions are not too different
        self.assertLess(kld_result2["cat"], 0.5)

    def test_kld_with_single_category_column(self) -> None:
        """Test KLD with categorical column having single unique value.

        Edge case where a categorical variable has only one level should
        still be processed without errors.
        """
        from balance.stats_and_plots import weighted_comparisons_stats

        sample_df = pd.DataFrame(
            {
                "constant": ["A", "A", "A", "A"],
            }
        )
        target_df = pd.DataFrame(
            {
                "constant": ["A", "A", "A", "A"],
            }
        )

        kld_result = weighted_comparisons_stats.kld(sample_df, target_df)

        # Should produce result without error
        self.assertIn("constant", kld_result.index)
        self.assertIn("mean(kld)", kld_result.index)

        # Identical single-category should have zero KLD
        self.assertAlmostEqual(kld_result["constant"], 0.0, places=5)

    def test_emd_identical_distributions(self) -> None:
        df = pd.DataFrame(
            {
                "category": ["A", "A", "B", "C"],
                "numeric": [1.0, 2.0, 3.0, 4.0],
            }
        )

        emd_result = weighted_comparisons_stats.emd(df, df)

        self.assertAlmostEqual(emd_result["category"], 0.0, places=6)
        self.assertAlmostEqual(emd_result["numeric"], 0.0, places=6)
        self.assertAlmostEqual(emd_result["mean(emd)"], 0.0, places=6)

    def test_emd_weighted_categorical(self) -> None:
        sample_df = pd.DataFrame({"binary": [0, 0, 1, 1]})
        target_df = pd.DataFrame({"binary": [0, 1, 1, 1]})

        sample_weights = np.array([1.0, 1.0, 2.0, 2.0])
        target_weights = np.array([1.0, 1.0, 1.0, 1.0])

        emd_unweighted = weighted_comparisons_stats.emd(sample_df, target_df)
        emd_weighted = weighted_comparisons_stats.emd(
            sample_df, target_df, sample_weights, target_weights
        )

        self.assertAlmostEqual(emd_unweighted["binary"], 0.25, places=6)
        self.assertAlmostEqual(emd_weighted["binary"], 1 / 12, places=6)

    def test_emd_numeric_matches_wasserstein_example(self) -> None:
        """EMD equals the 1D Wasserstein distance (L1 distance between CDFs)."""
        # See: https://en.wikipedia.org/wiki/Wasserstein_metric
        # Two point-masses at 0 and 1 have |F-G|=1 on [0, 1], so EMD=1.
        sample_df = pd.DataFrame({"x": [0.0, 0.0]})
        target_df = pd.DataFrame({"x": [1.0, 1.0]})

        emd_result = weighted_comparisons_stats.emd(sample_df, target_df)

        self.assertAlmostEqual(emd_result["x"], 1.0, places=6)

    def test_emd_numeric_preserves_distances_when_one_sample_looks_binary(self) -> None:
        sample = pd.DataFrame({"x": [0.0, 8.0]})
        target = pd.DataFrame({"x": [0.0, 100.0]})
        result = weighted_comparisons_stats.emd(sample, target, sample_weights=[1, 0])

        self.assertAlmostEqual(result["x"], 50.0)

    def test_emd_numeric_preserves_large_integer_spacing(self) -> None:
        sample = pd.DataFrame({"x": pd.Series([2**53], dtype="Int64")})
        target = pd.DataFrame({"x": pd.Series([2**53 + 1], dtype="Int64")})

        self.assertEqual(weighted_comparisons_stats.emd(sample, target)["x"], 1.0)

    def test_emd_preserves_small_differences_in_normalized_weight_mass(self) -> None:
        frame = pd.DataFrame({"x": [0.0, float(2**80)]})
        for weights, reference, expected in (
            ([1.0, 1.0 + 2.0**-52], [1.0, 1.0], float(2**26)),
            (
                pd.Series([2**53, 2**53 + 1], dtype="Int64"),
                [2**53, 2**53],
                float(2**25),
            ),
        ):
            with self.subTest(weights=weights):
                result = weighted_comparisons_stats.emd(
                    frame, frame, weights, reference
                )
                self.assertAlmostEqual(result["x"] / expected, 1.0, places=14)

    def test_emd_numeric_preserves_distant_low_weight_observations(self) -> None:
        for bounds, expected in (
            ([0.0, 1e100], 1e-100),
            ([-1e308, 1e308], 2e108),
        ):
            with self.subTest(bounds=bounds):
                sample = pd.DataFrame({"x": bounds})
                target = pd.DataFrame({"x": bounds[:1]})
                result = weighted_comparisons_stats.emd(
                    sample, target, sample_weights=[1.0, 1e-200]
                )
                self.assertAlmostEqual(result["x"] / expected, 1.0, places=14)

    def test_emd_categorical_uses_positive_weight_support(self) -> None:
        sample = pd.DataFrame({"category": ["A", "B"]})
        target = pd.DataFrame({"category": ["C", "B"]})

        for sample_weights, target_weights, expected in (
            ([1, 0], [1, 0], 1.0),
            ([1, 1], [1, 0], 1.5),
            ([1, 0], [1, 1], 1.5),
        ):
            with self.subTest(
                sample_weights=sample_weights, target_weights=target_weights
            ):
                result = weighted_comparisons_stats.emd(
                    sample, target, sample_weights, target_weights
                )
                self.assertEqual(
                    result.to_dict(), {"category": expected, "mean(emd)": expected}
                )

    def test_emd_numeric_column_with_binary_looking_sample(self) -> None:
        # The sample only has 0 and 1, but both columns are numeric, so moving
        # half of the mass from 1 to 5 costs 0.5 * 4.
        sample = pd.DataFrame({"x": [0.0, 1.0]})
        target = pd.DataFrame({"x": [0.0, 5.0]})

        self.assertEqual(weighted_comparisons_stats.emd(sample, target)["x"], 2.0)

    def test_emd_long_double_values_keep_their_precision(self) -> None:
        # The values differ by 2**-60, which rounding to float64 erases.
        if np.finfo(np.longdouble).eps >= 2.0**-60:
            self.skipTest("long double is not wider than float64 on this platform")
        one = np.longdouble(1)
        sample = pd.DataFrame({"x": np.array([one + one / 2**60], dtype=np.longdouble)})
        target = pd.DataFrame({"x": np.array([one], dtype=np.longdouble)})

        self.assertEqual(weighted_comparisons_stats.emd(sample, target)["x"], 2.0**-60)

    def test_emd_large_integer_spacing_skips_exact_arithmetic(self) -> None:
        # Floats round 2**60 + k to a multiple of 256. Shifting both samples by
        # the same integer keeps each unit step, so moving every value up by
        # one costs exactly 1, for any number of rows.
        values = 2**60 + np.arange(2000, dtype=np.int64)
        sample = pd.DataFrame({"x": values})
        target = pd.DataFrame({"x": values + 1})
        with mock.patch.object(
            weighted_comparisons_stats,
            "Fraction",
            side_effect=AssertionError("per-row exact arithmetic"),
            create=True,
        ):
            result = weighted_comparisons_stats.emd(sample, target)

        self.assertAlmostEqual(result["x"], 1.0, places=12)

    def test_emd_large_inputs_skip_exact_arithmetic(self) -> None:
        from scipy.stats import wasserstein_distance

        # A tiny weight or identical but reordered samples used to switch
        # every row to exact rational arithmetic, which takes seconds per
        # column at 100,000 rows. Large inputs keep the floating-point result.
        rng = np.random.default_rng(0)
        values = rng.normal(size=1000)
        target = rng.normal(0.25, 1.0, size=1000)
        weights = rng.uniform(0.5, 2.0, size=1000)
        tiny = weights.copy()
        tiny[0] = 1e-20
        order = rng.permutation(1000)
        cases = (
            (
                "one tiny weight",
                (values, target, tiny, np.ones(1000)),
                wasserstein_distance(values, target, tiny),
            ),
            (
                "same values reordered",
                (values, values[order], weights, weights[order]),
                0.0,
            ),
        )
        with mock.patch.object(
            weighted_comparisons_stats,
            "Fraction",
            side_effect=AssertionError("per-row exact arithmetic"),
            create=True,
        ):
            for name, (sample, other, sample_w, other_w), expected in cases:
                with self.subTest(case=name):
                    result = weighted_comparisons_stats.emd(
                        pd.DataFrame({"x": sample}),
                        pd.DataFrame({"x": other}),
                        sample_w,
                        other_w,
                    )
                    self.assertAlmostEqual(result["x"], expected, places=12)

    def test_emd_categorical_combines_weights_per_category(self) -> None:
        # Sample masses are (1/2, 1/2, 0) and target masses (1/3, 1/3, 1/3),
        # so the CDF gaps are 1/6 and 1/3. Each category is one point, so the
        # distance uses one combined weight per category, not one per row.
        sample = pd.DataFrame({"c": ["a"] * 1500 + ["b"] * 1500})
        target = pd.DataFrame({"c": ["a", "b", "c"] * 1000})
        with mock.patch.object(
            weighted_comparisons_stats,
            "_wasserstein_distance",
            wraps=weighted_comparisons_stats._wasserstein_distance,
        ) as distance:
            result = weighted_comparisons_stats.emd(sample, target)

        self.assertAlmostEqual(result["c"], 0.5, places=15)
        sample_points, target_points, sample_totals, target_totals = (
            distance.call_args.args
        )
        self.assertEqual(sample_points.tolist(), [0, 1])
        self.assertEqual(target_points.tolist(), [0, 1, 2])
        self.assertEqual(sample_totals.tolist(), [1500.0, 1500.0])
        self.assertEqual(target_totals.tolist(), [1000.0, 1000.0, 1000.0])

    def test_cvmd_discrete_matches_expected(self) -> None:
        sample_df = pd.DataFrame({"cat": ["A", "A", "B"]})
        target_df = pd.DataFrame({"cat": ["A", "B", "B"]})

        cvmd_result = weighted_comparisons_stats.cvmd(sample_df, target_df)

        expected = (1 / 3) ** 2 * 0.5
        self.assertAlmostEqual(cvmd_result["cat"], expected, places=6)

    def test_ks_discrete_matches_expected(self) -> None:
        sample_df = pd.DataFrame({"cat": ["A", "A", "B"]})
        target_df = pd.DataFrame({"cat": ["A", "B", "B"]})

        ks_result = weighted_comparisons_stats.ks(sample_df, target_df)

        self.assertAlmostEqual(ks_result["cat"], 1 / 3, places=6)

    def test_ks_numeric_matches_expected(self) -> None:
        sample_df = pd.DataFrame({"x": [0.0, 0.0, 1.0, 1.0]})
        target_df = pd.DataFrame({"x": [0.0, 1.0, 1.0, 1.0]})

        ks_result = weighted_comparisons_stats.ks(sample_df, target_df)

        self.assertAlmostEqual(ks_result["x"], 0.25, places=6)

    def test_emd_cvmd_ks_validation_errors(self) -> None:
        valid_df = pd.DataFrame({"a": [1, 2, 3]})
        invalid_series: Any = pd.Series([1, 2, 3])

        with self.assertRaisesRegex(ValueError, "sample_df must be pd.DataFrame"):
            weighted_comparisons_stats.emd(invalid_series, valid_df)
        with self.assertRaisesRegex(ValueError, "target_df must be pd.DataFrame"):
            weighted_comparisons_stats.emd(valid_df, invalid_series)

        with self.assertRaisesRegex(ValueError, "sample_df must be pd.DataFrame"):
            weighted_comparisons_stats.cvmd(invalid_series, valid_df)
        with self.assertRaisesRegex(ValueError, "target_df must be pd.DataFrame"):
            weighted_comparisons_stats.cvmd(valid_df, invalid_series)

        with self.assertRaisesRegex(ValueError, "sample_df must be pd.DataFrame"):
            weighted_comparisons_stats.ks(invalid_series, valid_df)
        with self.assertRaisesRegex(ValueError, "target_df must be pd.DataFrame"):
            weighted_comparisons_stats.ks(valid_df, invalid_series)

    def test_emd_cvmd_ks_skip_na_indicator(self) -> None:
        sample_df = pd.DataFrame({"value": [1, 2, 3, 4], "_is_na_value": [0, 0, 1, 0]})
        target_df = pd.DataFrame({"value": [2, 3, 4, 5], "_is_na_value": [0, 1, 0, 0]})

        emd_result = weighted_comparisons_stats.emd(sample_df, target_df)
        cvmd_result = weighted_comparisons_stats.cvmd(sample_df, target_df)
        ks_result = weighted_comparisons_stats.ks(sample_df, target_df)

        for result in (emd_result, cvmd_result, ks_result):
            self.assertNotIn("_is_na_value", result.index)
            self.assertIn("value", result.index)


class TestBalanceDFDiagnostics(balance.testutil.BalanceTestCase):
    def _make_samples(self) -> tuple["Sample", "Sample", "Sample"]:
        sample = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": (1, 2, 3, 4),
                    "x": (0, 1, 2, 3),
                    "w": (1.0, 1.0, 1.0, 1.0),
                }
            ),
            id_column="id",
            weight_column="w",
        )
        target = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": (1, 2, 3, 4),
                    "x": (1, 2, 3, 4),
                    "w": (1.0, 1.0, 1.0, 1.0),
                }
            ),
            id_column="id",
            weight_column="w",
        )
        adjusted = sample.set_target(target).adjust(method="null")
        return sample, target, adjusted

    def test_balance_df_emd_cvmd_ks_on_linked_samples(self) -> None:
        _, _, adjusted = self._make_samples()

        emd_df = adjusted.covars().emd()
        cvmd_df = adjusted.covars().cvmd()
        ks_df = adjusted.covars().ks()

        for df in (emd_df, cvmd_df, ks_df):
            self.assertIn("self", df.index)
            self.assertIn("unadjusted", df.index)
            self.assertIn("unadjusted - self", df.index)

    def test_balance_df_emd_cvmd_ks_without_linked_samples(self) -> None:
        _, target, adjusted = self._make_samples()

        emd_df = adjusted.covars().emd(on_linked_samples=False, target=target.covars())
        cvmd_df = adjusted.covars().cvmd(
            on_linked_samples=False, target=target.covars()
        )
        ks_df = adjusted.covars().ks(on_linked_samples=False, target=target.covars())

        for df in (emd_df, cvmd_df, ks_df):
            self.assertEqual(["covars"], df.index.tolist())

    def test_balance_df_emd_cvmd_ks_requires_target(self) -> None:
        sample = Sample.from_frame(
            pd.DataFrame({"id": (1, 2), "x": (0, 1), "w": (1.0, 1.0)}),
            id_column="id",
            weight_column="w",
        )

        with self.assertRaisesRegex(ValueError, "has no target set"):
            sample.covars().emd()
        with self.assertRaisesRegex(ValueError, "has no target set"):
            sample.covars().cvmd()
        with self.assertRaisesRegex(ValueError, "has no target set"):
            sample.covars().ks()


class TestWeightedEcdfValidation(balance.testutil.BalanceTestCase):
    """Test cases for _weighted_ecdf validation."""

    def test_weighted_ecdf_raises_on_non_1d_values(self) -> None:
        """Test _weighted_ecdf raises ValueError for non-1D values."""
        from balance.stats_and_plots.weighted_comparisons_stats import _weighted_ecdf

        values_2d = np.array([[1, 2], [3, 4]])
        weights = np.array([1.0, 1.0])
        with self.assertRaises(ValueError) as ctx:
            _weighted_ecdf(values_2d, weights)
        self.assertIn("must be 1D arrays", str(ctx.exception))

    def test_weighted_ecdf_raises_on_empty_values(self) -> None:
        """Test _weighted_ecdf raises ValueError for empty values."""
        from balance.stats_and_plots.weighted_comparisons_stats import _weighted_ecdf

        values = np.array([])
        weights = np.array([])
        with self.assertRaises(ValueError) as ctx:
            _weighted_ecdf(values, weights)
        self.assertIn("must not be empty", str(ctx.exception))

    def test_weighted_ecdf_raises_on_shape_mismatch(self) -> None:
        """Test _weighted_ecdf raises ValueError for shape mismatch."""
        from balance.stats_and_plots.weighted_comparisons_stats import _weighted_ecdf

        values = np.array([1.0, 2.0, 3.0])
        weights = np.array([1.0, 1.0])
        with self.assertRaises(ValueError) as ctx:
            _weighted_ecdf(values, weights)
        self.assertIn("must match", str(ctx.exception))

    def test_weighted_ecdf_raises_on_negative_weights(self) -> None:
        """Test _weighted_ecdf raises ValueError for negative weights."""
        from balance.stats_and_plots.weighted_comparisons_stats import _weighted_ecdf

        values = np.array([1.0, 2.0, 3.0])
        weights = np.array([1.0, -1.0, 1.0])
        with self.assertRaises(ValueError) as ctx:
            _weighted_ecdf(values, weights)
        self.assertIn("non-negative", str(ctx.exception))

    def test_weighted_ecdf_raises_on_zero_sum_weights(self) -> None:
        """Test _weighted_ecdf raises ValueError for zero sum weights."""
        from balance.stats_and_plots.weighted_comparisons_stats import _weighted_ecdf

        values = np.array([1.0, 2.0, 3.0])
        weights = np.array([0.0, 0.0, 0.0])
        with self.assertRaises(ValueError) as ctx:
            _weighted_ecdf(values, weights)
        self.assertIn("positive value", str(ctx.exception))


class TestCombinedWeightsValidation(balance.testutil.BalanceTestCase):
    """Test cases for _combined_weights validation (line 377)."""

    def test_combined_weights_raises_on_zero_sum(self) -> None:
        """Test _combined_weights raises ValueError for zero sum."""
        from balance.stats_and_plots.weighted_comparisons_stats import _combined_weights

        values = np.array([1.0, 2.0])
        weights = np.array([0.0, 0.0])
        with self.assertRaises(ValueError) as ctx:
            _combined_weights(values, weights)
        self.assertIn("positive value", str(ctx.exception))


class TestDistributionMetricsColumnWarnings(balance.testutil.BalanceTestCase):
    """Test cases for distribution metrics column warnings (lines 777, 910, 1054)."""

    def test_emd_warns_on_mismatched_columns(self) -> None:
        """Test emd warns when sample and target have different columns."""
        sample_df = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
        target_df = pd.DataFrame({"a": [1.0, 2.0], "c": [5.0, 6.0]})

        with self.assertLogs(level="WARNING") as log:
            weighted_comparisons_stats.emd(sample_df, target_df)
            self.assertTrue(any("same column names" in msg for msg in log.output))

    def test_cvmd_warns_on_mismatched_columns(self) -> None:
        """Test cvmd warns when sample and target have different columns."""
        sample_df = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
        target_df = pd.DataFrame({"a": [1.0, 2.0], "c": [5.0, 6.0]})

        with self.assertLogs(level="WARNING") as log:
            weighted_comparisons_stats.cvmd(sample_df, target_df)
            self.assertTrue(any("same column names" in msg for msg in log.output))

    def test_ks_warns_on_mismatched_columns(self) -> None:
        """Test ks warns when sample and target have different columns."""
        sample_df = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
        target_df = pd.DataFrame({"a": [1.0, 2.0], "c": [5.0, 6.0]})

        with self.assertLogs(level="WARNING") as log:
            weighted_comparisons_stats.ks(sample_df, target_df)
            self.assertTrue(any("same column names" in msg for msg in log.output))


class TestWeightedStatsPrepareArgs(balance.testutil.BalanceTestCase):
    """Test cases for _prepare_weighted_stat_args edge cases (lines 67, 283, 287)."""

    def test_prepare_weighted_stat_args_with_matrix_input(self) -> None:
        """Test _prepare_weighted_stat_args handles np.matrix input."""
        from balance.stats_and_plots.weighted_stats import _prepare_weighted_stat_args

        # Suppress PendingDeprecationWarning from np.matrix as it's expected
        # when testing backward compatibility with deprecated matrix input
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="the matrix subclass is not the recommended way",
                category=PendingDeprecationWarning,
            )
            v = np.matrix([[1, 2], [3, 4]])
            w = np.array([1.0, 1.0])
            result_v, result_w = _prepare_weighted_stat_args(v, w, inf_rm=True)
        self.assertIsInstance(result_v, pd.DataFrame)

    def test_ci_of_weighted_mean_with_series(self) -> None:
        """Test ci_of_weighted_mean with pd.Series input."""
        from balance.stats_and_plots.weighted_stats import ci_of_weighted_mean

        v = pd.Series([1.0, 2.0, 3.0, 4.0])
        w = pd.Series([1.0, 1.0, 1.0, 1.0])
        result = ci_of_weighted_mean(v, w)
        self.assertIsInstance(result, pd.Series)

    def test_ci_of_weighted_mean_with_dataframe(self) -> None:
        """Test ci_of_weighted_mean with pd.DataFrame input."""
        from balance.stats_and_plots.weighted_stats import ci_of_weighted_mean

        v = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
        w = pd.Series([1.0, 1.0, 1.0])
        result = ci_of_weighted_mean(v, w)
        self.assertIsInstance(result, pd.Series)
        self.assertIn("a", result.index)
        self.assertIn("b", result.index)


class TestDescriptiveStatsEdgeCases(balance.testutil.BalanceTestCase):
    """Test cases for descriptive_stats edge cases (lines 572, 677, 680, 683)."""

    def test_descriptive_stats_with_numeric_only_true(self) -> None:
        """Test descriptive_stats filters to numeric columns only."""
        from balance.stats_and_plots.weighted_stats import descriptive_stats

        df = pd.DataFrame({"a": [1.0, 2.0], "b": ["x", "y"]})
        weights = pd.Series([1.0, 1.0])
        result = descriptive_stats(df, stat="mean", weights=weights, numeric_only=True)
        self.assertIn("a", result.columns)
        self.assertNotIn("b", result.columns)

    def test_relative_frequency_table_with_series(self) -> None:
        """Test relative_frequency_table with pd.Series input."""
        from balance.stats_and_plots.weighted_stats import relative_frequency_table

        s = pd.Series(["a", "a", "b", "c"])
        result = relative_frequency_table(s)
        self.assertIsInstance(result, pd.DataFrame)
        self.assertIn("prop", result.columns)

    def test_relative_frequency_table_with_unnamed_series(self) -> None:
        """Test relative_frequency_table with unnamed pd.Series."""
        from balance.stats_and_plots.weighted_stats import relative_frequency_table

        s = pd.Series(["a", "a", "b"])
        s.name = None
        result = relative_frequency_table(s)
        self.assertIn("group", result.columns)

    def test_relative_frequency_table_raises_on_invalid_type(self) -> None:
        """Test relative_frequency_table raises on invalid input type."""
        from balance.stats_and_plots.weighted_stats import relative_frequency_table

        # Lists are not valid input - should raise an error (TypeError or AttributeError)
        with self.assertRaises((TypeError, AttributeError)):
            relative_frequency_table([1, 2, 3])  # type: ignore


class TestInputValidationIsinstanceSample(balance.testutil.BalanceTestCase):
    """Test cases for _isinstance_sample ImportError handling (lines 188-189)."""

    def test_isinstance_sample_handles_import_error(self) -> None:
        """Test _isinstance_sample returns False on ImportError."""
        from balance.utils.input_validation import _isinstance_sample

        # Should return False for non-Sample objects
        result = _isinstance_sample("not a sample")
        self.assertFalse(result)

        # Should return True for actual Sample objects
        sample = Sample.from_frame(pd.DataFrame({"id": [1, 2], "a": [3, 4]}))
        result = _isinstance_sample(sample)
        self.assertTrue(result)


class TestRelativeFrequencyTableSeries(balance.testutil.BalanceTestCase):
    """Test cases for relative_frequency_table with Series."""

    def test_relative_frequency_table_with_series(self) -> None:
        """Test relative_frequency_table with Series input."""
        from balance.stats_and_plots.weighted_stats import relative_frequency_table

        s = pd.Series(["a", "a", "b", "c"])
        result = relative_frequency_table(s)
        self.assertIsInstance(result, pd.DataFrame)
        self.assertIn("prop", result.columns)

    def test_relative_frequency_table_with_unnamed_series(self) -> None:
        """Test relative_frequency_table with unnamed Series."""
        from balance.stats_and_plots.weighted_stats import relative_frequency_table

        s = pd.Series(["a", "a", "b"])
        s.name = None
        result = relative_frequency_table(s)
        self.assertIn("group", result.columns)

    def test_relative_frequency_table_raises_on_invalid_type(self) -> None:
        """Test relative_frequency_table raises on invalid input type."""
        from balance.stats_and_plots.weighted_stats import relative_frequency_table

        with self.assertRaises((TypeError, AttributeError)):
            relative_frequency_table([1, 2, 3])  # type: ignore


class TestEmdEmptyCategories(balance.testutil.BalanceTestCase):
    """Test cases for emd with empty discrete categories."""

    def test_emd_raises_on_empty_discrete_categories(self) -> None:
        """Test emd raises ValueError when discrete columns have no categories."""
        sample_df = pd.DataFrame({"cat": pd.Categorical([])})
        target_df = pd.DataFrame({"cat": pd.Categorical([])})

        with self.assertRaisesRegex(ValueError, "at least one"):
            weighted_comparisons_stats.emd(sample_df, target_df)


class TestEmdEmptyNumericColumn(balance.testutil.BalanceTestCase):
    """Test cases for emd with empty numeric columns."""

    def test_emd_raises_on_empty_numeric_column(self) -> None:
        """Test emd raises ValueError when numeric columns become empty after dropna."""
        sample_df = pd.DataFrame({"num": [np.nan, np.nan, np.nan]})
        target_df = pd.DataFrame({"num": [1.0, 2.0, 3.0]})

        with self.assertRaisesRegex(ValueError, "at least one"):
            weighted_comparisons_stats.emd(sample_df, target_df)


class TestCvmdEmptyCategories(balance.testutil.BalanceTestCase):
    """Test cases for cvmd with empty discrete categories."""

    def test_cvmd_raises_on_empty_discrete_categories(self) -> None:
        """Test cvmd raises ValueError when discrete columns have no categories."""
        sample_df = pd.DataFrame({"cat": pd.Categorical([])})
        target_df = pd.DataFrame({"cat": pd.Categorical([])})

        with self.assertRaisesRegex(ValueError, "at least one"):
            weighted_comparisons_stats.cvmd(sample_df, target_df)


class TestCvmdEmptyNumericColumn(balance.testutil.BalanceTestCase):
    """Test cases for cvmd with empty numeric columns."""

    def test_cvmd_raises_on_empty_numeric_column(self) -> None:
        """Test cvmd raises ValueError when numeric columns become empty after dropna."""
        sample_df = pd.DataFrame({"num": [np.nan, np.nan, np.nan]})
        target_df = pd.DataFrame({"num": [1.0, 2.0, 3.0]})

        with self.assertRaisesRegex(ValueError, "at least one"):
            weighted_comparisons_stats.cvmd(sample_df, target_df)


class TestKsEmptyCategories(balance.testutil.BalanceTestCase):
    """Test cases for ks with empty discrete categories."""

    def test_ks_raises_on_empty_discrete_categories(self) -> None:
        """Test ks raises ValueError when discrete columns have no categories."""
        sample_df = pd.DataFrame({"cat": pd.Categorical([])})
        target_df = pd.DataFrame({"cat": pd.Categorical([])})

        with self.assertRaisesRegex(ValueError, "at least one"):
            weighted_comparisons_stats.ks(sample_df, target_df)


class TestKsEmptyNumericColumn(balance.testutil.BalanceTestCase):
    """Test cases for ks with empty numeric columns."""

    def test_ks_raises_on_empty_numeric_column(self) -> None:
        """Test ks raises ValueError when numeric columns become empty after dropna."""
        sample_df = pd.DataFrame({"num": [np.nan, np.nan, np.nan]})
        target_df = pd.DataFrame({"num": [1.0, 2.0, 3.0]})

        with self.assertRaisesRegex(ValueError, "at least one"):
            weighted_comparisons_stats.ks(sample_df, target_df)


class TestCiOfWeightedMeanIndexTypes(balance.testutil.BalanceTestCase):
    """Test cases for ci_of_weighted_mean with different input types."""

    def test_ci_of_weighted_mean_with_series_uses_index(self) -> None:
        """Test ci_of_weighted_mean uses Series index when v is a Series."""
        from balance.stats_and_plots.weighted_stats import ci_of_weighted_mean

        v = pd.Series([1.0, 2.0, 3.0, 4.0], index=["a", "b", "c", "d"])
        result = ci_of_weighted_mean(v, round_ndigits=3)
        self.assertIsInstance(result.index, pd.Index)

    def test_ci_of_weighted_mean_with_list_has_none_index(self) -> None:
        """Test ci_of_weighted_mean uses None index when v is a list."""
        from balance.stats_and_plots.weighted_stats import ci_of_weighted_mean

        v = [1.0, 2.0, 3.0, 4.0]
        result = ci_of_weighted_mean(v, round_ndigits=3)
        self.assertIsInstance(result, pd.Series)
        self.assertEqual(len(result), 1)

    def test_ci_of_weighted_mean_with_array_has_none_index(self) -> None:
        """Test ci_of_weighted_mean uses None index when v is a numpy array."""
        from balance.stats_and_plots.weighted_stats import ci_of_weighted_mean

        v = np.array([1.0, 2.0, 3.0, 4.0])
        result = ci_of_weighted_mean(v, round_ndigits=3)
        self.assertIsInstance(result, pd.Series)

    def test_ci_of_weighted_mean_with_dataframe_uses_columns(self) -> None:
        """Test ci_of_weighted_mean uses DataFrame columns when v is a DataFrame."""
        from balance.stats_and_plots.weighted_stats import ci_of_weighted_mean

        v = pd.DataFrame({"col1": [1.0, 2.0, 3.0], "col2": [4.0, 5.0, 6.0]})
        result = ci_of_weighted_mean(v, round_ndigits=3)
        self.assertIsInstance(result, pd.Series)
        self.assertEqual(list(result.index), ["col1", "col2"])


class TestRelativeFrequencyTableDataFrameWithColumn(balance.testutil.BalanceTestCase):
    """Test cases for relative_frequency_table with DataFrame and column."""

    def test_relative_frequency_table_dataframe_uses_first_column(self) -> None:
        """Test relative_frequency_table uses first column when column=None."""
        from balance.stats_and_plots.weighted_stats import relative_frequency_table

        df = pd.DataFrame({"a": ["x", "x", "y"], "b": ["p", "q", "r"]})
        result = relative_frequency_table(df, column=None)
        self.assertIn("a", result.columns)
        self.assertIn("prop", result.columns)
        self.assertNotIn("b", result.columns)


class TestCiOfWeightedMeanOriginalTypes(balance.testutil.BalanceTestCase):
    """Test cases for ci_of_weighted_mean with different original input types."""

    def test_ci_of_weighted_mean_with_series_input_uses_columns(self) -> None:
        """Test ci_of_weighted_mean uses columns when original input is a Series.

        This covers line 286 where original_v_is_series is True.
        """
        from balance.stats_and_plots.weighted_stats import ci_of_weighted_mean

        v = pd.Series([1.0, 2.0, 3.0, 4.0], name="test_col")
        result = ci_of_weighted_mean(v, round_ndigits=3)
        self.assertIsInstance(result, pd.Series)
        self.assertEqual(len(result), 1)

    def test_ci_of_weighted_mean_with_list_input_uses_none_index(self) -> None:
        """Test ci_of_weighted_mean uses None index when original input is a list.

        This covers line 290 where ci_index = None.
        """
        from balance.stats_and_plots.weighted_stats import ci_of_weighted_mean

        v = [1.0, 2.0, 3.0, 4.0]
        result = ci_of_weighted_mean(v, round_ndigits=3)
        self.assertIsInstance(result, pd.Series)
        self.assertEqual(len(result), 1)
        # When ci_index is None, the result index should be RangeIndex
        self.assertTrue(
            isinstance(result.index, pd.RangeIndex) or (result.index.tolist() == [0])
        )

    def test_ci_of_weighted_mean_with_numpy_array_uses_none_index(self) -> None:
        """Test ci_of_weighted_mean uses None index when original input is numpy array.

        This covers line 290 where ci_index = None.
        """
        from balance.stats_and_plots.weighted_stats import ci_of_weighted_mean

        v = np.array([1.0, 2.0, 3.0, 4.0])
        result = ci_of_weighted_mean(v, round_ndigits=3)
        self.assertIsInstance(result, pd.Series)
        self.assertEqual(len(result), 1)


class TestRelativeFrequencyTableTypeError(balance.testutil.BalanceTestCase):
    """Test cases for relative_frequency_table with invalid types."""

    def test_relative_frequency_table_raises_type_error_on_invalid_type(self) -> None:
        """Test relative_frequency_table raises TypeError on invalid input type.

        This covers line 683 where TypeError is raised for non-DataFrame/Series input.
        """
        from balance.stats_and_plots.weighted_stats import relative_frequency_table

        # Create an object that has a shape attribute but is not a DataFrame or Series
        class FakeDataFrame:
            @property
            def shape(self) -> tuple:
                return (3,)

        fake_df = FakeDataFrame()

        with self.assertRaises(TypeError) as context:
            relative_frequency_table(fake_df)  # type: ignore[arg-type]

        self.assertIn("DataFrame or Series", str(context.exception))


class TestEmptyCategoriesError(balance.testutil.BalanceTestCase):
    """Tests for the ValueError raised in emd, cvmd, and ks
    when discrete columns have no categories.
    """

    def test_emd_raises_on_empty_categories(self) -> None:
        """Test emd raises ValueError when _sorted_unique_categories returns empty list.

        This covers line 817 in weighted_comparisons_stats.py.
        """
        from unittest.mock import patch

        # Create DataFrames with categorical column (discrete)
        sample_df = pd.DataFrame({"a": ["x", "y"]})
        target_df = pd.DataFrame({"a": ["x", "y"]})

        # Mock _sorted_unique_categories to return empty list
        with patch(
            "balance.stats_and_plots.weighted_comparisons_stats._sorted_unique_categories",
            return_value=[],
        ):
            with self.assertRaisesRegex(
                ValueError, "Discrete columns must contain at least one category"
            ):
                weighted_comparisons_stats.emd(sample_df, target_df)

    def test_cvmd_raises_on_empty_categories(self) -> None:
        """Test cvmd raises ValueError when _sorted_unique_categories returns empty list.

        This covers line 950 in weighted_comparisons_stats.py.
        """
        from unittest.mock import patch

        # Create DataFrames with categorical column (discrete)
        sample_df = pd.DataFrame({"a": ["x", "y"]})
        target_df = pd.DataFrame({"a": ["x", "y"]})

        # Mock _sorted_unique_categories to return empty list
        with patch(
            "balance.stats_and_plots.weighted_comparisons_stats._sorted_unique_categories",
            return_value=[],
        ):
            with self.assertRaisesRegex(
                ValueError, "Discrete columns must contain at least one category"
            ):
                weighted_comparisons_stats.cvmd(sample_df, target_df)

    def test_ks_raises_on_empty_categories(self) -> None:
        """Test ks raises ValueError when _sorted_unique_categories returns empty list.

        This covers line 1090 in weighted_comparisons_stats.py.
        """
        from unittest.mock import patch

        # Create DataFrames with categorical column (discrete)
        sample_df = pd.DataFrame({"a": ["x", "y"]})
        target_df = pd.DataFrame({"a": ["x", "y"]})

        # Mock _sorted_unique_categories to return empty list
        with patch(
            "balance.stats_and_plots.weighted_comparisons_stats._sorted_unique_categories",
            return_value=[],
        ):
            with self.assertRaisesRegex(
                ValueError, "Discrete columns must contain at least one category"
            ):
                weighted_comparisons_stats.ks(sample_df, target_df)

    def test_coerce_r_indicator_propensities_scalar(self) -> None:
        """Test _coerce_r_indicator_propensities reshapes scalar (ndim==0) to 1D array (line 54)."""
        from balance.stats_and_plots.weighted_comparisons_stats import (
            _coerce_r_indicator_propensities,
        )

        result = _coerce_r_indicator_propensities(0.5, "test")
        self.assertEqual(result.ndim, 1)
        self.assertEqual(len(result), 1)
        self.assertAlmostEqual(result[0], 0.5)

    def test_asmd_unknown_std_type(self) -> None:
        """Test asmd raises ValueError for unknown std_type (line 613)."""
        sample_df = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
        target_df = pd.DataFrame({"a": [4.0, 5.0, 6.0]})
        with self.assertRaisesRegex(ValueError, "Unknown std_type"):
            # pyrefly: ignore [bad-argument-type]
            weighted_comparisons_stats.asmd(sample_df, target_df, std_type="invalid")

    def test_asmd_rejects_duplicate_column_names(self) -> None:
        """Test asmd rejects ambiguous duplicate DataFrame column labels."""
        duplicate_cases = [
            (
                pd.DataFrame(
                    [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], columns=["a", "a", "a"]
                ),
                pd.DataFrame(
                    [[1.0, 2.0, 3.0], [4.0, 5.0, 7.0]], columns=["a", "b", "c"]
                ),
            ),
            (
                pd.DataFrame([[1.0, 2.0], [3.0, 4.0]], columns=["a", "b"]),
                pd.DataFrame([[1.0, 2.0], [3.0, 5.0]], columns=["b", "b"]),
            ),
            (
                pd.DataFrame([[1.0, 2.0], [3.0, 4.0]], columns=[1, 1]),
                pd.DataFrame([[1.0, 2.0], [3.0, 5.0]], columns=[1, 2]),
            ),
            (
                pd.DataFrame(
                    [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
                    columns=[np.nan, np.nan, np.nan],
                ),
                pd.DataFrame(
                    [[1.0, 2.0, 3.0], [4.0, 5.0, 7.0]], columns=["a", "b", "c"]
                ),
            ),
            (
                pd.DataFrame(
                    [[1.0, 2.0], [3.0, 4.0]],
                    columns=pd.MultiIndex.from_tuples([("a", 1), ("a", 1)]),
                ),
                pd.DataFrame(
                    [[1.0, 2.0], [3.0, 5.0]],
                    columns=pd.MultiIndex.from_tuples([("a", 1), ("b", 2)]),
                ),
            ),
        ]

        for sample_df, target_df in duplicate_cases:
            with self.subTest(
                sample_columns=sample_df.columns, target_columns=target_df.columns
            ):
                with self.assertRaisesRegex(ValueError, "unique column names") as ctx:
                    weighted_comparisons_stats.asmd(sample_df, target_df)
                message = str(ctx.exception)
                self.assertNotIn("'a', 'a'", message)
                if not sample_df.columns.has_duplicates:
                    self.assertNotIn("Duplicate sample_df columns", message)
                if not target_df.columns.has_duplicates:
                    self.assertNotIn("Duplicate target_df columns", message)

    @unittest.skipUnless(HAS_SEABORN, "requires seaborn")
    def test_love_plot_rejects_non_bool_line_and_show_and_warns_layout_kwargs_for_seaborn(
        self,
    ) -> None:
        from balance.stats_and_plots.love_plot import love_plot

        before = pd.Series({"age": 0.42, "income": 0.31})
        after = pd.Series({"age": 0.05, "income": 0.08})
        with self.assertRaisesRegex(TypeError, "line must be a bool"):
            love_plot(before, after, line=1)  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "show must be a bool"):
            love_plot(before, after, show=1)  # type: ignore[arg-type]
        with self.assertLogs("balance", level="WARNING") as cm:
            love_plot(before, after, library="seaborn", title="ignored")
        self.assertIn("Ignoring plotly layout kwargs", " ".join(cm.output))

    def test_love_plot_no_covariates_after_nan_drop_and_ascii_output(self) -> None:
        from balance.stats_and_plots.love_plot import love_plot

        with self.assertRaisesRegex(ValueError, "no covariates to plot"):
            love_plot(pd.Series({"a": np.nan}), after=None)

        txt = love_plot(
            pd.Series({"a": 0.1}),
            pd.Series({"a": 0.5}),
            library="balance",
            line=True,
            threshold=0.2,
        )
        self.assertRegex(txt, r"(?i)legend")
        self.assertIn("Threshold", txt)
        self.assertIn(">", txt)

    @unittest.skipUnless(HAS_SEABORN, "requires seaborn")
    def test_love_plot_before_type_error_and_alignment_errors_and_order_none(
        self,
    ) -> None:
        from balance.stats_and_plots.love_plot import love_plot

        with self.assertRaisesRegex(TypeError, "before must be a pandas Series"):
            love_plot([0.1, 0.2], after=None)  # type: ignore[arg-type]

        before = pd.Series({"a": 0.1})
        after = pd.Series({"b": 0.2})
        with self.assertRaisesRegex(ValueError, "share no covariates"):
            love_plot(before, after)

        with self.assertRaisesRegex(
            ValueError, "no covariates to plot after dropping NaN"
        ):
            love_plot(pd.Series({"a": np.nan}), pd.Series({"a": np.nan}))

        ax = love_plot(
            pd.Series({"b": 0.2, "a": 0.1}), library="seaborn", order_by="none"
        )
        labels = [t.get_text() for t in ax.get_yticklabels()]
        self.assertIn("a", labels)
        self.assertIn("b", labels)

    @unittest.skipUnless(HAS_PLOTLY, "requires plotly")
    def test_love_plot_plotly_single_value_series(self) -> None:
        from balance.stats_and_plots.love_plot import love_plot

        fig = love_plot(pd.Series({"a": 0.2}), after=None, library="plotly")
        self.assertEqual(len(fig.data), 1)
        self.assertEqual(fig.data[0].name, "ASMD")

    def test_love_plot_threshold_type_validation(self) -> None:
        from balance.stats_and_plots.love_plot import love_plot

        before = pd.Series({"a": 0.1})
        with self.assertRaisesRegex(TypeError, "threshold must be"):
            love_plot(before, after=None, threshold="0.1")  # type: ignore[arg-type]

    def test_love_plot_ascii_axis_nonpositive_via_public_api(self) -> None:
        from balance.stats_and_plots.love_plot import love_plot

        txt = love_plot(
            pd.Series({"a": 0.0}),
            after=None,
            library="balance",
            threshold=None,
            bar_width=20,
        )
        self.assertRegex(txt, r"\|\s*[+-]?0(?:\.0+)?\s*\|")
        self.assertRegex(txt, r"(?i)legend")

    def test_asmd_improvement_zero_baseline_returns_zero(self) -> None:
        from balance.stats_and_plots import weighted_comparisons_stats as wcs

        sample = pd.DataFrame({"x": [0.0, 1.0]})
        target = pd.DataFrame({"x": [0.0, 1.0]})
        out = wcs.asmd_improvement(sample, sample, target)
        self.assertEqual(float(out), 0.0)

    @unittest.skipUnless(HAS_SEABORN, "requires seaborn")
    def test_love_plot_alignment_warning_with_partial_overlap(self) -> None:
        from balance.stats_and_plots.love_plot import love_plot

        before = pd.Series({"a": 0.1, "b": 0.2})
        after = pd.Series({"b": 0.05, "c": 0.3})
        with self.assertLogs("balance", level="WARNING") as cm:
            love_plot(before, after, library="seaborn")
        self.assertIn("aligning to 1 common covariates", " ".join(cm.output))

    def test_asmd_invalid_std_type_on_aligned_columns_reaches_else(self) -> None:
        from balance.stats_and_plots import weighted_comparisons_stats as wcs

        sample_df = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
        target_df = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
        with self.assertRaisesRegex(ValueError, "Unknown std_type"):
            # pyre-ignore[6]: Intentionally passing invalid std_type to test the error path.
            wcs.asmd(sample_df, target_df, std_type="not-a-real-mode")


class TestAsciiPositionEdge(balance.testutil.BalanceTestCase):
    def test_ascii_position_axis_max_nonpositive(self) -> None:
        from balance.stats_and_plots.love_plot import _ascii_position

        self.assertEqual(_ascii_position(1.0, 0.0, width=10), 0)
