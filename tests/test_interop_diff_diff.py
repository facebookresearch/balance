# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.


"""Tests for ``balance.interop.diff_diff`` and its shared helpers.

The test classes split into two groups:

* Package-agnostic helpers (rows T1-T7, T15-T17): apply to ANY future
  ``balance.interop.*`` adapter -- e.g. ``ActiveWeightColumnTest``,
  ``DropHistoryColumnsTest``, ``ConventionsTest``,
  ``AttachBalanceProvenanceTest``, ``ValidateRowCountTest``.
* diff-diff-specific (rows T8-T14, T18-T20): apply only to
  ``balance.interop.diff_diff`` -- e.g. ``ToSurveyDesignTest``,
  ``ToPanelForDidTest``, ``FitDidTest``, ``AsBalanceDiagnosticTest``.

Each test docstring tags its row(s). The :class:`ImportGuardTest` is
the only test class that always runs even without diff-diff installed.
"""

from __future__ import annotations

import unittest
import warnings
from contextlib import contextmanager
from typing import Any, Iterator
from unittest import mock

import balance
import numpy as np
import pandas as pd

try:
    import diff_diff as _dd  # noqa: F401

    _DIFF_DIFF_AVAILABLE: bool = True
except ImportError:
    _DIFF_DIFF_AVAILABLE = False


def _toy_balanced_panel() -> pd.DataFrame:
    """Tiny 8-unit / 3-period panel sufficient for adapter wiring tests.

    Multi-period staggered design: half the units are never-treated
    (``first_treat=0``) and half are treated at ``t=2``. This shape is the
    natural input for diff-diff's staggered estimators (``CallawaySantAnna``,
    ``StackedDiD``, etc.) which consume the cohort-year column directly via
    ``treatment_first=`` rather than a binary post-treatment indicator. The
    simpler 2x2 ``DifferenceInDifferences`` estimator is a poor match here:
    it would require both ``time`` and ``treatment`` to be binary 0/1
    vectors (see ``diff_diff.utils.validate_binary``).

    The survey weight ``w`` is drawn ONCE per unit and repeated across all
    of its time periods. Diff-diff's panel estimators
    (``CallawaySantAnna``, ``ContinuousDiD``, ``EfficientDiD``) collapse
    panel-level survey design columns down to one row per unit and require
    those columns to be constant within unit
    (``diff_diff.survey._validate_unit_constant_survey``). A per-row
    weight would fail that check before the test ever exercised the
    adapter's provenance behaviour.
    """
    rng: np.random.Generator = np.random.default_rng(20260430)
    rows: list[dict[str, float]] = []
    row_id: int = 0
    for unit in range(8):
        first_treat: int = 0 if unit < 4 else 2
        # Unit-constant survey weight: realistic for sampling weights too.
        unit_weight: float = float(rng.uniform(0.5, 2.0))
        for t in range(3):
            post_treatment: bool = first_treat > 0 and t >= first_treat
            rows.append(
                {
                    "id": float(row_id),
                    "unit": float(unit),
                    "t": float(t),
                    "first_treat": float(first_treat),
                    "x1": float(rng.normal()),
                    "x2": float(rng.normal()),
                    "y": float(rng.normal()) + (1.0 if post_treatment else 0.0),
                    "w": unit_weight,
                }
            )
            row_id += 1
    return pd.DataFrame(rows)


def _toy_target() -> pd.DataFrame:
    rng: np.random.Generator = np.random.default_rng(7)
    return pd.DataFrame(
        {
            "unit": np.arange(50, dtype=float),
            "x1": rng.normal(size=50),
            "x2": rng.normal(size=50),
            "w": np.ones(50),
        }
    )


def _make_sample() -> "balance.Sample":
    """Build a balance.Sample on the toy panel for reuse across tests."""
    return balance.Sample.from_frame(
        _toy_balanced_panel(),
        id_column="id",
        weight_column="w",
        outcome_columns=["y"],
    )


# ---------------------------------------------------------------------------
# Helper-level tests (run regardless of diff-diff availability)
# ---------------------------------------------------------------------------


@contextmanager
def _ignore_weight_normalization_warning() -> Iterator[None]:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r".*weights normalized to mean=1.*",
            category=UserWarning,
        )
        yield


class ActiveWeightColumnTest(unittest.TestCase):
    """§11.A — ``active_weight_column`` resolves the active weight name."""

    def test_returns_weight_column_name_when_set(self) -> None:
        """T1 — adapter forwards the column NAME, not the Series."""
        from balance.interop._common import active_weight_column

        s = _make_sample()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            self.assertEqual("w", active_weight_column(s))

    def test_raises_when_no_weight_column(self) -> None:
        """T2 — ``Sample`` without an active weight raises ``ValueError``."""
        from balance.interop._common import active_weight_column

        df: pd.DataFrame = _toy_balanced_panel().drop(columns=["w"])
        s = balance.Sample.from_frame(df, id_column="id", outcome_columns=["y"])
        # Force weight_column to None to simulate user-constructed Sample
        # with no weights.
        s._weight_column_name = None
        with self.assertRaises(ValueError):
            active_weight_column(s)


class DropHistoryColumnsTest(unittest.TestCase):
    """§11.A — ``drop_history_columns`` strips balance bookkeeping cols."""

    def test_drops_pre_adjust_and_adjusted_n(self) -> None:
        """T4 — ``weight_pre_adjust`` and ``weight_adjusted_*`` are stripped."""
        from balance.interop._common import drop_history_columns

        df: pd.DataFrame = _toy_balanced_panel()
        df["weight_pre_adjust"] = 1.0
        df["weight_adjusted_1"] = 1.1
        df["weight_adjusted_2"] = 1.2
        cleaned: pd.DataFrame = drop_history_columns(df)
        self.assertNotIn("weight_pre_adjust", cleaned.columns)
        self.assertNotIn("weight_adjusted_1", cleaned.columns)
        self.assertNotIn("weight_adjusted_2", cleaned.columns)
        # Sanity: the active weight column is NOT history-bookkeeping.
        self.assertIn("w", cleaned.columns)

    def test_drops_weight_trimmed_columns(self) -> None:
        """T4 (extension) — ``weight_trimmed_*`` is also stripped."""
        from balance.interop._common import drop_history_columns

        df: pd.DataFrame = _toy_balanced_panel()
        df["weight_trimmed_1"] = 1.0
        cleaned: pd.DataFrame = drop_history_columns(df)
        self.assertNotIn("weight_trimmed_1", cleaned.columns)

    def test_preserves_columns_named_for_analysis(self) -> None:
        from balance.interop._common import drop_history_columns

        frame = pd.DataFrame({"weight_adjusted_1": [2.0], "weight_trimmed_1": [3.0]})

        cleaned = drop_history_columns(frame, keep={"weight_adjusted_1"})

        self.assertEqual(cleaned.columns.tolist(), ["weight_adjusted_1"])
        self.assertIn("weight_trimmed_1", frame.columns)

    def test_no_history_columns_passthrough(self) -> None:
        """T4 (extension) — frames with no bookkeeping cols pass through."""
        from balance.interop._common import drop_history_columns

        df: pd.DataFrame = _toy_balanced_panel()
        cleaned: pd.DataFrame = drop_history_columns(df)
        self.assertEqual(set(df.columns), set(cleaned.columns))


class ConventionsTest(unittest.TestCase):
    """§11.A — column-name convention constants are stable."""

    def test_weight_column_constant(self) -> None:
        """Default weight column is ``"weight"`` (matches balance's
        post-``adjust()`` active column name)."""
        from balance.interop import conventions

        self.assertEqual("weight", conventions.WEIGHT_COLUMN)

    def test_default_design_columns_includes_weights(self) -> None:
        """``DEFAULT_DESIGN_COLUMNS`` exposes a ``"weights"`` key whose
        value is the canonical ``WEIGHT_COLUMN`` constant."""
        from balance.interop import conventions

        self.assertEqual(
            conventions.WEIGHT_COLUMN,
            conventions.DEFAULT_DESIGN_COLUMNS["weights"],
        )

    def test_weight_type_default_is_pweight(self) -> None:
        """``WEIGHT_TYPE_DEFAULT`` is ``"pweight"`` — required for the
        full diff-diff estimator family."""
        from balance.interop import conventions

        self.assertEqual("pweight", conventions.WEIGHT_TYPE_DEFAULT)


class AttachBalanceProvenanceTest(unittest.TestCase):
    """§11.A — ``attach_balance_provenance`` writes ``_balance_adjustment``."""

    def test_attaches_to_plain_object(self) -> None:
        """T15 — provenance attribute lands on a vanilla object."""
        from balance.interop._common import attach_balance_provenance

        class _Stub:
            pass

        target = _Stub()
        sample = _make_sample()
        attach_balance_provenance(target, sample)
        # ``_balance_adjustment`` is dynamically set by
        # ``attach_balance_provenance``; use ``getattr`` so Pyre does not
        # require a declared attribute on ``_Stub`` (which would defeat
        # the point of testing the side-channel attach behavior — the
        # ``hasattr`` early-return path inside the helper would skip the
        # assignment if a class-level attribute were declared).
        self.assertIs(sample, getattr(target, "_balance_adjustment", None))

    def test_idempotent_on_second_call(self) -> None:
        """T15 — second call does NOT clobber the original lineage."""
        from balance.interop._common import attach_balance_provenance

        class _Stub:
            pass

        target = _Stub()
        sample_a = _make_sample()
        sample_b = _make_sample()
        attach_balance_provenance(target, sample_a)
        attach_balance_provenance(target, sample_b)
        self.assertIs(sample_a, getattr(target, "_balance_adjustment", None))


class ValidateRowCountTest(unittest.TestCase):
    """§11.A — row-count guard catches ``na_action='drop'`` regressions."""

    def test_passes_when_counts_match(self) -> None:
        """T17 — equal counts: silent return (None)."""
        from balance.interop._common import validate_row_count

        s = _make_sample()
        # The function is documented to return ``None`` on a successful match
        # and to raise ``ValueError`` on mismatch (see _common.py). The
        # explicit assertion documents the success contract for the reader.
        self.assertIsNone(validate_row_count(s, len(s.df), ctx="test"))

    def test_raises_when_counts_differ(self) -> None:
        """T17 — mismatched counts surface a ``ValueError`` with ctx."""
        from balance.interop._common import validate_row_count

        s = _make_sample()
        with self.assertRaises(ValueError) as cm:
            validate_row_count(s, len(s.df) + 5, ctx="my_adapter")
        self.assertIn("my_adapter", str(cm.exception))


# ---------------------------------------------------------------------------
# diff-diff-specific tests (skipped when diff-diff isn't installed)
# ---------------------------------------------------------------------------


@unittest.skipUnless(_DIFF_DIFF_AVAILABLE, "diff-diff is not installed")
class ToSurveyDesignTest(unittest.TestCase):
    """§11.B — ``to_survey_design`` builds a ``diff_diff.SurveyDesign``."""

    def test_uses_weight_column_name(self) -> None:
        """T1 — adapter forwards the column NAME, not the Series."""
        from balance.interop import diff_diff as bd

        s = _make_sample()
        d: Any = bd.to_survey_design(s)
        # SurveyDesign.weights is the column name string.
        self.assertEqual("w", d.weights)

    def test_default_weight_type_is_pweight(self) -> None:
        """T3 — adapter defaults to ``weight_type='pweight'``."""
        from balance.interop import diff_diff as bd

        s = _make_sample()
        d: Any = bd.to_survey_design(s)
        self.assertEqual("pweight", d.weight_type)

    def test_design_columns_rejects_weights_key(self) -> None:
        """T8/T9 — ``design_columns`` cannot reset ``"weights"``."""
        from balance.interop import diff_diff as bd

        s = _make_sample()
        with self.assertRaises(ValueError) as cm:
            bd.to_survey_design(s, design_columns={"weights": "w"})
        self.assertIn("design_columns cannot set 'weights'", str(cm.exception))

    def test_design_columns_rejects_unknown_keys(self) -> None:
        """T13 — unknown SurveyDesign fields raise ``ValueError``."""
        from balance.interop import diff_diff as bd

        s = _make_sample()
        with self.assertRaises(ValueError) as cm:
            bd.to_survey_design(s, design_columns={"not_a_real_field": "anything"})
        self.assertIn("unknown SurveyDesign fields", str(cm.exception))


@unittest.skipUnless(_DIFF_DIFF_AVAILABLE, "diff-diff is not installed")
class ToPanelForDidTest(unittest.TestCase):
    """§11.B — ``to_panel_for_did`` wraps ``aggregate_survey``."""

    def test_uses_active_weight_with_history_column_name(self) -> None:
        from balance.interop import diff_diff as bd

        frame = pd.DataFrame(
            {
                "id": ["a", "b", "c", "d"],
                "unit": [1, 1, 2, 2],
                "t": [0, 0, 0, 0],
                "y": [1.0, 3.0, 3.0, 5.0],
                "w": [1.0] * 4,
            }
        )
        s = balance.Sample.from_frame(
            frame, id_column="id", weight_column="w", outcome_columns="y"
        )
        s.add_weight_column("weight_adjusted_1", pd.Series([0.5, 1.5, 0.5, 1.5]))
        s.set_active_weight("weight_adjusted_1")

        panel, design = bd.to_panel_for_did(s, by=["unit", "t"], outcomes="y")

        np.testing.assert_allclose(panel.sort_values("unit")["y_mean"], [2.5, 4.5])
        self.assertEqual(design.weight_type, "pweight")

    def test_accepts_history_names_for_panel_and_survey_design_columns(self) -> None:
        from balance.interop import diff_diff as bd

        frame = pd.DataFrame(
            {
                "id": list("abcd"),
                "weight_pre_adjust": [1, 1, 2, 2],
                "t": [0, 0, 0, 0],
                "weight_adjusted_1": [1.0, 3.0, 3.0, 5.0],
                "weight_adjusted_2": [10.0, 20.0, 30.0, 40.0],
                "weight_trimmed_1": [1, 1, 1, 1],
                "w": [1.0] * 4,
            }
        )
        s = balance.Sample.from_frame(
            frame, id_column="id", weight_column="w", standardize_types=False
        )

        panel, _ = bd.to_panel_for_did(
            s,
            by=["weight_pre_adjust", "t"],
            outcomes="weight_adjusted_1",
            covariates=["weight_adjusted_2"],
            design_columns={"strata": "weight_trimmed_1"},
        )

        np.testing.assert_allclose(panel["weight_adjusted_1_mean"], [2.0, 4.0])
        np.testing.assert_allclose(panel["weight_adjusted_2_mean"], [15.0, 35.0])

    def test_returns_two_tuple(self) -> None:
        """T11 — returns ``(panel_df, second_stage_design)``."""
        from balance.interop import diff_diff as bd

        s = _make_sample()
        # NOTE: only ``ImportError`` skips. Earlier revisions also swallowed
        # ``KeyError``, but a ``KeyError`` from ``aggregate_survey`` is a
        # genuine adapter contract regression (e.g. the adapter renamed
        # a column the upstream call still expects), not an "untestable
        # environment" signal — the adapter is the runtime contract with
        # diff-diff; we want CI to surface those, not skip them. We only
        # skip on ``ImportError`` to handle the rare build variant where
        # an optional cython sub-dependency of diff-diff is missing.
        # ``AssertionError``, ``AttributeError``, ``TypeError``, ``KeyError``
        # all fail the test.
        try:
            with _ignore_weight_normalization_warning():
                panel_df, second_stage = bd.to_panel_for_did(
                    s, by=["unit", "t"], outcomes="y"
                )
        except ImportError as e:
            self.skipTest(f"aggregate_survey unavailable in this build: {e}")
        self.assertIsInstance(panel_df, pd.DataFrame)
        # Second-stage weight column auto-named ``"{first_outcome}_weight"``.
        self.assertIn(second_stage.weights, panel_df.columns)

    def test_default_second_stage_weight_type_is_pweight(self) -> None:
        """T11 — ``second_stage_weights`` defaults to ``"pweight"``."""
        from balance.interop import diff_diff as bd

        s = _make_sample()
        # See note above re: narrow exception list (ImportError only).
        try:
            with _ignore_weight_normalization_warning():
                _, second_stage = bd.to_panel_for_did(s, by=["unit", "t"], outcomes="y")
        except ImportError as e:
            self.skipTest(f"aggregate_survey unavailable in this build: {e}")
        self.assertEqual("pweight", second_stage.weight_type)

    def test_panel_weights_match_direct_aggregate_survey(self) -> None:
        """T-NEW (numerical roundtrip) — panel weights produced by the adapter
        match those produced by a direct ``aggregate_survey`` call on the
        same toy sample. The adapter is a thin wrapper; this test guards
        against refactors that would silently change weight aggregation
        semantics (e.g. swapping which column becomes the active weight,
        forgetting to forward ``second_stage_weights``)."""
        import diff_diff as dd
        from balance.interop import diff_diff as bd

        s = _make_sample()
        try:
            with _ignore_weight_normalization_warning():
                adapter_panel, adapter_design = bd.to_panel_for_did(
                    s, by=["unit", "t"], outcomes="y"
                )
            # Direct route: replicate what to_panel_for_did does internally
            # (build first-stage SurveyDesign from s.weight_column, forward
            # the same second_stage_weights value, no history columns to
            # drop on this fixture).
            direct_design: Any = dd.SurveyDesign(
                weights="w", weight_type="pweight", lonely_psu="adjust"
            )
            direct_panel: pd.DataFrame
            with _ignore_weight_normalization_warning():
                direct_panel, _ = dd.aggregate_survey(
                    s.df,
                    by=["unit", "t"],
                    outcomes="y",
                    survey_design=direct_design,
                    second_stage_weights="pweight",
                )
        except ImportError as e:
            self.skipTest(f"aggregate_survey unavailable in this build: {e}")

        # Both routes must produce the same row count and the same
        # auto-generated weight column name (``{first_outcome}_weight``).
        self.assertEqual(len(adapter_panel), len(direct_panel))
        weight_col: str = adapter_design.weights
        self.assertIn(weight_col, direct_panel.columns)

        # Element-wise numerical agreement on the second-stage weight column,
        # after sorting by the join keys to remove ordering noise.
        adapter_sorted: pd.DataFrame = adapter_panel.sort_values(
            ["unit", "t"]
        ).reset_index(drop=True)
        direct_sorted: pd.DataFrame = direct_panel.sort_values(
            ["unit", "t"]
        ).reset_index(drop=True)
        np.testing.assert_allclose(
            adapter_sorted[weight_col].to_numpy(),
            direct_sorted[weight_col].to_numpy(),
            rtol=1e-12,
            atol=0.0,
        )

    def test_as_balance_diagnostic_uses_overall_att_fallback(self) -> None:
        from balance.interop import diff_diff as bd

        s = _make_sample()

        class R:
            def __init__(self) -> None:
                self.overall_att = 1.23
                self.se = 0.11

        out = bd.as_balance_diagnostic(s, R())
        self.assertEqual(out["att"], 1.23)

    def test_max_asmd_empty_path(self) -> None:
        from balance.interop.diff_diff import _max_per_covariate_asmd_post

        self.assertIsNone(_max_per_covariate_asmd_post(pd.DataFrame()))


class ValidateNonzeroWeightsTest(unittest.TestCase):
    """§11.A — ``validate_nonzero_weights`` rejects unusable weight vectors."""

    def test_passes_with_some_positive(self) -> None:
        """T-NEW — vector with at least one positive weight passes silently."""
        from balance.interop._common import validate_nonzero_weights

        df: pd.DataFrame = pd.DataFrame({"w": [0.0, 0.0, 0.5, 1.5]})
        # No exception, no return value -- mirrors validate_row_count contract.
        self.assertIsNone(validate_nonzero_weights(df, "w", ctx="my_adapter"))

    def test_raises_on_all_zero(self) -> None:
        """T-NEW — all-zero weights raise with an actionable message."""
        from balance.interop._common import validate_nonzero_weights

        df: pd.DataFrame = pd.DataFrame({"w": [0.0, 0.0, 0.0]})
        with self.assertRaises(ValueError) as cm:
            validate_nonzero_weights(df, "w", ctx="my_adapter")
        self.assertIn("my_adapter", str(cm.exception))
        self.assertIn("no positive entries", str(cm.exception))

    def test_raises_on_all_negative(self) -> None:
        """T-NEW — all-negative weights also raise (sum of squares is positive
        but the SurveyDesign still produces a meaningless fit)."""
        from balance.interop._common import validate_nonzero_weights

        df: pd.DataFrame = pd.DataFrame({"w": [-1.0, -2.0, -0.5]})
        with self.assertRaises(ValueError):
            validate_nonzero_weights(df, "w", ctx="my_adapter")

    def test_raises_on_mixed_sign_weights(self) -> None:
        """T-NEW (Copilot) — mixed-sign weights (e.g. ``[-1, 2]``) must also
        raise. The earlier guard checked only ``not (weights > 0).any()``,
        which was satisfied by the positive entry and let mixed-sign
        vectors through silently. Design weights are non-negative by
        contract (a negative entry usually points at the wrong column —
        a residual / centred / mean-deviation vector — not a design
        weight), so we now reject as soon as we see any negative entry
        before checking the positive-entry condition."""
        from balance.interop._common import validate_nonzero_weights

        df: pd.DataFrame = pd.DataFrame({"w": [-1.0, 2.0]})
        with self.assertRaises(ValueError) as cm:
            validate_nonzero_weights(df, "w", ctx="my_adapter")
        self.assertIn("negative", str(cm.exception))

    def test_raises_on_missing_column(self) -> None:
        """T-NEW — missing weight column fails fast with the same wording as
        ``drop_nan_weight_rows``."""
        from balance.interop._common import validate_nonzero_weights

        df: pd.DataFrame = pd.DataFrame({"x": [1.0, 2.0]})
        with self.assertRaises(ValueError) as cm:
            validate_nonzero_weights(df, "w", ctx="my_adapter")
        self.assertIn("not present in df.columns", str(cm.exception))


@unittest.skipUnless(_DIFF_DIFF_AVAILABLE, "diff-diff is not installed")
class FitDidTest(unittest.TestCase):
    """§11.B — ``fit_did`` resolves estimator and attaches provenance."""

    def test_preserves_active_weight_with_history_column_name(self) -> None:
        from balance.interop import diff_diff as bd

        s = _make_sample()
        s.add_weight_column("weight_pre_adjust", pd.Series(np.ones(len(s))))
        s.set_active_weight("weight_pre_adjust")

        result = bd.fit_did(
            s,
            estimator="CallawaySantAnna",
            outcome="y",
            time="t",
            unit="unit",
            treatment_first="first_treat",
        )

        att = bd.as_balance_diagnostic(s, result)["att"]
        self.assertTrue(np.isfinite(att))
        self.assertIs(getattr(result, "_balance_adjustment", None), s)

    def test_accepts_history_names_for_estimator_columns(self) -> None:
        from balance.interop import diff_diff as bd

        frame = _toy_balanced_panel().rename(
            columns={
                "y": "weight_pre_adjust",
                "t": "weight_adjusted_1",
                "unit": "weight_adjusted_2",
                "first_treat": "weight_trimmed_1",
            }
        )
        frame["w"] = 1.0
        s = balance.Sample.from_frame(
            frame,
            id_column="id",
            weight_column="w",
            outcome_columns="weight_pre_adjust",
        )

        result = bd.fit_did(
            s,
            outcome="weight_pre_adjust",
            time="weight_adjusted_1",
            unit="weight_adjusted_2",
            treatment_first="weight_trimmed_1",
        )

        att = bd.as_balance_diagnostic(s, result)["att"]
        self.assertTrue(np.isfinite(att))

    def test_preserves_history_names_for_estimator_specific_fit_columns(self) -> None:
        from balance.interop import diff_diff as bd

        class PartitionEstimator:
            def fit(
                self,
                data: pd.DataFrame,
                partition: str,
                controls: list[str],
                survey_design: object,
            ) -> pd.DataFrame:
                return data.assign(fitted_values=data[partition] + data[controls[0]])

        frame = _toy_balanced_panel().assign(
            weight_adjusted_1=lambda data: data["unit"] % 2,
            weight_trimmed_1=lambda data: data["x1"],
            weight_pre_adjust=1.0,
        )
        sample = balance.Sample.from_frame(
            frame, id_column="id", weight_column="w", outcome_columns="y"
        )

        with mock.patch.object(
            bd._require_diff_diff(),
            "PartitionEstimator",
            PartitionEstimator,
            create=True,
        ):
            result = bd.fit_did(
                sample,
                estimator="PartitionEstimator",
                outcome="y",
                time="t",
                unit="unit",
                partition="weight_adjusted_1",
                controls=["weight_trimmed_1"],
                preserve_adjustment=False,
            )

        assert isinstance(result, pd.DataFrame)
        self.assertNotIn("weight_pre_adjust", result.columns)
        self.assertNotIn("fitted_values", sample.df.columns)
        np.testing.assert_array_equal(
            result["fitted_values"],
            frame["weight_adjusted_1"] + frame["weight_trimmed_1"],
        )

    def test_did_routes_post_for_legacy_and_modern_estimators(self) -> None:
        from balance.interop import diff_diff as bd

        class LegacyDiD:
            def fit(
                self, data: pd.DataFrame, time: str, survey_design: object
            ) -> list[float]:
                return data[time].tolist()

        class ModernDiD:
            def fit(
                self,
                data: pd.DataFrame,
                post: str,
                survey_design: object,
                time: str | None = None,
            ) -> list[float]:
                if time is not None:
                    raise AssertionError("fit_did forwarded the deprecated time alias")
                return data[post].tolist()

        sample = balance.Sample.from_frame(
            _toy_balanced_panel().assign(weight_adjusted_1=1.0),
            id_column="id",
            weight_column="w",
            outcome_columns="y",
        )
        dd = bd._require_diff_diff()
        for estimator in (LegacyDiD, ModernDiD):
            with self.subTest(estimator=estimator.__name__):
                with mock.patch.object(dd, "DifferenceInDifferences", estimator):
                    self.assertEqual(
                        bd.fit_did(
                            sample,
                            estimator="DifferenceInDifferences",
                            outcome="y",
                            time="t",
                            unit="unit",
                            preserve_adjustment=False,
                        ),
                        sample.df["t"].tolist(),
                    )
                    self.assertEqual(
                        bd.fit_did(
                            sample,
                            estimator="DifferenceInDifferences",
                            outcome="y",
                            time="t",
                            unit="unit",
                            post="weight_adjusted_1",
                            preserve_adjustment=False,
                        ),
                        sample.df["weight_adjusted_1"].tolist(),
                    )

    def test_twfe_routes_static_post_and_event_study_time(self) -> None:
        from balance.interop import diff_diff as bd

        class ModernTWFE:
            def fit(
                self,
                data: pd.DataFrame,
                survey_design: object,
                time: str | None = None,
                post: str | None = None,
                event_study: bool = False,
            ) -> tuple[str | None, str | None]:
                return time, post

        sample = _make_sample()
        with mock.patch.object(
            bd._require_diff_diff(), "TwoWayFixedEffects", ModernTWFE
        ):
            for event_study, expected in ((False, (None, "t")), (True, ("t", None))):
                with self.subTest(event_study=event_study):
                    self.assertEqual(
                        bd.fit_did(
                            sample,
                            estimator="TwoWayFixedEffects",
                            outcome="y",
                            time="t",
                            unit="unit",
                            event_study=event_study,
                            preserve_adjustment=False,
                        ),
                        expected,
                    )

    def test_preserves_only_history_columns_named_in_a_fit_formula(self) -> None:
        from balance.interop import diff_diff as bd

        class FormulaEstimator:
            def fit(
                self, data: pd.DataFrame, formula: str, survey_design: object
            ) -> list[str]:
                return data.columns.tolist()

        frame = _toy_balanced_panel().assign(
            weight_adjusted_1=1.0, weight_adjusted_10=2.0, weight_trimmed_1=3.0
        )
        sample = balance.Sample.from_frame(
            frame, id_column="id", weight_column="w", outcome_columns="y"
        )
        with mock.patch.object(
            bd._require_diff_diff(), "FormulaEstimator", FormulaEstimator, create=True
        ):
            for quote in ("", "'", '"', "`"):
                with self.subTest(quote=quote):
                    columns = bd.fit_did(
                        sample,
                        estimator="FormulaEstimator",
                        outcome="y",
                        time="t",
                        unit="unit",
                        formula=(
                            f"y ~ unit * t + {quote}weight_adjusted_1{quote}"
                            ' + "unrelated weight_trimmed_1"'
                        ),
                        preserve_adjustment=False,
                    )
                    assert isinstance(columns, list)
                    self.assertIn("weight_adjusted_1", columns)
                    self.assertNotIn("weight_adjusted_10", columns)
                    self.assertNotIn("weight_trimmed_1", columns)

    def test_preserves_history_columns_used_inside_formula_terms(self) -> None:
        from balance.interop import diff_diff as bd

        class FormulaEstimator:
            def fit(
                self, data: pd.DataFrame, formula: str, survey_design: object
            ) -> list[str]:
                return data.columns.tolist()

        frame = _toy_balanced_panel().assign(
            weight_adjusted_1=1.0, weight_adjusted_10=2.0
        )
        sample = balance.Sample.from_frame(
            frame, id_column="id", weight_column="w", outcome_columns="y"
        )
        with mock.patch.object(
            bd._require_diff_diff(), "FormulaEstimator", FormulaEstimator, create=True
        ):
            for term in (
                "np.log(weight_adjusted_1)",
                "C(weight_adjusted_1)",
                "t - weight_adjusted_1",
                "t | weight_adjusted_1",
            ):
                with self.subTest(term=term):
                    columns = bd.fit_did(
                        sample,
                        estimator="FormulaEstimator",
                        outcome="y",
                        time="t",
                        unit="unit",
                        formula=f"y ~ unit + {term}",
                        preserve_adjustment=False,
                    )
                    assert isinstance(columns, list)
                    self.assertIn("weight_adjusted_1", columns)
                    self.assertNotIn("weight_adjusted_10", columns)

    def test_triple_difference_routes_period_by_adoption_mode(self) -> None:
        from balance.interop import diff_diff as bd

        class LegacyTripleDifference:
            def fit(self, data: pd.DataFrame, time: str, survey_design: object) -> str:
                return time

        class ModernTripleDifference:
            def fit(
                self,
                data: pd.DataFrame,
                survey_design: object,
                post: str | None = None,
                time: str | None = None,
                unit: str | None = None,
                first_treat: str | None = None,
            ) -> tuple[str | None, str | None, str | None, str | None]:
                return post, time, unit, first_treat

        dd = bd._require_diff_diff()
        sample = _make_sample()
        with mock.patch.object(dd, "TripleDifference", LegacyTripleDifference):
            self.assertEqual(
                bd.fit_did(
                    sample,
                    estimator="TripleDifference",
                    outcome="y",
                    time="t",
                    unit="unit",
                    post="post",
                    preserve_adjustment=False,
                ),
                "post",
            )

        with mock.patch.object(dd, "TripleDifference", ModernTripleDifference):
            self.assertEqual(
                bd.fit_did(
                    sample,
                    estimator="TripleDifference",
                    outcome="y",
                    time="t",
                    unit="unit",
                    post="post",
                    preserve_adjustment=False,
                ),
                ("post", None, None, None),
            )
            self.assertEqual(
                bd.fit_did(
                    sample,
                    estimator="TripleDifference",
                    outcome="y",
                    time="t",
                    unit="unit",
                    treatment_first="first_treat",
                    preserve_adjustment=False,
                ),
                (None, "t", "unit", "first_treat"),
            )

    def test_post_indicator_estimators_fit_with_installed_diff_diff(self) -> None:
        """DiD, static TWFE, and 2x2x2 DDD fit with the installed diff-diff.

        diff-diff 3.x before 3.9 names the 0/1 post column ``time``; later
        releases name it ``post`` and diff-diff 4 rejects ``time`` here.
        """
        from balance.interop import diff_diff as bd

        rng = np.random.default_rng(5)
        units = np.repeat(np.arange(24), 2)
        frame = pd.DataFrame(
            {
                "id": np.arange(48),
                "unit": units,
                "post": np.tile([0, 1], 24),
                "treated": units % 2,
                "partition": (units // 2) % 2,
                "w": np.repeat(rng.uniform(0.5, 2.0, size=24), 2),
            }
        )
        frame["y"] = rng.normal(size=48) + 2.0 * frame["treated"] * frame["post"]
        sample = balance.Sample.from_frame(
            frame, id_column="id", weight_column="w", outcome_columns="y"
        )

        # Without covariates, each estimate is a weighted difference of means.
        def change(rows: pd.DataFrame) -> float:
            post = rows["post"] == 1
            return float(
                np.average(rows.loc[post, "y"], weights=rows.loc[post, "w"])
                - np.average(rows.loc[~post, "y"], weights=rows.loc[~post, "w"])
            )

        treated = frame["treated"] == 1
        eligible = frame["partition"] == 1
        expected_did = change(frame[treated]) - change(frame[~treated])
        expected_ddd = (
            change(frame[treated & eligible])
            - change(frame[treated & ~eligible])
            - change(frame[~treated & eligible])
            + change(frame[~treated & ~eligible])
        )
        cases: tuple[tuple[str, dict[str, Any], float], ...] = (
            ("DifferenceInDifferences", {"treatment": "treated"}, expected_did),
            ("TwoWayFixedEffects", {"treatment": "treated"}, expected_did),
            (
                "TripleDifference",
                {"group": "treated", "partition": "partition"},
                expected_ddd,
            ),
        )
        for estimator, columns, expected in cases:
            with (
                self.subTest(estimator=estimator),
                warnings.catch_warnings(record=True) as caught,
            ):
                warnings.simplefilter("always")
                result: Any = bd.fit_did(
                    sample,
                    estimator=estimator,
                    outcome="y",
                    time="post",
                    unit="unit",
                    preserve_adjustment=False,
                    **columns,
                )
                self.assertAlmostEqual(float(result.att), expected, places=8)
                self.assertEqual(
                    [
                        str(warning.message)
                        for warning in caught
                        if issubclass(
                            warning.category, (DeprecationWarning, FutureWarning)
                        )
                        and "time=" in str(warning.message)
                    ],
                    [],
                )

    def test_attaches_balance_adjustment(self) -> None:
        """T15 — result carries ``_balance_adjustment`` for provenance.

        The attachment is the headline guarantee of ``preserve_adjustment``
        (the default for ``fit_did``), so this test enforces that exactly
        one of two things happens:

        1. ``_balance_adjustment`` is set on the result and points at the
           original ``Sample`` (the happy path for any result type that
           accepts ``setattr`` or has a writable ``__dict__``), OR
        2. ``attach_balance_provenance`` emits a ``UserWarning`` because
           the result type rejected both attachment paths (frozen
           dataclass / msgspec struct / read-only ``mappingproxy``).

        The previous formulation accepted ``None`` silently, which made the
        regression signal disappear when balance lineage stopped attaching
        on a real diff-diff result type.
        """
        from balance.interop import diff_diff as bd

        s = _make_sample()
        # See narrow-exception note in ToPanelForDidTest above. Real
        # AssertionError / TypeError / AttributeError from the estimator
        # should fail the test rather than silently skipping it -- the
        # whole point of this test is to catch regressions in the adapter
        # surface against diff-diff's runtime contract.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                # Use the staggered ``CallawaySantAnna`` estimator rather
                # than ``DifferenceInDifferences``: the simpler 2x2 DiD
                # estimator validates BOTH ``time`` and ``treatment`` as
                # binary 0/1 vectors (see
                # ``diff_diff.utils.validate_binary``), which is
                # incompatible with this multi-period staggered fixture.
                # Callaway-Sant'Anna is the natural fit for the ``first_treat``
                # cohort encoding the fixture already provides, and it
                # exercises the same provenance-attachment code path.
                res: object = bd.fit_did(
                    s,
                    estimator="CallawaySantAnna",
                    outcome="y",
                    time="t",
                    unit="unit",
                    treatment_first="first_treat",
                )
            except ImportError as e:
                # See ToPanelForDidTest comment — only ImportError is treated
                # as untestable-environment. KeyError / AssertionError / etc.
                # propagate so CI catches real adapter-contract regressions.
                self.skipTest(f"DiD fit unavailable in this build: {e}")
        attached: bool = getattr(res, "_balance_adjustment", None) is s
        provenance_warned: bool = any(
            issubclass(w.category, UserWarning)
            and "_balance_adjustment" in str(w.message)
            for w in caught
        )
        self.assertTrue(
            attached or provenance_warned,
            msg=(
                "fit_did(preserve_adjustment=True) must either attach "
                "`_balance_adjustment` to the result or emit a UserWarning "
                "explaining why it could not. Got neither -- provenance "
                "is silently broken."
            ),
        )

    def test_rejects_unknown_estimator(self) -> None:
        """A bad estimator name lists available classes without alias warnings."""
        from balance.interop import diff_diff as bd

        s = _make_sample()
        with (
            warnings.catch_warnings(record=True) as caught,
            self.assertRaises(ValueError) as cm,
        ):
            warnings.simplefilter("always")
            bd.fit_did(
                s,
                estimator="NotARealEstimator",
                outcome="y",
                time="t",
                unit="unit",
                treatment_first="first_treat",
            )
        self.assertIn("NotARealEstimator", str(cm.exception))
        self.assertIn("CallawaySantAnna", str(cm.exception))
        self.assertEqual(caught, [])

    def test_rejects_reserved_positional_kwargs(self) -> None:
        """T-NEW — kwargs that collide with positional / wired-in fit args
        raise ``TypeError`` with an actionable message rather than the
        cryptic ``TypeError: multiple values for argument 'data'`` that the
        unguarded splat would produce.

        Limited to names that genuinely flow through ``**estimator_kwargs``:
        ``data`` / ``df`` (would collide with the positional ``df`` argument
        passed to ``instance.fit(df, ...)``) and ``first_treat`` (the
        diff-diff column-name kwarg; fit_did exposes the same column via
        the ``treatment_first=`` adapter param). Names already in fit_did's
        explicit signature (``outcome``, ``time``, ``unit``, ``treatment``,
        ``covariates``) bind to those params during the user's call and
        never reach ``**estimator_kwargs``; Python's own
        "multiple values for argument" ``TypeError`` covers same-name
        duplicates before fit_did's body runs, so an adapter-level guard
        for those names would be dead code -- and a test for them would
        either pass for the wrong reason (no collision at all) or trigger
        Python's TypeError instead of the adapter's, defeating the purpose
        of the assertion.
        """
        from balance.interop import diff_diff as bd

        s = _make_sample()
        for reserved_kwarg in ("data", "df", "first_treat"):
            with self.subTest(reserved_kwarg=reserved_kwarg):
                with self.assertRaises(TypeError) as cm:
                    bd.fit_did(
                        s,
                        estimator="CallawaySantAnna",
                        outcome="y",
                        time="t",
                        unit="unit",
                        treatment_first="first_treat",
                        **{reserved_kwarg: "anything"},  # type: ignore[arg-type]
                    )
                self.assertIn(reserved_kwarg, str(cm.exception))
                self.assertIn("**estimator_kwargs", str(cm.exception))

    def test_rejects_all_zero_weights(self) -> None:
        """T-NEW — a Sample whose active weight column is all-zero raises
        ``ValueError`` at the seam rather than producing an inf / NaN fit."""
        from balance.interop import diff_diff as bd

        df: pd.DataFrame = _toy_balanced_panel()
        df["w"] = 0.0  # zero out every weight
        s = balance.Sample.from_frame(
            df, id_column="id", weight_column="w", outcome_columns=["y"]
        )
        with self.assertRaises(ValueError) as cm:
            bd.fit_did(
                s,
                estimator="CallawaySantAnna",
                outcome="y",
                time="t",
                unit="unit",
                treatment_first="first_treat",
            )
        self.assertIn("no positive entries", str(cm.exception))


@unittest.skipUnless(_DIFF_DIFF_AVAILABLE, "diff-diff is not installed")
class AsBalanceDiagnosticTest(unittest.TestCase):
    """§11.B — ``as_balance_diagnostic`` returns a flat dict."""

    def test_returns_flat_dict_with_required_keys(self) -> None:
        """T15 (cont.) — required keys present, missing values are ``None``."""
        from balance.interop import diff_diff as bd

        s = _make_sample()

        class _StubResult:
            att: float = 0.5
            se: float = 0.1
            conf_int: tuple[float, float] = (0.3, 0.7)
            n_obs: int = 24
            survey_metadata: object | None = None

        diag: dict[str, object] = bd.as_balance_diagnostic(s, _StubResult())
        for key in (
            "att",
            "se",
            "conf_int",
            "n_obs",
            "balance_kish_ess",
            "balance_design_effect",
            "diff_diff_design_effect",
            "diff_diff_effective_n",
            "diff_diff_sum_weights",
            "balance_asmd_max_post",
            "balance_asmd_mean_post",
        ):
            self.assertIn(key, diag)
        self.assertEqual(0.5, diag["att"])
        self.assertIsNone(diag["diff_diff_design_effect"])

    def test_propagates_diff_diff_metadata(self) -> None:
        """``diff_diff_design_effect`` etc. propagate from
        ``did_results.survey_metadata`` when present."""
        from balance.interop import diff_diff as bd

        s = _make_sample()

        class _Meta:
            design_effect: float = 1.7
            effective_n: float = 200.0
            sum_weights: float = 250.0

        class _StubResult:
            att: float = 0.0
            survey_metadata: _Meta = _Meta()

        diag: dict[str, object] = bd.as_balance_diagnostic(s, _StubResult())
        self.assertEqual(1.7, diag["diff_diff_design_effect"])
        self.assertEqual(200.0, diag["diff_diff_effective_n"])
        self.assertEqual(250.0, diag["diff_diff_sum_weights"])


# ---------------------------------------------------------------------------
# Import guard (always runs)
# ---------------------------------------------------------------------------


class ImportGuardTest(unittest.TestCase):
    """The ONLY test class that runs in both modes (with and without
    diff-diff). When diff-diff is available, the module imports cleanly;
    when missing, calling into it raises a helpful ImportError pointing
    users at the ``balance[did]`` extra."""

    def test_module_importable(self) -> None:
        """Importing the submodule must always succeed (lazy guard).

        Even without diff-diff installed, the module must import cleanly
        and expose its public symbols — only calls into the adapter
        functions raise. We assert on the public symbols rather than just
        on the module to validate the import did something meaningful.
        """
        from balance.interop import diff_diff as bd

        self.assertIsNotNone(bd)
        for name in (
            "to_survey_design",
            "to_panel_for_did",
            "fit_did",
            "as_balance_diagnostic",
        ):
            self.assertTrue(
                hasattr(bd, name),
                f"balance.interop.diff_diff is missing public symbol {name!r}",
            )

    @unittest.skipIf(
        _DIFF_DIFF_AVAILABLE,
        "this assertion only fires when diff-diff is missing",
    )
    def test_calling_without_diff_diff_raises(self) -> None:
        """Calling adapter functions without diff-diff installed raises
        a helpful ``ImportError`` citing ``pip install balance[did]``."""
        from balance.interop import diff_diff as bd

        df: pd.DataFrame = pd.DataFrame(
            {"id": [0, 1, 2], "x": [1.0, 2.0, 3.0], "w": [1.0, 1.0, 1.0]}
        )
        s = balance.Sample.from_frame(df, id_column="id", weight_column="w")
        with self.assertRaises(ImportError) as cm:
            bd.to_survey_design(s)
        self.assertIn("balance[did]", str(cm.exception))


class CommonAndSampleCoverageTest(unittest.TestCase):
    def test_sample_new_blocks_direct_call(self) -> None:
        from balance.sample_class import Sample

        with self.assertRaises((NotImplementedError, TypeError)) as cm:
            Sample()
        self.assertTrue(
            "Sample should not be constructed directly" in str(cm.exception)
            or "required positional" in str(cm.exception)
        )

    def test_sample_new_allows_internal_caller_path(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import patch

        from balance.sample_class import Sample

        stack = [
            SimpleNamespace(function="ignored"),
            SimpleNamespace(function="from_frame"),
        ]
        with patch("balance.sample_class.inspect.stack", return_value=stack):
            obj = Sample.__new__(Sample)
        self.assertIsInstance(obj, Sample)

    def test_drop_na_weights_missing_col_and_warn_drop(self) -> None:
        from balance.interop._common import drop_nan_weight_rows

        df = pd.DataFrame({"x": [1, 2], "w": [1.0, np.nan]})
        with self.assertRaisesRegex(ValueError, "not present"):
            drop_nan_weight_rows(df, "missing", ctx="ctx")
        with self.assertWarnsRegex(UserWarning, "dropping 1 row"):
            out = drop_nan_weight_rows(df, "w", ctx="ctx")
        self.assertEqual(len(out), 1)

    def test_validate_nonzero_weights_non_numeric(self) -> None:
        from balance.interop._common import validate_nonzero_weights

        with self.assertRaisesRegex(TypeError, "must be numeric"):
            validate_nonzero_weights(pd.DataFrame({"w": ["a", "b"]}), "w", ctx="ctx")

    def test_validate_row_count_nan_weight_path(self) -> None:
        from balance.interop._common import validate_row_count

        s = _make_sample()
        s.set_weights(pd.Series([np.nan] * len(s.df), index=s.df.index))
        with self.assertRaisesRegex(ValueError, "NaN entries"):
            validate_row_count(s, len(s.df), ctx="ctx")

    def test_attach_balance_provenance_fallback_warnings(self) -> None:
        from balance.interop._common import attach_balance_provenance

        s = _make_sample()

        class NoDict:
            __slots__ = ()

        with self.assertWarns(UserWarning):
            attach_balance_provenance(NoDict(), s)


class DiffDiffBranchCoverageTest(unittest.TestCase):
    def test_resolve_design_columns_reject_weight_type_and_non_string(self) -> None:
        from balance.interop.diff_diff import _resolve_design_columns

        s = _make_sample()
        with self.assertRaisesRegex(ValueError, "cannot set 'weight_type'"):
            _resolve_design_columns(s, {"weight_type": "aweight"})
        with self.assertRaisesRegex(ValueError, "must be strings"):
            _resolve_design_columns(s, {"strata": 1})

    def test_resolve_design_columns_missing_user_column_repr(self) -> None:
        from balance.interop.diff_diff import _resolve_design_columns

        s = _make_sample()
        with self.assertRaisesRegex(ValueError, "do not exist"):
            _resolve_design_columns(s, {"strata": "def_missing"})

    def test_require_diff_diff_import_error_branch(self) -> None:
        from balance.interop import diff_diff as bd

        original = bd._IMPORT_ERROR
        try:
            bd._IMPORT_ERROR = ImportError("boom")
            with self.assertRaises(ImportError):
                bd._require_diff_diff()
        finally:
            bd._IMPORT_ERROR = original

    def test_max_asmd_rows(self) -> None:
        from balance.interop.diff_diff import _max_per_covariate_asmd_post

        df = pd.DataFrame(
            {
                "metric": ["covar_main_asmd_adjusted", "covar_main_asmd_adjusted"],
                "var": ["x", "mean(asmd)"],
                "val": [0.2, 0.15],
            }
        )
        self.assertEqual(_max_per_covariate_asmd_post(df), 0.2)

    @unittest.skipUnless(_DIFF_DIFF_AVAILABLE, "requires diff_diff")
    def test_resolve_design_columns_autopopulates_psu(self) -> None:
        from balance.interop.diff_diff import _resolve_design_columns

        df = _toy_balanced_panel().copy()
        df["psu"] = 1
        s = balance.Sample.from_frame(
            df,
            id_column="id",
            weight_column="w",
            outcome_columns=["y"],
        )
        out = _resolve_design_columns(s, None)
        self.assertEqual(out.get("psu"), "psu")

    @unittest.skipUnless(_DIFF_DIFF_AVAILABLE, "requires diff_diff")
    def test_fit_did_overlap_and_missing_survey_design_warnings(self) -> None:
        import diff_diff as dd
        from balance.interop import diff_diff as bd

        s = _make_sample()

        class Est:
            def __init__(self, alpha: float = 0.0) -> None:
                self.alpha = alpha

            def fit(self, data: pd.DataFrame, alpha: float = 0.0) -> object:
                return object()

        old = getattr(dd, "TestOverlapEstimator", None)
        setattr(dd, "TestOverlapEstimator", Est)  # noqa: B010
        try:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                bd.fit_did(
                    s,
                    estimator="TestOverlapEstimator",
                    outcome="y",
                    time="t",
                    unit="unit",
                    treatment_first="first_treat",
                    covariates=["x1"],
                    alpha=0.1,
                )
            msgs = " ".join(str(x.message) for x in w)
            self.assertIn("appear in BOTH", msgs)
            self.assertIn("does not accept `survey_design`", msgs)
        finally:
            if old is None:
                delattr(dd, "TestOverlapEstimator")
            else:
                setattr(dd, "TestOverlapEstimator", old)  # noqa: B010


class CommonCoverageExtra(unittest.TestCase):
    def test_attach_balance_provenance_readonly_dict_warns(self) -> None:
        from balance.interop._common import attach_balance_provenance

        s = _make_sample()

        class ReadOnly:
            def __setattr__(self, name: str, value: object) -> None:
                raise AttributeError("frozen")

            @property
            def __dict__(self) -> dict[str, Any]:  # pyrefly: ignore[bad-override]
                class D(dict):
                    def __setitem__(self, k: object, v: object) -> None:
                        raise TypeError("ro")

                return D()

        with self.assertWarns(UserWarning):
            attach_balance_provenance(ReadOnly(), s)


class DiffDiffHelperLineCoverageTest(unittest.TestCase):
    def test_resolve_design_columns_autopopulates_psu_default(self) -> None:
        from balance.interop.diff_diff import _resolve_design_columns

        df = _toy_balanced_panel().copy()
        df["psu"] = 1
        s = balance.Sample.from_frame(
            df,
            id_column="id",
            weight_column="w",
            outcome_columns=["y"],
        )
        out = _resolve_design_columns(s, None)
        self.assertEqual(out.get("psu"), "psu")

    @unittest.skipUnless(_DIFF_DIFF_AVAILABLE, "requires diff_diff")
    def test_fit_did_rejects_survey_design_in_estimator_kwargs(self) -> None:
        from balance.interop import diff_diff as bd

        s = _make_sample()
        with self.assertRaisesRegex(
            TypeError, r"cannot be passed via `\*\*estimator_kwargs`"
        ):
            bd.fit_did(
                s,
                estimator="CallawaySantAnna",
                outcome="y",
                time="t",
                unit="unit",
                treatment_first="first_treat",
                survey_design="bad",  # goes through **estimator_kwargs
            )

    def test_extract_diag_metric_empty_and_bad_value_paths(self) -> None:
        from balance.interop.diff_diff import _scalar_from_diag

        df_empty = pd.DataFrame({"metric": ["a"], "var": ["x"], "val": [1.0]})
        self.assertIsNone(_scalar_from_diag(df_empty, "a", "missing"))

        df_bad = pd.DataFrame({"metric": ["a"], "var": ["x"], "val": ["oops"]})
        self.assertIsNone(_scalar_from_diag(df_bad, "a", "x"))

    def test_max_per_covariate_asmd_post_mean_only_returns_none(self) -> None:
        from balance.interop.diff_diff import _max_per_covariate_asmd_post

        df = pd.DataFrame(
            {
                "metric": ["covar_main_asmd_adjusted"],
                "var": ["mean(asmd)"],
                "val": [0.1],
            }
        )
        self.assertIsNone(_max_per_covariate_asmd_post(df))
