# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.


from __future__ import annotations

import unittest
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from balance.balancedf_class import (
    BalanceDFCovars,
    BalanceDFOutcomes,
    BalanceDFSource,
    BalanceDFWeights,
)
from balance.sample_class import Sample
from balance.sample_frame import SampleFrame
from balance.testutil import _SKLEARN_1_4_AVAILABLE, BalanceTestCase
from balance.util import _assert_type


class TestSampleFrame(BalanceTestCase):
    def test_direct_init_noop(self) -> None:
        # __init__ is a no-op; object is uninitialised (for deepcopy support)
        sf = SampleFrame.__new__(SampleFrame)
        sf.__init__()
        # No attributes set — just verifying it doesn't raise

    def test_create_basic(self) -> None:
        df = pd.DataFrame(
            {"id": [1, 2, 3], "x1": [10, 20, 30], "x2": [4, 5, 6], "w": [1.0, 1.0, 1.0]}
        )
        sf = SampleFrame._create(
            df=df,
            id_column="id",
            covar_columns=["x1", "x2"],
            weight_columns=["w"],
        )
        self.assertEqual(len(sf.df), 3)
        self.assertListEqual(sf._column_roles["covars"], ["x1", "x2"])
        self.assertListEqual(sf._column_roles["weights"], ["w"])
        self.assertListEqual(sf._column_roles["outcomes"], [])
        self.assertEqual(sf._weight_column_name, "w")

    def test_df_covars(self) -> None:
        df = pd.DataFrame({"id": [1, 2], "a": [10, 20], "b": [30, 40], "w": [1.0, 2.0]})
        sf = SampleFrame._create(
            df=df, id_column="id", covar_columns=["a", "b"], weight_columns=["w"]
        )
        covars = sf.df_covars
        self.assertListEqual(list(covars.columns), ["a", "b"])
        self.assertEqual(covars.shape, (2, 2))

    def test_df_weights(self) -> None:
        df = pd.DataFrame(
            {"id": [1, 2], "x": [10, 20], "w1": [1.0, 2.0], "w2": [3.0, 4.0]}
        )
        sf = SampleFrame._create(
            df=df, id_column="id", covar_columns=["x"], weight_columns=["w1", "w2"]
        )
        # Active weight is the first one
        self.assertListEqual(list(sf.df_weights.columns), ["w1"])

    def test_df_outcomes_none(self) -> None:
        df = pd.DataFrame({"id": [1], "x": [10], "w": [1.0]})
        sf = SampleFrame._create(
            df=df, id_column="id", covar_columns=["x"], weight_columns=["w"]
        )
        self.assertIsNone(sf.df_outcomes)

    def test_df_outcomes_present(self) -> None:
        df = pd.DataFrame({"id": [1, 2], "x": [10, 20], "w": [1.0, 1.0], "y": [5, 6]})
        sf = SampleFrame._create(
            df=df,
            id_column="id",
            covar_columns=["x"],
            weight_columns=["w"],
            outcome_columns=["y"],
        )
        self.assertIsNotNone(sf.df_outcomes)
        self.assertListEqual(list(sf.df_outcomes.columns), ["y"])

    def test_df_ignored_none(self) -> None:
        df = pd.DataFrame({"id": [1], "x": [10], "w": [1.0]})
        sf = SampleFrame._create(
            df=df, id_column="id", covar_columns=["x"], weight_columns=["w"]
        )
        self.assertIsNone(sf.df_ignored)

    def test_df_ignored_present(self) -> None:
        df = pd.DataFrame(
            {"id": [1, 2], "x": [10, 20], "w": [1.0, 1.0], "region": ["US", "UK"]}
        )
        sf = SampleFrame._create(
            df=df,
            id_column="id",
            covar_columns=["x"],
            weight_columns=["w"],
            ignored_columns=["region"],
        )
        self.assertIsNotNone(sf.df_ignored)
        self.assertListEqual(list(sf.df_ignored.columns), ["region"])

    def test_ignored_columns_none(self) -> None:
        df = pd.DataFrame({"id": [1, 2], "x": [10, 20], "w": [1.0, 1.0]})
        sf = SampleFrame._create(
            df=df, id_column="id", covar_columns=["x"], weight_columns=["w"]
        )
        self.assertIsNone(sf.df_ignored)

    def test_ignored_columns_present(self) -> None:
        df = pd.DataFrame(
            {"id": [1, 2], "x": [10, 20], "w": [1.0, 1.0], "region": ["US", "UK"]}
        )
        sf = SampleFrame._create(
            df=df,
            id_column="id",
            covar_columns=["x"],
            weight_columns=["w"],
            ignored_columns=["region"],
        )
        result = sf.df_ignored
        self.assertIsNotNone(result)
        self.assertListEqual(list(result.columns), ["region"])
        self.assertListEqual(list(result["region"]), ["US", "UK"])

    def test_id_series(self) -> None:
        df = pd.DataFrame({"id": [1, 2, 3], "x": [10, 20, 30], "w": [1.0, 1.0, 1.0]})
        sf = SampleFrame._create(
            df=df, id_column="id", covar_columns=["x"], weight_columns=["w"]
        )
        self.assertIsInstance(sf.id_series, pd.Series)
        self.assertListEqual(list(sf.id_series), [1, 2, 3])

    def test_df_returns_copy(self) -> None:
        df = pd.DataFrame({"id": [1, 2], "x": [10, 20], "w": [1.0, 1.0]})
        sf = SampleFrame._create(
            df=df, id_column="id", covar_columns=["x"], weight_columns=["w"]
        )
        df_copy = sf.df
        df_copy["x"] = [999, 999]
        # Internal state should be unchanged
        self.assertListEqual(list(sf.df["x"]), [10, 20])

    def test_create_copies_input_df(self) -> None:
        df = pd.DataFrame({"id": [1, 2], "x": [10, 20], "w": [1.0, 1.0]})
        sf = SampleFrame._create(
            df=df, id_column="id", covar_columns=["x"], weight_columns=["w"]
        )
        # Mutate the original DataFrame
        df["x"] = [999, 999]
        # Internal state should be unchanged
        self.assertListEqual(list(sf.df_covars["x"]), [10, 20])

    def test_repr(self) -> None:
        df = pd.DataFrame(
            {"id": [1, 2], "a": [10, 20], "b": [30, 40], "w": [1.0, 2.0], "y": [5, 6]}
        )
        sf = SampleFrame._create(
            df=df,
            id_column="id",
            covar_columns=["a", "b"],
            weight_columns=["w"],
            outcome_columns=["y"],
        )
        r = repr(sf)
        self.assertIn("2 observations", r)
        self.assertIn("2 covariates", r)
        self.assertIn("a,b", r)
        self.assertIn("id_column: id", r)
        self.assertIn("outcome_columns: y", r)


class TestSampleFrameMutableViewSafety(BalanceTestCase):
    """Verify that DataFrame/Series properties return copies, not views."""

    def _make_sf(self) -> SampleFrame:
        df = pd.DataFrame(
            {
                "id": ["1", "2", "3"],
                "a": [10.0, 20.0, 30.0],
                "b": [40.0, 50.0, 60.0],
                "weight": [1.0, 2.0, 1.5],
                "y": [5.0, 6.0, 7.0],
                "p_y": [0.3, 0.5, 0.7],
                "region": ["US", "UK", "CA"],
            }
        )
        return SampleFrame.from_frame(
            df,
            outcome_columns=["y"],
            outcomes_hat_columns=["p_y"],
            ignored_columns=["region"],
        )

    def test_df_covars_returns_copy(self) -> None:
        sf = self._make_sf()
        covars = sf.df_covars
        covars["a"] = [999.0, 999.0, 999.0]
        self.assertEqual(list(sf._df["a"]), [10.0, 20.0, 30.0])

    def test_df_weights_returns_copy(self) -> None:
        sf = self._make_sf()
        weights = sf.df_weights
        weights["weight"] = [999.0, 999.0, 999.0]
        self.assertEqual(list(sf._df["weight"]), [1.0, 2.0, 1.5])

    def test_df_outcomes_returns_copy(self) -> None:
        sf = self._make_sf()
        outcomes = sf.df_outcomes
        self.assertIsNotNone(outcomes)
        outcomes["y"] = [999.0, 999.0, 999.0]
        self.assertEqual(list(sf._df["y"]), [5.0, 6.0, 7.0])

    def test_df_ignored_returns_copy(self) -> None:
        sf = self._make_sf()
        ignored = sf.df_ignored
        self.assertIsNotNone(ignored)
        ignored["region"] = ["XX", "XX", "XX"]
        self.assertEqual(list(sf._df["region"]), ["US", "UK", "CA"])

    def test_id_series_returns_copy(self) -> None:
        sf = self._make_sf()
        ids = sf.id_series
        ids.iloc[0] = "MUTATED"
        self.assertEqual(sf._df[sf._id_column_name].iloc[0], "1")


class TestSampleFrameColumnRoleProperties(BalanceTestCase):
    def test_covar_columns(self) -> None:
        df = pd.DataFrame({"id": [1, 2], "a": [10, 20], "b": [30, 40], "w": [1.0, 2.0]})
        sf = SampleFrame._create(
            df=df, id_column="id", covar_columns=["a", "b"], weight_columns=["w"]
        )
        self.assertEqual(sf.covar_columns, ["a", "b"])

    def test_covar_columns_returns_copy(self) -> None:
        df = pd.DataFrame({"id": [1], "x": [10], "w": [1.0]})
        sf = SampleFrame._create(
            df=df, id_column="id", covar_columns=["x"], weight_columns=["w"]
        )
        result = sf.covar_columns
        result.append("injected")
        self.assertEqual(sf.covar_columns, ["x"])

    def test_weight_columns_all(self) -> None:
        df = pd.DataFrame({"id": [1], "x": [10], "w1": [1.0], "w2": [2.0]})
        sf = SampleFrame._create(
            df=df, id_column="id", covar_columns=["x"], weight_columns=["w1", "w2"]
        )
        self.assertEqual(sf.weight_columns_all, ["w1", "w2"])

    def test_weight_columns_all_returns_copy(self) -> None:
        df = pd.DataFrame({"id": [1], "x": [10], "w": [1.0]})
        sf = SampleFrame._create(
            df=df, id_column="id", covar_columns=["x"], weight_columns=["w"]
        )
        result = sf.weight_columns_all
        result.append("injected")
        self.assertEqual(sf.weight_columns_all, ["w"])

    def test_outcome_columns(self) -> None:
        df = pd.DataFrame({"id": [1], "x": [10], "w": [1.0], "y": [5]})
        sf = SampleFrame._create(
            df=df,
            id_column="id",
            covar_columns=["x"],
            weight_columns=["w"],
            outcome_columns=["y"],
        )
        self.assertEqual(sf.outcome_columns, ["y"])

    def test_outcome_columns_empty(self) -> None:
        df = pd.DataFrame({"id": [1], "x": [10], "w": [1.0]})
        sf = SampleFrame._create(
            df=df, id_column="id", covar_columns=["x"], weight_columns=["w"]
        )
        self.assertEqual(sf.outcome_columns, [])

    def test_outcome_columns_returns_copy(self) -> None:
        df = pd.DataFrame({"id": [1], "x": [10], "w": [1.0], "y": [5]})
        sf = SampleFrame._create(
            df=df,
            id_column="id",
            covar_columns=["x"],
            weight_columns=["w"],
            outcome_columns=["y"],
        )
        result = sf.outcome_columns
        result.append("injected")
        self.assertEqual(sf.outcome_columns, ["y"])

    def test_outcomes_hat_columns(self) -> None:
        df = pd.DataFrame({"id": [1], "x": [10], "w": [1.0], "p_y": [0.5]})
        sf = SampleFrame._create(
            df=df,
            id_column="id",
            covar_columns=["x"],
            weight_columns=["w"],
            outcomes_hat_columns=["p_y"],
        )
        self.assertEqual(sf.outcomes_hat_columns, ["p_y"])

    def test_outcomes_hat_columns_empty(self) -> None:
        df = pd.DataFrame({"id": [1], "x": [10], "w": [1.0]})
        sf = SampleFrame._create(
            df=df, id_column="id", covar_columns=["x"], weight_columns=["w"]
        )
        self.assertEqual(sf.outcomes_hat_columns, [])

    def test_outcomes_hat_columns_returns_copy(self) -> None:
        df = pd.DataFrame({"id": [1], "x": [10], "w": [1.0], "p_y": [0.5]})
        sf = SampleFrame._create(
            df=df,
            id_column="id",
            covar_columns=["x"],
            weight_columns=["w"],
            outcomes_hat_columns=["p_y"],
        )
        result = sf.outcomes_hat_columns
        result.append("injected")
        self.assertEqual(sf.outcomes_hat_columns, ["p_y"])

    def test_outcomes_hat_hard_removal_contract(self) -> None:
        """The rename removes the old public names outright (no alias)."""
        df = pd.DataFrame(
            {"id": ["1", "2"], "x": [10, 20], "weight": [1.0, 1.0], "p_y": [0.3, 0.7]}
        )
        sf = SampleFrame.from_frame(df, outcomes_hat_columns=["p_y"])
        # Renamed accessor works.
        self.assertEqual(sf.outcomes_hat_columns, ["p_y"])
        # Old property is gone (no alias, no FutureWarning).
        self.assertFalse(hasattr(sf, "predicted_outcome_columns"))
        # Old kwarg is removed outright -> TypeError. Passed via a str-keyed dict
        # (typed dict[str, object], so pyre can't validate the keys) so static
        # type checkers don't flag the intentionally-removed keyword.
        removed_kwarg: dict[str, Any] = {"predicted_outcome_columns": ["p_y"]}
        with self.assertRaises(TypeError):
            SampleFrame.from_frame(df, **removed_kwarg)

    def test_ignored_columns(self) -> None:
        df = pd.DataFrame({"id": [1], "x": [10], "w": [1.0], "region": ["US"]})
        sf = SampleFrame._create(
            df=df,
            id_column="id",
            covar_columns=["x"],
            weight_columns=["w"],
            ignored_columns=["region"],
        )
        self.assertEqual(sf.ignored_columns, ["region"])

    def test_ignored_columns_empty(self) -> None:
        df = pd.DataFrame({"id": [1], "x": [10], "w": [1.0]})
        sf = SampleFrame._create(
            df=df, id_column="id", covar_columns=["x"], weight_columns=["w"]
        )
        self.assertEqual(sf.ignored_columns, [])

    def test_ignored_columns_returns_copy(self) -> None:
        df = pd.DataFrame({"id": [1], "x": [10], "w": [1.0], "region": ["US"]})
        sf = SampleFrame._create(
            df=df,
            id_column="id",
            covar_columns=["x"],
            weight_columns=["w"],
            ignored_columns=["region"],
        )
        result = sf.ignored_columns
        result.append("injected")
        self.assertEqual(sf.ignored_columns, ["region"])

    def test_weight_column(self) -> None:
        df = pd.DataFrame({"id": [1], "x": [10], "w": [1.0]})
        sf = SampleFrame._create(
            df=df, id_column="id", covar_columns=["x"], weight_columns=["w"]
        )
        self.assertEqual(sf._weight_column_name, "w")

    def test_weight_column_none(self) -> None:
        df = pd.DataFrame({"id": [1], "x": [10]})
        sf = SampleFrame._create(
            df=df, id_column="id", covar_columns=["x"], weight_columns=[]
        )
        self.assertIsNone(sf._weight_column_name)

    def test_id_column_name(self) -> None:
        df = pd.DataFrame({"my_id": ["a", "b"], "x": [10, 20], "w": [1.0, 1.0]})
        sf = SampleFrame._create(
            df=df, id_column="my_id", covar_columns=["x"], weight_columns=["w"]
        )
        self.assertEqual(sf._id_column_name, "my_id")

    def test_id_column_name_from_frame(self) -> None:
        df = pd.DataFrame({"id": ["1", "2"], "x": [10, 20], "weight": [1.0, 1.0]})
        sf = SampleFrame.from_frame(df)
        self.assertEqual(sf._id_column_name, "id")


class TestSampleFrameFromFrame(BalanceTestCase):
    def test_standardization_preserves_integer_values(self) -> None:
        large = 2**53 + 1
        data = pd.DataFrame(
            {
                "id": ["a", "b"],
                "large": pd.Series([large, 1], dtype="int64"),
                "nullable": pd.array([large, pd.NA], dtype="Int64"),
                "medium": pd.Series([2**24 + 1, 1], dtype="int32"),
                "small": pd.Series([2**11 + 1, 1], dtype="int16"),
                "ordinary": pd.Series([3, 4], dtype="int32"),
            }
        )

        covariates = SampleFrame.from_frame(data).df_covars

        pd.testing.assert_series_equal(covariates["large"], data["large"])
        pd.testing.assert_series_equal(covariates["nullable"], data["nullable"])
        pd.testing.assert_series_equal(
            covariates["medium"], data["medium"].astype("float64")
        )
        pd.testing.assert_series_equal(
            covariates["small"], data["small"].astype("float32")
        )
        pd.testing.assert_series_equal(
            covariates["ordinary"], data["ordinary"].astype("float32")
        )

    def test_from_frame_auto_detect_id(self) -> None:
        df = pd.DataFrame(
            {"id": [1, 2, 3], "x": [10, 20, 30], "weight": [1.0, 1.0, 1.0]}
        )
        sf = SampleFrame.from_frame(df)
        self.assertEqual(list(sf.id_series), ["1", "2", "3"])

    def test_from_frame_explicit_id(self) -> None:
        df = pd.DataFrame({"my_id": ["a", "b"], "x": [10, 20], "weight": [1.0, 1.0]})
        sf = SampleFrame.from_frame(df, id_column="my_id")
        self.assertEqual(list(sf.id_series), ["a", "b"])

    def test_from_frame_auto_detect_weight(self) -> None:
        df = pd.DataFrame({"id": ["1", "2"], "x": [10, 20], "weight": [1.5, 2.5]})
        sf = SampleFrame.from_frame(df)
        self.assertAlmostEqual(sf.df_weights.iloc[0, 0], 1.5, places=5)
        self.assertAlmostEqual(sf.df_weights.iloc[1, 0], 2.5, places=5)

    def test_from_frame_auto_detect_weights_plural(self) -> None:
        df = pd.DataFrame({"id": ["1", "2"], "x": [10, 20], "weights": [1.5, 2.5]})
        sf = SampleFrame.from_frame(df)
        self.assertEqual(list(sf.df_weights.columns), ["weights"])

    def test_from_frame_default_weight(self) -> None:
        df = pd.DataFrame({"id": ["1", "2"], "x": [10, 20]})
        sf = SampleFrame.from_frame(df)
        self.assertAlmostEqual(sf.df_weights.iloc[0, 0], 1.0, places=5)
        self.assertAlmostEqual(sf.df_weights.iloc[1, 0], 1.0, places=5)
        self.assertEqual(list(sf.df_weights.columns), ["weight"])

    def test_from_frame_default_weight_no_standardize(self) -> None:
        df = pd.DataFrame({"id": ["1", "2"], "x": [10, 20]})
        sf = SampleFrame.from_frame(df, standardize_types=False)
        self.assertEqual(sf.df_weights.iloc[0, 0], 1)

    def test_from_frame_standardize_types(self) -> None:
        df = pd.DataFrame(
            {
                "id": ["1", "2", "3"],
                "x": pd.array([10, 20, 30], dtype="Int64"),
                "weight": [1.0, 1.0, 1.0],
            }
        )
        sf = SampleFrame.from_frame(df)
        # Int64 should be converted to float64
        self.assertEqual(sf.df_covars["x"].dtype, np.float64)

    def test_from_frame_pd_na_to_np_nan(self) -> None:
        df = pd.DataFrame(
            {
                "id": ["1", "2", "3"],
                "x": pd.array([10, pd.NA, 30], dtype="Int64"),
                "weight": [1.0, 1.0, 1.0],
            }
        )
        sf = SampleFrame.from_frame(df)
        # pd.NA should become np.nan
        self.assertTrue(np.isnan(sf.df_covars["x"].iloc[1]))

    def test_from_frame_null_id_raises(self) -> None:
        df = pd.DataFrame(
            {"id": [1, None, 3], "x": [10, 20, 30], "weight": [1.0, 1.0, 1.0]}
        )
        with self.assertRaises(ValueError):
            SampleFrame.from_frame(df)

    def test_from_frame_negative_weight_raises(self) -> None:
        df = pd.DataFrame({"id": ["1", "2"], "x": [10, 20], "weight": [1.0, -1.0]})
        with self.assertRaises(ValueError):
            SampleFrame.from_frame(df)

    def test_from_frame_null_weight_raises(self) -> None:
        df = pd.DataFrame({"id": ["1", "2"], "x": [10, 20], "weight": [1.0, None]})
        with self.assertRaises(ValueError):
            SampleFrame.from_frame(df)

    def test_from_frame_preserves_exact_nullable_integer_weights(self) -> None:
        df = pd.DataFrame(
            {
                "id": ["a", "b"],
                "x": [0.0, 1.0],
                "weight": pd.array([2**53 + 1, 1], dtype="Int64"),
            }
        )

        sample = SampleFrame.from_frame(df, id_column="id", weight_column="weight")

        pd.testing.assert_series_equal(sample.weight_series, df["weight"])
        self.assertEqual(sample.covars().mean().loc["self", "x"], 1 / (2**53 + 2))

    def test_from_frame_accepts_nullable_floating_point_weights(self) -> None:
        for dtype in ("Float32", "Float64"):
            for standardize_types in (False, True):
                with self.subTest(dtype=dtype, standardize_types=standardize_types):
                    df = pd.DataFrame(
                        {
                            "id": ["a", "b"],
                            "x": [10.0, 20.0],
                            "weight": pd.array([0.5, 1.5], dtype=dtype),
                        }
                    )
                    sample = SampleFrame.from_frame(
                        df,
                        id_column="id",
                        weight_column="weight",
                        standardize_types=standardize_types,
                    )
                    pd.testing.assert_series_equal(sample.weight_series, df["weight"])
                    self.assertEqual(sample.covars().mean().loc["self", "x"], 17.5)

    def test_from_frame_non_numeric_weight_raises(self) -> None:
        df = pd.DataFrame({"id": ["1", "2"], "x": [10, 20], "weight": ["a", "b"]})
        with self.assertRaises(ValueError):
            SampleFrame.from_frame(df)

    def test_from_frame_duplicate_id_raises(self) -> None:
        df = pd.DataFrame({"id": ["1", "1"], "x": [10, 20], "weight": [1.0, 1.0]})
        with self.assertRaises(ValueError):
            SampleFrame.from_frame(df)

    def test_from_frame_duplicate_id_allowed_when_unchecked(self) -> None:
        df = pd.DataFrame({"id": ["1", "1"], "x": [10, 20], "weight": [1.0, 1.0]})
        sf = SampleFrame.from_frame(df, check_id_uniqueness=False)
        self.assertEqual(len(sf.df), 2)

    def test_from_frame_covars_by_exclusion(self) -> None:
        df = pd.DataFrame(
            {
                "id": ["1", "2"],
                "a": [10, 20],
                "b": [30, 40],
                "weight": [1.0, 2.0],
                "y": [5, 6],
            }
        )
        sf = SampleFrame.from_frame(df, outcome_columns=["y"])
        self.assertListEqual(list(sf.df_covars.columns), ["a", "b"])

    def test_from_frame_explicit_covars(self) -> None:
        df = pd.DataFrame(
            {
                "id": ["1", "2"],
                "a": [10, 20],
                "b": [30, 40],
                "c": [50, 60],
                "weight": [1.0, 2.0],
            }
        )
        sf = SampleFrame.from_frame(df, covar_columns=["a", "b"])
        self.assertListEqual(list(sf.df_covars.columns), ["a", "b"])

    def test_from_frame_ignored_columns(self) -> None:
        df = pd.DataFrame(
            {
                "id": ["1", "2"],
                "a": [10, 20],
                "region": ["US", "UK"],
                "weight": [1.0, 2.0],
            }
        )
        sf = SampleFrame.from_frame(df, ignored_columns=["region"])
        self.assertIsNotNone(sf.df_ignored)
        self.assertListEqual(list(sf.df_ignored.columns), ["region"])
        # region should NOT be in covars
        self.assertNotIn("region", list(sf.df_covars.columns))

    def test_from_frame_missing_outcome_column_raises(self) -> None:
        df = pd.DataFrame({"id": ["1", "2"], "x": [10, 20], "weight": [1.0, 1.0]})
        with self.assertRaises(ValueError):
            SampleFrame.from_frame(df, outcome_columns=["nonexistent"])

    def test_from_frame_missing_outcomes_hat_column_raises(self) -> None:
        df = pd.DataFrame({"id": ["1", "2"], "x": [10, 20], "weight": [1.0, 1.0]})
        with self.assertRaises(ValueError):
            SampleFrame.from_frame(df, outcomes_hat_columns=["nonexistent"])

    def test_from_frame_missing_ignore_column_raises(self) -> None:
        df = pd.DataFrame({"id": ["1", "2"], "x": [10, 20], "weight": [1.0, 1.0]})
        with self.assertRaises(ValueError):
            SampleFrame.from_frame(df, ignored_columns=["nonexistent"])

    def test_from_frame_no_id_column_raises(self) -> None:
        df = pd.DataFrame({"x": [10, 20], "weight": [1.0, 1.0]})
        with self.assertRaises(ValueError):
            SampleFrame.from_frame(df)

    def test_from_frame_id_column_candidates(self) -> None:
        df = pd.DataFrame(
            {"respondent_id": ["a", "b"], "x": [10, 20], "weight": [1.0, 1.0]}
        )
        sf = SampleFrame.from_frame(df, id_column_candidates=["respondent_id"])
        self.assertEqual(list(sf.id_series), ["a", "b"])

    def test_from_frame_use_deepcopy_false(self) -> None:
        df = pd.DataFrame({"id": ["1", "2"], "x": [10, 20], "weight": [1.0, 1.0]})
        sf = SampleFrame.from_frame(df, use_deepcopy=False)
        # _create still copies, but the pre-processing doesn't deep-copy
        self.assertEqual(len(sf.df), 2)

    def test_from_frame_string_outcome(self) -> None:
        """Test that outcome_columns accepts a single string."""
        df = pd.DataFrame(
            {"id": ["1", "2"], "x": [10, 20], "weight": [1.0, 1.0], "y": [5, 6]}
        )
        sf = SampleFrame.from_frame(df, outcome_columns="y")
        self.assertIsNotNone(sf.df_outcomes)
        self.assertListEqual(list(sf.df_outcomes.columns), ["y"])

    def test_from_frame_equivalence_with_sample(self) -> None:
        """KEY TEST: SampleFrame.from_frame() and Sample.from_frame() produce
        equivalent data on the same input."""
        df = pd.DataFrame(
            {
                "id": [1, 2, 3, 4, 5],
                "age": [25, 30, 35, 40, 45],
                "gender": ["M", "F", "M", "F", "M"],
                "income": [50000.0, 60000.0, 70000.0, 80000.0, 90000.0],
                "weight": [1.0, 1.5, 0.8, 1.2, 1.1],
                "converted": [1, 0, 1, 0, 1],
            }
        )
        sample = Sample.from_frame(df, outcome_columns=["converted"])
        sf = SampleFrame.from_frame(df, outcome_columns=["converted"])

        # Covariates should match
        pd.testing.assert_frame_equal(sample.covars().df, sf.df_covars)

        # Weights should match
        pd.testing.assert_series_equal(
            sample.weight_series, sf.df_weights.iloc[:, 0], check_names=False
        )

        # IDs should match (both should be strings)
        pd.testing.assert_series_equal(
            sample.id_series, sf.id_series, check_names=False
        )

        # Outcomes should match
        pd.testing.assert_frame_equal(sample._outcome_columns, sf.df_outcomes)

    def test_from_frame_zero_weight_allowed(self) -> None:
        df = pd.DataFrame({"id": ["1", "2"], "x": [10, 20], "weight": [0.0, 1.0]})
        sf = SampleFrame.from_frame(df)
        self.assertAlmostEqual(sf.df_weights.iloc[0, 0], 0.0, places=5)

    def test_from_frame_overlapping_outcome_and_ignored_raises(self) -> None:
        """A column in both outcome_columns and ignored_columns raises ValueError."""
        df = pd.DataFrame(
            {"id": ["1", "2"], "x": [10, 20], "weight": [1.0, 1.0], "y": [5, 6]}
        )
        with self.assertRaisesRegex(
            ValueError, "appear in both 'outcomes' and 'ignored'"
        ):
            SampleFrame.from_frame(df, outcome_columns=["y"], ignored_columns=["y"])

    def test_from_frame_overlapping_covar_and_outcome_raises(self) -> None:
        """A column in both explicit covar_columns and outcome_columns raises ValueError."""
        df = pd.DataFrame(
            {"id": ["1", "2"], "x": [10, 20], "weight": [1.0, 1.0], "y": [5, 6]}
        )
        with self.assertRaisesRegex(
            ValueError, "appear in both 'covars' and 'outcomes'"
        ):
            SampleFrame.from_frame(df, covar_columns=["x", "y"], outcome_columns=["y"])


class TestSampleFrameDunderMethods(BalanceTestCase):
    def _make_sf(self) -> SampleFrame:
        df = pd.DataFrame({"id": [1, 2, 3], "x": [10, 20, 30], "w": [1.0, 1.0, 1.0]})
        return SampleFrame._create(
            df=df, id_column="id", covar_columns=["x"], weight_columns=["w"]
        )

    def test_len_returns_row_count(self) -> None:
        sf = self._make_sf()
        self.assertEqual(len(sf), 3)

    def test_len_empty_frame(self) -> None:
        df = pd.DataFrame({"id": [], "x": [], "w": []})
        sf = SampleFrame._create(
            df=df, id_column="id", covar_columns=["x"], weight_columns=["w"]
        )
        self.assertEqual(len(sf), 0)

    def test_deepcopy_produces_independent_copy(self) -> None:
        import copy

        sf = self._make_sf()
        sf2 = copy.deepcopy(sf)

        # Same values
        self.assertEqual(len(sf2), len(sf))
        self.assertListEqual(list(sf2._df["x"]), list(sf._df["x"]))

        # Independent data — mutating sf2's underlying df doesn't affect sf
        sf2._df.loc[0, "x"] = 999
        self.assertEqual(sf._df.loc[0, "x"], 10)

    def test_deepcopy_metadata_is_independent(self) -> None:
        import copy

        sf = self._make_sf()
        sf._column_roles["covars"].append("extra")
        sf2 = copy.deepcopy(sf)

        # Mutating sf2's column_roles doesn't affect sf
        sf2._column_roles["covars"].append("another")
        self.assertNotIn("another", sf._column_roles["covars"])

    def test_deepcopy_outcome_model_fit_dict_is_independent(self) -> None:
        """deepcopy shallow-copies the outcome model's ``fit`` mapping: a distinct
        dict container whose estimator VALUES are shared by identity, so mutating
        one frame's ``fit`` dict cannot leak into the other."""
        import copy

        from sklearn.linear_model import LinearRegression

        df = pd.DataFrame(
            {
                "id": [1, 2, 3, 4, 5, 6],
                "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                "y": [2.0, 4.1, 5.9, 8.2, 9.8, 12.1],
                "weight": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            }
        )
        sf = SampleFrame.from_frame(df, outcome_columns=["y"])
        sf.fit_outcome_model(model=LinearRegression())

        sf2 = copy.deepcopy(sf)
        orig_model = sf._outcome_model
        copy_model = sf2._outcome_model
        assert orig_model is not None
        assert copy_model is not None
        orig_fit = orig_model["fit"]
        copy_fit = copy_model["fit"]

        # (a) The two ``fit`` mappings are distinct container objects ...
        self.assertIsNot(copy_fit, orig_fit)
        # (b) ... but each fitted estimator VALUE is shared by identity.
        self.assertCountEqual(list(copy_fit), list(orig_fit))
        for col in orig_fit:
            self.assertIs(copy_fit[col], orig_fit[col])

        # (c) Mutating the copy's ``fit`` mapping does not affect the original's.
        copy_fit["_injected"] = None
        self.assertNotIn("_injected", orig_fit)
        del copy_fit["y"]
        self.assertIn("y", orig_fit)


class TestSampleFrameEdgeCases(BalanceTestCase):
    def test_from_frame_zero_rows(self) -> None:
        df = pd.DataFrame(
            {
                "id": pd.Series([], dtype="int64"),
                "x": pd.Series([], dtype="float64"),
                "weight": pd.Series([], dtype="float64"),
            }
        )
        sf = SampleFrame.from_frame(df, id_column="id", weight_column="weight")
        self.assertEqual(len(sf), 0)
        self.assertListEqual(list(sf.df_covars.columns), ["x"])
        self.assertEqual(sf.df_covars.shape[0], 0)

    def test_df_weights_empty_weight_columns(self) -> None:
        df = pd.DataFrame({"id": [1, 2], "x": [10, 20]})
        sf = SampleFrame._create(
            df=df, id_column="id", covar_columns=["x"], weight_columns=[]
        )
        w = sf.df_weights
        self.assertIsInstance(w, pd.DataFrame)
        self.assertEqual(w.shape[1], 0)

    def test_from_frame_outcomes_hat_column_missing_from_df(self) -> None:
        df = pd.DataFrame({"id": [1, 2], "x": [10.0, 20.0], "weight": [1.0, 1.0]})
        with self.assertRaises(ValueError):
            SampleFrame.from_frame(df, outcomes_hat_columns=["y_hat"])

    def test_skip_copy_optimization_preserves_isolation(self) -> None:
        # from_frame() passes _skip_copy=True to _create() since it already deep-copied.
        # Verify the resulting SampleFrame is still independent of the original DataFrame.
        df = pd.DataFrame(
            {"id": [1, 2, 3], "x": [10.0, 20.0, 30.0], "weight": [1.0, 1.0, 1.0]}
        )
        sf = SampleFrame.from_frame(df, id_column="id", weight_column="weight")
        # Mutate original df — sf must not be affected
        df.loc[0, "x"] = 999.0
        self.assertAlmostEqual(sf._df.loc[0, "x"], 10.0)


class TestSampleFrameWeightMetadata(BalanceTestCase):
    def _make_sf(self) -> SampleFrame:
        df = pd.DataFrame(
            {"id": ["1", "2", "3"], "x": [10, 20, 30], "weight": [1.0, 2.0, 1.5]}
        )
        return SampleFrame.from_frame(df)

    def test_weight_metadata_roundtrip(self) -> None:
        sf = self._make_sf()
        sf.set_weight_metadata("weight", {"method": "ipw", "max_iter": 100})
        meta = sf.weight_metadata("weight")
        self.assertEqual(meta, {"method": "ipw", "max_iter": 100})

    def test_weight_metadata_default_active(self) -> None:
        sf = self._make_sf()
        sf.set_weight_metadata("weight", {"method": "ipw"})
        # Calling without column should use active weight
        meta = sf.weight_metadata()
        self.assertEqual(meta, {"method": "ipw"})

    def test_weight_metadata_empty_when_unset(self) -> None:
        sf = self._make_sf()
        self.assertEqual(sf.weight_metadata(), {})

    def test_weight_metadata_invalid_column_raises(self) -> None:
        sf = self._make_sf()
        with self.assertRaises(ValueError) as ctx:
            sf.set_weight_metadata("nonexistent", {"key": "val"})
        self.assertIn("nonexistent", str(ctx.exception))

    def test_weight_metadata_empty_dict_stored(self) -> None:
        """Empty dict metadata should be stored (not treated as None)."""
        sf = self._make_sf()
        sf.set_weight_metadata("weight", {})
        meta = sf.weight_metadata("weight")
        self.assertEqual(meta, {})

    def test_set_active_weight(self) -> None:
        df = pd.DataFrame(
            {"id": [1, 2], "x": [10, 20], "w1": [1.0, 2.0], "w2": [3.0, 4.0]}
        )
        sf = SampleFrame._create(
            df=df, id_column="id", covar_columns=["x"], weight_columns=["w1", "w2"]
        )
        self.assertEqual(list(sf.df_weights.columns), ["w1"])
        sf.set_active_weight("w2")
        self.assertEqual(list(sf.df_weights.columns), ["w2"])

    def test_set_active_weight_invalid_raises(self) -> None:
        sf = self._make_sf()
        with self.assertRaises(ValueError) as ctx:
            sf.set_active_weight("nonexistent")
        self.assertIn("nonexistent", str(ctx.exception))

    def test_add_weight_column(self) -> None:
        sf = self._make_sf()
        sf.add_weight_column("w_adj", pd.Series([1.5, 1.5, 1.5]))
        self.assertListEqual(sf._column_roles["weights"], ["weight", "w_adj"])
        self.assertAlmostEqual(sf._df["w_adj"].iloc[0], 1.5, places=5)

    def test_add_weight_column_with_metadata(self) -> None:
        sf = self._make_sf()
        sf.add_weight_column(
            "w_adj", pd.Series([1.5, 1.5, 1.5]), metadata={"method": "rake"}
        )
        self.assertEqual(sf.weight_metadata("w_adj"), {"method": "rake"})

    def test_add_weight_column_with_empty_metadata(self) -> None:
        """Empty dict metadata should be stored, not silently skipped."""
        sf = self._make_sf()
        sf.add_weight_column("w_adj", pd.Series([1.5, 1.5, 1.5]), metadata={})
        self.assertEqual(sf.weight_metadata("w_adj"), {})

    def test_add_weight_column_duplicate_raises(self) -> None:
        sf = self._make_sf()
        with self.assertRaises(ValueError) as ctx:
            sf.add_weight_column("weight", pd.Series([1.0, 1.0, 1.0]))
        self.assertIn("already a weight column", str(ctx.exception))

    def test_add_weight_column_existing_non_weight_column_raises(self) -> None:
        """Adding a weight column whose name collides with an existing non-weight column."""
        sf = self._make_sf()
        with self.assertRaises(ValueError) as ctx:
            sf.add_weight_column("x", pd.Series([1.0, 1.0, 1.0]))
        self.assertIn("already exists in the DataFrame", str(ctx.exception))

    def test_add_weight_column_shorter_series_pads_with_nan(self) -> None:
        sf = self._make_sf()
        # Shorter Series is padded with NaN (supports na_action="drop")
        sf.add_weight_column("w_short", pd.Series([1.0, 1.0]))
        self.assertEqual(len(sf._df["w_short"]), 3)
        self.assertTrue(pd.isna(sf._df["w_short"].iloc[2]))

    def test_add_weight_column_longer_series_raises(self) -> None:
        sf = self._make_sf()
        with self.assertRaises(ValueError) as ctx:
            sf.add_weight_column("w_bad", pd.Series([1.0] * 5))
        self.assertIn("length", str(ctx.exception))

    def test_multiple_weight_columns_workflow(self) -> None:
        sf = self._make_sf()
        sf.set_weight_metadata("weight", {"method": "original"})
        sf.add_weight_column(
            "w_ipw", pd.Series([2.0, 0.5, 1.0]), metadata={"method": "ipw"}
        )
        sf.set_active_weight("w_ipw")
        self.assertEqual(list(sf.df_weights.columns), ["w_ipw"])
        self.assertEqual(len(sf._column_roles["weights"]), 2)
        self.assertEqual(sf.weight_metadata(), {"method": "ipw"})
        self.assertEqual(sf.weight_metadata("weight"), {"method": "original"})


class TestSampleFrameOutcomesHat(BalanceTestCase):
    """Data-model accessors + add_outcomes_hat_column for the outcomes_hat role."""

    def _make_sf(self) -> SampleFrame:
        df = pd.DataFrame(
            {
                "id": ["1", "2", "3", "4"],
                "age": [25.0, 30.0, 35.0, 40.0],
                "weight": [1.0, 1.0, 1.0, 1.0],
            }
        )
        return SampleFrame.from_frame(df)

    def test_df_outcomes_hat_none_when_empty(self) -> None:
        self.assertIsNone(self._make_sf().df_outcomes_hat)

    def test_add_outcomes_hat_column_example_snippet(self) -> None:
        # Mirrors the diff summary + docstring example.
        sf = self._make_sf()
        sf.add_outcomes_hat_column("happiness_hat", pd.Series([52.0, 58.0, 68.0, 79.0]))
        assert sf.df_outcomes_hat is not None
        self.assertEqual(
            sf.df_outcomes_hat["happiness_hat"].tolist(), [52.0, 58.0, 68.0, 79.0]
        )
        # Ŷ is registered under the outcomes_hat role, not as a covariate.
        self.assertEqual(list(sf.df_covars.columns), ["age"])
        self.assertEqual(sf.outcomes_hat_columns, ["happiness_hat"])

    def test_add_outcomes_hat_column_covariate_exclusion_after_add(self) -> None:
        sf = self._make_sf()
        sf.add_outcomes_hat_column("happiness_hat", pd.Series([1.0, 2.0, 3.0, 4.0]))
        self.assertNotIn("happiness_hat", sf.covar_columns)
        self.assertNotIn("happiness_hat", list(sf.df_covars.columns))

    def test__outcomes_hat_columns_returns_data(self) -> None:
        sf = self._make_sf()
        sf.add_outcomes_hat_column("happiness_hat", pd.Series([1.0, 2.0, 3.0, 4.0]))
        data = sf._outcomes_hat_columns
        assert data is not None
        self.assertIsInstance(data, pd.DataFrame)
        self.assertEqual(list(data.columns), ["happiness_hat"])

    def test__outcomes_hat_columns_none_when_empty(self) -> None:
        self.assertIsNone(self._make_sf()._outcomes_hat_columns)

    def test_df_outcomes_hat_returns_copy(self) -> None:
        sf = self._make_sf()
        sf.add_outcomes_hat_column("happiness_hat", pd.Series([1.0, 2.0, 3.0, 4.0]))
        out = sf.df_outcomes_hat
        assert out is not None
        out["happiness_hat"] = [9.0, 9.0, 9.0, 9.0]
        self.assertEqual(
            _assert_type(sf.df_outcomes_hat)["happiness_hat"].tolist(),
            [1.0, 2.0, 3.0, 4.0],
        )

    def test_add_outcomes_hat_column_with_metadata(self) -> None:
        sf = self._make_sf()
        sf.add_outcomes_hat_column(
            "happiness_hat",
            pd.Series([1.0, 2.0, 3.0, 4.0]),
            metadata={"learner": "manual"},
        )
        self.assertEqual(
            sf._prediction_metadata["happiness_hat"], {"learner": "manual"}
        )

    def test_add_outcomes_hat_column_duplicate_raises(self) -> None:
        sf = self._make_sf()
        sf.add_outcomes_hat_column("happiness_hat", pd.Series([1.0, 2.0, 3.0, 4.0]))
        with self.assertRaises(ValueError) as ctx:
            sf.add_outcomes_hat_column("happiness_hat", pd.Series([1.0, 2.0, 3.0, 4.0]))
        self.assertIn("already an outcomes_hat column", str(ctx.exception))

    def test_add_outcomes_hat_column_existing_column_raises(self) -> None:
        sf = self._make_sf()
        with self.assertRaises(ValueError) as ctx:
            sf.add_outcomes_hat_column("age", pd.Series([1.0, 2.0, 3.0, 4.0]))
        self.assertIn("already exists in the DataFrame", str(ctx.exception))

    def test_add_outcomes_hat_column_shorter_series_pads_nan(self) -> None:
        sf = self._make_sf()
        sf.add_outcomes_hat_column("happiness_hat", pd.Series([1.0, 2.0]))
        assert sf.df_outcomes_hat is not None
        self.assertEqual(len(sf.df_outcomes_hat["happiness_hat"]), 4)
        self.assertTrue(pd.isna(sf._df["happiness_hat"].iloc[2]))

    def test_add_outcomes_hat_column_longer_series_raises(self) -> None:
        sf = self._make_sf()
        with self.assertRaises(ValueError) as ctx:
            sf.add_outcomes_hat_column("happiness_hat", pd.Series([1.0] * 6))
        self.assertIn("length", str(ctx.exception))

    def test_add_outcomes_hat_column_non_hat_name_warns(self) -> None:
        sf = self._make_sf()
        self.assertWarnsRegexp(
            "naming convention",
            sf.add_outcomes_hat_column,
            "happiness_pred",
            pd.Series([1.0, 2.0, 3.0, 4.0]),
        )
        # The column is still registered despite the warning.
        self.assertEqual(sf.outcomes_hat_columns, ["happiness_pred"])

    def test_add_outcomes_hat_column_hat_name_does_not_warn(self) -> None:
        sf = self._make_sf()
        # A conventional "<outcome>_hat" name emits no log at all.
        self.assertNotWarns(
            sf.add_outcomes_hat_column,
            "happiness_hat",
            pd.Series([1.0, 2.0, 3.0, 4.0]),
        )

    def test_prediction_metadata_survives_deepcopy(self) -> None:
        import copy

        sf = self._make_sf()
        sf.add_outcomes_hat_column(
            "happiness_hat",
            pd.Series([1.0, 2.0, 3.0, 4.0]),
            metadata={"learner": "manual"},
        )
        sf2 = copy.deepcopy(sf)
        self.assertEqual(
            sf2._prediction_metadata["happiness_hat"], {"learner": "manual"}
        )
        # Independent copy: mutating sf2's metadata does not affect sf.
        sf2._prediction_metadata["happiness_hat"]["learner"] = "changed"
        self.assertEqual(sf._prediction_metadata["happiness_hat"]["learner"], "manual")

    def test_from_frame_stray_hat_column_warns(self) -> None:
        df = pd.DataFrame(
            {
                "id": ["1", "2"],
                "age": [25.0, 30.0],
                "weight": [1.0, 1.0],
                "happiness_hat": [0.3, 0.7],
            }
        )
        # Undeclared _hat column inferred as covariate -> warning.
        self.assertWarnsRegexp("_hat", SampleFrame.from_frame, df)

    def test_from_frame_declared_hat_column_does_not_warn(self) -> None:
        df = pd.DataFrame(
            {
                "id": ["1", "2"],
                "age": [25.0, 30.0],
                "weight": [1.0, 1.0],
                "happiness_hat": [0.3, 0.7],
            }
        )
        self.assertNotWarnsRegexp(
            "not declared as outcomes_hat_columns",
            SampleFrame.from_frame,
            df,
            outcomes_hat_columns=["happiness_hat"],
        )


class TestSampleFrameIntegration(BalanceTestCase):
    def test_full_lifecycle(self) -> None:
        """Exercise SampleFrame from construction through core features.

        This is the Phase 1 gate test verifying all SampleFrame features
        work together before proceeding to Phase 2 (BalanceFrame).

        Steps:
            1. Construction with auto-detection (id, weight, covars, outcomes)
            2. pd.NA → np.nan standardization
            3. Multiple weight columns with add/switch workflow
            4. Numerical equivalence with Sample.from_frame()
        """
        np.random.seed(2021)
        df = pd.DataFrame(
            {
                "id": range(100),
                "age": np.random.normal(40, 10, 100),
                "gender": np.random.choice(["M", "F"], 100),
                "income": np.random.uniform(20000, 100000, 100),
                "weight": np.random.uniform(0.5, 2.0, 100),
                "converted": np.random.binomial(1, 0.3, 100),
            }
        )

        # 1. Create with auto-detection
        sf = SampleFrame.from_frame(df, outcome_columns=["converted"])
        self.assertEqual(len(sf.df_covars.columns), 3)  # age, gender, income
        self.assertIsNotNone(sf.df_outcomes)

        # 2. Verify pd.NA handling
        df_with_na = df.copy()
        df_with_na.iloc[0, 1] = pd.NA
        sf_na = SampleFrame.from_frame(df_with_na, outcome_columns=["converted"])
        self.assertTrue(np.isnan(sf_na.df_covars.iloc[0, 0]))  # pd.NA became np.nan

        # 3. Multiple weight columns
        sf.add_weight_column("weight_adj", pd.Series(np.ones(100)), {"method": "test"})
        sf.set_active_weight("weight_adj")
        self.assertEqual(sf.df_weights.columns[0], "weight_adj")
        self.assertEqual(len(sf._column_roles["weights"]), 2)

        # 4. Numerical equivalence with Sample
        sample = Sample.from_frame(df, outcome_columns=["converted"])
        sf2 = SampleFrame.from_frame(df, outcome_columns=["converted"])
        pd.testing.assert_frame_equal(sample.covars().df, sf2.df_covars)


class TestSampleFrameBalanceDFSourceProtocol(BalanceTestCase):
    """Tests verifying SampleFrame satisfies the BalanceDFSource protocol."""

    def _make_sf(self) -> SampleFrame:
        df = pd.DataFrame(
            {
                "id": [1, 2, 3],
                "x": [10.0, 20.0, 30.0],
                "y": [5.0, 6.0, 7.0],
                "weight": [1.0, 2.0, 1.5],
            }
        )
        return SampleFrame.from_frame(df, outcome_columns=["y"])

    def test_isinstance_balancedf_source(self) -> None:
        """SampleFrame should satisfy BalanceDFSource isinstance check."""
        sf = self._make_sf()
        self.assertIsInstance(sf, BalanceDFSource)

    def test_weight_series_returns_series(self) -> None:
        sf = self._make_sf()
        wc = sf.weight_series
        self.assertIsInstance(wc, pd.Series)
        self.assertEqual(wc.tolist(), [1.0, 2.0, 1.5])

    def test_weight_series_returns_copy(self) -> None:
        sf = self._make_sf()
        wc = sf.weight_series
        wc.iloc[0] = 999.0
        self.assertAlmostEqual(sf.weight_series.iloc[0], 1.0, places=5)

    def test_weight_series_no_active_raises(self) -> None:
        df = pd.DataFrame({"id": [1], "x": [10.0]})
        sf = SampleFrame._create(
            df=df, id_column="id", covar_columns=["x"], weight_columns=[]
        )
        with self.assertRaises(ValueError):
            _ = sf.weight_series

    def test_id_series_returns_series(self) -> None:
        sf = self._make_sf()
        ic = sf.id_series
        self.assertIsInstance(ic, pd.Series)
        # from_frame casts id column to str
        self.assertEqual(ic.tolist(), ["1", "2", "3"])

    def test_links_default_empty(self) -> None:
        sf = self._make_sf()
        self.assertEqual(sf._links, {})
        self.assertIsInstance(sf._links, dict)

    def test_covar_columns_method(self) -> None:
        sf = self._make_sf()
        covars = sf._covar_columns()
        self.assertIsInstance(covars, pd.DataFrame)
        self.assertListEqual(list(covars.columns), ["x"])

    def test_covar_columns_method_returns_copy(self) -> None:
        sf = self._make_sf()
        covars = sf._covar_columns()
        covars["x"] = [999.0, 999.0, 999.0]
        self.assertAlmostEqual(sf._covar_columns()["x"].iloc[0], 10.0, places=5)

    def test_outcome_columns_property(self) -> None:
        sf = self._make_sf()
        oc = sf._outcome_columns
        self.assertIsNotNone(oc)
        self.assertListEqual(list(oc.columns), ["y"])

    def test_outcome_columns_none_when_no_outcomes(self) -> None:
        df = pd.DataFrame({"id": [1, 2], "x": [10.0, 20.0], "weight": [1.0, 1.0]})
        sf = SampleFrame.from_frame(df)
        self.assertIsNone(sf._outcome_columns)

    def test_set_weights_series(self) -> None:
        sf = self._make_sf()
        sf.set_weights(pd.Series([3.0, 4.0, 5.0]))
        self.assertEqual(sf.weight_series.tolist(), [3.0, 4.0, 5.0])

    def test_set_weights_float(self) -> None:
        sf = self._make_sf()
        sf.set_weights(2.5)
        self.assertEqual(sf.weight_series.tolist(), [2.5, 2.5, 2.5])

    def test_set_weights_casts_non_float_weight_column_to_float64(self) -> None:
        sf = self._make_sf()
        sf._df[sf._weight_column_name] = sf._df[sf._weight_column_name].astype("int64")
        sf.set_weights(pd.Series([3, 4, 5]))
        self.assertEqual(sf._df[sf._weight_column_name].dtype, np.float64)

    def test_set_weights_upcasts_float32_column_to_float64(self) -> None:
        sf = self._make_sf()
        sf._df[sf._weight_column_name] = sf._df[sf._weight_column_name].astype(
            "float32"
        )
        sf.set_weights(pd.Series([3.0, 4.0, 5.0], dtype="float32"))
        self.assertEqual(sf._df[sf._weight_column_name].dtype, np.float64)

    def test_set_weights_none_resets_to_one(self) -> None:
        sf = self._make_sf()
        sf.set_weights(None)
        self.assertEqual(sf.weight_series.tolist(), [1.0, 1.0, 1.0])

    def test_set_weights_length_mismatch_raises(self) -> None:
        sf = self._make_sf()
        with self.assertRaises(ValueError):
            sf.set_weights(pd.Series([1.0, 2.0]))

    def test_failed_set_weights_preserves_exact_integer_weights(self) -> None:
        sf = SampleFrame.from_frame(
            pd.DataFrame(
                {
                    "id": ["a", "b"],
                    "weight": np.array([2**53 + 1, 2**53 + 3], dtype="uint64"),
                },
                index=pd.Index([10, 20]),
            ),
            id_column="id",
            weight_column="weight",
        )
        original = sf.df

        with self.assertRaisesRegex(ValueError, "doesn't match DataFrame length"):
            sf.set_weights(pd.Series([1.0]))
        pd.testing.assert_frame_equal(sf.df, original)

        with self.assertRaises(ValueError):
            sf.set_weights(pd.Series(["bad", "2"], index=[10, 20]), use_index=True)
        pd.testing.assert_frame_equal(sf.df, original)

        sf.set_weights(pd.Series([2, 1], index=[20, 10]), use_index=True)
        pd.testing.assert_series_equal(
            sf.weight_series,
            pd.Series([1.0, 2.0], index=[10, 20], name="weight"),
        )

    def test_set_weights_no_active_raises(self) -> None:
        df = pd.DataFrame({"id": [1], "x": [10.0]})
        sf = SampleFrame._create(
            df=df, id_column="id", covar_columns=["x"], weight_columns=[]
        )
        with self.assertRaises(ValueError):
            sf.set_weights(pd.Series([1.0]))

    def test_set_weights_use_index_aligned(self) -> None:
        """use_index=True aligns weights by DataFrame index."""
        sf = self._make_sf()  # default index 0, 1, 2
        weights = pd.Series([10.0, 20.0, 30.0], index=[0, 1, 2])
        sf.set_weights(weights, use_index=True)
        self.assertEqual(sf.weight_series.tolist(), [10.0, 20.0, 30.0])

    def test_set_weights_use_index_partial_warns(self) -> None:
        """use_index=True warns when some DataFrame indices are missing from weights."""
        sf = self._make_sf()  # index 0, 1, 2
        weights = pd.Series([10.0, 20.0], index=[0, 1])  # missing index 2
        with self.assertLogs("balance", level="WARNING") as cm:
            sf.set_weights(weights, use_index=True)
        self.assertIn("missing some of the indices", cm.output[0])
        # Rows 0 and 1 updated, row 2 gets NaN (pandas index-alignment semantics)
        self.assertEqual(sf.weight_series.tolist()[0], 10.0)
        self.assertEqual(sf.weight_series.tolist()[1], 20.0)
        self.assertTrue(pd.isna(sf.weight_series.tolist()[2]))

    def test_set_weights_use_index_casts_float64(self) -> None:
        """use_index=True casts weights to float64."""
        sf = self._make_sf()
        weights = pd.Series([10, 20, 30], index=[0, 1, 2])  # int
        sf.set_weights(weights, use_index=True)
        self.assertEqual(sf._df[sf._weight_column_name].dtype, np.float64)

    def test_trim_returns_new_by_default(self) -> None:
        """trim() returns a new SampleFrame, leaving original unchanged."""
        sf = self._make_sf()
        # Give extreme weights to make trimming visible
        sf.set_weights(pd.Series([1.0, 1.0, 100.0]))
        sf2 = sf.trim(ratio=2)
        # Original unchanged
        self.assertEqual(sf.weight_series.tolist(), [1.0, 1.0, 100.0])
        # Trimmed copy has different weights
        self.assertTrue(sf2.weight_series.max() < 100.0)
        # History column present
        self.assertIn("weight_trimmed_1", sf2._df.columns)
        self.assertIn("weight_pre_adjust", sf2._df.columns)

    def test_trim_inplace(self) -> None:
        """trim(inplace=True) mutates self and returns self."""
        sf = self._make_sf()
        sf.set_weights(pd.Series([1.0, 1.0, 100.0]))
        result = sf.trim(ratio=2, inplace=True)
        self.assertIs(result, sf)
        self.assertTrue(sf.weight_series.max() < 100.0)
        self.assertIn("weight_trimmed_1", sf._df.columns)

    def test_failed_inplace_trim_preserves_weight_history(self) -> None:
        sf = self._make_sf()
        sf.set_weights(pd.Series([1.0, 1.0, 100.0]))
        original = sf.df
        original_weight_columns = sf.weight_columns_all

        with self.assertRaisesRegex(ValueError, "Only one of"):
            sf.trim(ratio=2, percentile=0.1, inplace=True)
        pd.testing.assert_frame_equal(sf.df, original)
        self.assertEqual(sf.weight_columns_all, original_weight_columns)

        sf.set_weights(pd.Series([2.0, 2.0, 200.0]))
        retry_weights = sf.weight_series
        sf.trim(ratio=2, inplace=True)
        self.assertEqual(
            sf.weight_columns_all,
            original_weight_columns + ["weight_pre_adjust", "weight_trimmed_1"],
        )
        pd.testing.assert_series_equal(
            sf.df["weight_pre_adjust"], retry_weights.rename("weight_pre_adjust")
        )

    def test_trim_global_action_number(self) -> None:
        """trim after adjust uses global action counter."""
        sf = self._make_sf()
        sf.set_weights(pd.Series([1.0, 1.0, 100.0]))
        # Simulate an adjust by adding weight_adjusted_1
        sf.add_weight_column("weight_adjusted_1", sf.weight_series.copy())
        sf2 = sf.trim(ratio=2)
        # Should be weight_trimmed_2 (not _1, since adjusted_1 exists)
        self.assertIn("weight_trimmed_2", sf2._df.columns)
        self.assertNotIn("weight_trimmed_1", sf2._df.columns)

    def test_trim_percentile(self) -> None:
        """trim with percentile works."""
        sf = self._make_sf()
        sf.set_weights(pd.Series([1.0, 50.0, 100.0]))
        sf2 = sf.trim(percentile=0.3, keep_sum_of_weights=False)
        # Weights should be winsorized
        self.assertTrue(sf2.weight_series.max() <= 100.0)
        self.assertIn("weight_trimmed_1", sf2._df.columns)

    def test_links_returns_empty_dict(self) -> None:
        """SampleFrame._links is a read-only property that returns {}."""
        import copy

        sf1 = self._make_sf()
        self.assertEqual(sf1._links, {})
        sf_copy = copy.deepcopy(sf1)
        self.assertEqual(sf_copy._links, {})

    def test_balancedf_covars_with_sample_frame(self) -> None:
        """BalanceDFCovars should work when constructed with a SampleFrame."""
        sf = self._make_sf()
        covars = BalanceDFCovars(sf)
        self.assertListEqual(list(covars.df.columns), ["x"])

    def test_balancedf_weights_with_sample_frame(self) -> None:
        """BalanceDFWeights should work when constructed with a SampleFrame."""
        sf = self._make_sf()
        weights = BalanceDFWeights(sf)
        deff = weights.design_effect()
        self.assertIsInstance(deff, float)

    def test_balancedf_outcomes_with_sample_frame(self) -> None:
        """BalanceDFOutcomes should work when constructed with a SampleFrame."""
        sf = self._make_sf()
        outcomes = BalanceDFOutcomes(sf)
        self.assertIsNotNone(outcomes.df)


class TestSampleFrameFromSample(BalanceTestCase):
    def test_from_sample_basic(self) -> None:
        df = pd.DataFrame(
            {"id": [1, 2, 3], "x": [10.0, 20.0, 30.0], "weight": [1.0, 2.0, 1.5]}
        )
        sample = Sample.from_frame(df)
        sf = SampleFrame.from_sample(sample)
        self.assertEqual(sf._id_column_name, "id")
        self.assertEqual(sf._column_roles["covars"], ["x"])
        self.assertEqual(sf._column_roles["weights"], ["weight"])
        self.assertEqual(sf._weight_column_name, "weight")
        self.assertEqual(len(sf._df), 3)

    def test_from_sample_with_outcomes(self) -> None:
        df = pd.DataFrame(
            {
                "id": ["a", "b"],
                "x": [1.0, 2.0],
                "y": [0.5, 0.8],
                "weight": [1.0, 1.0],
            }
        )
        sample = Sample.from_frame(df, outcome_columns=["y"])
        sf = SampleFrame.from_sample(sample)
        self.assertEqual(sf._column_roles["outcomes"], ["y"])
        self.assertEqual(sf._column_roles["covars"], ["x"])
        self.assertIsNotNone(sf.df_outcomes)
        assert sf.df_outcomes is not None
        self.assertEqual(list(sf.df_outcomes.columns), ["y"])

    def test_from_sample_with_ignored_columns(self) -> None:
        df = pd.DataFrame(
            {
                "id": ["a", "b"],
                "x": [1.0, 2.0],
                "extra": ["foo", "bar"],
                "weight": [1.0, 1.0],
            }
        )
        sample = Sample.from_frame(df, ignored_columns=["extra"])
        sf = SampleFrame.from_sample(sample)
        self.assertEqual(sf._column_roles["ignored"], ["extra"])
        self.assertEqual(sf._column_roles["covars"], ["x"])

    def test_from_sample_preserves_data(self) -> None:
        df = pd.DataFrame(
            {"id": [1, 2, 3], "x": [10.0, 20.0, 30.0], "weight": [1.0, 2.0, 3.0]}
        )
        sample = Sample.from_frame(df)
        sf = SampleFrame.from_sample(sample)
        self.assertEqual(list(sf.df_covars["x"]), [10.0, 20.0, 30.0])
        self.assertEqual(list(sf.df_weights["weight"]), [1.0, 2.0, 3.0])

    def test_from_sample_independence(self) -> None:
        df = pd.DataFrame({"id": [1, 2], "x": [10.0, 20.0], "weight": [1.0, 2.0]})
        sample = Sample.from_frame(df)
        sf = SampleFrame.from_sample(sample)
        # Modify SampleFrame data, Sample should be unaffected
        sf._df.iloc[0, sf._df.columns.get_loc("x")] = 999.0
        self.assertAlmostEqual(sample._df["x"].iloc[0], 10.0, places=5)

    def test_from_sample_type_error(self) -> None:
        with self.assertRaises(TypeError):
            SampleFrame.from_sample("not a sample")

    def test_from_sample_roundtrip_covars_match(self) -> None:
        df = pd.DataFrame(
            {
                "id": [1, 2, 3],
                "age": [25.0, 30.0, 35.0],
                "income": [50000.0, 60000.0, 70000.0],
                "weight": [1.0, 1.5, 2.0],
                "y": [0.1, 0.2, 0.3],
            }
        )
        sample = Sample.from_frame(df, outcome_columns=["y"])
        sf = SampleFrame.from_sample(sample)
        self.assertEqual(
            sorted(sf._column_roles["covars"]), sorted(sample._covar_columns_names())
        )

    def test_from_sample_no_outcomes(self) -> None:
        df = pd.DataFrame({"id": [1, 2], "x": [10.0, 20.0], "weight": [1.0, 1.0]})
        sample = Sample.from_frame(df)
        sf = SampleFrame.from_sample(sample)
        self.assertIsNone(sf.df_outcomes)
        self.assertEqual(sf._column_roles["outcomes"], [])

    def test_from_sample_preserves_outcomes_hat_role(self) -> None:
        df = pd.DataFrame(
            {
                "id": ["1", "2", "3"],
                "age": [25.0, 30.0, 35.0],
                "weight": [1.0, 1.0, 1.0],
                "p_y": [0.3, 0.5, 0.7],
            }
        )
        sample = Sample.from_frame(df, outcomes_hat_columns=["p_y"])
        sf = SampleFrame.from_sample(sample)
        # Round-trip carries the outcomes_hat role through...
        self.assertEqual(sf.outcomes_hat_columns, ["p_y"])
        assert sf.df_outcomes_hat is not None
        self.assertEqual(list(sf.df_outcomes_hat.columns), ["p_y"])
        # ...and the Ŷ column does NOT leak into the covariates.
        self.assertEqual(sf.covar_columns, ["age"])
        self.assertNotIn("p_y", sf.covar_columns)

    def test_from_frame_duplicate_columns_raises(self) -> None:
        df = pd.DataFrame([[1, 2, 3]], columns=["id", "x", "x"])
        with self.assertRaises(ValueError) as ctx:
            SampleFrame.from_frame(df, id_column="id")
        self.assertIn("duplicate column names", str(ctx.exception))


class TestSampleFrameFromFrameEdgeCases(BalanceTestCase):
    """Edge case tests for SampleFrame.from_frame() boundary conditions."""

    def test_zero_row_dataframe(self) -> None:
        """SampleFrame from an empty DataFrame should work."""
        df = pd.DataFrame(
            {
                "id": pd.Series([], dtype="str"),
                "x": pd.Series([], dtype="float64"),
                "weight": pd.Series([], dtype="float64"),
            }
        )
        sf = SampleFrame.from_frame(df, id_column="id", weight_column="weight")
        self.assertEqual(sf.df.shape[0], 0)
        self.assertEqual(sf.covar_columns, ["x"])

    def test_single_row_dataframe(self) -> None:
        """SampleFrame from a single-row DataFrame should work."""
        df = pd.DataFrame({"id": ["a"], "x": [1.0], "weight": [1.0]})
        sf = SampleFrame.from_frame(df, id_column="id", weight_column="weight")
        self.assertEqual(sf.df.shape[0], 1)

    def test_unicode_column_names(self) -> None:
        """SampleFrame should handle unicode column names."""
        df = pd.DataFrame({"id": ["1", "2"], "äge": [25.0, 30.0], "wëight": [1.0, 1.0]})
        sf = SampleFrame.from_frame(df, id_column="id", weight_column="wëight")
        self.assertEqual(sf.covar_columns, ["äge"])

    def test_weight_as_outcome_raises(self) -> None:
        """Weight column used as outcome should raise ValueError."""
        df = pd.DataFrame({"id": ["1", "2"], "x": [1.0, 2.0], "weight": [1.0, 1.0]})
        with self.assertRaises(ValueError):
            SampleFrame.from_frame(
                df,
                id_column="id",
                weight_column="weight",
                outcome_columns=["weight"],
            )


class TestSampleFrameUncoveredLines(BalanceTestCase):
    """Tests targeting specific uncovered lines in sample_frame.py."""

    def test_from_frame_outcomes_hat_columns_string(self) -> None:
        """outcomes_hat_columns as a string is normalised to a list."""
        df = pd.DataFrame(
            {"id": ["1", "2"], "x": [10, 20], "weight": [1.0, 1.0], "p_y": [0.3, 0.7]}
        )
        sf = SampleFrame.from_frame(df, outcomes_hat_columns="p_y")
        self.assertEqual(sf.outcomes_hat_columns, ["p_y"])

    def test_from_frame_missing_covar_columns_raises(self) -> None:
        """Line 402: ValueError when explicit covar_columns are not in df."""
        df = pd.DataFrame({"id": ["1", "2"], "x": [10, 20], "weight": [1.0, 1.0]})
        with self.assertRaises(ValueError) as ctx:
            SampleFrame.from_frame(df, covar_columns=["nonexistent"])
        self.assertIn("nonexistent", str(ctx.exception))

    def test_from_frame_covar_includes_id_warns(self) -> None:
        """Line 444: warns when explicit covariates include the id column."""
        df = pd.DataFrame({"id": ["1", "2"], "x": [10, 20], "weight": [1.0, 1.0]})
        with self.assertLogs("balance", level="WARNING") as cm:
            SampleFrame.from_frame(df, covar_columns=["x", "id"])
        self.assertTrue(
            any("id or weight columns" in msg for msg in cm.output),
            f"Expected warning about id/weight in covars, got: {cm.output}",
        )

    def test_weight_column_property_returns_column_name(self) -> None:
        """weight_column returns the active weight column name without warning."""
        df = pd.DataFrame({"id": ["1", "2"], "x": [10, 20], "weight": [1.0, 1.0]})
        sf = SampleFrame.from_frame(df)
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            self.assertEqual(sf.weight_column, "weight")

    def test_id_column_property_returns_column_name(self) -> None:
        """id_column returns the ID column name without warning."""
        df = pd.DataFrame({"id": ["1", "2"], "x": [10, 20], "weight": [1.0, 1.0]})
        sf = SampleFrame.from_frame(df)
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            self.assertEqual(sf.id_column, "id")

    def test_set_weights_use_index_non_series_raises(self) -> None:
        """Line 899: TypeError when use_index=True but weights is not a Series."""
        df = pd.DataFrame(
            {"id": ["1", "2", "3"], "x": [10, 20, 30], "weight": [1.0, 1.0, 1.0]}
        )
        sf = SampleFrame.from_frame(df)
        with self.assertRaises(TypeError) as ctx:
            # pyrefly: ignore [bad-argument-type]
            sf.set_weights(np.array([1.0, 2.0, 3.0]), use_index=True)
        self.assertIn("use_index=True requires a pandas Series", str(ctx.exception))

    def test_rename_weight_column_bad_old_name(self) -> None:
        """Lines 1214-1218: rename_weight_column raises when old_name is not a weight column."""
        df = pd.DataFrame({"id": ["1", "2"], "x": [10, 20], "weight": [1.0, 2.0]})
        sf = SampleFrame.from_frame(df)
        with self.assertRaisesRegex(ValueError, "is not a weight column"):
            sf.rename_weight_column("nonexistent", "new_weight")

    def test_rename_weight_column_new_name_exists(self) -> None:
        """Lines 1219-1223: rename_weight_column raises when new_name already exists in df."""
        df = pd.DataFrame({"id": ["1", "2"], "x": [10, 20], "weight": [1.0, 2.0]})
        sf = SampleFrame.from_frame(df)
        with self.assertRaisesRegex(ValueError, "already exists"):
            sf.rename_weight_column("weight", "x")

    def test_rename_weight_column(self) -> None:
        """Lines 1214-1234: rename_weight_column updates df, roles, pointer, metadata."""
        df = pd.DataFrame({"id": ["1", "2"], "x": [10, 20], "weight": [1.0, 2.0]})
        sf = SampleFrame.from_frame(df)
        sf.set_weight_metadata("weight", {"method": "ipw"})
        sf.rename_weight_column("weight", "w_new")
        # Old column gone, new column present
        self.assertNotIn("weight", sf._df.columns)
        self.assertIn("w_new", sf._df.columns)
        # Column roles updated
        self.assertIn("w_new", sf._column_roles["weights"])
        self.assertNotIn("weight", sf._column_roles["weights"])
        # Active weight pointer updated
        self.assertEqual(sf._weight_column_name, "w_new")
        # Metadata migrated
        self.assertEqual(sf.weight_metadata("w_new"), {"method": "ipw"})

    def test_from_sample_no_id_raises(self) -> None:
        """Line 1362: ValueError when Sample has no id_column."""
        from unittest.mock import MagicMock

        sample = MagicMock(spec=Sample)
        sample.id_series = None
        with self.assertRaises(ValueError) as ctx:
            SampleFrame.from_sample(sample)
        self.assertIn("id_column", str(ctx.exception))

    def test_from_sample_no_weight_raises(self) -> None:
        """Line 1366: ValueError when Sample has no weight_column."""
        from unittest.mock import MagicMock

        sample = MagicMock(spec=Sample)
        sample.id_series = pd.Series(["1"], name="id")
        sample.weight_series = None
        with self.assertRaises(ValueError) as ctx:
            SampleFrame.from_sample(sample)
        self.assertIn("weight_column", str(ctx.exception))

    def test_from_sample_no_dataframe_raises(self) -> None:
        """Line 1380: ValueError when Sample has no DataFrame."""
        from unittest.mock import MagicMock

        sample = MagicMock(spec=Sample)
        sample.id_series = pd.Series(["1"], name="id")
        sample.weight_series = pd.Series([1.0], name="weight")
        sample._outcome_columns = None
        sample._ignored_column_names = []
        sample._covar_columns_names.return_value = ["x"]
        sample._df = None
        with self.assertRaises(ValueError) as ctx:
            SampleFrame.from_sample(sample)
        self.assertIn("no DataFrame", str(ctx.exception))


class TestSampleFrameFitOutcomeModel(BalanceTestCase):
    """fit_outcome_model / predict_outcomes / fit_predict_outcomes + storage."""

    def _make_sf(
        self, n: int = 40, *, outcome: str = "happiness", binary: bool = False
    ) -> SampleFrame:
        rng = np.random.default_rng(0)
        age = rng.normal(50, 10, n)
        if binary:
            y = (age > np.median(age)).astype(float)
        else:
            y = age + rng.normal(0, 1, n)
        df = pd.DataFrame(
            {
                "id": [str(i) for i in range(n)],
                "age": age,
                "grp": rng.choice(["a", "b"], n),
                outcome: y,
                "weight": rng.uniform(0.5, 2.0, n),
            }
        )
        return SampleFrame.from_frame(df, outcome_columns=[outcome])

    def test_fit_outcome_model_example_snippet(self) -> None:
        # Mirrors the diff summary + docstring example.
        sf = self._make_sf()
        returned = sf.fit_outcome_model(model="auto")
        # inplace default -> mutates and returns self.
        self.assertIs(returned, sf)
        self.assertEqual(_assert_type(sf.outcome_model)["method"], "outcome_model")
        # fit does NOT persist Ŷ.
        self.assertIsNone(sf.df_outcomes_hat)
        # predict persists "<outcome>_hat".
        sf.predict_outcomes()
        assert sf.df_outcomes_hat is not None
        preds = sf.df_outcomes_hat["happiness_hat"].tolist()
        self.assertEqual(len(preds), 40)
        self.assertTrue(all(np.isfinite(preds)))

    def test_fit_stores_model_but_no_yhat(self) -> None:
        sf = self._make_sf()
        sf.fit_outcome_model(model="auto")
        self.assertIsNotNone(sf.outcome_model)
        self.assertEqual(sf.outcomes_hat_columns, [])
        self.assertIsNone(sf.df_outcomes_hat)

    def test_outcome_model_none_before_fit(self) -> None:
        self.assertIsNone(self._make_sf().outcome_model)

    def test_predict_outcomes_persists_yhat(self) -> None:
        sf = self._make_sf()
        sf.fit_outcome_model(model="auto")
        result = sf.predict_outcomes()
        self.assertEqual(list(result.columns), ["happiness_hat"])
        self.assertIn("happiness_hat", sf.outcomes_hat_columns)
        # Ŷ is not a covariate.
        self.assertNotIn("happiness_hat", sf.covar_columns)

    def test_predict_outcomes_no_populate_does_not_persist(self) -> None:
        sf = self._make_sf()
        sf.fit_outcome_model(model="auto")
        result = sf.predict_outcomes(populate=False)
        self.assertEqual(list(result.columns), ["happiness_hat"])
        self.assertEqual(sf.outcomes_hat_columns, [])

    def test_fit_predict_outcomes_does_both(self) -> None:
        sf = self._make_sf()
        result = sf.fit_predict_outcomes(model="auto")
        self.assertEqual(_assert_type(sf.outcome_model)["method"], "outcome_model")
        self.assertEqual(list(result.columns), ["happiness_hat"])
        self.assertIn("happiness_hat", sf.outcomes_hat_columns)

    def test_predict_before_fit_raises(self) -> None:
        sf = self._make_sf()
        with self.assertRaises(ValueError) as ctx:
            sf.predict_outcomes()
        self.assertIn("no outcome model has been fit", str(ctx.exception))

    def test_fit_no_outcome_columns_raises(self) -> None:
        df = pd.DataFrame({"id": ["1", "2"], "age": [25.0, 30.0], "weight": [1.0, 1.0]})
        sf = SampleFrame.from_frame(df)
        with self.assertRaises(ValueError) as ctx:
            sf.fit_outcome_model(model="auto")
        self.assertIn("at least one outcome column", str(ctx.exception))

    def test_fit_unknown_outcome_column_raises(self) -> None:
        sf = self._make_sf()
        with self.assertRaises(ValueError) as ctx:
            sf.fit_outcome_model(model="auto", outcome_columns=["not_a_col"])
        self.assertIn("not registered outcome columns", str(ctx.exception))

    def test_inplace_false_returns_copy(self) -> None:
        sf = self._make_sf()
        fitted = sf.fit_outcome_model(model="auto", inplace=False)
        self.assertIsNot(fitted, sf)
        # Original untouched.
        self.assertIsNone(sf.outcome_model)
        self.assertEqual(_assert_type(fitted.outcome_model)["method"], "outcome_model")

    def test_refit_preserves_stale_yhat_with_refresh_warning(self) -> None:
        sf = self._make_sf()
        sf.fit_predict_outcomes(model="auto")
        before = _assert_type(sf.df_outcomes_hat).copy(deep=True)
        with self.assertLogs("balance", level="WARNING") as logs:
            sf.fit_outcome_model(model="auto")
        self.assertEqual(sf.outcomes_hat_columns, ["happiness_hat"])
        pd.testing.assert_frame_equal(_assert_type(sf.df_outcomes_hat), before)
        self.assertIn("happiness_hat", " ".join(logs.output))
        self.assertIn("frame.predict_outcomes()", " ".join(logs.output))

    def test_predict_twice_replaces_column(self) -> None:
        sf = self._make_sf()
        sf.fit_outcome_model(model="auto")
        sf.predict_outcomes()
        # Predicting again should drop+re-add, not raise on duplicate.
        sf.predict_outcomes()
        self.assertEqual(sf.outcomes_hat_columns, ["happiness_hat"])

    def test_missing_y_rows_dropped_fit_succeeds(self) -> None:
        sf = self._make_sf()
        # Introduce a missing outcome value.
        sf._df.loc[0, "happiness"] = np.nan
        # Fit still succeeds; the missing-Y row is dropped and weights realign.
        sf.fit_outcome_model(model="auto", weighted=True)
        self.assertEqual(_assert_type(sf.outcome_model)["method"], "outcome_model")
        # perf n reflects the retained (complete-outcome) rows.
        self.assertEqual(_assert_type(sf.outcome_model)["perf"]["happiness"]["n"], 39)
        self.assertEqual(_assert_type(sf.outcome_model)["weighted"], True)

    def test_weighted_fit_drops_the_missing_outcome_row_with_a_duplicate_index(
        self,
    ) -> None:
        from sklearn.linear_model import LinearRegression

        frame = pd.DataFrame(
            {
                "id": ["a", "b", "c", "d"],
                "x": [0.0, 1.0, 2.0, 3.0],
                "y": [0.0, np.nan, 4.0, 0.0],
                "weight": [1.0, 100.0, 1.0, 2.0],
            },
            index=pd.Index([10, 10, 20, 30]),
        )
        sf = SampleFrame.from_frame(
            frame, id_column="id", weight_column="weight", outcome_columns="y"
        )

        sf.fit_outcome_model(model=LinearRegression(), weighted=True)
        predictions = sf.predict_outcomes(populate=False)

        self.assertEqual(_assert_type(sf.outcome_model)["perf"]["y"]["n"], 3)
        pd.testing.assert_index_equal(predictions.index, frame.index)
        np.testing.assert_allclose(predictions["y_hat"], [1.0] * len(frame))

    def test_unweighted_fit(self) -> None:
        sf = self._make_sf()
        sf.fit_outcome_model(model="auto", weighted=False)
        self.assertEqual(_assert_type(sf.outcome_model)["weighted"], False)

    def test_deepcopy_preserves_outcome_model_and_shares_estimator(self) -> None:
        import copy

        sf = self._make_sf()
        sf.fit_outcome_model(model="auto")
        sf2 = copy.deepcopy(sf)
        # The model is preserved across deepcopy.
        self.assertIsNotNone(sf2.outcome_model)
        self.assertEqual(sf2.outcome_model["method"], "outcome_model")
        # The fitted estimator is reference-shared (immutable post-fit), not
        # deep-cloned, by identity.
        for col in _assert_type(sf.outcome_model)["fit"]:
            self.assertIs(
                sf2.outcome_model["fit"][col],
                _assert_type(sf.outcome_model)["fit"][col],
            )

    def test_deepcopy_without_model_is_none(self) -> None:
        import copy

        sf = self._make_sf()
        sf2 = copy.deepcopy(sf)
        self.assertIsNone(sf2.outcome_model)

    def test_fit_outcome_model_positional_rejected(self) -> None:
        sf = self._make_sf()
        # model is keyword-only; a positional arg must be a TypeError.
        with self.assertRaises(TypeError):
            # pyre-ignore[19]: intentionally passing a positional arg.
            sf.fit_outcome_model("auto")

    def test_predict_outcomes_positional_rejected(self) -> None:
        sf = self._make_sf()
        sf.fit_outcome_model(model="auto")
        with self.assertRaises(TypeError):
            # pyre-ignore[19]: intentionally passing a positional arg.
            sf.predict_outcomes(sf)

    def test_predict_outcomes_on_data(self) -> None:
        sf = self._make_sf()
        sf.fit_outcome_model(model="auto")
        other = self._make_sf(n=10)
        result = sf.predict_outcomes(data=other, populate=False)
        # Predictions align to the OTHER frame's covariate rows.
        self.assertEqual(len(result), 10)
        self.assertEqual(list(result.columns), ["happiness_hat"])

    def test_predict_outcomes_data_populate_true_requires_matching_index(self) -> None:
        # Persisting a different frame's predictions onto self is only safe when
        # the row indices match exactly (add_outcomes_hat_column assigns equal-
        # length values positionally, so a same-length/different-index frame
        # would silently misalign).
        sf = self._make_sf()
        sf.fit_outcome_model(model="auto")

        # Same length, DIFFERENT row index -> must raise.
        mismatched = self._make_sf()
        mismatched._df.index = pd.RangeIndex(1000, 1000 + len(mismatched._df))
        with self.assertRaises(ValueError) as ctx:
            sf.predict_outcomes(data=mismatched, populate=True)
        self.assertIn("same row index", str(ctx.exception))

        # Matching row index -> allowed (persists onto self).
        aligned = self._make_sf()
        sf.predict_outcomes(data=aligned, populate=True)
        assert sf.df_outcomes_hat is not None
        self.assertIn("happiness_hat", sf.df_outcomes_hat.columns)

    def test_predict_outcomes_rejects_reordered_ids_with_matching_duplicate_index(
        self,
    ) -> None:
        df = pd.DataFrame(
            {
                "id": ["a", "b", "c"],
                "x": [10.0, 20.0, 30.0],
                "y": [2.0, 6.0, 9.0],
                "weight": [1.0, 1.0, 1.0],
            },
            index=pd.Index([8, 8, 9]),
        )
        sample = SampleFrame.from_frame(
            df, id_column="id", weight_column="weight", outcome_columns="y"
        )
        sample.fit_outcome_model()
        reordered = SampleFrame.from_frame(
            df.iloc[[1, 0, 2]],
            id_column="id",
            weight_column="weight",
            outcome_columns="y",
        )
        self.assertTrue(sample.df.index.equals(reordered.df.index))

        with self.assertRaisesRegex(ValueError, "unit IDs in the same order"):
            sample.predict_outcomes(data=reordered, populate=True)

        self.assertIsNone(sample.df_outcomes_hat)
        self.assertEqual(
            len(sample.predict_outcomes(data=reordered, populate=False)), 3
        )

    def test_binary_outcome_predict_proba(self) -> None:
        sf = self._make_sf(binary=True)
        sf.fit_predict_outcomes(model="auto")
        self.assertEqual(
            _assert_type(sf.outcome_model)["prediction_kind"]["happiness"], "proba"
        )
        assert sf.df_outcomes_hat is not None
        proba = sf.df_outcomes_hat["happiness_hat"]
        # Probabilities are in [0, 1].
        self.assertTrue(((proba >= 0.0) & (proba <= 1.0)).all())

    def test_fit_predict_outcomes_ignores_inplace_kwarg(self) -> None:
        # fit_predict_outcomes always fits in place; a stray inplace= is dropped.
        sf = self._make_sf()
        result = sf.fit_predict_outcomes(model="auto", inplace=False)
        self.assertEqual(_assert_type(sf.outcome_model)["method"], "outcome_model")
        self.assertEqual(list(result.columns), ["happiness_hat"])

    def test_docstring_four_row_fixture_runs(self) -> None:
        # The 4-row fixture used verbatim in the method docstrings must run.
        df = pd.DataFrame(
            {
                "id": ["1", "2", "3", "4"],
                "age": [25.0, 30.0, 35.0, 40.0],
                "happiness": [50.0, 55.0, 65.0, 80.0],
                "weight": [1.0, 1.0, 1.0, 1.0],
            }
        )
        sf = SampleFrame.from_frame(df, outcome_columns=["happiness"])
        self.assertIsNone(sf.outcome_model)
        self.assertIs(sf.fit_outcome_model(model="auto"), sf)
        self.assertEqual(_assert_type(sf.outcome_model)["method"], "outcome_model")
        self.assertIsNone(sf.df_outcomes_hat)
        preds = sf.predict_outcomes()
        self.assertEqual(list(preds.columns), ["happiness_hat"])
        self.assertIn("happiness_hat", sf.outcomes_hat_columns)

    def test_default_fit_is_unweighted(self) -> None:
        # weighted defaults to False: the fit ignores the design weight.
        sf = self._make_sf()
        sf.fit_outcome_model()
        self.assertFalse(_assert_type(sf.outcome_model)["weighted"])

    def test_variables_subset_restricts_covariates(self) -> None:
        # variables= limits the model inputs X to the named covariate subset.
        sf = self._make_sf()
        sf.fit_outcome_model(variables=["age"])
        cols = _assert_type(sf.outcome_model)["X_matrix_columns"]
        # Only 'age' feeds the model; the 'grp' covariate is excluded.
        self.assertTrue(any("age" in str(c) for c in cols))
        self.assertFalse(any("grp" in str(c) for c in cols))
        # Predict still works end-to-end: replay projects the full covars down
        # to the fitted 'age'-only design.
        preds = sf.predict_outcomes(populate=False)["happiness_hat"]
        self.assertEqual(len(preds), 40)
        self.assertTrue(np.all(np.isfinite(preds)))

    def test_variables_unknown_raises(self) -> None:
        sf = self._make_sf()
        with self.assertRaises(ValueError) as ctx:
            sf.fit_outcome_model(variables=["not_a_covar"])
        self.assertIn("not registered covariate columns", str(ctx.exception))

    def test_model_type_map_dispatch(self) -> None:
        # A {"_discrete": clf, "_continuous": reg} map picks the regressor here.
        from sklearn.linear_model import LinearRegression, LogisticRegression

        sf = self._make_sf()
        sf.fit_outcome_model(
            model={
                "_discrete": LogisticRegression(max_iter=1000),
                "_continuous": LinearRegression(),
            }
        )
        self.assertIsInstance(
            _assert_type(sf.outcome_model)["fit"]["happiness"], LinearRegression
        )

    def test_variables_empty_list_raises(self) -> None:
        sf = self._make_sf()
        with self.assertRaises(ValueError) as ctx:
            sf.fit_outcome_model(variables=[])
        self.assertIn("empty list", str(ctx.exception))

    def test_outcome_columns_empty_list_raises(self) -> None:
        # A frame that HAS outcomes but an empty selection: the message must say
        # "empty selection", not "no registered outcome columns".
        sf = self._make_sf()
        with self.assertRaises(ValueError) as ctx:
            sf.fit_outcome_model(outcome_columns=[])
        self.assertIn("empty selection", str(ctx.exception))

    def test_weighted_fit_estimator_without_sample_weight_raises(self) -> None:
        # weighted=True with an estimator whose fit() lacks sample_weight -> TypeError.
        from sklearn.neighbors import KNeighborsRegressor

        sf = self._make_sf()
        with self.assertRaises(TypeError) as ctx:
            sf.fit_outcome_model(
                model=KNeighborsRegressor(n_neighbors=3), weighted=True
            )
        self.assertIn("sample_weight", str(ctx.exception))


class TestSampleFrameFitOutcomeModelSklearn14(BalanceTestCase):
    """Native-categorical fit path (requires scikit-learn >= 1.4)."""

    def _make_sf(self, n: int = 40) -> SampleFrame:
        rng = np.random.default_rng(1)
        age = rng.normal(50, 10, n)
        df = pd.DataFrame(
            {
                "id": [str(i) for i in range(n)],
                "age": age,
                "grp": pd.Categorical(rng.choice(["a", "b", "c"], n)),
                "happiness": age + rng.normal(0, 1, n),
                "weight": rng.uniform(0.5, 2.0, n),
            }
        )
        return SampleFrame.from_frame(df, outcome_columns=["happiness"])

    @pytest.mark.requires_sklearn_1_4
    @unittest.skipUnless(_SKLEARN_1_4_AVAILABLE, "requires sklearn >= 1.4")
    def test_native_categorical_fit_predict(self) -> None:
        sf = self._make_sf()
        sf.fit_predict_outcomes(model="auto")
        # The boosting default uses the native-categorical path on sklearn>=1.4.
        self.assertEqual(_assert_type(sf.outcome_model)["use_model_matrix"], False)
        assert sf.df_outcomes_hat is not None
        self.assertEqual(len(sf.df_outcomes_hat["happiness_hat"]), 40)
