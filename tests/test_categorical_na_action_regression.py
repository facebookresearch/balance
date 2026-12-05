# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import unittest
import warnings

import numpy as np
import pandas as pd
from balance import Sample
from balance.utils.data_transformation import add_na_indicator
from balance.utils.pandas_utils import _safe_fillna_and_infer


class CategoricalNAActionRegressionTest(unittest.TestCase):
    def test_scalar_fill_preserves_exact_object_values(self) -> None:
        integer = 2**53 + 1
        rounded = float(integer)
        column = pd.Series([integer, rounded, None], dtype=object, name="a")
        filled = _safe_fillna_and_infer(column, "__NaN__")
        filled_frame = _safe_fillna_and_infer(column.to_frame(), "__NaN__")

        for result in (filled, filled_frame["a"]):
            self.assertEqual(result.dtype, object)
            self.assertIs(type(result.iloc[0]), int)
            self.assertEqual(result.tolist(), [integer, rounded, "__NaN__"])
        self.assertIsNone(column.iloc[-1])

    def test_public_indicator_keeps_complete_categorical_columns(self) -> None:
        frame = pd.DataFrame({"a": pd.Categorical(["a", "b"])})
        result = add_na_indicator(frame, replace_val_obj="__NaN__")
        pd.testing.assert_frame_equal(result, frame)

    def test_public_indicator_adds_missing_category_without_mutating_input(
        self,
    ) -> None:
        frame = pd.DataFrame({"a": pd.Categorical(["a", None])})
        original = frame.copy(deep=True)
        result = add_na_indicator(frame, replace_val_obj="__NaN__")
        self.assertEqual(result["a"].tolist(), ["a", "__NaN__"])
        self.assertEqual(result["_is_na_a"].tolist(), [False, True])
        pd.testing.assert_frame_equal(frame, original)

    def test_public_indicator_reuses_unused_ordered_category(self) -> None:
        dtype = pd.CategoricalDtype(["low", "__NaN__", "high"], ordered=True)
        frame = pd.DataFrame(
            {"a": pd.Categorical(["low", None, "high"], dtype=dtype)},
            index=pd.Index([9, 2, 5], name="respondent"),
        )
        original = frame.copy(deep=True)
        expected = pd.DataFrame(
            {
                "a": pd.Categorical(["low", "__NaN__", "high"], dtype=dtype),
                "_is_na_a": [False, True, False],
            },
            index=frame.index,
        )

        result = add_na_indicator(frame, replace_val_obj="__NaN__")

        pd.testing.assert_frame_equal(result, expected)
        pd.testing.assert_frame_equal(frame, original)

    def test_public_indicator_rejects_observed_replacement_category(self) -> None:
        frame = pd.DataFrame({"a": pd.Categorical(["_NA", None, "high"])})

        with self.assertRaisesRegex(ValueError, "columns containing NAs and the value"):
            add_na_indicator(frame)

    def test_covariate_model_matrix_with_unused_missing_category(self) -> None:
        frame = pd.DataFrame(
            {
                "id": ["a", "b", "c"],
                "group": pd.Categorical(
                    ["low", None, "high"], categories=["low", "_NA", "high"]
                ),
                "w": [1.0, 1.0, 1.0],
            },
            index=pd.Index([9, 2, 5], name="respondent"),
        )
        sample = Sample.from_frame(frame, id_column="id", weight_column="w")

        matrix = sample.covars().model_matrix()

        pd.testing.assert_index_equal(matrix.index, frame.index)
        expected = [0.0, 1.0, 0.0]
        self.assertEqual(matrix["group[_NA]"].to_list(), expected)
        self.assertEqual(matrix["_is_na_group[T.True]"].to_list(), expected)

    def test_public_indicator_numeric_fill_preserves_nullable_dtype(self) -> None:
        for dtype in ("Int64", "Float64"):
            with self.subTest(dtype=dtype):
                frame = pd.DataFrame({"a": pd.Series([1, pd.NA], dtype=dtype)})
                original = frame.copy(deep=True)
                result = add_na_indicator(frame)
                self.assertEqual(result["a"].tolist(), [1, 0])
                self.assertEqual(str(result["a"].dtype), dtype)
                self.assertEqual(result["_is_na_a"].tolist(), [False, True])
                pd.testing.assert_frame_equal(frame, original)

    def test_nullable_numeric_fill_uses_object_only_for_string_sentinel(self) -> None:
        for dtype in ("Int64", "Float64"):
            with self.subTest(dtype=dtype):
                series = pd.Series([1, pd.NA], dtype=dtype)
                original = series.copy(deep=True)
                sentinel = _safe_fillna_and_infer(series, "__NaN__")
                self.assertEqual(sentinel.tolist(), [1, "__NaN__"])
                self.assertEqual(sentinel.dtype, object)
                numeric = _safe_fillna_and_infer(series, 0)
                self.assertEqual(numeric.tolist(), [1, 0])
                self.assertEqual(str(numeric.dtype), dtype)
                pd.testing.assert_series_equal(series, original)

    def test_numpy_numeric_fill_with_string_sentinel_promotes_only_missing_columns(
        self,
    ) -> None:
        frame = pd.DataFrame(
            {"missing": [1.5, np.nan], "complete": [2.0, 3.0]},
            index=pd.Index([3, 1], name="respondent"),
        )
        frame.attrs["design_weights"] = np.array([2.0, 3.0])
        original = frame.copy(deep=True)
        expected = frame.assign(
            missing=pd.Series(
                [1.5, "__NaN__"], index=frame.index, name="missing", dtype=object
            )
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            filled_series = _safe_fillna_and_infer(frame["missing"], "__NaN__")
            filled_frame = _safe_fillna_and_infer(frame, "__NaN__")

        pd.testing.assert_series_equal(filled_series, expected["missing"])
        pd.testing.assert_frame_equal(filled_frame, expected)
        np.testing.assert_array_equal(
            filled_frame.attrs["design_weights"], original.attrs["design_weights"]
        )
        pd.testing.assert_frame_equal(frame, original)

    def test_public_numeric_missing_fit_and_weight_replay(self) -> None:
        expected_weights = pd.Series([9.0, 3.0, 12.0, 4.0, 15.0, 5.0], name="w")
        for method in ("rake", "poststratify"):
            for dtype, missing in (
                ("Int64", pd.NA),
                ("Float64", pd.NA),
                ("float64", np.nan),
            ):
                with self.subTest(method=method, dtype=dtype):
                    frame = pd.DataFrame(
                        {
                            "id": ["1", "2", "3", "4", "5", "6"],
                            "a": pd.Series([1, 1, 2, 2, missing, missing], dtype=dtype),
                            "b": ["x", "y"] * 3,
                            "w": [1.0, 2.0, 2.0, 4.0, 3.0, 6.0],
                        }
                    )
                    sample = Sample.from_frame(
                        frame,
                        id_column="id",
                        weight_column="w",
                        standardize_types=False,
                    )
                    target = Sample.from_frame(
                        frame.assign(
                            id=["7", "8", "9", "10", "11", "12"], w=expected_weights
                        ),
                        id_column="id",
                        weight_column="w",
                        standardize_types=False,
                    )
                    sample = sample.set_target(target)
                    adjusted = sample.adjust(
                        method=method,
                        transformations=None,
                        na_action="add_indicator",
                        store_fit_metadata=True,
                    )
                    # The sample and target tables both have independent marginals,
                    # so rake and poststratify recover the same non-uniform cell totals.
                    pd.testing.assert_series_equal(
                        adjusted.weight_series, expected_weights
                    )
                    pd.testing.assert_series_equal(
                        adjusted.predict_weights(), expected_weights
                    )

                    scoring_sample = Sample.from_frame(
                        frame.iloc[::-1].assign(
                            id=["13", "14", "15", "16", "17", "18"]
                        ),
                        id_column="id",
                        weight_column="w",
                        standardize_types=False,
                    ).set_target(target)
                    predicted = adjusted.predict_weights(data=scoring_sample)
                    pd.testing.assert_series_equal(
                        predicted, expected_weights.iloc[::-1]
                    )

    def test_mixed_temporal_and_nullable_markers_preserve_frame_metadata(self) -> None:
        frame = pd.DataFrame(
            {
                "date": pd.to_datetime(["2025-02-01", None], utc=True),
                "elapsed": pd.to_timedelta(["2 days", None]),
                "number": pd.array([1, None], dtype="Int64"),
                "label": pd.Categorical(["a", None]),
                "object": pd.Series([1.0, 2.0], dtype=object),
            }
        )
        frame.attrs["vector"] = np.array([1, 2])
        original = frame.copy(deep=True)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            filled = _safe_fillna_and_infer(frame, "__NaN__")

        self.assertEqual(
            filled.loc[1, ["date", "elapsed", "number", "label"]].tolist(),
            ["__NaN__"] * 4,
        )
        self.assertEqual(filled.loc[0, "date"], original.loc[0, "date"])
        self.assertEqual(filled.loc[0, "elapsed"], original.loc[0, "elapsed"])
        self.assertEqual(filled["object"].dtype, object)
        np.testing.assert_array_equal(filled.attrs["vector"], [1, 2])
        pd.testing.assert_frame_equal(frame, original)

    def test_public_categorical_fit_and_weight_replay(self) -> None:
        for method in ("rake", "poststratify"):
            for values in (["a", "b"], ["a", None]):
                with self.subTest(method=method, values=values):
                    frame = pd.DataFrame(
                        {"id": ["1", "2"], "a": pd.Categorical(values), "w": [1.0, 1.0]}
                    )
                    sample = Sample.from_frame(
                        frame,
                        id_column="id",
                        weight_column="w",
                        standardize_types=False,
                    )
                    target = Sample.from_frame(
                        frame.assign(id=["3", "4"]),
                        id_column="id",
                        weight_column="w",
                        standardize_types=False,
                    )
                    sample = sample.set_target(target)
                    adjusted = sample.adjust(
                        method=method,
                        transformations=None,
                        na_action="add_indicator",
                        store_fit_metadata=True,
                    )
                    predicted = adjusted.predict_weights(data=sample)
                    np.testing.assert_allclose(predicted.to_numpy(), [1.0, 1.0])
