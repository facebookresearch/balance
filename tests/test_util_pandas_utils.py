# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.


from __future__ import annotations

import warnings
from copy import deepcopy
from typing import Any, Callable
from unittest.mock import patch

import balance.testutil
import numpy as np
import pandas as pd
from balance.sample_class import Sample
from balance.util import _coerce_scalar
from balance.utils.pandas_utils import (
    _are_dtypes_equal,
    _astype_in_df_from_dtypes,
    _concat_rows,
    _detect_high_cardinality_features,
    _dict_intersect,
    _is_categorical_dtype,
    _make_df_column_names_unique,
    _pd_convert_all_types,
    _process_series_for_missing_mask,
    _safe_divide_with_zero_handling,
    _safe_fillna_and_infer,
    _safe_groupby_apply,
    _safe_replace_and_infer,
    _safe_show_legend,
    _sorted_unique_categories,
    _warn_of_df_dtypes_change,
)
from numpy import dtype


class TestUtil(
    balance.testutil.BalanceTestCase,
):
    def test__is_categorical_dtype_object(self) -> None:
        """Test _is_categorical_dtype when series dtype is object.

        Verifies that the function returns True when series dtype is an object type (common for string columns).
        """
        # Setup: Create an object dtype series
        series = pd.Series(["a", "b", "c"])

        # Execute: Check if dtype is categorical
        result = _is_categorical_dtype(series)

        # Assert: Object type should return True
        self.assertTrue(result)

    def test__is_categorical_dtype_numeric(self) -> None:
        """Test _is_categorical_dtype when series dtype is numeric.

        Verifies that the function returns False when series dtype is a numeric type (int or float).
        """
        # Setup: Create numeric dtype series
        int_series = pd.Series([1, 2, 3])
        float_series = pd.Series([4.0, 5.0, 6.0])

        # Execute: Check if dtypes are categorical
        int_result = _is_categorical_dtype(int_series)
        float_result = _is_categorical_dtype(float_series)

        # Assert: Numeric types should return False
        self.assertFalse(int_result)
        self.assertFalse(float_result)

    def test__is_categorical_dtype_with_category_dtype(self) -> None:
        """Test _is_categorical_dtype with pandas categorical dtype.

        Verifies that the function correctly identifies pandas categorical dtype as categorical.
        """
        # Setup: Create pandas categorical dtype series
        series = pd.Series(pd.Categorical(["a", "b", "c"]))

        # Execute: Check if dtype is categorical
        result = _is_categorical_dtype(series)

        # Assert: Categorical dtype should return True
        self.assertTrue(result)

    def test__is_categorical_dtype_with_string_dtype(self) -> None:
        """Test _is_categorical_dtype with pandas string dtype.

        Verifies that the function correctly identifies pandas string dtype (StringDtype) as categorical.
        """
        # Setup: Create pandas string dtype series
        series = pd.Series(["a", "b", "c"], dtype="string")

        # Execute: Check if dtype is categorical
        result = _is_categorical_dtype(series)

        # Assert: String dtype should return True
        self.assertTrue(result)

    def test__is_categorical_dtype_bool(self) -> None:
        """Test _is_categorical_dtype when dtype is boolean.

        Verifies that the function returns False for boolean dtypes, as they are not considered categorical for this purpose.
        """
        # Setup: Create boolean dtype series
        series = pd.Series([True, False, True])

        # Execute: Check if dtype is categorical
        result = _is_categorical_dtype(series)

        # Assert: Boolean types are not categorical, should return False
        self.assertFalse(result)

    def test__coerce_scalar(self) -> None:
        """Ensure scalar coercion handles edge cases without raising errors."""

        self.assertTrue(np.isnan(_coerce_scalar(None)))
        self.assertTrue(np.isnan(_coerce_scalar([1, 2, 3])))
        self.assertEqual(_coerce_scalar(5), 5.0)
        self.assertEqual(_coerce_scalar(np.float64(2.5)), 2.5)
        self.assertTrue(np.isnan(_coerce_scalar("not-a-number")))
        self.assertEqual(_coerce_scalar(True), 1.0)
        self.assertEqual(_coerce_scalar("7.125"), 7.125)
        self.assertTrue(np.isnan(_coerce_scalar(complex(1, 2))))
        self.assertTrue(np.isnan(_coerce_scalar(np.complex128(1 + 2j))))
        self.assertTrue(np.isnan(_coerce_scalar(10**400)))
        self.assertTrue(np.isnan(_coerce_scalar(())))
        self.assertTrue(np.isnan(_coerce_scalar(np.array([4.5]))))

    def test__dict_intersect(self) -> None:
        d1 = {"a": 1, "b": 2}
        d2 = {"c": 3, "b": 2222}
        self.assertEqual(_dict_intersect(d1, d2), {"b": 2})

    def test__astype_in_df_from_dtypes(self) -> None:
        df = pd.DataFrame({"id": ("1", "2"), "a": (1.0, 2.0), "weight": (1.0, 2.0)})
        df_orig = pd.DataFrame(
            {"id": (1, 2), "a": (1, 2), "forest": ("tree", "banana")}
        )

        id_dtype = df.dtypes.to_dict()["id"]
        self.assertTrue(
            pd.api.types.is_object_dtype(id_dtype)
            or pd.api.types.is_string_dtype(id_dtype)
        )
        self.assertEqual(
            df.dtypes.to_dict()["a"],
            dtype("float64"),
        )
        self.assertEqual(
            df.dtypes.to_dict()["weight"],
            dtype("float64"),
        )
        forest_dtype = df_orig.dtypes.to_dict()["forest"]
        self.assertTrue(
            pd.api.types.is_object_dtype(forest_dtype)
            or pd.api.types.is_string_dtype(forest_dtype)
        )
        self.assertEqual(
            df_orig.dtypes.to_dict()["id"],
            dtype("int64"),
        )
        self.assertEqual(
            df_orig.dtypes.to_dict()["a"],
            dtype("int64"),
        )

        df_fixed = _astype_in_df_from_dtypes(df, df_orig.dtypes)
        self.assertEqual(
            df_fixed.dtypes.to_dict(),
            {"id": dtype("int64"), "a": dtype("int64"), "weight": dtype("float64")},
        )

    def test__are_dtypes_equal(self) -> None:
        df1 = pd.DataFrame({"int": np.arange(5), "flt": np.random.randn(5)})
        df2 = pd.DataFrame({"flt": np.random.randn(5), "int": np.random.randn(5)})
        df11 = pd.DataFrame(
            {"int": np.arange(5), "flt": np.random.randn(5), "miao": np.random.randn(5)}
        )

        self.assertTrue(_are_dtypes_equal(df1.dtypes, df1.dtypes)["is_equal"])
        self.assertFalse(_are_dtypes_equal(df1.dtypes, df2.dtypes)["is_equal"])
        self.assertFalse(_are_dtypes_equal(df11.dtypes, df2.dtypes)["is_equal"])

    def test__warn_of_df_dtypes_change(self) -> None:
        df = pd.DataFrame({"int": np.arange(5), "flt": np.random.randn(5)})
        new_df = deepcopy(df)
        new_df.int = new_df.int.astype(float)
        new_df.flt = new_df.flt.astype(int)

        self.assertWarnsRegexp(
            "The dtypes of new_df were changed from the original dtypes of the input df, here are the differences - ",
            _warn_of_df_dtypes_change,
            df.dtypes,
            new_df.dtypes,
        )

    def test__make_df_column_names_unique(self) -> None:
        # Sample DataFrame with duplicate column names
        data = {
            "A": [1, 2, 3],
            "B": [4, 5, 6],
            "A2": [7, 8, 9],
            "C": [10, 11, 12],
        }

        df1 = pd.DataFrame(data)
        df1.columns = ["A", "B", "A", "A"]

        self.assertEqual(
            _make_df_column_names_unique(df1).to_dict(),
            {
                "A": {0: 1, 1: 2, 2: 3},
                "B": {0: 4, 1: 5, 2: 6},
                "A_1": {0: 7, 1: 8, 2: 9},
                "A_2": {0: 10, 1: 11, 2: 12},
            },
        )

    def test__make_df_column_names_unique_existing_suffixes(self) -> None:
        """Ensure duplicate renaming does not collide with existing suffixed names."""

        df = pd.DataFrame([[1, 2, 3, 4]], columns=["a", "a_1", "a", "a_2"])

        result = _make_df_column_names_unique(df)

        self.assertEqual(result.columns.tolist(), ["a", "a_1", "a_2", "a_2_1"])

    def test__make_df_column_names_unique_non_string_columns(self) -> None:
        """Ensure duplicate renaming works for non-string column labels."""

        df = pd.DataFrame([[1, 2, 3, 4]], columns=[1, "1_1", 1, "1_2"])

        result = _make_df_column_names_unique(df)

        self.assertEqual(result.columns.tolist(), [1, "1_1", "1_2", "1_2_1"])

    def test__make_df_column_names_unique_when_already_unique(self) -> None:
        """Return the input DataFrame unchanged when columns are already unique."""

        df = pd.DataFrame([[1, 2]], columns=["a", "b"])

        result = _make_df_column_names_unique(df)

        self.assertIs(result, df)
        self.assertEqual(result.columns.tolist(), ["a", "b"])

    def test__safe_replace_and_infer(self) -> None:
        """Test safe replacement and dtype inference to avoid pandas deprecation warnings."""
        # Test with Series containing infinities
        series_with_inf = pd.Series([1.0, np.inf, 2.0, -np.inf, 3.0])
        result = _safe_replace_and_infer(series_with_inf)
        expected = pd.Series([1.0, np.nan, 2.0, np.nan, 3.0])
        pd.testing.assert_series_equal(result, expected)

        # Test with DataFrame
        df_with_inf = pd.DataFrame({"a": [1.0, np.inf, 2.0], "b": [-np.inf, 3.0, 4.0]})
        result = _safe_replace_and_infer(df_with_inf)
        expected = pd.DataFrame({"a": [1.0, np.nan, 2.0], "b": [np.nan, 3.0, 4.0]})
        pd.testing.assert_frame_equal(result, expected)

        # Test with custom replace values
        series_test = pd.Series([1, 2, 3, 4])
        result = _safe_replace_and_infer(series_test, to_replace=2, value=99)
        expected = pd.Series([1, 99, 3, 4])
        pd.testing.assert_series_equal(result, expected)

        # Test with object dtype
        series_obj = pd.Series(["a", "b", "c"], dtype="object")
        result = _safe_replace_and_infer(series_obj, to_replace="b", value="x")
        expected = pd.Series(["a", "x", "c"], dtype="object")
        pd.testing.assert_series_equal(result, expected)

        # Test with DataFrame containing object columns (covers line 268)
        df_with_obj = pd.DataFrame(
            {"a": [1.0, np.inf, 2.0], "b": ["x", "y", "z"]}, dtype=object
        )
        result = _safe_replace_and_infer(df_with_obj)
        expected = pd.DataFrame(
            {"a": [1.0, np.nan, 2.0], "b": ["x", "y", "z"]}, dtype=object
        )
        pd.testing.assert_frame_equal(result, expected)
        self.assertEqual(result["a"].dtype, object)
        self.assertEqual(result["b"].dtype, object)

    def test__safe_fillna_and_infer(self) -> None:
        """Test safe NA filling and dtype inference to avoid pandas deprecation warnings."""
        # Test with Series containing NaN values
        series_with_nan = pd.Series([1.0, np.nan, 2.0, np.nan, 3.0])
        result = _safe_fillna_and_infer(series_with_nan, value=0)
        expected = pd.Series([1.0, 0.0, 2.0, 0.0, 3.0])
        pd.testing.assert_series_equal(result, expected)

    def test_replace_preserves_object_dtype_with_duplicate_columns_and_metadata(
        self,
    ) -> None:
        frame = pd.concat(
            [pd.Series([1.0, np.inf], dtype=object), pd.Series([2.0, 3.0])], axis=1
        )
        frame.columns = ["value", "value"]
        frame.attrs["vector"] = np.array([1, 2])
        replaced = _safe_replace_and_infer(frame)

        self.assertEqual(
            [replaced.iloc[:, i].dtype for i in range(replaced.shape[1])],
            [np.dtype(object), np.dtype(float)],
        )
        self.assertTrue(pd.isna(replaced.iloc[1, 0]))
        self.assertEqual(replaced.iloc[1, 1], 3.0)
        self.assertTrue(np.isinf(frame.iloc[1, 0]))
        np.testing.assert_array_equal(replaced.attrs["vector"], [1, 2])

        # Test with DataFrame
        df_with_nan = pd.DataFrame({"a": [1.0, np.nan, 2.0], "b": [np.nan, 3.0, 4.0]})
        result = _safe_fillna_and_infer(df_with_nan, value=-1)
        expected = pd.DataFrame({"a": [1.0, -1.0, 2.0], "b": [-1.0, 3.0, 4.0]})
        pd.testing.assert_frame_equal(result, expected)

        # Test with DataFrame containing object columns to cover object-cast branch
        df_with_obj = pd.DataFrame({"a": ["x", None], "b": [1, None]}, dtype=object)
        result = _safe_fillna_and_infer(df_with_obj, value="missing")
        expected = pd.DataFrame(
            {"a": ["x", "missing"], "b": [1, "missing"]}, dtype=object
        )
        pd.testing.assert_frame_equal(result, expected)
        self.assertEqual(result["a"].dtype, object)
        self.assertEqual(result["b"].dtype, object)

        # Test with string replacement
        series_str = pd.Series(["a", None, "c"])
        result = _safe_fillna_and_infer(series_str, value="_NA")
        expected = pd.Series(["a", "_NA", "c"])
        pd.testing.assert_series_equal(result, expected)

        # Test with no value provided (default None -> nan)
        series_test = pd.Series([1, None, 3])
        result = _safe_fillna_and_infer(series_test)
        expected = pd.Series([1.0, np.nan, 3.0])  # Type gets converted to float
        pd.testing.assert_series_equal(result, expected)

    def test__safe_groupby_apply(self) -> None:
        """Test safe groupby apply operations that handle include_groups parameter."""
        # Create test DataFrame
        df = pd.DataFrame(
            {
                "group": ["A", "A", "B", "B", "C"],
                "value": [1, 2, 3, 4, 5],
                "other": [10, 20, 30, 40, 50],
            }
        )

        # Test with simple aggregation function
        result = _safe_groupby_apply(df, "group", lambda x: x["value"].sum())
        expected = pd.Series([3, 7, 5], index=pd.Index(["A", "B", "C"], name="group"))
        pd.testing.assert_series_equal(result, expected)

        # Test with multiple grouping columns
        df_multi = pd.DataFrame(
            {
                "group1": ["A", "A", "B", "B"],
                "group2": ["X", "Y", "X", "Y"],
                "value": [1, 2, 3, 4],
            }
        )
        result = _safe_groupby_apply(
            df_multi, ["group1", "group2"], lambda x: x["value"].mean()
        )
        expected = pd.Series(
            [1.0, 2.0, 3.0, 4.0],
            index=pd.MultiIndex.from_tuples(
                [("A", "X"), ("A", "Y"), ("B", "X"), ("B", "Y")],
                names=["group1", "group2"],
            ),
        )
        pd.testing.assert_series_equal(result, expected)

        # Test with function that accesses the grouping column
        result = _safe_groupby_apply(df, "group", len)
        expected = pd.Series([2, 2, 1], index=pd.Index(["A", "B", "C"], name="group"))
        pd.testing.assert_series_equal(result, expected)

    def test_safe_groupby_apply_filters_both_pandas_warning_categories(self) -> None:
        frame = pd.DataFrame({"group": ["A", "A"], "value": [1.0, 2.0]})
        expected = pd.Series([3.0], index=pd.Index(["A"], name="group"))

        for category in (DeprecationWarning, FutureWarning):

            def apply(
                aggregate: Callable[[pd.DataFrame], float],
                category: type[Warning] = category,
            ) -> pd.Series:
                warnings.warn(
                    "DataFrameGroupBy.apply operated on the grouping columns. "
                    "This behavior is deprecated.",
                    category,
                    stacklevel=2,
                )
                return pd.Series([aggregate(frame)], index=expected.index)

            with (
                self.subTest(category=category.__name__),
                patch.object(frame, "groupby") as groupby,
                warnings.catch_warnings(),
            ):
                groupby.return_value.apply.side_effect = apply
                warnings.simplefilter("error")
                result = _safe_groupby_apply(frame, "group", lambda x: x["value"].sum())
                pd.testing.assert_series_equal(result, expected)

    def test_safe_groupby_apply_preserves_callback_warnings(self) -> None:
        frame = pd.DataFrame({"group": ["A", "A"], "value": [1.0, 2.0]})

        def aggregate(group: pd.DataFrame) -> float:
            warnings.warn("custom aggregation warning", FutureWarning, stacklevel=2)
            return float(group["value"].sum())

        with self.assertWarnsRegex(FutureWarning, "custom aggregation warning"):
            result = _safe_groupby_apply(frame, "group", aggregate)

        expected = pd.Series([3.0], index=pd.Index(["A"], name="group"))
        pd.testing.assert_series_equal(result, expected)

    def test_concat_rows_ignores_only_the_interval_hashing_warning(self) -> None:
        # Simulate the warning pandas 2.3 can raise while comparing interval
        # categories. Other frames and other warnings must still surface.
        intervals = pd.DataFrame({"key": pd.cut([0.2, 0.7], [0.0, 0.5, 1.0])})
        numbers = pd.DataFrame({"key": [0.2, 0.7]})
        real_concat = pd.concat

        def concat_warning(message: str) -> Callable[..., Any]:
            def concat(*args: Any, **kwargs: Any) -> Any:
                warnings.warn_explicit(
                    message,
                    RuntimeWarning,
                    "hashing.py",
                    1,
                    module="pandas.core.util.hashing",
                )
                return real_concat(*args, **kwargs)

            return concat

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with patch.object(
                pd, "concat", concat_warning("invalid value encountered in cast")
            ):
                result = _concat_rows((intervals, intervals), ignore_index=True)
                with self.assertRaisesRegex(RuntimeWarning, "invalid value"):
                    _concat_rows((numbers, numbers))
            with patch.object(
                pd, "concat", concat_warning("overflow encountered in cast")
            ):
                with self.assertRaisesRegex(RuntimeWarning, "overflow"):
                    _concat_rows((intervals, intervals))

        self.assertEqual(result["key"].dtype, intervals["key"].dtype)
        self.assertEqual(
            result["key"].astype(str).tolist(), ["(0.0, 0.5]", "(0.5, 1.0]"] * 2
        )

    def test__safe_show_legend(self) -> None:
        """Test safe legend display that only shows legends when there are labeled artists."""
        import matplotlib.pyplot as plt

        # Test with labeled artists
        fig, ax = plt.subplots()
        ax.plot([1, 2, 3], [1, 2, 3], label="line1")
        ax.plot([1, 2, 3], [3, 2, 1], label="line2")

        # This should not raise a warning
        _safe_show_legend(ax)

        # Verify legend was created
        legend = ax.get_legend()
        self.assertIsNotNone(legend)
        self.assertEqual(len(legend.get_texts()), 2)

        plt.close(fig)

        # Test with no labeled artists
        fig, ax = plt.subplots()
        ax.plot([1, 2, 3], [1, 2, 3])  # No label
        ax.plot([1, 2, 3], [3, 2, 1])  # No label

        # This should not create a legend or raise warnings
        _safe_show_legend(ax)

        # Verify no legend was created
        legend = ax.get_legend()
        self.assertIsNone(legend)

        plt.close(fig)

        # Test with mixed labeled and unlabeled artists
        fig, ax = plt.subplots()
        ax.plot([1, 2, 3], [1, 2, 3], label="labeled")
        ax.plot([1, 2, 3], [3, 2, 1])  # No label

        _safe_show_legend(ax)

        # Verify legend was created with only labeled items
        legend = ax.get_legend()
        self.assertIsNotNone(legend)
        self.assertEqual(len(legend.get_texts()), 1)
        self.assertEqual(legend.get_texts()[0].get_text(), "labeled")

        plt.close(fig)

    def test__safe_divide_with_zero_handling(self) -> None:
        """Test safe division with proper numpy error state management."""
        # Test normal division
        result = _safe_divide_with_zero_handling(10, 2)
        self.assertEqual(result, 5.0)

        # Test with numpy arrays - the main use case for this function
        numerator = np.array([1, 2, 3, 4])
        denominator = np.array([1, 0, 3, 2])
        result = _safe_divide_with_zero_handling(numerator, denominator)
        expected = np.array([1.0, np.inf, 1.0, 2.0])
        np.testing.assert_array_equal(result, expected)

        # Test with pandas Series
        num_series = pd.Series([10, 20, 30])
        den_series = pd.Series([2, 0, 5])
        result = _safe_divide_with_zero_handling(num_series, den_series)
        expected = pd.Series([5.0, np.inf, 6.0])
        pd.testing.assert_series_equal(result, expected)

    def test__process_series_for_missing_mask(self) -> None:
        """Test _process_series_for_missing_mask with various input scenarios."""
        test_cases = [
            # (input_series, expected_mask, description)
            (
                pd.Series([1.0, 2.0, np.inf, -np.inf, np.nan, 5.0]),
                pd.Series([False, False, True, True, True, False]),
                "Series with inf, -inf, nan, and regular values",
            ),
            (
                pd.Series([1.0, 2.0, 3.0, 4.0]),
                pd.Series([False, False, False, False]),
                "Series with no missing values",
            ),
            (
                pd.Series([np.inf, -np.inf, np.nan]),
                pd.Series([True, True, True]),
                "Series with only missing values",
            ),
        ]

        for input_series, expected_mask, description in test_cases:
            with self.subTest(description=description):
                result = _process_series_for_missing_mask(input_series)
                pd.testing.assert_series_equal(result, expected_mask)

    def test__pd_convert_all_types(self) -> None:
        """Test _pd_convert_all_types with various conversion scenarios."""
        # Test 1: Convert pandas Int64 to float64, keeping other types unchanged
        df1 = pd.DataFrame(
            {
                "a": pd.array([1, 2, 3], dtype=pd.Int64Dtype()),
                "b": pd.array([4.0, 5.0, 6.0], dtype=np.float64),
            }
        )
        result1 = _pd_convert_all_types(df1, "Int64", "float64")
        self.assertEqual(result1["a"].dtype, np.float64)  # Int64 -> float64
        self.assertEqual(result1["b"].dtype, np.float64)  # float64 unchanged

        # Test 2: Multiple Int64 columns and column order preservation
        df2 = pd.DataFrame(
            {
                "z": pd.array([1, 2], dtype=pd.Int64Dtype()),
                "a": pd.array([3, 4], dtype=np.float64),
                "m": pd.array([5, 6], dtype=pd.Int64Dtype()),
            }
        )
        result2 = _pd_convert_all_types(df2, "Int64", "float64")
        # Check conversions
        self.assertEqual(result2["z"].dtype, np.float64)
        self.assertEqual(result2["a"].dtype, np.float64)  # Already float64
        self.assertEqual(result2["m"].dtype, np.float64)
        # Check column order preserved
        self.assertEqual(list(result2.columns), ["z", "a", "m"])


class TestSample_high_cardinality_warnings(balance.testutil.BalanceTestCase):
    """Tests for high-cardinality feature warnings during adjustment."""

    def test_warns_for_high_cardinality_features_with_nas(self) -> None:
        """Adjust should warn when high-cardinality features with NAs lead to equal weights."""
        unique_values = [f"user_{i}" for i in range(10)]
        sample_df = pd.DataFrame(
            {
                "identifier": unique_values + [np.nan],
                "id": range(11),
            }
        )
        target_df = pd.DataFrame(
            {
                "identifier": unique_values + [np.nan],
                "id": range(11),
            }
        )

        sample = Sample.from_frame(sample_df)
        target = Sample.from_frame(target_df)

        with self.assertLogs("balance", level="WARNING") as logs:
            result = sample.adjust(target, variables=["identifier"], num_lambdas=1)

        self.assertTrue(np.allclose(result.weight_series, np.ones(len(sample_df))))
        self.assertTrue(
            any(
                "High-cardinality features detected" in log and "unique=10" in log
                for log in logs.output
            )
        )

    def test_warns_for_high_cardinality_features_with_nas_when_dropping(
        self,
    ) -> None:
        """The high-cardinality NA warning should surface even when NAs are dropped."""
        unique_values = [f"user_{i}" for i in range(10)]
        sample_df = pd.DataFrame(
            {"identifier": unique_values + [np.nan], "id": range(11)}
        )
        target_df = pd.DataFrame(
            {"identifier": unique_values + [np.nan], "id": range(11)}
        )

        sample = Sample.from_frame(sample_df)
        target = Sample.from_frame(target_df)

        with self.assertLogs("balance", level="WARNING") as logs:
            sample.adjust(
                target, variables=["identifier"], num_lambdas=1, na_action="drop"
            )

        # The main assertion: verify the high-cardinality warning appears
        self.assertTrue(
            any(
                "High-cardinality features detected" in log and "unique=10" in log
                for log in logs.output
            )
        )

    def test_warns_for_high_cardinality_categoricals_with_nas(self) -> None:
        """Categorical dtype columns with high cardinality and NAs should be flagged."""
        sample_df = pd.DataFrame(
            {
                "identifier": pd.Series(
                    [f"user_{i}" for i in range(9)] + [np.nan], dtype="category"
                ),
                "id": range(10),
            }
        )
        target_df = sample_df.copy()

        sample = Sample.from_frame(sample_df)
        target = Sample.from_frame(target_df)

        with self.assertLogs("balance", level="WARNING") as logs:
            result = sample.adjust(target, variables=["identifier"], num_lambdas=1)

        self.assertTrue(np.allclose(result.weight_series, np.ones(len(sample_df))))
        self.assertTrue(
            any(
                "High-cardinality features detected" in log and "unique=9" in log
                for log in logs.output
            )
        )

    def test_does_not_flag_low_cardinality_categoricals_with_nas(self) -> None:
        """Low-cardinality categoricals with NAs should not be reported as a cause."""
        sample_df = pd.DataFrame(
            {
                "identifier": pd.Series(["a", "a", "b", np.nan], dtype="category"),
                "id": range(4),
            }
        )
        target_df = sample_df.copy()

        sample = Sample.from_frame(sample_df)
        target = Sample.from_frame(target_df)

        with self.assertLogs("balance", level="WARNING") as logs:
            result = sample.adjust(target, variables=["identifier"], num_lambdas=1)

        self.assertTrue(np.allclose(result.weight_series, np.ones(len(sample_df))))
        self.assertFalse(
            any("High-cardinality features detected" in log for log in logs.output)
        )

    def test_warns_for_high_cardinality_features_without_nas(self) -> None:
        """High-cardinality categoricals should be reported even without missing values."""
        identifiers = [f"user_{i}" for i in range(8)]
        sample_df = pd.DataFrame(
            {
                "identifier": identifiers,
                "signal": np.concatenate((np.zeros(4), np.ones(4))),
                "id": range(8),
            }
        )
        target_df = pd.DataFrame(
            {
                "identifier": identifiers[::-1],
                "signal": np.concatenate((np.ones(4), np.zeros(4))),
                "id": range(8),
            }
        )

        sample = Sample.from_frame(sample_df)
        target = Sample.from_frame(target_df)

        with self.assertLogs("balance", level="WARNING") as logs:
            sample.adjust(target, variables=["identifier", "signal"], num_lambdas=1)

        self.assertTrue(
            any(
                "High-cardinality features detected" in log
                and "identifier (unique=8" in log
                for log in logs.output
            )
        )

    def test_does_not_warn_for_high_cardinality_numeric_features(self) -> None:
        """High-cardinality numeric features (e.g., IDs) should NOT be reported."""
        identifiers = np.arange(12)
        sample_df = pd.DataFrame({"identifier": identifiers, "id": range(12)})
        target_df = pd.DataFrame({"identifier": identifiers, "id": range(12)})

        sample = Sample.from_frame(sample_df)
        target = Sample.from_frame(target_df)

        with self.assertLogs("balance", level="WARNING") as logs:
            sample.adjust(target, variables=["identifier"], num_lambdas=1)

        self.assertFalse(
            any("High-cardinality features detected" in log for log in logs.output),
            "Numeric features should not be flagged as high-cardinality.",
        )

    def test_high_cardinality_warning_sorts_by_cardinality(self) -> None:
        """Warnings should list columns from highest to lowest cardinality."""
        sample_df = pd.DataFrame(
            {
                "higher": [f"user_{i}" for i in range(7)],
                "high": [f"alias_{i}" for i in range(6)] + ["alias_0"],
                "id": range(7),
            }
        )
        target_df = sample_df.copy()

        sample = Sample.from_frame(sample_df)
        target = Sample.from_frame(target_df)

        with self.assertLogs("balance", level="WARNING") as logs:
            sample.adjust(target, variables=["higher", "high"], num_lambdas=1)

        warning_logs = [
            log for log in logs.output if "High-cardinality features detected" in log
        ]
        self.assertTrue(warning_logs)
        self.assertTrue(
            warning_logs[0].find("higher (unique")
            < warning_logs[0].find(", high (unique"),
            "Expected higher-cardinality column to appear first in warning.",
        )


class TestDetectHighCardinalityEdgeCases(balance.testutil.BalanceTestCase):
    """Test edge cases in detect_high_cardinality_features (line 100)."""

    def test_detect_high_cardinality_with_all_unique_null_column(self) -> None:
        """Test that columns with zero unique values are skipped (line 100)."""
        # Create a dataframe where a categorical column has zero unique non-null values
        df = pd.DataFrame(
            {
                "all_null": pd.Series([None, None, None], dtype=object),
                "normal": ["a", "b", "c"],
            }
        )

        result = _detect_high_cardinality_features(df, threshold=0.5)

        # The all_null column should be skipped (no unique values)
        # normal column: 3 unique / 3 total = 1.0 ratio >= 0.5 threshold
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].column, "normal")


class TestSortedUniqueCategoriesEdgeCases(balance.testutil.BalanceTestCase):
    """Test edge cases in _sorted_unique_categories (lines 183, 186-187)."""

    def test_sorted_unique_categories_empty_result(self) -> None:
        """Test that empty list is returned when all values are null (line 183)."""
        values = pd.Series([None, None, None])

        result = _sorted_unique_categories(values)

        self.assertEqual(result, [])

    def test_sorted_unique_categories_with_uncomparable_types(self) -> None:
        """Test sorting falls back to str conversion for uncomparable types (lines 186-187)."""
        # Create a series with types that can't be directly compared using < operator
        # Using complex numbers which are hashable but not comparable
        values = pd.Series([complex(1, 2), complex(3, 4), complex(0, 1)], dtype=object)

        # Should not raise and should return sorted by string representation
        result = _sorted_unique_categories(values)

        # The exact order depends on str() representation
        self.assertEqual(len(result), 3)
        # Verify all items are present
        self.assertTrue(all(isinstance(item, complex) for item in result))
