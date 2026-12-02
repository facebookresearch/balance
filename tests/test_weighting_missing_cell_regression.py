# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from balance import BalanceFrame, SampleFrame
from balance.util import _assert_type


def _identity(values: pd.Series) -> pd.Series:
    return values


def _frame(sample: pd.DataFrame, target: pd.DataFrame) -> BalanceFrame:
    return BalanceFrame(
        sample=SampleFrame.from_frame(sample, standardize_types=False),
        target=SampleFrame.from_frame(target, standardize_types=False),
    )


class WeightingMissingCellTest(unittest.TestCase):
    def test_custom_transformation_cannot_make_distinct_numeric_cells_match(
        self,
    ) -> None:
        large = 2**53 + 1
        sample = pd.DataFrame({"id": ["s1", "s2"], "a": [large, 3], "b": ["x", "y"]})
        target = pd.DataFrame(
            {"id": ["t1", "t2"], "a": [float(large), 3.0], "b": ["x", "y"]}
        )
        transformations = {"a": _identity, "b": _identity}

        with self.assertRaisesRegex(ValueError, "all combinations of cells"):
            _frame(sample, target).fit(
                method="poststratify", transformations=transformations
            )
        with self.assertRaisesRegex(ValueError, "must be present in target"):
            _frame(sample, target).fit(method="rake", transformations=transformations)

    def test_custom_transformation_preserves_exact_cells_when_scoring(self) -> None:
        large = 2**53
        sample = pd.DataFrame(
            {"id": ["s1", "s2"], "a": [float(large), 3.0], "b": ["x", "y"]}
        )
        target = sample.assign(id=["t1", "t2"], weight=[7.0, 2.0])
        scoring = sample.assign(id=["h1", "h2"], a=[large, 3])
        unmatched = _frame(scoring.assign(a=[large + 1, 3]), target)
        transformations = {"a": _identity, "b": _identity}
        for method, message in (
            ("rake", "do not map to stored"),
            ("poststratify", "missing from stored fit-time cell ratios"),
        ):
            with self.subTest(method=method):
                fitted = _frame(sample, target).fit(
                    method=method, transformations=transformations
                )
                np.testing.assert_allclose(
                    fitted.predict_weights(data=_frame(scoring, target)), [7.0, 2.0]
                )
                with self.assertRaisesRegex(ValueError, message):
                    fitted.predict_weights(data=unmatched)

    def test_poststratify_replays_zero_design_weights_without_infinite_ratios(
        self,
    ) -> None:
        sample = pd.DataFrame({"id": ["s1", "s2"], "a": [1, 2], "weight": [0.0, 2.0]})
        target = sample.assign(id=["t1", "t2"], weight=[3.0, 5.0])
        fitted = _frame(sample, target).fit(method="poststratify", transformations=None)
        np.testing.assert_allclose(fitted.weight_series, [0.0, 5.0])
        np.testing.assert_allclose(fitted.predict_weights(), [0.0, 5.0])
        unsupported = _frame(sample.assign(weight=[1.0, 2.0]), target)
        with self.assertRaisesRegex(
            ValueError, "missing from stored fit-time cell ratios"
        ):
            fitted.predict_weights(data=unsupported)

    def test_poststratify_predicts_with_nullable_integer_design_weights(self) -> None:
        large = 2**53 + 1
        sample = pd.DataFrame(
            {
                "id": ["s1", "s2"],
                "a": [large - 1, large],
                "b": ["x", "x"],
                "weight": pd.array([0, large], dtype="Int64"),
            }
        )
        target = sample.assign(
            id=["t1", "t2"], weight=pd.array([3, large], dtype="Int64")
        )
        scoring = sample.iloc[::-1].assign(id=["h2", "h1"])
        scoring_target = target.assign(weight=pd.array([0, 7], dtype="Int64"))

        for variables in (["a"], ["a", "b"]):
            with self.subTest(variables=variables):
                fitted = _frame(sample, target).fit(
                    method="poststratify", variables=variables, transformations=None
                )
                expected = pd.Series([0.0, float(large)], name="weight")
                pd.testing.assert_series_equal(fitted.weight_series, expected)
                pd.testing.assert_series_equal(fitted.predict_weights(), expected)
                pd.testing.assert_series_equal(
                    fitted.predict_weights(data=_frame(scoring, scoring_target)),
                    pd.Series([7.0, 0.0], index=scoring.index, name="weight"),
                )

    def test_poststratify_fits_when_only_target_has_missing_numeric_values(
        self,
    ) -> None:
        sample = pd.DataFrame({"id": ["s1", "s2"], "a": [1.0, 2.0]})
        target = pd.DataFrame(
            {
                "id": ["t1", "t2", "t3"],
                "a": [1.0, 2.0, np.nan],
                "weight": [3.0, 5.0, 7.0],
            }
        )
        for sample_data, target_data in (
            (sample, target),
            (sample.assign(b=["x", "y"]), target.assign(b=["x", "y", "x"])),
        ):
            with self.subTest(variables=len(sample_data.columns) - 1):
                fitted = _frame(sample_data, target_data).fit(
                    method="poststratify", transformations=None
                )
                np.testing.assert_allclose(fitted.weight_series, [3.0, 5.0])
                np.testing.assert_allclose(fitted.predict_weights(), [3.0, 5.0])

    def test_poststratify_transfers_to_complete_numeric_rows(self) -> None:
        sample = pd.DataFrame({"id": ["s1", "s2", "s3"], "a": [1.0, 2.0, np.nan]})
        target = sample.assign(id=["t1", "t2", "t3"], weight=[3.0, 5.0, 7.0])
        fitted = _frame(sample, target).fit(method="poststratify", transformations=None)
        scoring = _frame(sample.iloc[:2].assign(id=["h1", "h2"]), target.iloc[:2])
        np.testing.assert_allclose(fitted.predict_weights(data=scoring), [3.0, 5.0])

    def test_poststratify_distinguishes_numeric_and_text_cell_values(self) -> None:
        sample = pd.DataFrame(
            {"id": ["s1", "s2", "s3"], "a": pd.Series([1, "1", np.nan], dtype=object)}
        )
        target = sample.assign(id=["t1", "t2", "t3"], weight=[3.0, 5.0, 7.0])
        fitted = _frame(sample, target).fit(method="poststratify", transformations=None)
        np.testing.assert_allclose(fitted.weight_series, [3.0, 5.0, 7.0])
        np.testing.assert_allclose(fitted.predict_weights(), [3.0, 5.0, 7.0])

    def test_poststratify_does_not_round_integer_cell_values_during_fit(self) -> None:
        large = 2**53
        sample = pd.DataFrame({"id": ["s1", "s2"], "a": [large + 1, 3]})
        target = pd.DataFrame(
            {"id": ["t1", "t2"], "a": [float(large), 3.0], "weight": [7.0, 2.0]}
        )
        for joint in (False, True):
            with self.subTest(joint=joint):
                frame = (
                    _frame(sample.assign(b=["x", "y"]), target.assign(b=["x", "y"]))
                    if joint
                    else _frame(sample, target)
                )
                with self.assertRaisesRegex(ValueError, "all combinations of cells"):
                    frame.fit(method="poststratify", transformations=None)
                fitted = frame.fit(
                    method="poststratify",
                    transformations=None,
                    strict_matching=False,
                    inplace=False,
                )
                np.testing.assert_allclose(fitted.weight_series, [0.0, 2.0])
                np.testing.assert_allclose(fitted.predict_weights(), [0.0, 2.0])

    def test_poststratify_keeps_distinct_numeric_values_in_an_object_column(
        self,
    ) -> None:
        large = 2**53
        sample = pd.DataFrame(
            {
                "id": ["s1", "s2", "s3"],
                "a": pd.Series(
                    [np.int64(large + 1), np.float64(large), 3], dtype=object
                ),
            }
        )
        target = sample.assign(id=["t1", "t2", "t3"], weight=[7.0, 2.0, 5.0])
        for joint in (False, True):
            with self.subTest(joint=joint):
                frame = (
                    _frame(sample.assign(b="x"), target.assign(b="x"))
                    if joint
                    else _frame(sample, target)
                )
                fitted = frame.fit(method="poststratify", transformations=None)
                np.testing.assert_allclose(fitted.weight_series, [7.0, 2.0, 5.0])
                np.testing.assert_allclose(fitted.predict_weights(), [7.0, 2.0, 5.0])

    def test_poststratify_transfer_uses_exact_current_and_legacy_cell_keys(
        self,
    ) -> None:
        large = 2**53
        sample = pd.DataFrame({"id": ["s1", "s2"], "a": [float(large), 3.0]})
        target = sample.assign(id=["t1", "t2"], weight=[7.0, 2.0])
        for joint in (False, True):
            train, population = (
                (sample.assign(b=["x", "y"]), target.assign(b=["x", "y"]))
                if joint
                else (sample, target)
            )
            fitted = _frame(train, population).fit(
                method="poststratify", transformations=None
            )
            model = _assert_type(fitted.model)
            ratios = _assert_type(model["cell_weight_ratio"], pd.Series)
            if isinstance(ratios.index, pd.MultiIndex):
                legacy_index = ratios.index.set_levels(
                    ratios.index.levels[0].astype("float64"), level=0
                )
            else:
                legacy_index = ratios.index.astype("float64")
            matching = _frame(train.assign(id=["h1", "h2"], a=[large, 3]), population)
            unmatched = _frame(
                train.assign(id=["h1", "h2"], a=[large + 1, 3]), population
            )
            for index in (ratios.index, legacy_index):
                with self.subTest(
                    joint=joint,
                    dtype=(
                        index.dtypes
                        if isinstance(index, pd.MultiIndex)
                        else index.dtype
                    ),
                ):
                    model["cell_weight_ratio"] = ratios.set_axis(index)
                    np.testing.assert_allclose(
                        fitted.predict_weights(data=matching), [7.0, 2.0]
                    )
                    with self.assertRaisesRegex(ValueError, "missing from stored"):
                        fitted.predict_weights(data=unmatched)

    def test_poststratify_drops_only_the_missing_row_with_duplicate_labels(
        self,
    ) -> None:
        sample = pd.DataFrame(
            {
                "id": ["s1", "s2", "s3"],
                "a": [1.0, np.nan, 2.0],
                "weight": [1.0, 10.0, 2.0],
            },
            index=pd.Index([2, 2, 1]),
        )
        target = pd.DataFrame(
            {"id": ["t1", "t2"], "a": [1.0, 2.0], "weight": [3.0, 5.0]}
        )
        for method in ("poststratify", "rake"):
            with self.subTest(method=method):
                fitted = _frame(sample, target).fit(
                    method=method, transformations=None, na_action="drop"
                )
                expected = pd.Series(
                    [3.0, np.nan, 5.0], index=sample.index, name="weight"
                )
                pd.testing.assert_series_equal(fitted.weight_series, expected)
                pd.testing.assert_series_equal(fitted.predict_weights(), expected)

    def test_rake_keeps_zero_design_mass_rows_at_zero_in_fit_and_replay(self) -> None:
        sample = pd.DataFrame(
            {
                "id": ["s1", "s2", "s3", "s4"],
                "a": ["a", "a", "b", "b"],
                "b": ["x", "y", "x", "y"],
                "weight": [0.0, 2.0, 3.0, 4.0],
            }
        )
        target = sample.assign(id=["t1", "t2", "t3", "t4"], weight=[1.0, 1.0, 2.0, 5.0])
        fitted = _frame(sample, target).fit(method="rake", transformations=None)
        expected = sample["weight"]
        pd.testing.assert_series_equal(fitted.weight_series, expected)
        pd.testing.assert_series_equal(fitted.predict_weights(), expected)
        scoring = _frame(sample.assign(id=["h1", "h2", "h3", "h4"]), target)
        pd.testing.assert_series_equal(fitted.predict_weights(data=scoring), expected)
        unsupported = _frame(sample.assign(weight=[1.0, 2.0, 3.0, 4.0]), target)
        with self.assertRaisesRegex(ValueError, "zero fit-time sample mass"):
            fitted.predict_weights(data=unsupported)
