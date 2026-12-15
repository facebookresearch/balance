# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import unittest
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
from balance import BalanceFrame, SampleFrame
from balance.testutil import _SKLEARN_1_4_AVAILABLE
from balance.util import _assert_type
from balance.utils.model_matrix import model_matrix
from sklearn.ensemble import HistGradientBoostingClassifier


def _identity(values: pd.Series) -> pd.Series:
    return values


def _frame(sample: pd.DataFrame, target: pd.DataFrame) -> BalanceFrame:
    return BalanceFrame(
        sample=SampleFrame.from_frame(sample, standardize_types=False),
        target=SampleFrame.from_frame(target, standardize_types=False),
    )


def _population(groups: list[str | None], prefix: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": [f"{prefix}{position}" for position in range(len(groups))],
            "a": pd.Categorical(groups),
            "weight": [1.0] * len(groups),
        }
    )


class WeightingMissingCellTest(unittest.TestCase):
    def test_model_matrix_and_covariate_means_separate_literal_and_missing(
        self,
    ) -> None:
        sample = _population(["_NA", None, "a"], "s").assign(weight=[2.0, 7.0, 3.0])
        result = model_matrix(sample[["a"]], return_type="one")
        matrix = _assert_type(result["model_matrix"], pd.DataFrame)
        np.testing.assert_array_equal(matrix["a[_NA]"], [1, 0, 0])
        np.testing.assert_array_equal(matrix["a[__balance_na__]"], [0, 1, 0])
        means = SampleFrame.from_frame(sample, standardize_types=False).covars().mean()
        self.assertAlmostEqual(float(means["a[_NA]"].iloc[0]), 2 / 12)
        self.assertAlmostEqual(float(means["a[__balance_na__]"].iloc[0]), 7 / 12)

    def test_literal_missing_label_and_null_have_distinct_cell_weights(self) -> None:
        values = ["__NaN__", None, "a", "__balance_cell_literal____NaN__"]
        for dtype in ("object", "category"):
            sample = pd.DataFrame(
                {
                    "id": ["s0", "s1", "s2", "s3"],
                    "a": pd.array(values, dtype=dtype),
                    "b": ["x"] * 4,
                    "weight": [1.0] * 4,
                },
                index=pd.Index([9, 9, 3, 2], name="row"),
            )
            expected = pd.Series(
                [2.0, 7.0, 3.0, 5.0], index=sample.index, name="weight"
            )
            target = sample.assign(id=["t0", "t1", "t2", "t3"], weight=expected)
            for method in ("rake", "poststratify"):
                with self.subTest(dtype=dtype, method=method):
                    fitted = _frame(sample, target).fit(
                        method=method, transformations=None
                    )
                    pd.testing.assert_series_equal(fitted.weight_series, expected)
                    pd.testing.assert_series_equal(fitted.predict_weights(), expected)
                    pd.testing.assert_series_equal(
                        fitted.predict_weights(data=_frame(sample.iloc[::-1], target)),
                        expected.iloc[::-1],
                    )

    def test_literal_and_null_cannot_alias_a_fitted_cell_during_transfer(self) -> None:
        for fit_level, scoring_level in ((None, "__NaN__"), ("__NaN__", None)):
            sample = pd.DataFrame(
                {
                    "id": ["s0", "s1"],
                    "a": [fit_level, "a"],
                    "b": ["x", "x"],
                    "weight": [1.0, 1.0],
                }
            )
            target = sample.assign(id=["t0", "t1"], weight=[2.0, 3.0])
            holdout = sample.assign(id=["h0", "h1"], a=[scoring_level, "a"])
            for method, message in (
                ("rake", "do not map to stored"),
                ("poststratify", "missing from stored fit-time"),
            ):
                with self.subTest(method=method, fit_level=fit_level):
                    fitted = _frame(sample, target).fit(
                        method=method, transformations=None
                    )
                    with self.assertRaisesRegex(ValueError, message):
                        fitted.predict_weights(data=_frame(holdout, target))

    def test_legacy_missing_labels_replay_and_transfer_missing_values(
        self,
    ) -> None:
        # Models saved by earlier releases have no ``escaped_cell_labels`` entry
        # and store missing values under the plain ``"__NaN__"`` label.
        sample = pd.DataFrame(
            {
                "id": ["s0", "s1"],
                "a": [None, "a"],
                "b": ["x", "x"],
                "weight": [1.0, 1.0],
            }
        )
        target = sample.assign(id=["t0", "t1"], weight=[2.0, 3.0])
        scoring = sample.assign(id=["h0", "h1"], weight=[3.0, 2.0])
        literal = scoring.assign(a=["__NaN__", "a"])
        for method in ("rake", "poststratify"):
            with self.subTest(method=method):
                fitted = _frame(sample, target).fit(method=method, transformations=None)
                model = _assert_type(fitted.model)
                for key in (
                    "escaped_cell_labels",
                    "sample_cell_mass",
                    "target_cell_mass",
                ):
                    model.pop(key, None)
                np.testing.assert_allclose(fitted.predict_weights(), [2.0, 3.0])
                # New missing values map to the stored missing-value cell, as
                # they did in the release that saved the model.
                np.testing.assert_allclose(
                    fitted.predict_weights(data=_frame(scoring, target)), [2.5, 2.5]
                )
                np.testing.assert_allclose(
                    fitted.predict_weights(data=_frame(sample.iloc[1:], target)), [5.0]
                )
                with self.assertRaisesRegex(
                    ValueError, "ambiguous missing-cell labels"
                ):
                    fitted.predict_weights(data=_frame(literal, target))

    def test_encoded_propensity_models_reject_cross_batch_missing_label_aliases(
        self,
    ) -> None:
        for fit_level, scoring_level in ((None, "_NA"), ("_NA", None)):
            sample = _population(["a"] * 8 + ["b"] * 4 + [fit_level] * 2, "s")
            target = _population(["a"] * 2 + ["b"] * 4 + [fit_level] * 8, "t")
            holdout_target = _population(["a", "b"], "j")
            for method, options in (
                ("ipw", {"num_lambdas": 1, "lambda_max": 0.001}),
                ("cbps", {}),
            ):
                with self.subTest(method=method, fit_level=fit_level):
                    fitted = _frame(sample, target).fit(
                        method=method,
                        transformations=None,
                        formula="C(a)",
                        **cast(dict[str, Any], options),
                    )
                    fitting_levels = _frame(
                        _population([fit_level, "a", "b"], "h"), holdout_target
                    )
                    aliased_level = _frame(
                        _population([scoring_level, "a", "b"], "h"), holdout_target
                    )
                    for legacy in (False, True):
                        with self.subTest(legacy=legacy):
                            if legacy:
                                _assert_type(fitted.model)["preprocessing_state"].pop(
                                    "categorical_na_markers"
                                )
                            self.assertTrue(
                                np.isfinite(
                                    fitted.predict_weights(data=fitting_levels)
                                ).all()
                            )
                            with self.assertRaisesRegex(
                                ValueError, "unseen categories"
                            ):
                                fitted.predict_weights(data=aliased_level)

    def test_encoded_propensity_models_fit_literal_and_missing_levels_separately(
        self,
    ) -> None:
        sample = _population(["a"] * 8 + ["b"] * 4 + ["_NA"] * 6 + [None] * 2, "s")
        target = _population(["a"] * 2 + ["b"] * 4 + ["_NA"] * 2 + [None] * 8, "t")
        holdout = _frame(_population(["_NA", None, "a", "b"], "h"), target)
        for method, options in (
            ("ipw", {"num_lambdas": 1, "lambda_max": 0.001}),
            ("cbps", {}),
        ):
            with self.subTest(method=method):
                fitted = _frame(sample, target).fit(
                    method=method,
                    transformations=None,
                    formula='C(a, Treatment(reference="_NA"))',
                    **cast(dict[str, Any], options),
                )
                pd.testing.assert_series_equal(
                    fitted.predict_weights(), fitted.weight_series
                )
                transferred = fitted.predict_weights(data=holdout)
                self.assertGreater(
                    float(transferred.iloc[1]), float(transferred.iloc[0])
                )

    @pytest.mark.requires_sklearn_1_4
    @unittest.skipUnless(_SKLEARN_1_4_AVAILABLE, "requires sklearn >= 1.4")
    def test_native_ipw_preserves_literal_and_missing_categories(self) -> None:
        sample = _population(["a"] * 8 + ["b"] * 4 + ["_NA"] * 6 + [None] * 2, "s")
        target = _population(["a"] * 2 + ["b"] * 4 + ["_NA"] * 2 + [None] * 8, "t")
        fitted = _frame(sample, target).fit(
            method="ipw",
            transformations=None,
            use_model_matrix=False,
            model=HistGradientBoostingClassifier(
                categorical_features="from_dtype", min_samples_leaf=1, max_iter=12
            ),
        )
        holdout = _frame(_population(["_NA", None, "a", "b"], "h"), target)
        transferred = fitted.predict_weights(data=holdout)
        self.assertGreater(float(transferred.iloc[1]), float(transferred.iloc[0]))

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
