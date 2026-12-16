# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.


from __future__ import (
    absolute_import,
    annotations,
    division,
    print_function,
    unicode_literals,
)

import warnings

import balance.testutil
import numpy as np
import pandas as pd
from balance import adjustment as balance_adjustment
from balance.sample_class import Sample
from balance.util import _assert_type
from balance.weighting_methods.poststratify import (
    _predict_weights_from_model,
    poststratify,
)


def _astype_str(s: pd.Series) -> pd.Series:
    return s.astype(str)


class Testpoststratify(
    balance.testutil.BalanceTestCase,
):
    def test_poststratify_binned_cells_do_not_warn(self) -> None:
        # Default transformations bin the numeric covariate `a` into pandas
        # intervals, which pandas 2.x would infer as an IntervalIndex with a
        # FutureWarning when looking up each row's cell.
        sample = pd.DataFrame(
            {
                "a": (0, 0, 0, 0, 1, 1, 0, 1),
                "c": ("a", "a", "a", "a", "a", "a", "b", "b"),
            },
        )
        target = pd.DataFrame({"a": (0, 1, 0, 1), "c": ("a", "a", "b", "b")})
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            result = poststratify(
                sample_df=sample,
                sample_weights=pd.Series([1] * 8),
                target_df=target,
                target_weights=pd.Series([4, 2, 2, 8]),
            )["weight"]
        self.assertEqual(result.tolist(), [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 8.0])

    def test_poststratify(self) -> None:
        s = pd.DataFrame(
            {
                "a": (0, 1, 0, 1),
                "c": ("a", "a", "b", "b"),
            },
        )
        s_weights = pd.Series([4, 2, 1, 1])
        t = s
        t_weights = pd.Series([4, 2, 2, 8])
        result = poststratify(
            sample_df=s, sample_weights=s_weights, target_df=t, target_weights=t_weights
        )["weight"]
        self.assertEqual(result, t_weights.astype("float64"))

        # same example when dataframe of elements are all related to weights of one
        s = pd.DataFrame(
            {
                "a": (0, 0, 0, 0, 1, 1, 0, 1),
                "c": ("a", "a", "a", "a", "a", "a", "b", "b"),
            },
        )
        s_weights = pd.Series([1, 1, 1, 1, 1, 1, 1, 1])
        result = poststratify(
            sample_df=s, sample_weights=s_weights, target_df=t, target_weights=t_weights
        )["weight"]
        self.assertEqual(result, pd.Series((1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 8.0)))

        # same example with normalized weights
        s = pd.DataFrame(
            {
                "a": (0, 1, 0, 1),
                "c": ("a", "a", "b", "b"),
            },
        )
        s_weights = pd.Series([1 / 2, 1 / 4, 1 / 8, 1 / 8])
        result = poststratify(
            sample_df=s, sample_weights=s_weights, target_df=t, target_weights=t_weights
        )["weight"]
        self.assertEqual(result, t_weights.astype("float64"))

        sample = Sample.from_frame(
            df=s.assign(id=range(len(s)), w=s_weights),
            id_column="id",
            weight_column="w",
        )
        target = Sample.from_frame(
            df=t.assign(id=range(len(t)), w=t_weights),
            id_column="id",
            weight_column="w",
        )
        adjusted = sample.adjust(target, method="poststratify", transformations=None)
        expected_adjusted_weights = t_weights.astype("float64").rename("w")
        pd.testing.assert_series_equal(
            adjusted.weights().df["w"].reset_index(drop=True),
            expected_adjusted_weights,
        )
        self.assertAlmostEqual(
            float(adjusted.weights().df["w"].sum()), float(t_weights.sum())
        )

        # test through adjustment
        sample = Sample.from_frame(
            df=pd.DataFrame(
                {
                    "a": (1, 2, 3, 1),
                    "b": (-42, 8, 2, -42),
                    "o": (7, 8, 9, 10),
                    "c": ("x", "y", "z", "x"),
                    "id": (1, 2, 3, 4),
                    "w": (0.5, 2, 1, 1),
                }
            ),
            id_column="id",
            weight_column="w",
            outcome_columns="o",
        )
        target = Sample.from_frame(
            pd.DataFrame(
                {
                    "a": (1, 2, 3),
                    "b": (-42, 8, 2),
                    "c": ("x", "y", "z"),
                    "id": (1, 2, 3),
                    "w": (2, 0.5, 1),
                }
            ),
            id_column="id",
            weight_column="w",
        )
        result = sample.adjust(target, method="poststratify", transformations=None)
        expected = pd.Series(
            (
                (2 / 1.5 * 0.5),
                (0.5 / 2 * 2),
                (1 / 1 * 1),
                (2 / 1.5 * 1),
            )
        )
        self.assertEqual(expected, result.weights().df.iloc[:, 0].values)

    def test_poststratify_weight_trimming_applied(self) -> None:
        s = pd.DataFrame(
            {
                "a": (0, 1, 0, 1),
                "c": ("a", "a", "b", "b"),
            },
        )
        s_weights = pd.Series([4, 2, 1, 1])
        t = s
        t_weights = pd.Series([4, 2, 2, 8])

        baseline_result = poststratify(
            sample_df=s,
            sample_weights=s_weights,
            target_df=t,
            target_weights=t_weights,
        )["weight"]
        assert isinstance(baseline_result, pd.Series)
        baseline = baseline_result

        trimmed_result = poststratify(
            sample_df=s,
            sample_weights=s_weights,
            target_df=t,
            target_weights=t_weights,
            weight_trimming_mean_ratio=1.0,
        )["weight"]
        assert isinstance(trimmed_result, pd.Series)
        trimmed = trimmed_result

        expected = balance_adjustment.trim_weights(
            baseline,
            target_sum_weights=baseline.sum(),
            weight_trimming_mean_ratio=1.0,
        ).rename(baseline.name)

        pd.testing.assert_series_equal(trimmed, expected)

    def test_poststratify_percentile_trimming_applied(self) -> None:
        s = pd.DataFrame(
            {
                "a": (0, 1, 0, 1),
                "c": ("a", "a", "b", "b"),
            },
        )
        s_weights = pd.Series([4, 2, 1, 1])
        t = s
        t_weights = pd.Series([4, 2, 2, 8])

        baseline_result = poststratify(
            sample_df=s,
            sample_weights=s_weights,
            target_df=t,
            target_weights=t_weights,
        )["weight"]
        assert isinstance(baseline_result, pd.Series)
        baseline = baseline_result

        trimmed_result = poststratify(
            sample_df=s,
            sample_weights=s_weights,
            target_df=t,
            target_weights=t_weights,
            weight_trimming_percentile=0.25,
        )["weight"]
        assert isinstance(trimmed_result, pd.Series)
        trimmed = trimmed_result

        expected = balance_adjustment.trim_weights(
            baseline,
            target_sum_weights=baseline.sum(),
            weight_trimming_percentile=0.25,
        ).rename(baseline.name)

        pd.testing.assert_series_equal(trimmed, expected)

    def test_poststratify_stores_fit_metadata_when_enabled(self) -> None:
        sample_df = pd.DataFrame({"a": ["x", "y", "x"], "b": ["u", "u", "v"]})
        target_df = pd.DataFrame({"a": ["x", "y", "x"], "b": ["u", "u", "v"]})
        s_weights = pd.Series([1.0, 1.0, 1.0])
        t_weights = pd.Series([1.0, 1.0, 1.0])

        result = poststratify(
            sample_df=sample_df,
            sample_weights=s_weights,
            target_df=target_df,
            target_weights=t_weights,
            variables=["a", "b"],
            transformations=None,
            store_fit_metadata=True,
        )
        model = result["model"]
        assert isinstance(model, dict)
        self.assertEqual(model["method"], "poststratify")
        self.assertIn("cell_weight_ratio", model)
        self.assertIn("training_sample_weights", model)
        self.assertIn("training_target_weights", model)
        self.assertIn("variables", model)
        self.assertIsNone(model.get("transformations_origin"))
        self.assertTrue(bool(model.get("store_fit_metadata")))

    def test_poststratify_stores_resolved_default_transformations_in_metadata(
        self,
    ) -> None:
        sample_df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": ["x", "y", "x"]})
        target_df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": ["x", "y", "x"]})
        s_weights = pd.Series([1.0, 1.0, 1.0])
        t_weights = pd.Series([1.0, 1.0, 1.0])

        result = poststratify(
            sample_df=sample_df,
            sample_weights=s_weights,
            target_df=target_df,
            target_weights=t_weights,
            variables=["a", "b"],
            transformations="default",
            store_fit_metadata=True,
        )
        model = result["model"]
        assert isinstance(model, dict)
        self.assertIsInstance(model.get("transformations"), dict)
        self.assertEqual(model.get("transformations_origin"), "default")
        self.assertEqual(set(model["transformations"].keys()), {"a", "b"})

    def test_poststratify_defaults_to_minimal_model_payload(self) -> None:
        sample_df = pd.DataFrame({"a": ["x", "y", "x"]})
        target_df = pd.DataFrame({"a": ["x", "x", "y"]})
        weights = pd.Series([1.0, 1.0, 1.0])
        result = poststratify(
            sample_df=sample_df,
            sample_weights=weights,
            target_df=target_df,
            target_weights=weights,
            variables=["a"],
            transformations=None,
        )
        model = result["model"]
        assert isinstance(model, dict)
        self.assertEqual(model, {"method": "poststratify"})

    def test_poststratify_can_disable_fit_metadata_storage(self) -> None:
        sample_df = pd.DataFrame({"a": ["x", "y", "x"]})
        target_df = pd.DataFrame({"a": ["x", "x", "y"]})
        s_weights = pd.Series([1.0, 1.0, 1.0])
        t_weights = pd.Series([1.0, 1.0, 1.0])

        result = poststratify(
            sample_df=sample_df,
            sample_weights=s_weights,
            target_df=target_df,
            target_weights=t_weights,
            variables=["a"],
            transformations=None,
            store_fit_metadata=False,
        )
        model = result["model"]
        assert isinstance(model, dict)
        self.assertEqual(model, {"method": "poststratify"})

    def test_poststratify_na_drop_stores_full_training_weight_indices(self) -> None:
        sample_df = pd.DataFrame({"a": ["x", "y", None], "b": ["u", "v", "u"]})
        target_df = pd.DataFrame({"a": ["x", "y", None], "b": ["u", "v", "v"]})
        s_weights = pd.Series([1.0, 2.0, 3.0], index=["s0", "s1", "s2"])
        t_weights = pd.Series([1.0, 1.0, 1.0], index=["t0", "t1", "t2"])
        sample_df.index = s_weights.index
        target_df.index = t_weights.index

        result = poststratify(
            sample_df=sample_df,
            sample_weights=s_weights,
            target_df=target_df,
            target_weights=t_weights,
            variables=["a"],
            transformations=None,
            na_action="drop",
            strict_matching=False,
            store_fit_metadata=True,
        )
        model = result["model"]
        assert isinstance(model, dict)
        stored_sample = _assert_type(model.get("training_sample_weights"))
        stored_target = _assert_type(model.get("training_target_weights"))
        self.assertTrue(stored_sample.index.equals(s_weights.index))
        self.assertTrue(stored_target.index.equals(t_weights.index))

    def test_poststratify_rejects_non_bool_store_fit_metadata(self) -> None:
        sample_df = pd.DataFrame({"a": ["x", "y"]})
        target_df = pd.DataFrame({"a": ["x", "y"]})
        weights = pd.Series([1.0, 1.0])
        with self.assertRaisesRegex(TypeError, "store_fit_metadata"):
            poststratify(
                sample_df=sample_df,
                sample_weights=weights,
                target_df=target_df,
                target_weights=weights,
                variables=["a"],
                transformations=None,
                store_fit_metadata="False",  # type: ignore[arg-type]
            )

    def test_poststratify_rejects_unknown_kwargs(self) -> None:
        sample_df = pd.DataFrame({"a": ["x", "y"]})
        target_df = pd.DataFrame({"a": ["x", "y"]})
        weights = pd.Series([1.0, 1.0])
        with self.assertRaisesRegex(TypeError, "Unexpected keyword arguments: typo"):
            poststratify(
                sample_df=sample_df,
                sample_weights=weights,
                target_df=target_df,
                target_weights=weights,
                variables=["a"],
                transformations=None,
                typo=True,
            )

    def test_poststratify_rejects_unpickleable_transformations_when_storing_metadata(
        self,
    ) -> None:
        sample_df = pd.DataFrame({"a": ["x", "y", "x"]})
        target_df = pd.DataFrame({"a": ["x", "y", "y"]})
        weights = pd.Series([1.0, 1.0, 1.0])

        with self.assertRaisesRegex(ValueError, "must be pickleable"):
            poststratify(
                sample_df=sample_df,
                sample_weights=weights,
                target_df=target_df,
                target_weights=weights,
                variables=["a"],
                transformations={"a": lambda x: x},
                store_fit_metadata=True,
            )

    def test_poststratify_variables_arg(self) -> None:
        s = pd.DataFrame(
            {
                "a": (0, 1, 0, 1),
                "c": ("a", "a", "b", "b"),
            },
        )
        s_weights = pd.Series([4, 2, 2, 3])
        t = s
        t_weights = pd.Series([4, 2, 2, 8])
        result = poststratify(
            sample_df=s,
            sample_weights=s_weights,
            target_df=t,
            target_weights=t_weights,
            variables=["a"],
        )["weight"]
        self.assertEqual(result, pd.Series([4.0, 4.0, 2.0, 6.0]))

    def test_poststratify_transformations(self) -> None:
        # for numeric
        size = 10000
        s = pd.DataFrame({"age": np.random.uniform(0, 1, size)})
        tmp = int(size * 0.2)
        t = pd.DataFrame(
            {
                "age": np.concatenate(
                    (
                        np.random.uniform(0, 0.4, tmp),
                        np.random.uniform(0.4, 1, size - tmp),
                    )
                )
            }
        )
        result = poststratify(
            sample_df=s,
            sample_weights=pd.Series([1] * size),
            target_df=t,
            target_weights=pd.Series([1] * size),
        )["weight"]

        # age>0.4 has 4 times as many people than age <0.4 in the target
        # Check that the weights come out as 0.2 and 0.8
        eps = 0.05
        self.assertAlmostEqual(result[s.age < 0.4].sum() / size, 0.2, delta=eps)
        self.assertAlmostEqual(result[s.age >= 0.4].sum() / size, 0.8, delta=eps)

        # for strings
        size = 10000
        s = pd.DataFrame(
            {"x": np.random.choice(("a", "b", "c"), size, p=(0.95, 0.035, 0.015))}
        )
        t = pd.DataFrame(
            {"x": np.random.choice(("a", "b", "c"), size, p=(0.95, 0.015, 0.035))}
        )
        result = poststratify(
            sample_df=s,
            sample_weights=pd.Series([1] * size),
            target_df=t,
            target_weights=pd.Series([1] * size),
        )["weight"]

        # Output weights should ignore the difference between values 'b' and 'c'
        # since these are combined in default transformations (into '_lumped_other').
        # Hence their frequency would be as in sample
        eps = 0.05
        self.assertAlmostEqual(result[s.x == "a"].sum() / size, 0.95, delta=eps)
        self.assertAlmostEqual(result[s.x == "b"].sum() / size, 0.035, delta=eps)
        self.assertAlmostEqual(result[s.x == "c"].sum() / size, 0.015, delta=eps)

    def test_poststratify_formula(self) -> None:
        s = pd.DataFrame(
            {
                "a": (0, 1, 0, 1),
                "c": ("a", "a", "b", "b"),
            },
        )
        s_weights = pd.Series([4, 2, 2, 3])
        t = s
        t_weights = pd.Series([4, 2, 2, 8])

        result_formula = poststratify(
            sample_df=s,
            sample_weights=s_weights,
            target_df=t,
            target_weights=t_weights,
            formula=["a"],
            transformations=None,
        )["weight"]
        self.assertEqual(result_formula, pd.Series([4.0, 4.0, 2.0, 6.0]))

        sample = Sample.from_frame(
            df=pd.DataFrame(
                {
                    "a": (0, 1, 0, 1),
                    "c": ("a", "a", "b", "b"),
                    "id": (1, 2, 3, 4),
                    "w": s_weights,
                }
            ),
            id_column="id",
            weight_column="w",
        )
        target = Sample.from_frame(
            pd.DataFrame(
                {
                    "a": (0, 1, 0, 1),
                    "c": ("a", "a", "b", "b"),
                    "id": (5, 6, 7, 8),
                    "w": t_weights,
                }
            ),
            id_column="id",
            weight_column="w",
        )
        adjusted = sample.adjust(
            target,
            method="poststratify",
            formula=["a"],
            transformations=None,
        )
        self.assertEqual(
            adjusted.weights().df.iloc[:, 0].reset_index(drop=True),
            pd.Series([4.0, 4.0, 2.0, 6.0], name="w"),
        )

    def test_blog_v0_20_0_poststratify_interaction_formula(self) -> None:
        """Mirrors the "Formula support for poststratification" snippet from
        the v0.20.0 blog post
        (``website/blog/2026/04/26/balance-0-20-0.md``)."""
        sample_df = pd.DataFrame(
            {
                "id": ["1", "2", "3", "4"],
                "gender": ["F", "F", "M", "M"],
                "age_group": ["18-34", "35+", "18-34", "35+"],
                "weight": [1.0, 1.0, 1.0, 1.0],
            }
        )
        target_df = pd.DataFrame(
            {
                "id": ["11", "12", "13", "14", "15", "16"],
                "gender": ["F", "F", "F", "M", "M", "M"],
                "age_group": ["18-34", "18-34", "35+", "18-34", "35+", "35+"],
                "weight": [1.0] * 6,
            }
        )

        sample = Sample.from_frame(
            sample_df,
            id_column="id",
            weight_column="weight",
            standardize_types=False,
        )
        target = Sample.from_frame(
            target_df,
            id_column="id",
            weight_column="weight",
            standardize_types=False,
        )
        adj = sample.adjust(target, method="poststratify", formula="gender:age_group")

        weights = adj.weights().df["weight"].round(3).tolist()
        self.assertEqual(weights, [2.0, 1.0, 1.0, 2.0])

    def test_poststratify_formula_edge_cases(self) -> None:
        s = pd.DataFrame(
            {
                "a": (0, 1, 0, 1),
                "b": ("x", "x", "y", "y"),
                "c": ("u", "v", "u", "v"),
            },
        )
        s_weights = pd.Series([1.0, 1.0, 1.0, 1.0])
        t = s.copy()
        t_weights = pd.Series([1.0, 3.0, 1.0, 3.0])

        # Reference result: joint cells on (a, b) via `variables=`.
        result_with_variables = poststratify(
            sample_df=s,
            sample_weights=s_weights,
            target_df=t,
            target_weights=t_weights,
            variables=["a", "b"],
            transformations=None,
        )["weight"]

        # Interaction operator `:` is the canonical poststratify syntax.
        result_with_interaction = poststratify(
            sample_df=s,
            sample_weights=s_weights,
            target_df=t,
            target_weights=t_weights,
            formula="a:b",
            transformations=None,
        )["weight"]
        pd.testing.assert_series_equal(result_with_interaction, result_with_variables)

        # Dot expansion with exclusion: all common columns minus `c`.
        result_with_dot = poststratify(
            sample_df=s,
            sample_weights=s_weights,
            target_df=t,
            target_weights=t_weights,
            formula=". - c",
            transformations=None,
        )["weight"]
        pd.testing.assert_series_equal(result_with_dot, result_with_variables)

        # Plain `.` picks up every common column jointly.
        result_with_bare_dot = poststratify(
            sample_df=s,
            sample_weights=s_weights,
            target_df=t,
            target_weights=t_weights,
            formula=".",
            transformations=None,
        )["weight"]
        result_with_all_vars = poststratify(
            sample_df=s,
            sample_weights=s_weights,
            target_df=t,
            target_weights=t_weights,
            variables=["a", "b", "c"],
            transformations=None,
        )["weight"]
        pd.testing.assert_series_equal(result_with_bare_dot, result_with_all_vars)

        # A leading `~` LHS is ignored.
        result_with_tilde = poststratify(
            sample_df=s,
            sample_weights=s_weights,
            target_df=t,
            target_weights=t_weights,
            formula="outcome ~ a:b",
            transformations=None,
        )["weight"]
        pd.testing.assert_series_equal(result_with_tilde, result_with_variables)

        # List form joint-cells all items, equivalent to ":"-joining them.
        result_with_list = poststratify(
            sample_df=s,
            sample_weights=s_weights,
            target_df=t,
            target_weights=t_weights,
            formula=["a", "b"],
            transformations=None,
        )["weight"]
        pd.testing.assert_series_equal(result_with_list, result_with_variables)

        # Three-way interaction still works.
        result_with_triple_interaction = poststratify(
            sample_df=s,
            sample_weights=s_weights,
            target_df=t,
            target_weights=t_weights,
            formula="a:b:c",
            transformations=None,
        )["weight"]
        pd.testing.assert_series_equal(
            result_with_triple_interaction, result_with_all_vars
        )

    def test_poststratify_formula_filters_out_of_scope_transformations(self) -> None:
        s = pd.DataFrame(
            {
                "a": (0, 0, 1, 1),
                "b": ("x", "y", "x", "y"),
            }
        )
        s_weights = pd.Series([1.0, 1.0, 1.0, 1.0])
        t = s.copy()
        t_weights = pd.Series([1.0, 1.0, 3.0, 3.0])

        expected = poststratify(
            sample_df=s,
            sample_weights=s_weights,
            target_df=t,
            target_weights=t_weights,
            formula="a",
            transformations=None,
        )["weight"]

        transformed = poststratify(
            sample_df=s,
            sample_weights=s_weights,
            target_df=t,
            target_weights=t_weights,
            formula="a",
            transformations={"b": lambda x: x},
        )["weight"]
        pd.testing.assert_series_equal(transformed, expected)

    def test_poststratify_formula_keeps_positional_argument_compatibility(self) -> None:
        s = pd.DataFrame(
            {
                "a": (0, 1, 0, 1),
                "c": ("a", "a", "b", "b"),
            },
        )
        s_weights = pd.Series([4, 2, 2, 3])
        t = s
        t_weights = pd.Series([4, 2, 2, 8])

        result_positional = poststratify(
            s,
            s_weights,
            t,
            t_weights,
            None,  # variables
            None,  # transformations
            True,  # transformations_drop
            True,  # strict_matching
            "add_indicator",  # na_action
            None,  # weight_trimming_mean_ratio
            None,  # weight_trimming_percentile
            True,  # keep_sum_of_weights
        )["weight"]
        result_keywords = poststratify(
            sample_df=s,
            sample_weights=s_weights,
            target_df=t,
            target_weights=t_weights,
            transformations=None,
        )["weight"]
        pd.testing.assert_series_equal(result_positional, result_keywords)

        result_with_formula = poststratify(
            s,
            s_weights,
            t,
            t_weights,
            None,
            None,
            True,
            True,
            "add_indicator",
            None,
            None,
            True,
            formula=["a"],
        )["weight"]
        self.assertEqual(result_with_formula, pd.Series([4.0, 4.0, 2.0, 6.0]))

    def test_poststratify_na_action(self) -> None:
        s = pd.DataFrame(
            {
                "a": (1, np.nan, 2),
                "b": ("x", "x", "y"),
            }
        )
        t = s.copy()
        s_weights = pd.Series([1, 1, 1])
        t_weights = pd.Series([2, 3, 4])

        result_add = poststratify(
            sample_df=s,
            sample_weights=s_weights,
            target_df=t,
            target_weights=t_weights,
            na_action="add_indicator",
            transformations=None,
        )["weight"]
        self.assertEqual(result_add, t_weights.astype("float64"))

        result_drop = poststratify(
            sample_df=s,
            sample_weights=s_weights,
            target_df=t,
            target_weights=t_weights,
            na_action="drop",
            transformations=None,
        )["weight"]
        expected = t_weights.loc[s.dropna().index].astype("float64")
        self.assertEqual(result_drop, expected)

    def _numeric_with_missing_frames(
        self,
    ) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
        # Identical sample and target rows; the target up-weights age < 50.
        age = pd.Series(list(np.arange(100, dtype=float)) + [np.nan] * 5)
        df = pd.DataFrame({"age": age})
        sample_weights = pd.Series(np.ones(len(df)))
        target_weights = pd.Series(np.where(age < 50, 3.0, 1.0))
        return df, sample_weights, target_weights

    def test_poststratify_default_transformations_bin_numeric_with_missing(
        self,
    ) -> None:
        """A numeric covariate with missing values is still binned by the
        default transformations (NaN forms its own cell) instead of being
        lumped into a single cell."""
        df, sample_weights, target_weights = self._numeric_with_missing_frames()
        result = poststratify(
            sample_df=df,
            sample_weights=sample_weights,
            target_df=df.copy(),
            target_weights=target_weights,
        )["weight"]
        np.testing.assert_allclose(result.to_numpy(), target_weights.to_numpy())

    def test_poststratify_replay_bins_numeric_with_missing(self) -> None:
        """In-place replay of a default-transformation fit reproduces the
        binned numeric-with-missing weights."""
        df, sample_weights, target_weights = self._numeric_with_missing_frames()
        model = poststratify(
            sample_df=df,
            sample_weights=sample_weights,
            target_df=df.copy(),
            target_weights=target_weights,
            store_fit_metadata=True,
        )["model"]
        replayed = _predict_weights_from_model(
            model,
            df,
            sample_weights,
            df.copy(),
            target_weights,
            is_transfer=False,
        )
        np.testing.assert_allclose(replayed.to_numpy(), target_weights.to_numpy())

    def test_poststratify_categorical_columns_match_object_columns(self) -> None:
        """Unobserved categorical levels do not create cells: weights and stored
        cell ratios match the equivalent object-dtype fit (no inf ratios for
        target-only levels)."""
        levels = pd.CategoricalDtype(["a", "b", "c"])
        sample_df = pd.DataFrame({"g": pd.Series(["a", "b", "a", "b"], dtype=levels)})
        target_df = pd.DataFrame({"g": pd.Series(["a", "b", "c", "c"], dtype=levels)})
        kwargs = {
            "sample_weights": pd.Series(np.ones(4)),
            "target_weights": pd.Series(np.ones(4)),
            "transformations": None,
            "na_action": "drop",
            "store_fit_metadata": True,
        }
        categorical = poststratify(sample_df=sample_df, target_df=target_df, **kwargs)
        as_object = poststratify(
            sample_df=sample_df.astype(object),
            target_df=target_df.astype(object),
            **kwargs,
        )
        np.testing.assert_allclose(
            categorical["weight"].to_numpy(), as_object["weight"].to_numpy()
        )
        categorical_ratio = categorical["model"]["cell_weight_ratio"]
        self.assertFalse(np.isinf(categorical_ratio.to_numpy()).any())
        self.assertEqual(
            categorical_ratio.dropna().to_dict(),
            as_object["model"]["cell_weight_ratio"].dropna().to_dict(),
        )

    def test_poststratify_na_drop_warns(self) -> None:
        sample = Sample.from_frame(
            pd.DataFrame(
                {
                    "a": (1, np.nan, 2),
                    "id": (1, 2, 3),
                }
            ),
            id_column="id",
        )
        target = Sample.from_frame(
            pd.DataFrame(
                {
                    "a": (1, 2, np.nan),
                    "id": (1, 2, 3),
                }
            ),
            id_column="id",
        )
        self.assertWarnsRegexp(
            "Dropped 1/3 rows of sample",
            sample.adjust,
            target,
            method="poststratify",
            na_action="drop",
            transformations=None,
        )

    def test_poststratify_dropna_empty(self) -> None:
        s = pd.DataFrame({"a": (np.nan, None), "b": (np.nan, None)})
        s_w = pd.Series((1, 2))
        self.assertRaisesRegex(
            ValueError,
            "Dropping rows led to empty",
            poststratify,
            s,
            s_w,
            s,
            s_w,
            na_action="drop",
            transformations=None,
        )

    def test_poststratify_exceptions(self) -> None:
        # column with name weight
        s = pd.DataFrame(
            {
                "weight": (0, 1, 0, 1),
                "c": ("a", "a", "b", "b"),
            },
        )
        s_weights = pd.Series([4, 2, 1, 1])
        t = pd.DataFrame(
            {
                "a": (0, 1, 0, 1),
                "c": ("a", "a", "b", "b"),
            },
        )
        t_weights = pd.Series([4, 2, 2, 8])
        with self.assertRaisesRegex(
            ValueError,
            "weight can't be a name of a column in sample or target when applying poststratify",
        ):
            poststratify(s, s_weights, t, t_weights)
        with self.assertRaisesRegex(
            ValueError,
            "weight can't be a name of a column in sample or target when applying poststratify",
        ):
            poststratify(t, t_weights, s, s_weights)

        # not all sample cells are in target
        s = pd.DataFrame(
            {
                "a": ("x", "y"),
                "b": (0, 1),
            },
        )
        s_weights = pd.Series([1] * 2)
        t = pd.DataFrame(
            {
                "a": ("x", "x", "y"),
                "b": (0, 1, 0),
            },
        )
        t_weights = pd.Series([2] * 3)
        with self.assertRaisesRegex(
            ValueError, "all combinations of cells in sample_df must be in target_df"
        ):
            poststratify(s, s_weights, t, t_weights)

        # Check that strict_matching=False works
        result = poststratify(
            sample_df=s,
            sample_weights=s_weights,
            target_df=t,
            target_weights=t_weights,
            strict_matching=False,
        )["weight"]
        self.assertEqual(result, pd.Series([2.0, 0.0]))

        with self.assertRaisesRegex(
            ValueError, "`na_action` must be 'add_indicator' or 'drop'"
        ):
            poststratify(
                sample_df=s,
                sample_weights=s_weights,
                target_df=t,
                target_weights=t_weights,
                na_action="invalid",
            )

        with self.assertRaisesRegex(
            ValueError, "Specify only one of `variables` or `formula`"
        ):
            poststratify(
                sample_df=s,
                sample_weights=s_weights,
                target_df=t,
                target_weights=t_weights,
                variables=["a"],
                formula=["a"],
            )

        result_with_empty_variables_and_formula = poststratify(
            sample_df=s,
            sample_weights=s_weights,
            target_df=t,
            target_weights=t_weights,
            variables=[],
            formula=["a"],
        )["weight"]
        self.assertEqual(
            result_with_empty_variables_and_formula,
            pd.Series([4.0, 2.0]),
        )

        with self.assertRaisesRegex(
            ValueError, "`formula` must contain at least one formula string"
        ):
            poststratify(
                sample_df=s,
                sample_weights=s_weights,
                target_df=t,
                target_weights=t_weights,
                formula=[],
            )

        with self.assertRaisesRegex(
            ValueError, "Each element of `formula` must be a string"
        ):
            poststratify(
                sample_df=s,
                sample_weights=s_weights,
                target_df=t,
                target_weights=t_weights,
                formula=["a", 123],  # type: ignore[list-item]
            )

        with self.assertRaisesRegex(
            ValueError, "`formula` must be a string or list of strings"
        ):
            poststratify(
                sample_df=s,
                sample_weights=s_weights,
                target_df=t,
                target_weights=t_weights,
                formula=123,  # type: ignore[arg-type]
            )

        with self.assertRaisesRegex(
            ValueError, "`formula` must be a string or list of strings"
        ):
            poststratify(
                sample_df=s,
                sample_weights=s_weights,
                target_df=t,
                target_weights=t_weights,
                formula=("a",),  # type: ignore[arg-type]
            )

        with self.assertRaisesRegex(
            ValueError, "Formula items must be non-empty strings"
        ):
            poststratify(
                sample_df=s,
                sample_weights=s_weights,
                target_df=t,
                target_weights=t_weights,
                formula=["   "],
            )

        with self.assertRaisesRegex(
            ValueError, "Variable 'missing_var' from `formula` is not present"
        ):
            poststratify(
                sample_df=s,
                sample_weights=s_weights,
                target_df=t,
                target_weights=t_weights,
                formula="missing_var:a",
            )

        with self.assertRaisesRegex(
            ValueError, "Unsupported poststratify formula term"
        ):
            poststratify(
                sample_df=s,
                sample_weights=s_weights,
                target_df=t,
                target_weights=t_weights,
                formula="np.log(a)",
            )

        # `+` (additive) is rejected because poststratify always joint-cells.
        with self.assertRaisesRegex(
            ValueError,
            r"Poststratify formula operator '\+' is not supported",
        ):
            poststratify(
                sample_df=s,
                sample_weights=s_weights,
                target_df=t,
                target_weights=t_weights,
                formula="a + b",
            )

        # `+` inside a list item is also rejected.
        with self.assertRaisesRegex(
            ValueError,
            r"Poststratify formula operator '\+' is not supported",
        ):
            poststratify(
                sample_df=s,
                sample_weights=s_weights,
                target_df=t,
                target_weights=t_weights,
                formula=["a + b"],
            )

        # `*` (main + interaction) is rejected for the same reason.
        with self.assertRaisesRegex(
            ValueError,
            r"Poststratify formula operator '\*' is not supported",
        ):
            poststratify(
                sample_df=s,
                sample_weights=s_weights,
                target_df=t,
                target_weights=t_weights,
                formula="a * b",
            )

        # `+` on the RHS of a `~` is also caught (LHS is ignored).
        with self.assertRaisesRegex(
            ValueError,
            r"Poststratify formula operator '\+' is not supported",
        ):
            poststratify(
                sample_df=s,
                sample_weights=s_weights,
                target_df=t,
                target_weights=t_weights,
                formula="outcome ~ a + b",
            )

        # Mixed `+` inside a dot-expansion expression is rejected BEFORE
        # our internal dot substitution (which also uses `+`).
        with self.assertRaisesRegex(
            ValueError,
            r"Poststratify formula operator '\+' is not supported",
        ):
            poststratify(
                sample_df=s,
                sample_weights=s_weights,
                target_df=t,
                target_weights=t_weights,
                formula="a + . - c",
            )

    def test_chained_adjustment_ipw_then_poststratify_improves_poststrat_covars(
        self,
    ) -> None:
        sample_df = pd.DataFrame(
            {
                "id": [f"s{i}" for i in range(8)],
                "w": np.ones(8),
                "signal": [0, 0, 0, 1, 1, 1, 1, 1],
                "age_group": [
                    "young",
                    "young",
                    "young",
                    "young",
                    "old",
                    "old",
                    "old",
                    "old",
                ],
            }
        )
        target_df = pd.DataFrame(
            {
                "id": [f"t{i}" for i in range(8)],
                "w": np.ones(8),
                "signal": [0, 1, 0, 1, 0, 1, 0, 1],
                "age_group": ["young", "old", "old", "old", "old", "old", "old", "old"],
            }
        )
        sample = Sample.from_frame(sample_df, id_column="id", weight_column="w")
        target = Sample.from_frame(target_df, id_column="id", weight_column="w")

        stage_1 = sample.adjust(
            target,
            method="ipw",
            variables=["signal"],
            transformations=None,
            num_lambdas=1,
        )
        stage_2 = stage_1.adjust(
            method="poststratify",
            variables=["age_group"],
            transformations=None,
        )

        stage_1_asmd = stage_1.covars().asmd()
        stage_2_asmd = stage_2.covars().asmd()
        self.assertLessEqual(
            float(stage_2_asmd.loc["self", "age_group[young]"]),
            float(stage_1_asmd.loc["self", "age_group[young]"]),
        )
        self.assertAlmostEqual(
            float(stage_2_asmd.loc["self", "age_group[young]"]),
            0.0,
            places=10,
        )

    def test_transformations_identity_only_uses_transformed_columns(self) -> None:
        sample_df = pd.DataFrame(
            {
                "age_group": ["young", "young", "old", "old"],
                "region": ["east", "west", "east", "west"],
            }
        )
        target_df = pd.DataFrame(
            {
                "age_group": ["young", "young", "old", "old"],
                "region": ["east", "west", "east", "west"],
            }
        )
        s_weights = pd.Series([1.0, 1.0, 1.0, 1.0])
        t_weights = pd.Series([1.0, 1.0, 1.0, 1.0])

        transformed_only = poststratify(
            sample_df=sample_df,
            sample_weights=s_weights,
            target_df=target_df,
            target_weights=t_weights,
            transformations={"age_group": lambda x: x},
            store_fit_metadata=False,
        )["weight"]
        via_variables = poststratify(
            sample_df=sample_df,
            sample_weights=s_weights,
            target_df=target_df,
            target_weights=t_weights,
            variables=["age_group"],
            transformations=None,
        )["weight"]

        pd.testing.assert_series_equal(transformed_only, via_variables)

    def test_reordered_transformation_preserves_poststratification_cells(self) -> None:
        sample = pd.DataFrame({"group": ["b", "a", "a", "b"]}, index=(5, 2, 5, 8))
        target = pd.DataFrame({"group": ["a", "b", "b"]}, index=(5, 0, 3))

        result = poststratify(
            sample_df=sample,
            sample_weights=pd.Series(1.0, index=sample.index),
            target_df=target,
            target_weights=pd.Series(1.0, index=target.index),
            transformations={"group": lambda values: values.iloc[::-1]},
        )["weight"]

        pd.testing.assert_series_equal(
            result, pd.Series([1.0, 0.5, 0.5, 1.0], index=sample.index)
        )

    def test_transformations_drop_false_keeps_untransformed_columns(self) -> None:
        sample_df = pd.DataFrame(
            {
                "age_group": ["young", "young", "old", "old"],
                "region": ["east", "west", "east", "west"],
            }
        )
        target_df = pd.DataFrame(
            {
                "age_group": ["young", "young", "old", "old"],
                "region": ["east", "west", "east", "west"],
            }
        )
        s_weights = pd.Series([1.0, 1.0, 1.0, 1.0])
        t_weights = pd.Series([1.0, 1.0, 1.0, 1.0])

        transformed_keep_rest = poststratify(
            sample_df=sample_df,
            sample_weights=s_weights,
            target_df=target_df,
            target_weights=t_weights,
            transformations={"age_group": lambda x: x},
            transformations_drop=False,
            store_fit_metadata=False,
        )["weight"]
        via_both_variables = poststratify(
            sample_df=sample_df,
            sample_weights=s_weights,
            target_df=target_df,
            target_weights=t_weights,
            variables=["age_group", "region"],
            transformations=None,
        )["weight"]

        pd.testing.assert_series_equal(transformed_keep_rest, via_both_variables)

    def test_variables_and_transformations_prioritize_explicit_variables(self) -> None:
        def _must_not_run(_: object) -> object:
            raise AssertionError(
                "Transformation outside explicit variables should not run."
            )

        sample_df = pd.DataFrame(
            {
                "age_group": ["young", "young", "old", "old"],
                "region": ["east", "west", "east", "west"],
            }
        )
        target_df = pd.DataFrame(
            {
                "age_group": ["young", "old", "old", "old"],
                "region": ["west", "east", "east", "east"],
            }
        )
        s_weights = pd.Series([1.0, 1.0, 1.0, 1.0])
        t_weights = pd.Series([1.0, 1.0, 1.0, 1.0])

        mixed_arguments = poststratify(
            sample_df=sample_df,
            sample_weights=s_weights,
            target_df=target_df,
            target_weights=t_weights,
            variables=["region"],
            transformations={"age_group": _must_not_run},
            store_fit_metadata=False,
        )["weight"]
        via_region = poststratify(
            sample_df=sample_df,
            sample_weights=s_weights,
            target_df=target_df,
            target_weights=t_weights,
            variables=["region"],
            transformations=None,
        )["weight"]

        pd.testing.assert_series_equal(mixed_arguments, via_region)

    def test_poststratify_drives_asmd_to_zero_on_poststrat_variables(self) -> None:
        sample_df = pd.DataFrame(
            {
                "id": ["1", "2", "3", "4"],
                "w": [1.0, 1.0, 1.0, 1.0],
                "age_group": ["young", "young", "old", "old"],
            }
        )
        target_df = pd.DataFrame(
            {
                "id": ["5", "6", "7", "8"],
                "w": [1.0, 1.0, 1.0, 1.0],
                "age_group": ["young", "old", "old", "old"],
            }
        )
        sample = Sample.from_frame(sample_df, id_column="id", weight_column="w")
        target = Sample.from_frame(target_df, id_column="id", weight_column="w")
        adjusted = sample.adjust(
            target,
            method="poststratify",
            variables=["age_group"],
            transformations=None,
        )

        asmd = adjusted.covars().asmd()
        self.assertAlmostEqual(
            float(asmd.loc["self", "age_group[young]"]), 0.0, places=10
        )
        self.assertAlmostEqual(
            float(asmd.loc["self", "age_group[old]"]), 0.0, places=10
        )

    def test_poststratify_updates_outcome_distribution_toward_target(self) -> None:
        sample = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": ["1", "2", "3", "4"],
                    "w": [1.0, 1.0, 1.0, 1.0],
                    "age_group": ["young", "young", "old", "old"],
                    "y": [1.0, 1.0, 10.0, 10.0],
                }
            ),
            id_column="id",
            weight_column="w",
            outcome_columns=["y"],
        )
        target = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": ["5", "6", "7", "8"],
                    "w": [1.0, 1.0, 1.0, 1.0],
                    "age_group": ["young", "old", "old", "old"],
                    "y": [1.0, 10.0, 10.0, 10.0],
                }
            ),
            id_column="id",
            weight_column="w",
            outcome_columns=["y"],
        )

        adjusted = sample.adjust(
            target,
            method="poststratify",
            variables=["age_group"],
            transformations=None,
        )
        means = _assert_type(adjusted.outcomes()).mean()
        self.assertAlmostEqual(
            float(means.loc["self", "y"]), float(means.loc["target", "y"])
        )
        self.assertNotAlmostEqual(
            float(means.loc["self", "y"]),
            float(means.loc["unadjusted", "y"]),
        )

    def test_poststratify_on_continuous_variable_with_default_transformations(
        self,
    ) -> None:
        sample_df = pd.DataFrame(
            {
                "x": [10.0, 20.0, 30.0, 40.0],
            }
        )
        target_df = pd.DataFrame(
            {
                "x": [12.0, 18.0, 33.0, 45.0],
            }
        )
        s_weights = pd.Series([1.0, 1.0, 1.0, 1.0])
        t_weights = pd.Series([1.0, 1.0, 1.0, 1.0])

        with self.assertRaisesRegex(
            ValueError, "Cannot normalise weights because their sum is zero"
        ):
            poststratify(
                sample_df=sample_df,
                sample_weights=s_weights,
                target_df=target_df,
                target_weights=t_weights,
                variables=["x"],
                transformations="default",
                strict_matching=False,
            )

    def test_poststratify_stores_explicit_dict_in_transformations_origin(
        self,
    ) -> None:
        # Pins the contract that transformations_origin stores the
        # user-supplied dict verbatim — downstream transfer guards rely
        # on this to detect data-dependent helpers (quantize / fct_lump).
        sample_df = pd.DataFrame({"a": ["x", "y", "x"], "b": ["p", "q", "p"]})
        target_df = pd.DataFrame({"a": ["x", "y", "x"], "b": ["p", "q", "p"]})
        s_weights = pd.Series([1.0, 1.0, 1.0])
        t_weights = pd.Series([1.0, 1.0, 1.0])
        transformations = {"a": _astype_str, "b": _astype_str}

        result = poststratify(
            sample_df=sample_df,
            sample_weights=s_weights,
            target_df=target_df,
            target_weights=t_weights,
            variables=["a", "b"],
            transformations=transformations,
            store_fit_metadata=True,
        )
        model = result["model"]
        assert isinstance(model, dict)
        self.assertEqual(model.get("transformations_origin"), transformations)

    def test_predict_weights_from_model_direct_call_in_place_replay(self) -> None:
        # Direct-call coverage for _predict_weights_from_model with
        # is_transfer=False — pins the helper's public contract
        # independently of the BalanceFrame wrapper.
        from balance.weighting_methods.poststratify import _predict_weights_from_model

        sample_df = pd.DataFrame(
            {"age_group": ["young", "young", "old", "old"]},
            index=pd.Index(["s0", "s1", "s2", "s3"]),
        )
        target_df = pd.DataFrame(
            {"age_group": ["young", "old", "old", "old"]},
            index=pd.Index(["t0", "t1", "t2", "t3"]),
        )
        s_weights = pd.Series([1.0, 1.0, 1.0, 1.0], index=sample_df.index)
        t_weights = pd.Series([1.0, 1.0, 1.0, 1.0], index=target_df.index)
        result = poststratify(
            sample_df=sample_df,
            sample_weights=s_weights,
            target_df=target_df,
            target_weights=t_weights,
            variables=["age_group"],
            transformations=None,
            store_fit_metadata=True,
        )
        model = result["model"]
        assert isinstance(model, dict)

        predicted = _predict_weights_from_model(
            model=model,
            sample_df=sample_df,
            sample_weights_full=s_weights,
            target_df=target_df,
            target_weights=t_weights,
            is_transfer=False,
        )

        self.assertEqual(list(predicted.index), list(sample_df.index))
        # Cell ratios: young=1/2, old=3/2. Raw=[0.5, 0.5, 1.5, 1.5],
        # sum=4.0; in-place replay normalizes to raw sum (no rescale).
        np.testing.assert_allclose(predicted.to_numpy(), [0.5, 0.5, 1.5, 1.5])

    def test_predict_weights_from_model_direct_call_transfer(self) -> None:
        # Direct-call coverage for _predict_weights_from_model with
        # is_transfer=True — verifies the rescale-to-target-sum
        # contract independently of the BalanceFrame wrapper.
        from balance.weighting_methods.poststratify import _predict_weights_from_model

        train_sample_df = pd.DataFrame(
            {"age_group": ["young", "young", "old", "old"]},
            index=pd.Index(["s0", "s1", "s2", "s3"]),
        )
        train_target_df = pd.DataFrame(
            {"age_group": ["young", "old", "old", "old"]},
            index=pd.Index(["t0", "t1", "t2", "t3"]),
        )
        train_s = pd.Series([1.0, 1.0, 1.0, 1.0], index=train_sample_df.index)
        train_t = pd.Series([1.0, 1.0, 1.0, 1.0], index=train_target_df.index)
        result = poststratify(
            sample_df=train_sample_df,
            sample_weights=train_s,
            target_df=train_target_df,
            target_weights=train_t,
            variables=["age_group"],
            transformations=None,
            store_fit_metadata=True,
        )
        model = result["model"]
        assert isinstance(model, dict)

        score_sample_df = pd.DataFrame(
            {"age_group": ["young", "old", "old", "young"]},
            index=pd.Index(["h0", "h1", "h2", "h3"]),
        )
        score_target_df = pd.DataFrame(
            {"age_group": ["young", "young", "old", "old", "old"]},
            index=pd.Index(["u0", "u1", "u2", "u3", "u4"]),
        )
        score_s = pd.Series([2.0, 1.0, 1.0, 2.0], index=score_sample_df.index)
        score_t = pd.Series([2.0, 2.0, 2.0, 2.0, 2.0], index=score_target_df.index)

        predicted = _predict_weights_from_model(
            model=model,
            sample_df=score_sample_df,
            sample_weights_full=score_s,
            target_df=score_target_df,
            target_weights=score_t,
            is_transfer=True,
        )

        # Raw = [0.5*2, 1.5*1, 1.5*1, 0.5*2] = [1, 1.5, 1.5, 1] sum=5;
        # rescaled to target sum 10: [2, 3, 3, 2].
        np.testing.assert_allclose(predicted.to_numpy(), [2.0, 3.0, 3.0, 2.0])
        self.assertAlmostEqual(float(predicted.sum()), 10.0, places=6)

    def test_predict_weights_from_model_validation_branches(self) -> None:
        from balance.weighting_methods.poststratify import _predict_weights_from_model

        sample_df = pd.DataFrame({"a": ["x", "y", "x"]})
        target_df = pd.DataFrame({"a": ["x", "y", "x"]})
        sample_w = pd.Series([1.0, 1.0, 1.0])
        target_w = pd.Series([1.0, 1.0, 1.0])

        fitted = poststratify(
            sample_df=sample_df,
            sample_weights=sample_w,
            target_df=target_df,
            target_weights=target_w,
            transformations=None,
            store_fit_metadata=True,
        )["model"]

        with self.assertRaisesRegex(ValueError, "missing fit-time metadata"):
            _predict_weights_from_model(
                {},
                sample_df,
                sample_w,
                target_df,
                target_w,
                False,
            )  # type: ignore[arg-type]

        bad = dict(fitted)
        bad["variables"] = "a"
        with self.assertRaisesRegex(ValueError, "invalid 'variables'"):
            _predict_weights_from_model(
                bad, sample_df, sample_w, target_df, target_w, False
            )

        bad = dict(fitted)
        bad["na_action"] = "weird"
        with self.assertRaisesRegex(ValueError, "invalid na_action"):
            _predict_weights_from_model(
                bad, sample_df, sample_w, target_df, target_w, False
            )

    def test_predict_weights_from_model_remaining_error_paths(self) -> None:
        from balance.weighting_methods.poststratify import _predict_weights_from_model

        sample_df = pd.DataFrame({"a": ["x", "y"]}, index=pd.Index(["s0", "s1"]))
        target_df = pd.DataFrame({"a": ["x", "y"]}, index=pd.Index(["t0", "t1"]))
        sw = pd.Series([1.0, 1.0], index=sample_df.index)
        tw = pd.Series([1.0, 1.0], index=target_df.index)
        model = poststratify(
            sample_df, sw, target_df, tw, transformations=None, store_fit_metadata=True
        )["model"]

        m = dict(model)
        m["variables_before_transformations"] = [1]
        with self.assertRaisesRegex(ValueError, "variables_before_transformations"):
            _predict_weights_from_model(m, sample_df, sw, target_df, tw, False)

        m = dict(model)
        m["cell_weight_ratio"] = 1
        with self.assertRaisesRegex(ValueError, "missing cell-weight ratio"):
            _predict_weights_from_model(m, sample_df, sw, target_df, tw, False)

        m = dict(model)
        m["training_sample_weights"] = pd.Series([1.0])
        with self.assertRaisesRegex(ValueError, "fit-time sample design weights"):
            _predict_weights_from_model(m, sample_df, sw, target_df, tw, False)

        m = dict(model)
        m["training_target_weights"] = pd.Series([1.0])
        with self.assertRaisesRegex(ValueError, "fit-time target design weights"):
            _predict_weights_from_model(m, sample_df, sw, target_df, tw, False)

        m = dict(model)
        m.pop("transformations_origin", None)
        with self.assertRaisesRegex(ValueError, "transformations_origin"):
            _predict_weights_from_model(m, sample_df, sw, target_df, tw, True)

    def test_predict_weights_from_model_drop_na_and_missing_ratio_paths(self) -> None:
        from balance.weighting_methods.poststratify import _predict_weights_from_model

        sample_df = pd.DataFrame(
            {"a": ["x", None, "z"]}, index=pd.Index(["s0", "s1", "s2"])
        )
        target_df = pd.DataFrame(
            {"a": ["x", None, "y"]}, index=pd.Index(["t0", "t1", "t2"])
        )
        sw = pd.Series([1.0, 1.0, 1.0], index=sample_df.index)
        tw = pd.Series([1.0, 1.0, 1.0], index=target_df.index)
        m = poststratify(
            sample_df,
            sw,
            target_df.assign(a=["x", None, "z"]),
            tw,
            transformations=None,
            na_action="drop",
            strict_matching=False,
            store_fit_metadata=True,
        )["model"]
        m["strict_matching"] = False
        with self.assertLogs("balance", level="WARNING") as cm:
            pred = _predict_weights_from_model(m, sample_df, sw, target_df, tw, False)
        self.assertIn("Dropped 1/3 rows of sample", " ".join(cm.output))
        self.assertEqual(len(pred), len(sw))
        self.assertTrue(pred.isna().any())

    def test_predict_weights_from_model_more_branches(self) -> None:
        from balance.weighting_methods.poststratify import _predict_weights_from_model

        sample_df = pd.DataFrame({"a": ["x", "y"]}, index=pd.Index(["s0", "s1"]))
        target_df = pd.DataFrame({"a": ["x", "y"]}, index=pd.Index(["t0", "t1"]))
        sw = pd.Series([1.0, 1.0], index=sample_df.index)
        tw = pd.Series([1.0, 1.0], index=target_df.index)
        model = poststratify(
            sample_df, sw, target_df, tw, transformations=None, store_fit_metadata=True
        )["model"]

        with self.assertRaisesRegex(ValueError, "cannot find required covariate"):
            _predict_weights_from_model(
                model, sample_df.rename(columns={"a": "aa"}), sw, target_df, tw, False
            )

        m = dict(model)
        m["variables"] = ["missing_after_transform"]
        with self.assertRaisesRegex(
            ValueError, "transform output is missing stored variable"
        ):
            _predict_weights_from_model(m, sample_df, sw, target_df, tw, False)

        m = dict(model)
        m["cell_weight_ratio"] = pd.Series([1.0], index=pd.Index(["x"], name="a"))
        m["strict_matching"] = False
        with self.assertLogs("balance", level="WARNING") as cm:
            _predict_weights_from_model(m, sample_df, sw, target_df, tw, False)
        self.assertIn("missing from stored fit-time cell ratios", " ".join(cm.output))

        m = dict(model)
        m["cell_weight_ratio"] = pd.Series(
            [0.0, 0.0], index=pd.Index(["x", "y"], name="a")
        )
        with self.assertRaisesRegex(ValueError, "zero total raw weights"):
            _predict_weights_from_model(
                m, sample_df, sw, target_df.assign(a=["x", "z"]), tw, True
            )

    def test_variables_from_formula_error_branches(self) -> None:
        from balance.weighting_methods.poststratify import _variables_from_formula

        s = pd.DataFrame({"a": [1], "b": [2]})
        t = pd.DataFrame({"c": [1]})
        with self.assertRaisesRegex(ValueError, "Could not resolve"):
            _variables_from_formula(s, t, ".")
        with self.assertRaisesRegex(ValueError, "Could not resolve"):
            _variables_from_formula(
                pd.DataFrame({"a": [1]}), pd.DataFrame({"b": [1]}), "~1"
            )

    def test_predict_weights_from_model_ratio_name_collision_and_strict_matching_and_nonfinite_target(
        self,
    ) -> None:
        from balance.weighting_methods.poststratify import _predict_weights_from_model

        sample_df = pd.DataFrame(
            {"a": ["x", "y"], "_cell_ratio": [1, 2]}, index=pd.Index(["s0", "s1"])
        )
        target_df = pd.DataFrame(
            {"a": ["x", "y"], "_cell_ratio": [3, 4]}, index=pd.Index(["t0", "t1"])
        )
        sw = pd.Series([1.0, 1.0], index=sample_df.index)
        tw = pd.Series([1.0, 1.0], index=target_df.index)
        model = poststratify(
            sample_df,
            sw,
            target_df,
            tw,
            variables=["a"],
            transformations=None,
            store_fit_metadata=True,
        )["model"]

        m = dict(model)
        m["cell_weight_ratio"] = pd.Series([1.0], index=pd.Index(["x"], name="a"))
        with self.assertRaisesRegex(ValueError, "missing from"):
            _predict_weights_from_model(m, sample_df, sw, target_df, tw, False)

        with self.assertRaisesRegex(ValueError, "non-finite"):
            _predict_weights_from_model(
                model,
                sample_df,
                sw,
                target_df,
                pd.Series([float("inf"), 1.0], index=target_df.index),
                True,
            )

    def test_variables_from_formula_dot_expansion_no_common_columns_branch(
        self,
    ) -> None:
        from balance.weighting_methods.poststratify import _variables_from_formula

        s = pd.DataFrame({"a": [1]})
        t = pd.DataFrame({"b": [1]})
        with self.assertRaisesRegex(ValueError, "Cannot expand '\\.'"):
            _variables_from_formula(s, t, "x:.")

    def test_predict_weights_from_model_ratio_name_multi_collision_is_safe(
        self,
    ) -> None:
        from balance.weighting_methods.poststratify import _predict_weights_from_model

        sample_df = pd.DataFrame(
            {
                "a": ["x", "y"],
                "_cell_ratio": [1, 2],
                "_cell_ratio_tmp": [3, 4],
            },
            index=pd.Index(["s0", "s1"]),
        )
        target_df = pd.DataFrame({"a": ["x", "y"]}, index=pd.Index(["t0", "t1"]))
        sw = pd.Series([1.0, 1.0], index=sample_df.index)
        tw = pd.Series([1.0, 1.0], index=target_df.index)

        model = poststratify(
            sample_df[["a"]],
            sw,
            target_df,
            tw,
            variables=["a"],
            transformations=None,
            store_fit_metadata=True,
        )["model"]

        pred = _predict_weights_from_model(model, sample_df, sw, target_df, tw, False)
        self.assertEqual(len(pred), 2)
        self.assertTrue(np.isfinite(pred.to_numpy()).all())

    def test_predict_weights_from_model_ratio_name_collision_loop_on_selected_variable(
        self,
    ) -> None:
        """Cover ratio-name collision loop when `_cell_ratio*` survives variable slice."""
        from balance.weighting_methods.poststratify import _predict_weights_from_model

        sample_df = pd.DataFrame(
            {
                "_cell_ratio": ["x", "y"],
                "_cell_ratio_tmp": ["x", "y"],
                "_cell_ratio_tmp2": ["x", "y"],
            },
            index=pd.Index(["s0", "s1"]),
        )
        target_df = pd.DataFrame(
            {"_cell_ratio": ["x", "y"]}, index=pd.Index(["t0", "t1"])
        )
        sw = pd.Series([1.0, 1.0], index=sample_df.index)
        tw = pd.Series([1.0, 1.0], index=target_df.index)

        model = poststratify(
            sample_df[["_cell_ratio"]],
            sw,
            target_df,
            tw,
            variables=["_cell_ratio"],
            transformations=None,
            store_fit_metadata=True,
        )["model"]

        pred = _predict_weights_from_model(model, sample_df, sw, target_df, tw, False)
        self.assertEqual(len(pred), len(sw))
        self.assertTrue(np.isfinite(pred.to_numpy()).all())
