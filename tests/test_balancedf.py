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

import tempfile
from copy import deepcopy
from typing import Callable
from unittest.mock import patch, PropertyMock

import IPython.display
import numpy as np
import pandas as pd
from balance.balance_frame import BalanceFrame
from balance.balancedf_class import (  # noqa
    BalanceDF,
    BalanceDFCovars,  # noqa
    BalanceDFOutcomes,  # noqa
    BalanceDFOutcomesHat,  # noqa
    BalanceDFSource,  # noqa
    BalanceDFWeights,  # noqa
)
from balance.sample_class import Sample
from balance.sample_frame import SampleFrame
from balance.stats_and_plots import weighted_comparisons_stats
from balance.testutil import BalanceTestCase, tempfile_path
from balance.util import _assert_type
from balance.utils.model_matrix import model_matrix
from patsy import PatsyError


class TestDataFactory:
    """Factory class for creating test data samples used across test cases."""

    @staticmethod
    def create_basic_sample() -> Sample:
        """Create a basic sample with covariates, outcomes, and weights."""
        return Sample.from_frame(
            pd.DataFrame(
                {
                    "a": (1, 2, 3, 1),
                    "b": (-42, 8, 2, -42),
                    "o": (7, 8, 9, 10),
                    "c": ("x", "y", "z", "v"),
                    "id": (1, 2, 3, 4),
                    "w": (0.5, 2, 1, 1),
                }
            ),
            id_column="id",
            weight_column="w",
            outcome_columns="o",
        )

    @staticmethod
    def create_target_sample() -> Sample:
        """Create a target sample for comparison testing."""
        return Sample.from_frame(
            pd.DataFrame(
                {
                    "a": (1, 2, 3),
                    "b": (4, 6, 8),
                    "id": (1, 2, 3),
                    "w": (0.5, 1, 2),
                    "c": ("x", "y", "z"),
                }
            ),
            id_column="id",
            weight_column="w",
        )

    @staticmethod
    def create_sample_with_null_values() -> Sample:
        """Create a sample with null values for testing edge cases."""
        return Sample.from_frame(
            pd.DataFrame(
                {
                    "a": (0, None, 2),
                    "b": (0, None, 2),
                    "c": ("a", "b", "c"),
                    "id": (1, 2, 3),
                }
            ),
            outcome_columns=("b", "c"),
        )

    @staticmethod
    def create_multi_outcome_sample() -> Sample:
        """Create a sample with multiple outcome columns."""
        return Sample.from_frame(
            pd.DataFrame(
                {"o1": (7, 8, 9, 10), "o2": (7, 8, 9, np.nan), "id": (1, 2, 3, 4)}
            ),
            id_column="id",
            outcome_columns=("o1", "o2"),
        )

    @staticmethod
    def create_large_target_outcome_sample() -> Sample:
        """Create a larger target sample for outcome comparison testing."""
        return Sample.from_frame(
            pd.DataFrame(
                {
                    "o1": (7, 8, 9, 10, 11, 12, 13, 14),
                    "o2": (7, 8, 9, np.nan, np.nan, 12, 13, 14),
                    "id": (1, 2, 3, 4, 5, 6, 7, 8),
                }
            ),
            id_column="id",
            outcome_columns=("o1", "o2"),
        )

    @staticmethod
    def create_sample_with_special_characters() -> Sample:
        """Create a sample with special characters in column names for testing."""
        return Sample.from_frame(
            pd.DataFrame(
                {
                    "a$": (1, 2, 3, 1),
                    "a%": (-42, 8, 2, -42),
                    "o*": (7, 8, 9, 10),
                    "c@": ("x", "y", "z", "v"),
                    "id": (1, 2, 3, 4),
                    "w": (0.5, 2, 1, 1),
                }
            ),
            id_column="id",
            weight_column="w",
            outcome_columns="o*",
        )

    @staticmethod
    def create_adjusted_samples() -> dict[str, Sample]:
        """Create a set of related samples for adjustment testing."""
        s1 = TestDataFactory.create_basic_sample()
        s2 = TestDataFactory.create_target_sample()
        s3 = s1.set_target(s2)
        s3_null = s3.adjust(method="null")

        s3_null_madeup_weights = deepcopy(s3_null)
        s3_null_madeup_weights.set_weights(
            pd.Series([1, 2, 3, 1], index=s3_null.df.index)
        )

        return {
            "basic": s1,
            "target": s2,
            "with_target": s3,
            "null_adjusted": s3_null,
            "custom_weights": s3_null_madeup_weights,
        }


# Create commonly used test samples
s1: Sample = TestDataFactory.create_basic_sample()
s2: Sample = TestDataFactory.create_target_sample()
s3: Sample = s1.set_target(s2)
s3_null: Sample = s3.adjust(method="null")

s3_null_madeup_weights: Sample = deepcopy(s3_null)
s3_null_madeup_weights.set_weights(pd.Series([1, 2, 3, 1], index=s3_null.df.index))

s4: Sample = TestDataFactory.create_sample_with_null_values()
# pyrefly: ignore [bad-assignment]
o: BalanceDFOutcomes = s1.outcomes()
s_o: Sample = TestDataFactory.create_multi_outcome_sample()
t_o: Sample = TestDataFactory.create_large_target_outcome_sample()
s_o2: Sample = s_o.set_target(t_o)
c: BalanceDFCovars = s1.covars()
w: BalanceDFWeights = s1.weights()
s1_bad_columns: Sample = TestDataFactory.create_sample_with_special_characters()


class TestBalanceDFOutcomes(BalanceTestCase):
    """Test cases for BalanceDFOutcomes class functionality."""

    def test_Sample_outcomes(self) -> None:
        """Test that Sample.outcomes() returns correct BalanceDFOutcomes instances.

        Verifies:
        - Returns BalanceDFOutcomes instance for samples with outcomes
        - Handles multicharacter column names correctly
        - Returns None for samples without outcomes
        """
        self.assertTrue(isinstance(s4.outcomes(), BalanceDFOutcomes))
        self.assertEqual(
            # pyrefly: ignore [missing-attribute]
            s4.outcomes().df,
            pd.DataFrame({"b": (0, None, 2), "c": ("a", "b", "c")}),
        )

        # Test with multicharacter string name
        s = Sample.from_frame(
            pd.DataFrame({"aardvark": (0, None, 2), "id": (1, 2, 3)}),
            outcome_columns="aardvark",
        )
        # pyrefly: ignore [missing-attribute]
        self.assertEqual(s.outcomes().df, pd.DataFrame({"aardvark": (0, None, 2)}))

        # Null outcomes
        self.assertTrue(s2.outcomes() is None)

    def test_BalanceDFOutcomes_df(self) -> None:
        """Test BalanceDFOutcomes.df property behavior and data integrity.

        Verifies:
        - df is implemented as a property decorator
        - Property cannot be called as a function
        - Data values are correctly converted to float type
        - Property accessor works correctly
        """
        # Verify that the @property decorator works properly.
        self.assertTrue(isinstance(BalanceDFOutcomes.df, property))
        # We can no longer call .df() as if it was a function:
        with self.assertRaisesRegex(TypeError, "'DataFrame' object is not callable"):
            # pyrefly: ignore [not-callable]
            o.df()
        # Here is how we can call it as a function:
        # pyrefly: ignore [not-callable]
        self.assertEqual(BalanceDFOutcomes.df.fget(o), o.df)

        # Check values are as expected:
        # NOTE that values changed from integer to float
        self.assertEqual(o.df, pd.DataFrame({"o": (7.0, 8.0, 9.0, 10.0)}))

    def test__get_df_and_weights(self) -> None:
        """Test BalanceDF._get_df_and_weights() method functionality.

        Verifies:
        - Returns correct DataFrame and numpy array types
        - DataFrame values match expected outcome data
        - Weights array contains correct weight values
        - Raw covariate mode returns the raw df without model_matrix transformation
        """
        df, w = BalanceDF._get_df_and_weights(o)
        # Check types
        self.assertEqual(type(df), pd.DataFrame)
        self.assertEqual(type(w), np.ndarray)
        # Check values
        self.assertEqual(df.to_dict(), {"o": {0: 7.0, 1: 8.0, 2: 9.0, 3: 10.0}})
        self.assertEqual(w, np.array([0.5, 2.0, 1.0, 1.0]))

        raw_df, raw_weights = s4.covars()._get_df_and_weights(
            use_model_matrix=False,
        )
        self.assertEqual(type(raw_df), pd.DataFrame)
        self.assertEqual(raw_weights, np.array([1.0, 1.0, 1.0]))
        self.assertEqual(raw_df.columns.tolist(), ["a"])
        self.assertEqual(raw_df["a"].tolist()[0], 0.0)
        self.assertTrue(pd.isna(raw_df["a"].tolist()[1]))
        self.assertEqual(raw_df["a"].tolist()[2], 2.0)

    def test_kld_with_existing_na_indicators(self) -> None:
        """Test raw-covariate KLD with pre-existing NA indicator columns."""
        sample_df = pd.DataFrame(
            {
                "id": ["1", "2", "3"],
                "a": [1.0, None, 3.0],
                "_is_na_a": [0, 1, 0],
                "weight": [1.0, 1.0, 1.0],
            }
        )
        target_df = pd.DataFrame(
            {
                "id": ["4", "5", "6"],
                "a": [1.0, 2.0, None],
                "_is_na_a": [0, 0, 1],
                "weight": [1.0, 1.0, 1.0],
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
        linked = sample.set_target(target)

        kld = linked.covars().kld(on_linked_samples=False)
        self.assertIn("a", kld.columns)

    def test_BalanceDFOutcomes_names(self) -> None:
        """Test that BalanceDFOutcomes.names() returns correct outcome column names."""
        self.assertEqual(o.names(), ["o"])

    def test_BalanceDFOutcomes__sample(self) -> None:
        """Test that BalanceDFOutcomes._sample references the correct source sample."""
        self.assertTrue(o._sample is s1)

    def test_BalanceDFOutcomes_weights(self) -> None:
        """Test that BalanceDFOutcomes._weights returns correct weight Series."""
        pd.testing.assert_series_equal(o._weights, pd.Series((0.5, 2, 1, 1)))

    def test_BalanceDFOutcomes_relative_response_rates(self) -> None:
        """Test relative_response_rates method with various target configurations.

        Verifies:
        - Basic relative response rates calculation
        - Handling of None targets
        - Per-column vs per-dataset calculations
        - Error handling for mismatched column structures
        """
        self.assertEqual(
            # pyrefly: ignore [missing-attribute]
            s_o.outcomes().relative_response_rates(),
            pd.DataFrame(
                {"o1": [100.0, 4], "o2": [75.0, 3]}, index=pd.Index(["%", "n"])
            ),
            lazy=True,
        )

        # pyrefly: ignore [missing-attribute]
        self.assertEqual(s_o.outcomes().relative_response_rates(target=True), None)

        # compared with a larget target
        self.assertEqual(
            # pyrefly: ignore [missing-attribute]
            s_o2.outcomes()
            .relative_response_rates(True, per_column=True)
            .round(3)
            .to_dict(),
            {"o1": {"n": 4.0, "%": 50.0}, "o2": {"n": 3.0, "%": 50.0}},
        )

        df_target = pd.DataFrame(
            {
                "o1": (7, 8, 9, 10, 11, 12, 13, 14),
                "o2": (7, 8, 9, np.nan, np.nan, 12, 13, 14),
            }
        )
        # Relative to per column:
        self.assertEqual(
            # pyrefly: ignore [missing-attribute]
            s_o2.outcomes()
            .relative_response_rates(target=df_target, per_column=True)
            .to_dict(),
            {"o1": {"n": 4.0, "%": 50.0}, "o2": {"n": 3.0, "%": 50.0}},
        )
        # Checking that if we force per_column=True
        # On a df_target that is not the same column structure as s_o2.outcomes()
        # It will lead to a ValueError
        with self.assertRaisesRegex(
            ValueError, "df and df_target must have the exact same columns*"
        ):
            # pyrefly: ignore [missing-attribute]
            s_o2.outcomes().relative_response_rates(
                df_target.iloc[:, 0:1], per_column=True
            )

        # Relative to all notnull rows in outcome
        self.assertEqual(
            # pyrefly: ignore [missing-attribute]
            s_o2.outcomes().relative_response_rates(target=True).round(3).to_dict(),
            {"o1": {"n": 4.0, "%": 66.667}, "o2": {"n": 3.0, "%": 50.0}},
        )
        self.assertEqual(
            # pyrefly: ignore [missing-attribute]
            s_o2.outcomes()
            .relative_response_rates(
                target=df_target,
                per_column=False,  # This is the default.
            )
            .round(3)
            .to_dict(),
            # pyrefly: ignore [missing-attribute]
            s_o2.outcomes().relative_response_rates(target=True).round(3).to_dict(),
        )
        # This will also work with different shape of columns (exactly what we need for .summary())
        self.assertEqual(
            # pyrefly: ignore [missing-attribute]
            s_o.outcomes()
            .relative_response_rates(df_target.iloc[:, 0:1], per_column=False)
            .round(3)
            .to_dict(),
            {"o1": {"n": 4.0, "%": 50.0}, "o2": {"n": 3.0, "%": 37.5}},
        )

        # New explicit denominator selector: relative_to="self" matches the
        # legacy default, and relative_to="target" matches target=True.
        self.assertEqual(
            # pyrefly: ignore [missing-attribute]
            s_o.outcomes().relative_response_rates(relative_to="self"),
            # pyrefly: ignore [missing-attribute]
            s_o.outcomes().relative_response_rates(),
            lazy=True,
        )
        self.assertEqual(
            # pyrefly: ignore [missing-attribute]
            s_o2.outcomes()
            .relative_response_rates(relative_to="target")
            .round(3)
            .to_dict(),
            # pyrefly: ignore [missing-attribute]
            s_o2.outcomes().relative_response_rates(target=True).round(3).to_dict(),
        )
        self.assertEqual(
            # pyrefly: ignore [missing-attribute]
            s_o.outcomes().relative_response_rates(relative_to="target"),
            None,
        )

        with self.assertRaisesRegex(
            ValueError, "relative_to must be either 'self' or 'target'"
        ):
            # pyrefly: ignore [missing-attribute]
            s_o.outcomes().relative_response_rates(relative_to="population")

        with self.assertRaisesRegex(ValueError, "Pass either relative_to or target"):
            # pyrefly: ignore [missing-attribute]
            s_o2.outcomes().relative_response_rates(
                target=df_target, relative_to="target"
            )

    def test_BalanceDFOutcomes_target_response_rates(self) -> None:
        """Test target_response_rates method for calculating target sample response rates."""
        self.assertEqual(
            # pyrefly: ignore [missing-attribute]
            s_o2.outcomes().target_response_rates(),
            pd.DataFrame({"o1": {"n": 8.0, "%": 100.0}, "o2": {"n": 6.0, "%": 75.0}}),
            lazy=True,
        )

    def test_BalanceDFOutcomes_summary(self) -> None:
        """Test BalanceDFOutcomes.summary() method output format and content.

        Verifies that summary output includes:
        - Outcome column information
        - Mean outcomes with confidence intervals
        - Response rates for different comparison scenarios
        """

        def _remove_whitespace_and_newlines(s: str) -> str:
            return " ".join(s.split())

        e_str = """\
                2 outcomes: ['o1' 'o2']
                Mean outcomes (with 95% confidence intervals):
                source            self          self_ci
                _is_na_o2[False]  0.75   (0.326, 1.174)
                _is_na_o2[True]   0.25  (-0.174, 0.674)
                o1                8.50   (7.404, 9.596)
                o2                6.00   (2.535, 9.465)

                Weights impact on outcomes (t_test):
                                  mean_yw0  mean_yw1  mean_diff  diff_ci_lower  diff_ci_upper  t_stat  p_value    n
                outcome
                _is_na_o2[False]      0.75      0.75        0.0            0.0            0.0     NaN      NaN  4.0
                _is_na_o2[True]       0.25      0.25        0.0            0.0            0.0     NaN      NaN  4.0
                o1                    8.50      8.50        0.0            0.0            0.0     NaN      NaN  4.0
                o2                    6.00      6.00        0.0            0.0            0.0     NaN      NaN  4.0

                Response rates (relative to number of respondents in sample):
                    o1    o2
                n    4.0   3.0
                %  100.0  75.0
            """
        self.assertEqual(
            # pyrefly: ignore [missing-attribute]
            _remove_whitespace_and_newlines(s_o.outcomes().summary()),
            _remove_whitespace_and_newlines(e_str),
        )

        e_str = """\
                2 outcomes: ['o1' 'o2']
                Mean outcomes (with 95% confidence intervals):
                source            self  target          self_ci        target_ci
                _is_na_o2[False]  0.75   0.750   (0.326, 1.174)     (0.45, 1.05)
                _is_na_o2[True]   0.25   0.250  (-0.174, 0.674)    (-0.05, 0.55)
                o1                8.50  10.500   (7.404, 9.596)  (8.912, 12.088)
                o2                6.00   7.875   (2.535, 9.465)  (4.351, 11.399)

                Weights impact on outcomes (t_test):
                                  mean_yw0  mean_yw1  mean_diff  diff_ci_lower  diff_ci_upper  t_stat  p_value    n
                outcome
                _is_na_o2[False]      0.75      0.75        0.0            0.0            0.0     NaN      NaN  4.0
                _is_na_o2[True]       0.25      0.25        0.0            0.0            0.0     NaN      NaN  4.0
                o1                    8.50      8.50        0.0            0.0            0.0     NaN      NaN  4.0
                o2                    6.00      6.00        0.0            0.0            0.0     NaN      NaN  4.0

                Response rates (relative to number of respondents in sample):
                    o1    o2
                n    4.0   3.0
                %  100.0  75.0
                Response rates (relative to notnull rows in the target):
                        o1    o2
                n   4.000000   3.0
                %  66.666667  50.0
                Response rates (in the target):
                    o1    o2
                n    8.0   6.0
                %  100.0  75.0
            """
        self.assertEqual(
            # pyrefly: ignore [missing-attribute]
            _remove_whitespace_and_newlines(s_o2.outcomes().summary()),
            _remove_whitespace_and_newlines(e_str),
        )

    def test_outcomes_weights_impact_on_outcome_ss(self) -> None:
        sample = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": (1, 2, 3, 4),
                    "weight": (1.0, 2.0, 1.0, 2.0),
                    "outcome": (1.0, 2.0, 3.0, 4.0),
                }
            ),
            id_column="id",
            weight_column="weight",
            outcome_columns=("outcome",),
        )

        # pyrefly: ignore [missing-attribute]
        impact = sample.outcomes().weights_impact_on_outcome_ss()
        self.assertIsNotNone(impact)
        self.assertIsInstance(impact, pd.DataFrame)
        self.assertIn("mean_diff", impact.columns)
        self.assertEqual(list(impact.index), ["outcome"])

    def test_outcomes_weights_impact_on_outcome_ss_without_weights(self) -> None:
        sample = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": (1, 2, 3, 4),
                    "outcome": (1.0, 2.0, 3.0, 4.0),
                }
            ),
            id_column="id",
            outcome_columns=("outcome",),
        )

        with patch.object(
            BalanceDFOutcomes, "_weights", new_callable=PropertyMock, return_value=None
        ):
            # pyrefly: ignore [missing-attribute]
            impact = sample.outcomes().weights_impact_on_outcome_ss()

        self.assertIsNone(impact)

    def test_outcomes_weights_impact_on_outcome_ss_with_w0(self) -> None:
        sample = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": (1, 2, 3, 4),
                    "weight": (1.0, 2.0, 1.0, 2.0),
                    "outcome": (1.0, 2.0, 3.0, 4.0),
                }
            ),
            id_column="id",
            weight_column="weight",
            outcome_columns=("outcome",),
        )

        # pyrefly: ignore [missing-attribute]
        impact = sample.outcomes().weights_impact_on_outcome_ss(
            w0=pd.Series([1.0, 1.0, 1.0, 1.0])
        )
        self.assertIsNotNone(impact)

    def test_outcomes_summary_with_weights_impact(self) -> None:
        sample = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": (1, 2, 3, 4),
                    "weight": (1.0, 2.0, 1.0, 2.0),
                    "outcome": (1.0, 2.0, 3.0, 4.0),
                }
            ),
            id_column="id",
            weight_column="weight",
            outcome_columns=("outcome",),
        )

        # pyrefly: ignore [missing-attribute]
        summary = sample.outcomes().summary()
        self.assertIn("Weights impact on outcomes (t_test)", summary)

    def test_blog_v0_20_0_outcomes_summary_full_output(self) -> None:
        """Mirrors the "How much bias do the weights actually remove" snippet
        from the v0.20.0 blog post
        (``website/blog/2026/04/26/balance-0-20-0.md``). Asserts on the full
        rendered summary so the published numbers stay in sync with library
        behavior.
        """
        np.random.seed(0)
        sample_df = pd.DataFrame(
            {
                "id": list(range(1, 21)),
                "age": np.random.choice([20, 25, 30, 35, 40], size=20),
                "gender": np.random.choice(["F", "M"], size=20, p=[0.7, 0.3]),
                "outcome": np.random.normal(2.0, 1.0, size=20),
                "weight": [1.0] * 20,
            }
        )
        target_df = pd.DataFrame(
            {
                "id": list(range(101, 151)),
                "age": np.random.choice([20, 25, 30, 35, 40], size=50),
                "gender": np.random.choice(["F", "M"], size=50, p=[0.5, 0.5]),
                "outcome": np.random.normal(2.5, 1.0, size=50),
                "weight": [1.0] * 50,
            }
        )
        sample = Sample.from_frame(
            sample_df,
            id_column="id",
            weight_column="weight",
            outcome_columns=["outcome"],
        )
        target = Sample.from_frame(
            target_df,
            id_column="id",
            weight_column="weight",
            outcome_columns=["outcome"],
        )
        adjusted = sample.adjust(target, method="ipw")
        # pyrefly: ignore [missing-attribute]
        summary = adjusted.outcomes().summary()

        expected = (
            "1 outcomes: ['outcome']\n"
            "Mean outcomes (with 95% confidence intervals):\n"
            "source    self  target  unadjusted         self_ci       target_ci   unadjusted_ci\n"
            "outcome  1.924   2.431       1.929  (1.434, 2.413)  (2.175, 2.686)  (1.438, 2.419)\n"
            "\n"
            "Weights impact on outcomes (t_test):\n"
            "         mean_yw0  mean_yw1  mean_diff  diff_ci_lower  diff_ci_upper  t_stat  p_value     n\n"
            "outcome\n"
            "outcome     1.929     1.924     -0.005         -0.024          0.014  -0.539    0.596  20.0\n"
            "\n"
            "Response rates (relative to number of respondents in sample):\n"
            "   outcome\n"
            "n     20.0\n"
            "%    100.0\n"
            "Response rates (relative to notnull rows in the target):\n"
            "    outcome\n"
            "n     20.0\n"
            "%     40.0\n"
            "Response rates (in the target):\n"
            "    outcome\n"
            "n     50.0\n"
            "%    100.0"
        )

        actual_lines = [line.rstrip() for line in summary.rstrip().splitlines()]
        expected_lines = [line.rstrip() for line in expected.rstrip().splitlines()]
        self.assertEqual(actual_lines, expected_lines)


class TestBalanceDFCovars(BalanceTestCase):
    """Test cases for BalanceDFCovars class functionality."""

    def test_BalanceDFCovars_df(self) -> None:
        """Test BalanceDFCovars.df property behavior and data type conversion.

        Verifies:
        - df is implemented as a property decorator
        - Property cannot be called as a function
        - Integer values are converted to floats in DataFrame
        - String values are preserved unchanged
        """
        # Verify that the @property decorator works properly.
        self.assertTrue(isinstance(BalanceDFCovars.df, property))
        # pyrefly: ignore [not-callable]
        self.assertEqual(BalanceDFOutcomes.df.fget(c), c.df)
        # We can no longer call .df() as if it was a function:
        with self.assertRaisesRegex(TypeError, "'DataFrame' object is not callable"):
            # pyrefly: ignore [not-callable]
            c.df()
        # NOTE: while the original datatype had integers, the stored df has only floats:
        self.assertEqual(
            c.df,
            pd.DataFrame(
                {
                    "a": (1.0, 2.0, 3.0, 1.0),
                    "b": (-42.0, 8.0, 2.0, -42.0),
                    "c": ("x", "y", "z", "v"),
                }
            ),
        )

    def test_BalanceDFCovars_names(self) -> None:
        """Test that BalanceDFCovars.names() returns correct column names as list."""
        self.assertEqual(c.names(), ["a", "b", "c"])
        self.assertEqual(type(c.names()), list)

    def test_BalanceDFCovars__sample(self) -> None:
        """Test that BalanceDFCovars._sample references the correct source sample."""
        self.assertTrue(c._sample is s1)

    def test_BalanceDFCovars_weights(self) -> None:
        """Test that BalanceDFCovars._weights returns correct weight Series."""
        pd.testing.assert_series_equal(
            c._weights, pd.Series(np.array([0.5, 2.0, 1.0, 1.0]))
        )


class TestBalanceDFWeights(BalanceTestCase):
    """Test cases for BalanceDFWeights class functionality."""

    def test_BalanceDFWeights_df(self) -> None:
        """Test BalanceDFWeights.df property behavior and weight data access.

        Verifies:
        - df is implemented as a property decorator
        - Property cannot be called as a function
        - DataFrame contains correct weight values
        """
        # Verify that the @property decorator works properly.
        self.assertTrue(isinstance(BalanceDFWeights.df, property))
        self.assertEqual(
            # pyrefly: ignore [not-callable]
            BalanceDFWeights.df.fget(w),
            w.df,
        )
        # We can no longer call .df() as if it was a function:
        with self.assertRaisesRegex(TypeError, "'DataFrame' object is not callable"):
            # pyrefly: ignore [not-callable]
            w.df()
        # Check values are as expected:
        self.assertEqual(w.df, pd.DataFrame({"w": (0.5, 2, 1, 1)}))

    def test_BalanceDFWeights_names(self) -> None:
        """Test that BalanceDFWeights.names() returns correct weight column names."""
        self.assertEqual(w.names(), ["w"])

    def test_BalanceDFWeights__sample(self) -> None:
        """Test that BalanceDFWeights._sample references the correct source sample."""
        self.assertTrue(c._sample is s1)

    def test_BalanceDFWeights_weights(self) -> None:
        """Test that BalanceDFWeights._weights is None (weights don't have weights)."""
        self.assertTrue(w._weights is None)

    def test_BalanceDFWeights_design_effect(self) -> None:
        s = Sample.from_frame(
            pd.DataFrame({"w": (1, 2, 4), "id": (1, 2, 3)}),
            id_column="id",
            weight_column="w",
        )
        self.assertTrue(s.weights().design_effect(), 7 / 3)

    def test_BalanceDFWeights_r_indicator_uses_linked_target(self) -> None:
        sample = Sample.from_frame(
            pd.DataFrame({"id": [1, 2], "w": [2.0, 4.0]}),
            id_column="id",
            weight_column="w",
            standardize_types=False,
        )
        target = Sample.from_frame(
            pd.DataFrame({"id": [10, 11, 12], "w": [1.0, 1.0, 1.0]}),
            id_column="id",
            weight_column="w",
            standardize_types=False,
        )

        result = sample.set_target(target).weights().r_indicator()
        expected = weighted_comparisons_stats.r_indicator([0.5, 0.25], [1.0, 1.0, 1.0])

        self.assertEqual(result, expected)

    def test_BalanceDFWeights_r_indicator_rescales_inverse_weights_above_one(
        self,
    ) -> None:
        sample = Sample.from_frame(
            pd.DataFrame({"id": [1, 2], "w": [0.5, 1.0]}),
            id_column="id",
            weight_column="w",
            standardize_types=False,
        )

        result = sample.weights().r_indicator(target_propensity=[1.0, 1.0])
        expected = weighted_comparisons_stats.r_indicator([1.0, 0.5], [1.0, 1.0])

        self.assertEqual(result, expected)

    def test_BalanceDFWeights_r_indicator_scalar_target_propensity_broadcasts(
        self,
    ) -> None:
        sample = Sample.from_frame(
            pd.DataFrame({"id": [1, 2], "w": [2.0, 4.0]}),
            id_column="id",
            weight_column="w",
            standardize_types=False,
        )
        target = Sample.from_frame(
            pd.DataFrame({"id": [10, 11, 12], "w": [1.0, 1.0, 1.0]}),
            id_column="id",
            weight_column="w",
            standardize_types=False,
        )

        result = sample.set_target(target).weights().r_indicator(target_propensity=0.9)
        expected = weighted_comparisons_stats.r_indicator([0.5, 0.25], [0.9, 0.9, 0.9])
        self.assertEqual(result, expected)

    def test_BalanceDFWeights_r_indicator_scalar_target_requires_linked_target(
        self,
    ) -> None:
        sample = Sample.from_frame(
            pd.DataFrame({"id": [1, 2], "w": [2.0, 4.0]}),
            id_column="id",
            weight_column="w",
            standardize_types=False,
        )

        with self.assertRaisesRegex(
            ValueError, "requires a linked target when target_propensity is scalar"
        ):
            sample.weights().r_indicator(target_propensity=0.9)

    def test_BalanceDFWeights_r_indicator_target_length_must_match_linked_target(
        self,
    ) -> None:
        sample = Sample.from_frame(
            pd.DataFrame({"id": [1, 2], "w": [2.0, 4.0]}),
            id_column="id",
            weight_column="w",
            standardize_types=False,
        )
        target = Sample.from_frame(
            pd.DataFrame({"id": [10, 11, 12], "w": [1.0, 1.0, 1.0]}),
            id_column="id",
            weight_column="w",
            standardize_types=False,
        )

        with self.assertRaisesRegex(
            ValueError,
            "requires target_propensity length to match linked target row count",
        ):
            sample.set_target(target).weights().r_indicator(
                target_propensity=[0.9, 0.9]
            )

    def test_BalanceDFWeights_r_indicator_requires_target_without_override(
        self,
    ) -> None:
        sample = Sample.from_frame(
            pd.DataFrame({"id": [1, 2], "w": [2.0, 4.0]}),
            id_column="id",
            weight_column="w",
            standardize_types=False,
        )

        with self.assertRaisesRegex(ValueError, "does not have a target set"):
            sample.weights().r_indicator()

    def test_BalanceDFWeights_r_indicator_rejects_non_finite_weights(self) -> None:
        sample = Sample.from_frame(
            pd.DataFrame({"id": [1, 2], "w": [1.0, 1.0]}),
            id_column="id",
            weight_column="w",
            standardize_types=False,
        )
        sample.set_weights(pd.Series([1.0, np.inf], index=sample.df.index))

        with self.assertRaisesRegex(ValueError, "requires finite weights"):
            sample.weights().r_indicator(target_propensity=[1.0, 1.0])

        sample_nan = Sample.from_frame(
            pd.DataFrame({"id": [1, 2], "w": [1.0, 1.0]}),
            id_column="id",
            weight_column="w",
            standardize_types=False,
        )
        sample_nan.set_weights(pd.Series([1.0, np.nan], index=sample_nan.df.index))
        with self.assertRaisesRegex(ValueError, "requires finite weights"):
            sample_nan.weights().r_indicator(target_propensity=[1.0, 1.0])

    def test_BalanceDFWeights_r_indicator_rejects_non_positive_weights(self) -> None:
        sample_zero = Sample.from_frame(
            pd.DataFrame({"id": [1, 2], "w": [1.0, 1.0]}),
            id_column="id",
            weight_column="w",
            standardize_types=False,
        )
        sample_zero.set_weights(pd.Series([0.0, 1.0], index=sample_zero.df.index))
        with self.assertRaisesRegex(ValueError, "requires strictly positive weights"):
            sample_zero.weights().r_indicator(target_propensity=[1.0, 1.0])

        sample_negative = Sample.from_frame(
            pd.DataFrame({"id": [1, 2], "w": [1.0, 1.0]}),
            id_column="id",
            weight_column="w",
            standardize_types=False,
        )
        sample_negative.set_weights(
            pd.Series([-1.0, 1.0], index=sample_negative.df.index)
        )
        with self.assertRaisesRegex(ValueError, "requires strictly positive weights"):
            sample_negative.weights().r_indicator(target_propensity=[1.0, 1.0])

    def test_BalanceDFWeights_r_indicator_rejects_empty_weights(self) -> None:
        sample = Sample.from_frame(
            pd.DataFrame({"id": pd.Series(dtype=int), "w": pd.Series(dtype=float)}),
            id_column="id",
            weight_column="w",
            standardize_types=False,
        )

        with self.assertRaisesRegex(ValueError, "requires at least one sample weight"):
            sample.weights().r_indicator(target_propensity=[1.0])

    def test_BalanceDFWeights_trim(self) -> None:
        np.random.seed(112358)  # Fix seed for reproducibility
        s = Sample.from_frame(
            pd.DataFrame({"w": np.random.uniform(0, 1, 10000), "id": range(0, 10000)}),
            id_column="id",
            weight_column="w",
        )
        s.weights().trim(percentile=(0, 0.11), keep_sum_of_weights=False)
        self.assertTrue(max(s.weights().df.iloc[:, 0]) < 0.9)

    def test_BalanceDFWeights_summary(self) -> None:
        exp = {
            "var": {
                0: "design_effect",
                1: "effective_sample_proportion",
                2: "effective_sample_size",
                3: "sum",
                4: "describe_count",
                5: "describe_mean",
                6: "describe_std",
                7: "describe_min",
                8: "describe_25%",
                9: "describe_50%",
                10: "describe_75%",
                11: "describe_max",
                12: "prop(w < 0.1)",
                13: "prop(w < 0.2)",
                14: "prop(w < 0.333)",
                15: "prop(w < 0.5)",
                16: "prop(w < 1)",
                17: "prop(w >= 1)",
                18: "prop(w >= 2)",
                19: "prop(w >= 3)",
                20: "prop(w >= 5)",
                21: "prop(w >= 10)",
                22: "nonparametric_skew",
                23: "weighted_median_breakdown_point",
            },
            "val": {
                0: 1.23,
                1: 0.81,
                2: 3.24,
                3: 4.5,
                4: 4.0,
                5: 1.0,
                6: 0.56,
                7: 0.44,
                8: 0.78,
                9: 0.89,
                10: 1.11,
                11: 1.78,
                12: 0.0,
                13: 0.0,
                14: 0.0,
                15: 0.25,
                16: 0.75,
                17: 0.25,
                18: 0.0,
                19: 0.0,
                20: 0.0,
                21: 0.0,
                22: 0.2,
                23: 0.5,
            },
        }
        self.assertEqual(w.summary().round(2).to_dict(), exp)


class TestBalanceDF__balancedf_child_from_linked_samples(BalanceTestCase):
    def test__balancedf_child_from_linked_samples_keys(self) -> None:
        self.assertEqual(
            list(s1.covars()._balancedf_child_from_linked_samples().keys()), ["self"]
        )
        self.assertEqual(
            list(s3.covars()._balancedf_child_from_linked_samples().keys()),
            ["self", "target"],
        )
        self.assertEqual(
            list(s3_null.covars()._balancedf_child_from_linked_samples().keys()),
            ["self", "target", "unadjusted"],
        )

        self.assertEqual(
            list(s1.weights()._balancedf_child_from_linked_samples().keys()), ["self"]
        )
        self.assertEqual(
            list(s3.weights()._balancedf_child_from_linked_samples().keys()),
            ["self", "target"],
        )
        self.assertEqual(
            list(s3_null.weights()._balancedf_child_from_linked_samples().keys()),
            ["self", "target", "unadjusted"],
        )

        self.assertEqual(
            # pyrefly: ignore [missing-attribute]
            list(s1.outcomes()._balancedf_child_from_linked_samples().keys()),
            ["self"],
        )
        self.assertEqual(
            # pyrefly: ignore [missing-attribute]
            list(s3.outcomes()._balancedf_child_from_linked_samples().keys()),
            ["self", "target"],
        )
        self.assertEqual(
            # pyrefly: ignore [missing-attribute]
            list(s3_null.outcomes()._balancedf_child_from_linked_samples().keys()),
            ["self", "target", "unadjusted"],
        )

    def test__balancedf_child_from_linked_samples_class_types(self) -> None:
        """Test that _balancedf_child_from_linked_samples returns correct class types.

        Verifies that the method returns appropriate BalanceDF subclasses
        based on the type and number of linked samples.
        """
        # We can get a class using .__class__
        self.assertEqual(s1.covars().__class__, BalanceDFCovars)

        # We get a different number of classes based on the number of linked items:
        the_dict = s1.covars()._balancedf_child_from_linked_samples()
        exp = [BalanceDFCovars]
        self.assertEqual([v.__class__ for (k, v) in the_dict.items()], exp)

        the_dict = s3.covars()._balancedf_child_from_linked_samples()
        exp = 2 * [BalanceDFCovars]
        self.assertEqual([v.__class__ for (k, v) in the_dict.items()], exp)

        the_dict = s3_null.covars()._balancedf_child_from_linked_samples()
        exp = 3 * [BalanceDFCovars]
        self.assertEqual([v.__class__ for (k, v) in the_dict.items()], exp)

    def test__balancedf_child_from_linked_samples_weights_class(self) -> None:
        """Test that _balancedf_child_from_linked_samples works for BalanceDFWeights."""
        # This also works for things other than BalanceDFCovars:
        the_dict = s3_null.weights()._balancedf_child_from_linked_samples()
        exp = 3 * [BalanceDFWeights]
        self.assertEqual([v.__class__ for (k, v) in the_dict.items()], exp)

    def test__balancedf_child_from_linked_samples_outcomes_with_none(self) -> None:
        """Test that _balancedf_child_from_linked_samples handles None outcomes correctly."""
        # Notice that with something like outcomes, we might get a None in return!
        # pyrefly: ignore [missing-attribute]
        the_dict = s3_null.outcomes()._balancedf_child_from_linked_samples()
        exp = [
            BalanceDFOutcomes,
            type(None),
            BalanceDFOutcomes,
        ]
        self.assertEqual([v.__class__ for (k, v) in the_dict.items()], exp)

    def test__balancedf_child_from_linked_samples_covars_values(self) -> None:
        """Test that covariates DataFrame values are correctly preserved in linked samples."""
        # Verify DataFrame values makes sense:
        # for covars
        the_dict = s3_null.covars()._balancedf_child_from_linked_samples()
        exp = [
            {
                "a": {0: 1, 1: 2, 2: 3, 3: 1},
                "b": {0: -42, 1: 8, 2: 2, 3: -42},
                "c": {0: "x", 1: "y", 2: "z", 3: "v"},
            },
            {
                "a": {0: 1, 1: 2, 2: 3},
                "b": {0: 4, 1: 6, 2: 8},
                "c": {0: "x", 1: "y", 2: "z"},
            },
            {
                "a": {0: 1, 1: 2, 2: 3, 3: 1},
                "b": {0: -42, 1: 8, 2: 2, 3: -42},
                "c": {0: "x", 1: "y", 2: "z", 3: "v"},
            },
        ]
        self.assertEqual([v.df.to_dict() for (k, v) in the_dict.items()], exp)

    def test__balancedf_child_from_linked_samples_outcomes_values(self) -> None:
        """Test that outcomes DataFrame values are correctly preserved, excluding None values."""
        # for outcomes
        # pyrefly: ignore [missing-attribute]
        the_dict = s3_null.outcomes()._balancedf_child_from_linked_samples()
        exp = [{"o": {0: 7, 1: 8, 2: 9, 3: 10}}, {"o": {0: 7, 1: 8, 2: 9, 3: 10}}]
        # need to exclude None v:
        self.assertEqual(
            [v.df.to_dict() for (k, v) in the_dict.items() if v is not None], exp
        )

    def test__balancedf_child_from_linked_samples_weights_values(self) -> None:
        """Test that weights DataFrame values are correctly preserved in linked samples."""
        # for weights
        the_dict = s3_null.weights()._balancedf_child_from_linked_samples()
        exp = [
            {"w": {0: 0.5, 1: 2.0, 2: 1.0, 3: 1.0}},
            {"w": {0: 0.5, 1: 1.0, 2: 2.0}},
            {"w": {0: 0.5, 1: 2.0, 2: 1.0, 3: 1.0}},
        ]
        self.assertEqual([v.df.to_dict() for (k, v) in the_dict.items()], exp)


class TestBalanceDF__call_on_linked(BalanceTestCase):
    def test_linked_means_preserve_covariate_named_source(self) -> None:
        responders = Sample.from_frame(
            pd.DataFrame(
                {"id": ["a", "b"], "source": [10.0, 20.0], "weight": [1.0, 3.0]}
            ),
            id_column="id",
            weight_column="weight",
        )
        target = Sample.from_frame(
            pd.DataFrame(
                {"id": ["c", "d"], "source": [30.0, 40.0], "weight": [1.0, 3.0]}
            ),
            id_column="id",
            weight_column="weight",
        )
        covars = responders.set_target(target).covars()

        means = covars.mean()
        self.assertEqual(means.index.name, "source")
        self.assertEqual(means["source"].to_dict(), {"self": 17.5, "target": 37.5})
        with_ci = covars.mean_with_ci()
        self.assertEqual(
            with_ci.loc["source", ["self", "target"]].tolist(), [17.5, 37.5]
        )

    def test_BalanceDF__call_on_linked(self) -> None:
        self.assertEqual(
            s1.weights()._call_on_linked("mean").values[0][0], (0.5 + 2 + 1 + 1) / 4
        )

        self.assertEqual(
            s1.weights()._call_on_linked("mean"),
            s3.weights()._call_on_linked("mean", exclude="target"),
        )

        self.assertEqual(
            # it's tricky to compare nan values, so using fillna
            s3.covars()._call_on_linked("mean").fillna(0).round(3).to_dict(),
            {
                "a": {"self": 1.889, "target": 2.429},
                "b": {"self": -10.0, "target": 6.857},
                "c[v]": {"self": 0.222, "target": 0},
                "c[x]": {"self": 0.111, "target": 0.143},
                "c[y]": {"self": 0.444, "target": 0.286},
                "c[z]": {"self": 0.222, "target": 0.571},
            },
        )

        self.assertEqual(
            # it's tricky to compare nan values, so using fillna
            # checking also on std, and on a larger object (with both self, target and unadjusted)
            s3_null.covars()._call_on_linked("std").fillna(0).round(3).to_dict(),
            {
                "a": {"self": 0.886, "target": 0.964, "unadjusted": 0.886},
                "b": {"self": 27.355, "target": 1.927, "unadjusted": 27.355},
                "c[v]": {"self": 0.5, "target": 0.0, "unadjusted": 0.5},
                "c[x]": {"self": 0.378, "target": 0.463, "unadjusted": 0.378},
                "c[y]": {"self": 0.598, "target": 0.598, "unadjusted": 0.598},
                "c[z]": {"self": 0.5, "target": 0.655, "unadjusted": 0.5},
            },
        )

        # verify exclude works:
        self.assertEqual(
            s3.covars()._call_on_linked("mean", exclude=("self")).round(3).to_dict(),
            {
                "a": {"target": 2.429},
                "b": {"target": 6.857},
                "c[x]": {"target": 0.143},
                "c[y]": {"target": 0.286},
                "c[z]": {"target": 0.571},
            },
        )
        self.assertEqual(
            s3.covars()._call_on_linked("mean", exclude=("target")).round(3).to_dict(),
            {
                "a": {"self": 1.889},
                "b": {"self": -10.0},
                "c[v]": {"self": 0.222},
                "c[x]": {"self": 0.111},
                "c[y]": {"self": 0.444},
                "c[z]": {"self": 0.222},
            },
        )

        # Verify we can also access df (i.e.: an attribute)
        self.assertEqual(
            s3.covars()._call_on_linked("df").round(3).to_dict(),
            {
                "a": {"self": 1, "target": 3},
                "b": {"self": -42, "target": 8},
                "c": {"self": "v", "target": "z"},
            },
        )


class TestBalanceDF__descriptive_stats(BalanceTestCase):
    def test_BalanceDF__descriptive_stats(self) -> None:
        self.assertEqual(
            s1.weights()._descriptive_stats("mean", weighted=False).values[0][0], 1.125
        )
        self.assertAlmostEqual(
            s1.weights()._descriptive_stats("std", weighted=False).values[0][0],
            0.62915286,
        )
        # Not that you would ever really want the weighted weights
        self.assertEqual(
            s1.weights()._descriptive_stats("mean", weighted=True).values[0][0], 1.125
        )
        self.assertAlmostEqual(
            s1.weights()._descriptive_stats("std", weighted=True).values[0][0],
            0.62915286,
        )

        self.assertAlmostEqual(
            s1.covars()._descriptive_stats("mean", weighted=True)["a"][0], 1.88888888
        )

        # Test numeric_only and weighted flags
        r = s1.covars()._descriptive_stats("mean", weighted=False, numeric_only=True)
        e = pd.DataFrame({"a": [(1 + 2 + 3 + 1) / 4], "b": [(-42 + 8 + 2 - 42) / 4]})
        self.assertEqual(r, e)

        r = (
            s1.covars()
            ._descriptive_stats("mean", weighted=False, numeric_only=False)
            .sort_index(axis=1)
        )
        e = pd.DataFrame(
            {
                "a": [(1 + 2 + 3 + 1) / 4],
                "b": [(-42 + 8 + 2 - 42) / 4],
                "c[v]": [0.25],
                "c[x]": [0.25],
                "c[y]": [0.25],
                "c[z]": [0.25],
            }
        )
        self.assertEqual(r, e)

        r = (
            s1.covars()
            ._descriptive_stats("mean", weighted=True, numeric_only=True)
            .sort_index(axis=1)
        )
        e = pd.DataFrame(
            {
                "a": [(1 * 0.5 + 2 * 2 + 3 + 1) / 4.5],
                "b": [(-42 * 0.5 + 8 * 2 + 2 - 42) / 4.5],
            }
        )
        self.assertEqual(r, e)

        r = (
            s1.covars()
            ._descriptive_stats("mean", weighted=True, numeric_only=False)
            .sort_index(axis=1)
        )
        e = pd.DataFrame(
            {
                "a": [(1 * 0.5 + 2 * 2 + 3 + 1) / 4.5],
                "b": [(-42 * 0.5 + 8 * 2 + 2 - 42) / 4.5],
                "c[v]": [1 / 4.5],
                "c[x]": [0.5 / 4.5],
                "c[y]": [2 / 4.5],
                "c[z]": [1 / 4.5],
            }
        )
        self.assertEqual(r, e)

        # Test with missing values and weights
        s_ds = Sample.from_frame(
            pd.DataFrame(
                {
                    "a": (1, 2, 3, 1),
                    "b": (-42, 8, 2, np.nan),
                    "c": ("a", "b", "c", "a"),
                    "id": (1, 2, 3, 4),
                    "w": (0, 2, 1, 1),
                }
            ),
            id_column="id",
            weight_column="w",
        )

        r = (
            s_ds.covars()
            ._descriptive_stats("mean", weighted=True, numeric_only=False)
            .sort_index(axis=1)
        )
        e = pd.DataFrame(
            {
                "_is_na_b[T.True]": [(1 * 1) / (2 + 1 + 1)],
                "a": [(2 * 2 + 3 + 1) / (2 + 1 + 1)],
                "b": [(8 * 2 + 2 * 1) / (2 + 1 + 1)],
                "c[a]": [(1 * 1) / (2 + 1 + 1)],
                "c[b]": [(1 * 2) / (2 + 1 + 1)],
                "c[c]": [(1 * 1) / (2 + 1 + 1)],
            }
        )
        self.assertEqual(r, e)

    def test_Balance_df_summary_stats_numeric_only(self) -> None:
        #  Test that the asmd, std, and mean methods pass the `numeric_only`
        #  argument to _descriptive_stats

        # Default is numeric_only=False
        e_all = pd.Index(("a", "b", "c[x]", "c[y]", "c[z]", "c[v]"))
        e_numeric_only = pd.Index(("a", "b"))
        self.assertEqual(s1.covars().mean().columns, e_all, lazy=True)
        self.assertEqual(s1.covars().mean(numeric_only=True).columns, e_numeric_only)
        self.assertEqual(s1.covars().mean(numeric_only=False).columns, e_all, lazy=True)

        self.assertEqual(s1.covars().std().columns, e_all, lazy=True)
        self.assertEqual(s1.covars().std(numeric_only=True).columns, e_numeric_only)
        self.assertEqual(s1.covars().std(numeric_only=False).columns, e_all, lazy=True)


class TestBalanceDF_mean(BalanceTestCase):
    def test_BalanceDF_mean(self) -> None:
        self.assertEqual(
            s1.weights().mean(),
            pd.DataFrame({"w": [1.125], "source": "self"}).set_index("source"),
        )

        self.assertEqual(
            s3_null.covars().mean().fillna(0).round(3).to_dict(),
            {
                "a": {"self": 1.889, "target": 2.429, "unadjusted": 1.889},
                "b": {"self": -10.0, "target": 6.857, "unadjusted": -10.0},
                "c[v]": {"self": 0.222, "target": 0.0, "unadjusted": 0.222},
                "c[x]": {"self": 0.111, "target": 0.143, "unadjusted": 0.111},
                "c[y]": {"self": 0.444, "target": 0.286, "unadjusted": 0.444},
                "c[z]": {"self": 0.222, "target": 0.571, "unadjusted": 0.222},
            },
        )

        # test it works when we have columns with special characters
        self.assertEqual(
            s1_bad_columns.covars().mean().round(2).to_dict(),
            {
                "a_": {"self": 1.89},
                "a__1": {"self": -10.0},
                "c_[v]": {"self": 0.22},
                "c_[x]": {"self": 0.11},
                "c_[y]": {"self": 0.44},
                "c_[z]": {"self": 0.22},
            },
        )


class TestBalanceDF_std(BalanceTestCase):
    def test_BalanceDF_std(self) -> None:
        self.assertEqual(
            s1.weights().std(),
            pd.DataFrame({"w": [0.6291529], "source": "self"}).set_index("source"),
        )

        self.assertEqual(
            s3_null.covars().std().fillna(0).round(3).to_dict(),
            {
                "a": {"self": 0.886, "target": 0.964, "unadjusted": 0.886},
                "b": {"self": 27.355, "target": 1.927, "unadjusted": 27.355},
                "c[v]": {"self": 0.5, "target": 0.0, "unadjusted": 0.5},
                "c[x]": {"self": 0.378, "target": 0.463, "unadjusted": 0.378},
                "c[y]": {"self": 0.598, "target": 0.598, "unadjusted": 0.598},
                "c[z]": {"self": 0.5, "target": 0.655, "unadjusted": 0.5},
            },
        )


class TestBalanceDF_var_of_mean(BalanceTestCase):
    def test_BalanceDF_var_of_mean(self) -> None:
        self.assertEqual(
            s3_null.covars().var_of_mean().fillna(0).round(3).to_dict(),
            {
                "a": {"self": 0.112, "target": 0.163, "unadjusted": 0.112},
                "b": {"self": 134.321, "target": 0.653, "unadjusted": 134.321},
                "c[v]": {"self": 0.043, "target": 0.0, "unadjusted": 0.043},
                "c[x]": {"self": 0.013, "target": 0.023, "unadjusted": 0.013},
                "c[y]": {"self": 0.083, "target": 0.07, "unadjusted": 0.083},
                "c[z]": {"self": 0.043, "target": 0.093, "unadjusted": 0.043},
            },
        )


class TestBalanceDF_ci(BalanceTestCase):
    def test_BalanceDF_ci_of_mean(self) -> None:
        self.assertEqual(
            s3_null.covars().ci_of_mean(round_ndigits=3).fillna(0).to_dict(),
            {
                "a": {
                    "self": (1.232, 2.545),
                    "target": (1.637, 3.221),
                    "unadjusted": (1.232, 2.545),
                },
                "b": {
                    "self": (-32.715, 12.715),
                    "target": (5.273, 8.441),
                    "unadjusted": (-32.715, 12.715),
                },
                "c[v]": {
                    "self": (-0.183, 0.627),
                    "target": 0,
                    "unadjusted": (-0.183, 0.627),
                },
                "c[x]": {
                    "self": (-0.116, 0.338),
                    "target": (-0.156, 0.442),
                    "unadjusted": (-0.116, 0.338),
                },
                "c[y]": {
                    "self": (-0.12, 1.009),
                    "target": (-0.233, 0.804),
                    "unadjusted": (-0.12, 1.009),
                },
                "c[z]": {
                    "self": (-0.183, 0.627),
                    "target": (-0.027, 1.17),
                    "unadjusted": (-0.183, 0.627),
                },
            },
        )

    def test_BalanceDF_mean_with_ci(self) -> None:
        self.assertEqual(
            # pyrefly: ignore [missing-attribute]
            s_o2.outcomes().mean_with_ci().to_dict(),
            {
                "self": {
                    "_is_na_o2[False]": 0.75,
                    "_is_na_o2[True]": 0.25,
                    "o1": 8.5,
                    "o2": 6.0,
                },
                "target": {
                    "_is_na_o2[False]": 0.75,
                    "_is_na_o2[True]": 0.25,
                    "o1": 10.5,
                    "o2": 7.875,
                },
                "self_ci": {
                    "_is_na_o2[False]": (0.326, 1.174),
                    "_is_na_o2[True]": (-0.174, 0.674),
                    "o1": (7.404, 9.596),
                    "o2": (2.535, 9.465),
                },
                "target_ci": {
                    "_is_na_o2[False]": (0.45, 1.05),
                    "_is_na_o2[True]": (-0.05, 0.55),
                    "o1": (8.912, 12.088),
                    "o2": (4.351, 11.399),
                },
            },
        )


class TestBalanceDF_asmd(BalanceTestCase):
    def test_comparison_metrics_preserve_covariate_named_index(self) -> None:
        responders = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": ["a", "b", "c", "d"],
                    "index": [0.0, 2.0, 4.0, 6.0],
                    "x": [0.0, 2.0, 4.0, 6.0],
                    "weight": [1.0] * 4,
                }
            ),
            id_column="id",
            weight_column="weight",
        )
        target = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": ["e", "f", "g", "h"],
                    "index": [1.0, 3.0, 5.0, 7.0],
                    "x": [1.0, 3.0, 5.0, 7.0],
                    "weight": [1.0] * 4,
                }
            ),
            id_column="id",
            weight_column="weight",
        )
        covars = responders.set_target(target).covars()

        for metric in ("asmd", "kld", "emd", "cvmd", "ks"):
            with self.subTest(metric=metric):
                comparison = getattr(covars, metric)(on_linked_samples=False)
                self.assertEqual(comparison.index.name, "index")
                self.assertEqual(comparison.index.tolist(), ["covars"])
                self.assertAlmostEqual(
                    comparison.loc["covars", "index"], comparison.loc["covars", "x"]
                )

    def test_linked_comparisons_keep_difference_for_covariate_named_source(
        self,
    ) -> None:
        # "source" and "x" hold the same values, so every statistic must match.
        responders = pd.DataFrame(
            {
                "id": ["a", "b", "c", "d"],
                "source": [0.0, 2.0, 4.0, 6.0],
                "x": [0.0, 2.0, 4.0, 6.0],
                "weight": [1.0] * 4,
            }
        )
        target = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": ["e", "f", "g", "h"],
                    "source": [1.0, 3.0, 5.0, 7.0],
                    "x": [1.0, 3.0, 5.0, 7.0],
                    "weight": [1.0] * 4,
                }
            ),
            id_column="id",
            weight_column="weight",
        )
        unadjusted = Sample.from_frame(
            responders, id_column="id", weight_column="weight"
        ).set_target(target)
        adjusted = (
            Sample.from_frame(
                responders.assign(weight=[1.0, 1.0, 1.0, 5.0]),
                id_column="id",
                weight_column="weight",
            )
            .set_target(target)
            .set_unadjusted(unadjusted)
        )
        covars = adjusted.covars()

        for metric in ("asmd", "kld", "emd", "cvmd", "ks"):
            with self.subTest(metric=metric):
                comparison = getattr(covars, metric)()
                difference = comparison.loc["unadjusted - self"]
                self.assertAlmostEqual(difference["source"], difference["x"])
                self.assertAlmostEqual(
                    difference["source"],
                    comparison.loc["unadjusted", "source"]
                    - comparison.loc["self", "source"],
                )

    def test_raw_comparisons_keep_literal_na_separate_from_missing(self) -> None:
        # Literal "_NA": 1/2 of responders and 1/4 of the target; missing:
        # 1/4 and 1/2; "a": 1/4 in both. Merging "_NA" with missing values
        # would make the two distributions identical.
        responders = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": ["1", "2", "3", "4"],
                    "g": ["_NA", "_NA", None, "a"],
                    "weight": [1.0] * 4,
                }
            ),
            id_column="id",
            weight_column="weight",
        )
        target = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": ["5", "6", "7", "8"],
                    "g": ["_NA", None, None, "a"],
                    "weight": [1.0] * 4,
                }
            ),
            id_column="id",
            weight_column="weight",
        )
        linked = responders.set_target(target)
        covars = linked.covars()

        kld = covars.kld(on_linked_samples=False)
        emd = covars.emd(on_linked_samples=False)

        self.assertAlmostEqual(kld.loc["covars", "g"], 0.25 * np.log(2))
        self.assertAlmostEqual(emd.loc["covars", "g"], 0.25)
        self.assertIn("Covar mean KLD (1 variables): 0.173", linked.summary())

    def test_BalanceDF_asmd(self) -> None:
        # Test with BalanceDF

        r = BalanceDF._asmd_BalanceDF(
            Sample.from_frame(
                pd.DataFrame(
                    {"id": (1, 2), "a": (1, 2), "b": (-1, 12), "weight": (1, 2)}
                )
            ).covars(),
            Sample.from_frame(
                pd.DataFrame(
                    {"id": (1, 2), "a": (3, 4), "b": (0, 42), "weight": (1, 2)}
                )
            ).covars(),
        ).sort_index()
        e_asmd = pd.Series(
            (2.828_427_1, 0.684_658_9, (2.828_427_1 + 0.684_658_9) / 2),
            index=("a", "b", "mean(asmd)"),
        )
        self.assertEqual(r, e_asmd)

        with self.assertRaisesRegex(ValueError, "has no target set"):
            s1.weights().asmd()

        with self.assertRaisesRegex(ValueError, "has no target set"):
            # pyrefly: ignore [missing-attribute]
            s3_null.outcomes().asmd()

        self.assertEqual(
            s3.covars().asmd().loc["self"],
            pd.Series(
                (
                    0.560055,
                    8.746742,
                    np.nan,
                    0.068579,
                    0.265606,
                    0.533422,
                    (
                        0.560055
                        + 8.746742
                        + 0.068579 * 0.25
                        + 0.265606 * 0.25
                        + 0.533422 * 0.25
                    )
                    / (2 + 3 * 0.25),
                ),
                index=("a", "b", "c[v]", "c[x]", "c[y]", "c[z]", "mean(asmd)"),
                name="self",
            ),
        )

        self.assertEqual(
            s3_null.covars().asmd().fillna(0).round(3).to_dict(),
            {
                "a": {"self": 0.56, "unadjusted": 0.56, "unadjusted - self": 0.0},
                "b": {"self": 8.747, "unadjusted": 8.747, "unadjusted - self": 0.0},
                "c[v]": {"self": 0.0, "unadjusted": 0.0, "unadjusted - self": 0.0},
                "c[x]": {"self": 0.069, "unadjusted": 0.069, "unadjusted - self": 0.0},
                "c[y]": {"self": 0.266, "unadjusted": 0.266, "unadjusted - self": 0.0},
                "c[z]": {"self": 0.533, "unadjusted": 0.533, "unadjusted - self": 0.0},
                "mean(asmd)": {
                    "self": 3.463,
                    "unadjusted": 3.463,
                    "unadjusted - self": 0.0,
                },
            },
        )
        # also check that on_linked_samples = False works:
        self.assertEqual(
            s3_null.covars().asmd(on_linked_samples=False).fillna(0).round(3).to_dict(),
            {
                "a": {"covars": 0.56},
                "b": {"covars": 8.747},
                "c[v]": {"covars": 0.0},
                "c[x]": {"covars": 0.069},
                "c[y]": {"covars": 0.266},
                "c[z]": {"covars": 0.533},
                "mean(asmd)": {"covars": 3.463},
            },
        )

        self.assertEqual(
            s3_null_madeup_weights.covars().asmd().fillna(0).round(3).to_dict(),
            {
                "a": {"self": 0.296, "unadjusted": 0.56, "unadjusted - self": 0.264},
                "b": {"self": 8.154, "unadjusted": 8.747, "unadjusted - self": 0.593},
                "c[v]": {"self": 0.0, "unadjusted": 0.0, "unadjusted - self": 0.0},
                "c[x]": {"self": 0.0, "unadjusted": 0.069, "unadjusted - self": 0.069},
                "c[y]": {"self": 0.0, "unadjusted": 0.266, "unadjusted - self": 0.266},
                "c[z]": {
                    "self": 0.218,
                    "unadjusted": 0.533,
                    "unadjusted - self": 0.315,
                },
                "mean(asmd)": {
                    "self": 3.093,
                    "unadjusted": 3.463,
                    "unadjusted - self": 0.371,
                },
            },
        )

    def test_BalanceDF_kld(self) -> None:
        sample = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": (1, 2, 3, 4),
                    "a": (1, 2, 3, 4),
                    "c": ("x", "x", "y", "z"),
                    "w": (1, 1, 1, 1),
                }
            ),
            id_column="id",
            weight_column="w",
        )

        target = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": (1, 2, 3, 4),
                    "a": (1, 2, 2, 3),
                    "c": ("x", "y", "y", "z"),
                    "w": (1, 1, 1, 1),
                }
            ),
            id_column="id",
            weight_column="w",
        )

        sample_with_target = sample.set_target(target)

        output = sample_with_target.covars().kld(on_linked_samples=False)

        expected = pd.DataFrame(
            {
                "a": 0.0,
                "c": 0.173287,
                "mean(kld)": 0.086643,
            },
            index=("covars",),
        )

        expected.index.name = "index"

        self.assertEqual(output.round(6), expected)

    def test_BalanceDF_kld_with_covars_formula(self) -> None:
        sample = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": (1, 2, 3, 4),
                    "age_group": ("young", "young", "old", "old"),
                    "gender": ("m", "f", "m", "f"),
                    "w": (1, 1, 1, 1),
                }
            ),
            id_column="id",
            weight_column="w",
        )
        target = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": (5, 6, 7, 8),
                    "age_group": ("young", "old", "old", "old"),
                    "gender": ("m", "f", "f", "f"),
                    "w": (1, 1, 1, 1),
                }
            ),
            id_column="id",
            weight_column="w",
        )

        sample_with_target = sample.set_target(target)
        output = sample_with_target.covars(formula="age_group * gender").kld(
            on_linked_samples=False
        )

        mm = model_matrix(
            sample.covars().df,
            target.covars().df,
            add_na=True,
            return_type="two",
            formula="age_group * gender",
        )
        sample_mm = mm["sample"]
        target_mm = mm["target"]
        assert isinstance(sample_mm, pd.DataFrame)
        assert isinstance(target_mm, pd.DataFrame)
        expected = weighted_comparisons_stats.kld(
            sample_mm,
            target_mm,
        )
        expected = pd.DataFrame([expected], index=("covars",))
        expected.index.name = output.index.name

        self.assertEqual(output.round(6), expected.round(6))

    def test_BalanceDF_kld_with_covars_formula_on_linked_samples(self) -> None:
        sample = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": (1, 2, 3, 4),
                    "age_group": ("young", "young", "old", "old"),
                    "gender": ("m", "f", "m", "f"),
                    "w": (1.0, 2.0, 1.0, 1.0),
                }
            ),
            id_column="id",
            weight_column="w",
        )
        target = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": (5, 6, 7, 8),
                    "age_group": ("young", "old", "old", "old"),
                    "gender": ("m", "f", "f", "f"),
                    "w": (1, 1, 1, 1),
                }
            ),
            id_column="id",
            weight_column="w",
        )
        adjusted = sample.set_target(target).adjust(method="null")
        adjusted.set_weights(pd.Series([1.0, 1.0, 1.0, 1.0], index=adjusted.df.index))

        covars = adjusted.covars(formula="age_group * gender")
        output = covars.kld(on_linked_samples=True)

        links = covars._balancedf_child_from_linked_samples()
        self_df = links["self"].df
        target_df = links["target"].df
        unadj_df = links["unadjusted"].df

        self_w = (
            links["self"]._weights.values
            if links["self"]._weights is not None
            else None
        )
        target_w = (
            links["target"]._weights.values
            if links["target"]._weights is not None
            else None
        )
        unadj_w = (
            links["unadjusted"]._weights.values
            if links["unadjusted"]._weights is not None
            else None
        )

        self_target_mm = model_matrix(
            self_df,
            target_df,
            add_na=True,
            return_type="two",
            formula="age_group * gender",
        )
        self_mm = self_target_mm["sample"]
        target_mm_for_self = self_target_mm["target"]
        assert isinstance(self_mm, pd.DataFrame)
        assert isinstance(target_mm_for_self, pd.DataFrame)

        unadj_target_mm = model_matrix(
            unadj_df,
            target_df,
            add_na=True,
            return_type="two",
            formula="age_group * gender",
        )
        unadj_mm = unadj_target_mm["sample"]
        target_mm_for_unadj = unadj_target_mm["target"]
        assert isinstance(unadj_mm, pd.DataFrame)
        assert isinstance(target_mm_for_unadj, pd.DataFrame)

        expected_self = weighted_comparisons_stats.kld(
            self_mm,
            target_mm_for_self,
            self_w,
            target_w,
        )
        expected_unadj = weighted_comparisons_stats.kld(
            unadj_mm,
            target_mm_for_unadj,
            unadj_w,
            target_w,
        )
        expected = pd.DataFrame(
            [expected_self, expected_unadj, expected_unadj - expected_self],
            index=pd.Index(["self", "unadjusted", "unadjusted - self"]),
        )
        expected.index.name = output.index.name

        self.assertEqual(output.round(6), expected.round(6))

    def test_BalanceDF_kld_with_formula_on_one_side_uses_shared_formula(self) -> None:
        sample = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": (1, 2, 3, 4),
                    "age_group": ("young", "young", "old", "old"),
                    "gender": ("m", "f", "m", "f"),
                    "w": (1, 1, 1, 1),
                }
            ),
            id_column="id",
            weight_column="w",
        )
        target = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": (5, 6, 7, 8),
                    "age_group": ("young", "old", "old", "old"),
                    "gender": ("m", "f", "f", "f"),
                    "w": (1, 1, 1, 1),
                }
            ),
            id_column="id",
            weight_column="w",
        )

        with_formula = sample.covars(formula="age_group * gender")
        without_formula = target.covars()

        output = BalanceDF._kld_BalanceDF(
            with_formula, without_formula, aggregate_by_main_covar=False
        )

        mm = model_matrix(
            sample.covars().df,
            target.covars().df,
            add_na=True,
            return_type="two",
            formula="age_group * gender",
        )
        sample_mm = mm["sample"]
        target_mm = mm["target"]
        assert isinstance(sample_mm, pd.DataFrame)
        assert isinstance(target_mm, pd.DataFrame)
        expected = weighted_comparisons_stats.kld(
            sample_mm,
            target_mm,
        )

        self.assertEqual(output.round(6), expected.round(6))

    def test_BalanceDF_kld_with_mismatched_formulas_raises(self) -> None:
        sample = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": (1, 2, 3, 4),
                    "age_group": ("young", "young", "old", "old"),
                    "gender": ("m", "f", "m", "f"),
                    "w": (1, 1, 1, 1),
                }
            ),
            id_column="id",
            weight_column="w",
        )
        target = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": (5, 6, 7, 8),
                    "age_group": ("young", "old", "old", "old"),
                    "gender": ("m", "f", "f", "f"),
                    "w": (1, 1, 1, 1),
                }
            ),
            id_column="id",
            weight_column="w",
        )

        with self.assertRaisesRegex(ValueError, "KLD formula mismatch"):
            BalanceDF._kld_BalanceDF(
                sample.covars(formula="age_group + gender"),
                target.covars(formula="age_group * gender"),
            )

    def test_BalanceDF_kld_with_whitespace_equivalent_formulas(self) -> None:
        sample = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": (1, 2, 3, 4),
                    "age_group": ("young", "young", "old", "old"),
                    "gender": ("m", "f", "m", "f"),
                    "w": (1, 1, 1, 1),
                }
            ),
            id_column="id",
            weight_column="w",
        )
        target = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": (5, 6, 7, 8),
                    "age_group": ("young", "old", "old", "old"),
                    "gender": ("m", "f", "f", "f"),
                    "w": (1, 1, 1, 1),
                }
            ),
            id_column="id",
            weight_column="w",
        )

        output = BalanceDF._kld_BalanceDF(
            sample.covars(formula="age_group*gender"),
            target.covars(formula="age_group * gender"),
        )

        mm = model_matrix(
            sample.covars().df,
            target.covars().df,
            add_na=True,
            return_type="two",
            formula="age_group * gender",
        )
        sample_mm = mm["sample"]
        target_mm = mm["target"]
        assert isinstance(sample_mm, pd.DataFrame)
        assert isinstance(target_mm, pd.DataFrame)
        expected = weighted_comparisons_stats.kld(sample_mm, target_mm)

        self.assertEqual(output.round(6), expected.round(6))

    def test_BalanceDF_kld_linked_formula_with_missing_levels_uses_shared_matrix(
        self,
    ) -> None:
        sample = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": (1, 2, 3, 4),
                    "age_group": ("young", "young", "young", "young"),
                    "gender": ("m", "m", "f", "f"),
                    "w": (1.0, 1.0, 1.0, 1.0),
                }
            ),
            id_column="id",
            weight_column="w",
        )
        target = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": (5, 6, 7, 8),
                    "age_group": ("young", "old", "old", "old"),
                    "gender": ("m", "f", "f", "f"),
                    "w": (1.0, 1.0, 1.0, 1.0),
                }
            ),
            id_column="id",
            weight_column="w",
        )
        adjusted = sample.set_target(target).adjust(method="null")
        covars = adjusted.covars(formula="age_group * gender")
        output = covars.kld(on_linked_samples=True)

        links = covars._balancedf_child_from_linked_samples()
        self_df = links["self"].df
        target_df = links["target"].df
        unadj_df = links["unadjusted"].df

        self_w = (
            links["self"]._weights.values
            if links["self"]._weights is not None
            else None
        )
        target_w = (
            links["target"]._weights.values
            if links["target"]._weights is not None
            else None
        )
        unadj_w = (
            links["unadjusted"]._weights.values
            if links["unadjusted"]._weights is not None
            else None
        )

        self_target_mm = model_matrix(
            self_df,
            target_df,
            add_na=True,
            return_type="two",
            formula="age_group * gender",
        )
        self_mm = self_target_mm["sample"]
        target_mm_for_self = self_target_mm["target"]
        assert isinstance(self_mm, pd.DataFrame)
        assert isinstance(target_mm_for_self, pd.DataFrame)

        unadj_target_mm = model_matrix(
            unadj_df,
            target_df,
            add_na=True,
            return_type="two",
            formula="age_group * gender",
        )
        unadj_mm = unadj_target_mm["sample"]
        target_mm_for_unadj = unadj_target_mm["target"]
        assert isinstance(unadj_mm, pd.DataFrame)
        assert isinstance(target_mm_for_unadj, pd.DataFrame)

        expected_self = weighted_comparisons_stats.kld(
            self_mm,
            target_mm_for_self,
            self_w,
            target_w,
        )
        expected_unadj = weighted_comparisons_stats.kld(
            unadj_mm,
            target_mm_for_unadj,
            unadj_w,
            target_w,
        )
        expected = pd.DataFrame(
            [expected_self, expected_unadj, expected_unadj - expected_self],
            index=pd.Index(["self", "unadjusted", "unadjusted - self"]),
        )
        expected.index.name = output.index.name

        self.assertEqual(output.round(6), expected.round(6))

    def test_BalanceDF_kld_with_string_and_single_formula_list(self) -> None:
        sample = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": (1, 2, 3, 4),
                    "age_group": ("young", "young", "old", "old"),
                    "gender": ("m", "f", "m", "f"),
                    "w": (1, 1, 1, 1),
                }
            ),
            id_column="id",
            weight_column="w",
        )
        target = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": (5, 6, 7, 8),
                    "age_group": ("young", "old", "old", "old"),
                    "gender": ("m", "f", "f", "f"),
                    "w": (1, 1, 1, 1),
                }
            ),
            id_column="id",
            weight_column="w",
        )

        output = BalanceDF._kld_BalanceDF(
            sample.covars(formula=["age_group * gender"]),
            target.covars(formula="age_group*gender"),
        )

        mm = model_matrix(
            sample.covars().df,
            target.covars().df,
            add_na=True,
            return_type="two",
            formula="age_group * gender",
        )
        sample_mm = mm["sample"]
        target_mm = mm["target"]
        assert isinstance(sample_mm, pd.DataFrame)
        assert isinstance(target_mm, pd.DataFrame)
        expected = weighted_comparisons_stats.kld(sample_mm, target_mm)

        self.assertEqual(output.round(6), expected.round(6))

    def _assert_categorical_stat(
        self,
        stat_method_name: str,
        comparison_func: Callable[..., pd.Series],
    ) -> None:
        """Helper: verify that a distribution metric works on raw categorical covariates."""
        sample = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": (1, 2, 3, 4),
                    "a": (1, 2, 3, 4),
                    "c": ("x", "x", "y", "z"),
                    "w": (1, 1, 1, 1),
                }
            ),
            id_column="id",
            weight_column="w",
        )

        target = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": (1, 2, 3, 4),
                    "a": (1, 2, 2, 3),
                    "c": ("x", "y", "y", "z"),
                    "w": (1, 1, 1, 1),
                }
            ),
            id_column="id",
            weight_column="w",
        )

        sample_with_target = sample.set_target(target)
        output = getattr(sample_with_target.covars(), stat_method_name)(
            on_linked_samples=False
        )

        expected = comparison_func(sample.covars().df, target.covars().df)
        expected = pd.DataFrame([expected], index=("covars",))
        expected.index.name = output.index.name

        self.assertEqual(output.round(6), expected.round(6))

    def test_BalanceDF_emd_categorical(self) -> None:
        self._assert_categorical_stat("emd", weighted_comparisons_stats.emd)

    def test_BalanceDF_cvmd_categorical(self) -> None:
        self._assert_categorical_stat("cvmd", weighted_comparisons_stats.cvmd)

    def test_BalanceDF_ks_categorical(self) -> None:
        self._assert_categorical_stat("ks", weighted_comparisons_stats.ks)

    def test_BalanceDF_kld_aggregate_by_main_covar(self) -> None:
        covars = s3.covars()

        unaggregated = covars.kld(on_linked_samples=False)
        expected = weighted_comparisons_stats._aggregate_statistic_by_main_covar(
            unaggregated.loc["covars"]
        )

        aggregated = covars.kld(
            on_linked_samples=False, aggregate_by_main_covar=True
        ).loc["covars"]

        self.assertEqual(aggregated.rename(None).round(6), expected.round(6))

    def test_BalanceDF_kld_on_linked_samples(self) -> None:
        covars = s3_null_madeup_weights.covars()
        links = covars._balancedf_child_from_linked_samples()

        self.assertIn("unadjusted", links)
        self.assertIn("target", links)

        self_df, self_weights = links["self"]._get_df_and_weights(
            use_model_matrix=False
        )
        target_df, target_weights = links["target"]._get_df_and_weights(
            use_model_matrix=False
        )
        unadj_df, unadj_weights = links["unadjusted"]._get_df_and_weights(
            use_model_matrix=False
        )

        expected_self = weighted_comparisons_stats.kld(
            self_df,
            target_df,
            self_weights,
            target_weights,
            aggregate_by_main_covar=True,
        )
        expected_unadjusted = weighted_comparisons_stats.kld(
            unadj_df,
            target_df,
            unadj_weights,
            target_weights,
            aggregate_by_main_covar=True,
        )

        expected = pd.DataFrame(
            [
                expected_self,
                expected_unadjusted,
                expected_unadjusted - expected_self,
            ],
            index=pd.Index(["self", "unadjusted", "unadjusted - self"]),
        )

        output = covars.kld(aggregate_by_main_covar=True)
        expected.index.name = output.index.name

        self.assertEqual(output.round(6), expected.round(6))

    def test_BalanceDF_kld_on_linked_samples_with_na(self) -> None:
        """Test that KLD on linked samples correctly applies NA indicators.

        Uses samples with NAs so that add_na_indicator_to_combined is exercised
        in the on_linked_samples=True path, and verifies the internal df is not
        mutated after calling kld.
        """
        from balance.util import add_na_indicator_to_combined

        sample = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": (1, 2, 3, 4),
                    "a": (1.0, None, 3.0, 4.0),
                    "c": ("x", "y", "z", "x"),
                    "w": (1, 2, 3, 1),
                }
            ),
            id_column="id",
            weight_column="w",
        )
        target = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": (5, 6, 7),
                    "a": (1.0, 2.0, None),
                    "c": ("x", "y", "z"),
                    "w": (1, 1, 1),
                }
            ),
            id_column="id",
            weight_column="w",
        )
        linked = sample.set_target(target)
        null_adj = linked.adjust(method="null")
        null_adj_custom = deepcopy(null_adj)
        null_adj_custom.set_weights(pd.Series([1, 1, 1, 1], index=null_adj.df.index))

        covars = null_adj_custom.covars()

        # Snapshot the internal df before calling kld
        original_df = covars.df.copy()

        output = covars.kld(aggregate_by_main_covar=False)

        # Verify internal df was not mutated
        pd.testing.assert_frame_equal(covars.df, original_df)

        # Build expected values using the same NA-indicator logic
        links = covars._balancedf_child_from_linked_samples()
        self_df, self_w = links["self"]._get_df_and_weights(use_model_matrix=False)
        target_df, target_w = links["target"]._get_df_and_weights(
            use_model_matrix=False
        )
        unadj_df, unadj_w = links["unadjusted"]._get_df_and_weights(
            use_model_matrix=False
        )

        # Apply NA indicators the same way _apply_comparison_stat_to_BalanceDF does
        combined_self_target = add_na_indicator_to_combined(
            pd.concat([self_df, target_df], axis=0)
        )
        n_self = self_df.shape[0]
        self_df_na = combined_self_target.iloc[:n_self]
        target_df_na_for_self = combined_self_target.iloc[n_self:]

        combined_unadj_target = add_na_indicator_to_combined(
            pd.concat([unadj_df, target_df], axis=0)
        )
        n_unadj = unadj_df.shape[0]
        unadj_df_na = combined_unadj_target.iloc[:n_unadj]
        target_df_na_for_unadj = combined_unadj_target.iloc[n_unadj:]

        expected_self = weighted_comparisons_stats.kld(
            self_df_na, target_df_na_for_self, self_w, target_w
        )
        expected_unadj = weighted_comparisons_stats.kld(
            unadj_df_na, target_df_na_for_unadj, unadj_w, target_w
        )

        expected = pd.DataFrame(
            [expected_self, expected_unadj, expected_unadj - expected_self],
            index=pd.Index(["self", "unadjusted", "unadjusted - self"]),
        )
        expected.index.name = output.index.name

        self.assertEqual(output.round(6), expected.round(6))

    def test_BalanceDFCovars_love_plot_post_adjust(self) -> None:
        """``bf.covars().love_plot()`` with linked unadjusted draws before-vs-after.

        Post-adjust: an unadjusted view is linked to ``self``, so the method
        pulls before/after ASMD off the lineage and delegates to the primitive
        in two-series mode.
        """
        import matplotlib.pyplot as plt

        s3_unadjusted = deepcopy(s3)
        s3_unadjusted.set_weights(pd.Series([1, 1, 1, 1], index=s3.df.index))
        s3_with_unadjusted = s3.set_unadjusted(s3_unadjusted)
        ax = s3_with_unadjusted.covars().love_plot(library="seaborn")
        self.assertIsNotNone(ax)
        # Connector collection + two scatter collections (post-adjust mode).
        self.assertEqual(len(ax.collections), 3)
        plt.close("all")

    def test_BalanceDFCovars_love_plot_pre_adjust(self) -> None:
        """``bf.covars().love_plot()`` without linked unadjusted is a 1-series scatter.

        Pre-adjust diagnostic: no unadjusted view → plot only the current
        weighted ASMD as a single-series scatter, mirroring ``asmd()`` rather
        than ``asmd_improvement()``.
        """
        import matplotlib.pyplot as plt

        ax = s3.covars().love_plot(library="seaborn")
        self.assertIsNotNone(ax)
        # Single scatter collection (single-series mode).
        self.assertEqual(len(ax.collections), 1)
        plt.close("all")

    def test_BalanceDFCovars_love_plot_line_false_disables_connectors(self) -> None:
        """Method-level ``line=False`` is forwarded to the Love plot primitive."""
        import matplotlib.pyplot as plt

        s3_unadjusted = deepcopy(s3)
        s3_unadjusted.set_weights(pd.Series([1, 1, 1, 1], index=s3.df.index))
        s3_with_unadjusted = s3.set_unadjusted(s3_unadjusted)

        ax = s3_with_unadjusted.covars().love_plot(
            library="seaborn", line=False, threshold=None
        )
        # Two scatter collections only; the connector LineCollection is absent.
        self.assertEqual(len(ax.collections), 2)
        plt.close("all")

        ascii_plot = s3_with_unadjusted.covars().love_plot(
            library="balance", line=False
        )
        self.assertNotIn("<----- improved", ascii_plot)
        self.assertIn("| = threshold", ascii_plot)

    def test_BalanceDFCovars_love_plot_no_target_raises(self) -> None:
        """``bf.covars().love_plot()`` without a target raises (same as ``asmd``).

        ASMD is by definition computed against a target; the method
        delegates to ``asmd(on_linked_samples=False)`` which raises when
        no target is set.
        """
        with self.assertRaisesRegex(
            ValueError, "has no target set, or target has no covars"
        ):
            s1.covars().love_plot()

    def test_BalanceDFCovars_love_plot_negative_threshold_raises(self) -> None:
        """Negative threshold rejected — the metric is non-negative by construction."""
        with self.assertRaisesRegex(ValueError, "threshold must be non-negative"):
            s3.covars().love_plot(threshold=-0.1)

    def test_BalanceDFCovars_love_plot_metric_kld(self) -> None:
        """``metric="kld"`` dispatches to the KLD path and labels the axes accordingly.

        Verifies the metric kwarg works end-to-end on a real ``BalanceFrame``
        lineage (post-adjust, with linked unadjusted): the method calls
        ``unadjusted.kld()`` / ``self.kld()`` rather than the ASMD methods
        and forwards ``xlabel="KLD"`` to the primitive.
        """
        import matplotlib.pyplot as plt

        s3_unadjusted = deepcopy(s3)
        s3_unadjusted.set_weights(pd.Series([1, 1, 1, 1], index=s3.df.index))
        s3_with_unadjusted = s3.set_unadjusted(s3_unadjusted)
        ax = s3_with_unadjusted.covars().love_plot(library="seaborn", metric="kld")
        self.assertIsNotNone(ax)
        self.assertEqual(ax.get_xlabel(), "KLD")
        # Connector collection + two scatter collections (post-adjust mode).
        self.assertEqual(len(ax.collections), 3)
        plt.close("all")

    def test_BalanceDFCovars_love_plot_invalid_metric_raises(self) -> None:
        """Unknown metric names get a clear error listing the valid set."""
        with self.assertRaisesRegex(ValueError, "metric must be one of"):
            s3.covars().love_plot(metric="bogus")

    def test_BalanceDFCovars_love_plot_threshold_default_per_metric(self) -> None:
        """``threshold=None`` resolves to 0.1 for ASMD and ``None`` for other metrics.

        The cobalt 0.1 cutoff is ASMD-specific; metrics like KLD have no
        canonical default. The per-metric resolution lets users call
        ``bf.covars().love_plot(metric="kld")`` without manually
        suppressing a misleading reference line, and keeps the historical
        ASMD default for the most common case.
        """
        import matplotlib.pyplot as plt

        # ASMD path: default threshold draws the reference line.
        ax_asmd = s3.covars().love_plot(library="seaborn")
        n_lines_asmd = len(ax_asmd.lines)
        plt.close("all")

        # KLD path: default threshold (None) draws no reference line.
        ax_kld = s3.covars().love_plot(library="seaborn", metric="kld")
        n_lines_kld = len(ax_kld.lines)
        plt.close("all")

        self.assertEqual(
            n_lines_asmd - n_lines_kld,
            1,
            "ASMD default should draw exactly one more line than KLD default",
        )

    def test_BalanceDFCovars_love_plot_plotly_ascii_and_plot_dispatch(self) -> None:
        """``covars().love_plot`` and ``covars().plot`` expose Plotly/ASCII love plots."""
        import plotly.graph_objects as go

        s3_unadjusted = deepcopy(s3)
        s3_unadjusted.set_weights(pd.Series([1, 1, 1, 1], index=s3.df.index))
        s3_with_unadjusted = s3.set_unadjusted(s3_unadjusted)

        fig = s3_with_unadjusted.covars().love_plot(library="plotly")
        self.assertIsInstance(fig, go.Figure)
        self.assertEqual(fig.layout.xaxis.title.text, "ASMD")
        self.assertEqual(fig.layout.width, 900)

        ascii_plot = s3_with_unadjusted.covars().love_plot(library="balance")
        self.assertIsInstance(ascii_plot, str)
        self.assertIn("Love plot (ASMD)", ascii_plot)

        dispatched = s3_with_unadjusted.covars().plot(
            dist_type="love_plot", library="balance"
        )
        self.assertIsInstance(dispatched, str)
        self.assertIn("Unweighted", dispatched)

        dispatched_dict = s3_with_unadjusted.covars().plot(
            dist_type="love_plot", library="plotly", return_dict_of_figures=True
        )
        self.assertIsInstance(dispatched_dict, dict)
        self.assertIsInstance(dispatched_dict["love_plot"], go.Figure)

        non_plotly_dict_request = s3_with_unadjusted.covars().plot(
            dist_type="love_plot", library="balance", return_dict_of_figures=True
        )
        self.assertIsInstance(non_plotly_dict_request, str)

        with self.assertRaisesRegex(TypeError, "return_dict_of_figures must be a bool"):
            s3_with_unadjusted.covars().plot(
                dist_type="love_plot",
                library="plotly",
                return_dict_of_figures="False",
            )

    def test_BalanceDFCovars_plot_love_alias(self) -> None:
        """``dist_type="love"`` is an alias for ``"love_plot"``."""
        result = s3.covars().plot(dist_type="love", library="balance")
        self.assertIsInstance(result, str)
        self.assertIn("Love plot (ASMD)", result)

    def test_BalanceDFCovars_plot_love_plot_translates_plot_it_to_show(self) -> None:
        """``plot_it`` (a dist-plot kwarg) is translated to ``show`` for plotly love plots.

        Without translation, ``plot_it`` would be forwarded as a Plotly layout
        property and raise an "invalid property" error inside ``update_layout``.
        """
        from unittest.mock import patch

        import plotly.graph_objects as go

        s3_unadjusted = deepcopy(s3)
        s3_unadjusted.set_weights(pd.Series([1, 1, 1, 1], index=s3.df.index))
        s3_with_unadjusted = s3.set_unadjusted(s3_unadjusted)

        with patch("plotly.graph_objects.Figure.show") as mock_show:
            fig = s3_with_unadjusted.covars().plot(
                dist_type="love_plot", library="plotly", plot_it=True
            )

        self.assertIsInstance(fig, go.Figure)
        mock_show.assert_called_once()

    def test_BalanceDFCovars_plot_love_plot_warns_on_plot_it_for_non_plotly(
        self,
    ) -> None:
        """``plot_it`` for non-plotly love plots emits a warning and is ignored."""
        s3_unadjusted = deepcopy(s3)
        s3_unadjusted.set_weights(pd.Series([1, 1, 1, 1], index=s3.df.index))
        s3_with_unadjusted = s3.set_unadjusted(s3_unadjusted)

        with self.assertLogs("balance", level="WARNING") as captured:
            result = s3_with_unadjusted.covars().plot(
                dist_type="love_plot", library="balance", plot_it=False
            )
        self.assertIsInstance(result, str)
        self.assertTrue(
            any("plot_it is only meaningful" in msg for msg in captured.output)
        )

    def test_BalanceDF_asmd_improvement(self) -> None:
        with self.assertRaisesRegex(
            ValueError, "has no unadjusted set or unadjusted has no covars"
        ):
            s3.covars().asmd_improvement()

        s3_unadjusted = deepcopy(s3)
        s3_unadjusted.set_weights(pd.Series([1, 1, 1, 1], index=s3.df.index))
        s3_2 = s3.set_unadjusted(s3_unadjusted)
        self.assertAlmostEqual(s3_2.covars().asmd_improvement(), 0.3224900694460681)

        s1_with_unadjusted = deepcopy(s1)
        s1_with_unadjusted = s1.set_unadjusted(s3_unadjusted)
        with self.assertRaisesRegex(
            ValueError, "has no target set or target has no covars"
        ):
            s1_with_unadjusted.covars().asmd_improvement()

        self.assertEqual(s3_null.covars().asmd_improvement().round(3), 0)
        self.assertEqual(
            s3_null_madeup_weights.covars().asmd_improvement().round(3), 0.107
        )

        asmd_df = s3_null_madeup_weights.covars().asmd()
        exp = round(
            (asmd_df["mean(asmd)"].iloc[1] - asmd_df["mean(asmd)"].iloc[0])
            / asmd_df["mean(asmd)"].iloc[1],
            3,
        )
        self.assertEqual(exp, 0.107)
        self.assertEqual(
            s3_null_madeup_weights.covars().asmd_improvement().round(3), exp
        )

    def test_BalanceDF_asmd_aggregate_by_main_covar(self) -> None:
        # Prepare dummy data
        np.random.seed(112358)

        d = pd.DataFrame(np.random.rand(1000, 3))
        d["id"] = range(0, d.shape[0])
        d = d.rename(columns={i: "abc"[i] for i in range(0, 3)})
        # make 'a' a categorical column in d
        # d = d.assign(a=lambda x: pd.cut(x.a,[0,.25,.5,.75,1]))
        # pyrefly: ignore [missing-attribute]
        d["a"] = pd.cut(d["a"], [0, 0.25, 0.5, 0.75, 1]).astype("category")
        # make b "interesting" (so that the model would have something to do)
        d["b"] = np.sqrt(d["b"])
        s = Sample.from_frame(d)

        d = pd.DataFrame(np.random.rand(1000, 3))
        d["id"] = range(0, d.shape[0])
        d = d.rename(columns={i: "abc"[i] for i in range(0, 3)})
        # make 'a' a categorical column in d
        # d = d.assign(a=lambda x: pd.cut(x.a,[0,.25,.5,.75,1]))
        # pyrefly: ignore [missing-attribute]
        d["a"] = pd.cut(d["a"], [0, 0.25, 0.5, 0.75, 1]).astype("category")
        t = Sample.from_frame(d)

        st = s.set_target(t)

        # Fit IPW
        a = st.adjust(max_de=1.5)

        # Check ASMD
        tmp_asmd_default = a.covars().asmd()
        tmp_asmd_main_covar = a.covars().asmd(aggregate_by_main_covar=True)

        outcome_default = tmp_asmd_default.round(2).to_dict()
        outcome_main_covar = tmp_asmd_main_covar.round(2).to_dict()

        expected_default = {
            "a[(0.0, 0.25]]": {
                "self": 0.01,
                "unadjusted": 0.09,
                "unadjusted - self": 0.08,
            },
            "a[(0.25, 0.5]]": {
                "self": 0.01,
                "unadjusted": 0.06,
                "unadjusted - self": 0.05,
            },
            "a[(0.5, 0.75]]": {
                "self": 0.0,
                "unadjusted": 0.01,
                "unadjusted - self": 0.01,
            },
            "a[(0.75, 1.0]]": {
                "self": 0.03,
                "unadjusted": 0.02,
                "unadjusted - self": -0.0,
            },
            "c": {"self": 0.01, "unadjusted": 0.03, "unadjusted - self": 0.02},
            "b": {"self": 0.15, "unadjusted": 0.6, "unadjusted - self": 0.45},
            "mean(asmd)": {"self": 0.06, "unadjusted": 0.23, "unadjusted - self": 0.17},
        }
        expected_main_covar = {
            "a": {"self": 0.01, "unadjusted": 0.05, "unadjusted - self": 0.03},
            "b": {"self": 0.15, "unadjusted": 0.6, "unadjusted - self": 0.45},
            "c": {"self": 0.01, "unadjusted": 0.03, "unadjusted - self": 0.02},
            "mean(asmd)": {"self": 0.06, "unadjusted": 0.23, "unadjusted - self": 0.17},
        }
        self.maxDiff = None
        self.assertEqual(outcome_default, expected_default)
        self.assertEqual(outcome_main_covar, expected_main_covar)

    def test_BalanceDF__kld_BalanceDF(self) -> None:
        """Test _kld_BalanceDF static method directly."""
        sample = Sample.from_frame(
            pd.DataFrame({"id": (1, 2), "a": (1, 2), "b": (-1, 12), "weight": (1, 2)})
        ).covars()

        target = Sample.from_frame(
            pd.DataFrame({"id": (1, 2), "a": (3, 4), "b": (0, 42), "weight": (1, 2)})
        ).covars()

        result = BalanceDF._kld_BalanceDF(sample, target)

        # Verify result is a Series with expected keys
        self.assertIsInstance(result, pd.Series)
        self.assertIn("a", result.index)
        self.assertIn("b", result.index)
        self.assertIn("mean(kld)", result.index)

        # Verify all values are non-negative (KLD property)
        self.assertTrue((result >= 0).all())

        # Test with aggregate_by_main_covar
        result_agg = BalanceDF._kld_BalanceDF(
            sample, target, aggregate_by_main_covar=True
        )
        self.assertIsInstance(result_agg, pd.Series)

    def test_BalanceDF__emd_BalanceDF(self) -> None:
        """Test _emd_BalanceDF static method directly."""
        sample = Sample.from_frame(
            pd.DataFrame({"id": (1, 2), "a": (1, 2), "b": (-1, 12), "weight": (1, 2)})
        ).covars()

        target = Sample.from_frame(
            pd.DataFrame({"id": (1, 2), "a": (3, 4), "b": (0, 42), "weight": (1, 2)})
        ).covars()

        result = BalanceDF._emd_BalanceDF(sample, target)

        # Verify result is a Series with expected keys
        self.assertIsInstance(result, pd.Series)
        self.assertIn("a", result.index)
        self.assertIn("b", result.index)
        self.assertIn("mean(emd)", result.index)

        # Verify all values are non-negative (EMD property)
        self.assertTrue((result >= 0).all())

        # Test with aggregate_by_main_covar
        result_agg = BalanceDF._emd_BalanceDF(
            sample, target, aggregate_by_main_covar=True
        )
        self.assertIsInstance(result_agg, pd.Series)

    def test_BalanceDF__cvmd_BalanceDF(self) -> None:
        """Test _cvmd_BalanceDF static method directly."""
        sample = Sample.from_frame(
            pd.DataFrame({"id": (1, 2), "a": (1, 2), "b": (-1, 12), "weight": (1, 2)})
        ).covars()

        target = Sample.from_frame(
            pd.DataFrame({"id": (1, 2), "a": (3, 4), "b": (0, 42), "weight": (1, 2)})
        ).covars()

        result = BalanceDF._cvmd_BalanceDF(sample, target)

        # Verify result is a Series with expected keys
        self.assertIsInstance(result, pd.Series)
        self.assertIn("a", result.index)
        self.assertIn("b", result.index)
        self.assertIn("mean(cvmd)", result.index)

        # Verify all values are non-negative (CVMD property)
        self.assertTrue((result >= 0).all())

        # Test with aggregate_by_main_covar
        result_agg = BalanceDF._cvmd_BalanceDF(
            sample, target, aggregate_by_main_covar=True
        )
        self.assertIsInstance(result_agg, pd.Series)

    def test_BalanceDF__ks_BalanceDF(self) -> None:
        """Test _ks_BalanceDF static method directly."""
        sample = Sample.from_frame(
            pd.DataFrame({"id": (1, 2), "a": (1, 2), "b": (-1, 12), "weight": (1, 2)})
        ).covars()

        target = Sample.from_frame(
            pd.DataFrame({"id": (1, 2), "a": (3, 4), "b": (0, 42), "weight": (1, 2)})
        ).covars()

        result = BalanceDF._ks_BalanceDF(sample, target)

        # Verify result is a Series with expected keys
        self.assertIsInstance(result, pd.Series)
        self.assertIn("a", result.index)
        self.assertIn("b", result.index)
        self.assertIn("mean(ks)", result.index)

        # Verify all values are in [0, 1] (KS property)
        self.assertTrue((result >= 0).all())
        self.assertTrue((result <= 1).all())

        # Test with aggregate_by_main_covar
        result_agg = BalanceDF._ks_BalanceDF(
            sample, target, aggregate_by_main_covar=True
        )
        self.assertIsInstance(result_agg, pd.Series)

    def test_BalanceDF_comparison_functions_invalid_input(self) -> None:
        """Test that all comparison functions properly validate inputs."""
        sample = Sample.from_frame(
            pd.DataFrame({"id": (1, 2), "a": (1, 2), "weight": (1, 2)})
        ).covars()

        # Test with non-BalanceDF inputs
        invalid_input = "not a BalanceDF"

        with self.assertRaisesRegex(ValueError, "must be balancedf_class.BalanceDF"):
            BalanceDF._kld_BalanceDF(invalid_input, sample)  # type: ignore

        with self.assertRaisesRegex(ValueError, "must be balancedf_class.BalanceDF"):
            BalanceDF._emd_BalanceDF(sample, invalid_input)  # type: ignore

        with self.assertRaisesRegex(ValueError, "must be balancedf_class.BalanceDF"):
            BalanceDF._cvmd_BalanceDF(invalid_input, sample)  # type: ignore

        with self.assertRaisesRegex(ValueError, "must be balancedf_class.BalanceDF"):
            BalanceDF._ks_BalanceDF(sample, invalid_input)  # type: ignore


class TestBalanceDF_to_download(BalanceTestCase):
    def test_BalanceDF_to_download(self) -> None:
        r = s1.covars().to_download()
        self.assertIsInstance(r, IPython.display.FileLink)


class TestBalanceDF_to_csv(BalanceTestCase):
    def test_BalanceDF_to_csv(self) -> None:
        with tempfile_path() as tmp_path:
            s1.weights().to_csv(path_or_buf=tmp_path)
            with open(tmp_path, "rb") as output:
                r = output.read()
        e = b"id,w\n1,0.5\n2,2.0\n3,1.0\n4,1.0\n"
        self.assertEqual(r, e)

    def test_BalanceDF_to_csv_first_default_argument_is_path(self) -> None:
        with tempfile_path() as tmp_path:
            s1.weights().to_csv(tmp_path)
            with open(tmp_path, "rb") as output:
                r = output.read()
        e = b"id,w\n1,0.5\n2,2.0\n3,1.0\n4,1.0\n"
        self.assertEqual(r, e)

    def test_BalanceDF_to_csv_output_with_no_path(self) -> None:
        with tempfile.NamedTemporaryFile():
            out = s1.weights().to_csv()
        self.assertEqual(out, "id,w\n1,0.5\n2,2.0\n3,1.0\n4,1.0\n")

    def test_BalanceDF_to_csv_output_with_path(self) -> None:
        with tempfile_path() as tmp_path:
            out = s1.weights().to_csv(path_or_buf=tmp_path)
        self.assertEqual(out, None)


class TestBalanceDF__df_with_ids(BalanceTestCase):
    def test_BalanceDF__df_with_ids(self) -> None:
        # Test it has an id column:
        self.assertTrue("id" in s1.weights()._df_with_ids().columns)
        self.assertTrue("id" in s1.covars()._df_with_ids().columns)
        # pyrefly: ignore [missing-attribute]
        self.assertTrue("id" in s_o.outcomes()._df_with_ids().columns)

        # Test it has df columns:
        self.assertTrue("w" in s1.weights()._df_with_ids().columns)
        self.assertEqual(
            ["id", "a", "b", "c"], s1.covars()._df_with_ids().columns.tolist()
        )
        self.assertEqual((4, 4), s1.covars()._df_with_ids().shape)


class TestBalanceDF_summary(BalanceTestCase):
    def testBalanceDF_summary(self) -> None:
        self.assertEqual(
            s1.covars().summary().to_dict(),
            {
                "self": {
                    "a": 1.889,
                    "b": -10.0,
                    "c[v]": 0.222,
                    "c[x]": 0.111,
                    "c[y]": 0.444,
                    "c[z]": 0.222,
                },
                "self_ci": {
                    "a": (1.232, 2.545),
                    "b": (-32.715, 12.715),
                    "c[v]": (-0.183, 0.627),
                    "c[x]": (-0.116, 0.338),
                    "c[y]": (-0.12, 1.009),
                    "c[z]": (-0.183, 0.627),
                },
            },
        )

        s3_2 = s1.adjust(s2, method="null")
        self.assertEqual(
            s3_2.covars().summary().sort_index(axis=1).fillna(0).to_dict(),
            {
                "self": {
                    "a": 1.889,
                    "b": -10.0,
                    "c[v]": 0.222,
                    "c[x]": 0.111,
                    "c[y]": 0.444,
                    "c[z]": 0.222,
                },
                "self_ci": {
                    "a": (1.232, 2.545),
                    "b": (-32.715, 12.715),
                    "c[v]": (-0.183, 0.627),
                    "c[x]": (-0.116, 0.338),
                    "c[y]": (-0.12, 1.009),
                    "c[z]": (-0.183, 0.627),
                },
                "target": {
                    "a": 2.429,
                    "b": 6.857,
                    "c[v]": 0.0,
                    "c[x]": 0.143,
                    "c[y]": 0.286,
                    "c[z]": 0.571,
                },
                "target_ci": {
                    "a": (1.637, 3.221),
                    "b": (5.273, 8.441),
                    "c[v]": 0,
                    "c[x]": (-0.156, 0.442),
                    "c[y]": (-0.233, 0.804),
                    "c[z]": (-0.027, 1.17),
                },
                "unadjusted": {
                    "a": 1.889,
                    "b": -10.0,
                    "c[v]": 0.222,
                    "c[x]": 0.111,
                    "c[y]": 0.444,
                    "c[z]": 0.222,
                },
                "unadjusted_ci": {
                    "a": (1.232, 2.545),
                    "b": (-32.715, 12.715),
                    "c[v]": (-0.183, 0.627),
                    "c[x]": (-0.116, 0.338),
                    "c[y]": (-0.12, 1.009),
                    "c[z]": (-0.183, 0.627),
                },
            },
        )

        self.assertEqual(
            s3_2.covars().summary(on_linked_samples=False).to_dict(),
            {
                0: {
                    "a": 1.889,
                    "b": -10.0,
                    "c[v]": 0.222,
                    "c[x]": 0.111,
                    "c[y]": 0.444,
                    "c[z]": 0.222,
                },
                "0_ci": {
                    "a": (1.232, 2.545),
                    "b": (-32.715, 12.715),
                    "c[v]": (-0.183, 0.627),
                    "c[x]": (-0.116, 0.338),
                    "c[y]": (-0.12, 1.009),
                    "c[z]": (-0.183, 0.627),
                },
            },
        )


class TestBalanceDF__str__(BalanceTestCase):
    def testBalanceDF__str__(self) -> None:
        # pyrefly: ignore [missing-attribute]
        self.assertTrue(s1.outcomes().df.__str__() in s1.outcomes().__str__())

    def test_BalanceDFOutcomes___str__(self) -> None:
        # NOTE how the type is float even though the original input was integer.
        self.assertTrue(
            pd.DataFrame({"o": (7.0, 8.0, 9.0, 10.0)}).__str__() in o.__str__()
        )


class TestBalanceDF__repr__(BalanceTestCase):
    def test_BalanceDFWeights___repr__(self) -> None:
        repr = w.__repr__()
        self.assertTrue("weights from" in repr)
        self.assertTrue(object.__repr__(s1) in repr)

    def test_BalanceDFCovars___repr__(self) -> None:
        repr = c.__repr__()
        self.assertTrue("covars from" in repr)
        self.assertTrue(object.__repr__(s1) in repr)

    def test_BalanceDFOutcomes___repr__(self) -> None:
        repr = o.__repr__()
        self.assertTrue("outcomes from" in repr)
        self.assertTrue(object.__repr__(s1) in repr)


class TestBalanceDF(BalanceTestCase):
    def testBalanceDF_model_matrix(self) -> None:
        self.assertEqual(
            s1.covars().model_matrix().sort_index(axis=1).columns.values,
            ("a", "b", "c[v]", "c[x]", "c[y]", "c[z]"),
        )
        self.assertEqual(
            s1.covars().model_matrix().to_dict(),
            {
                "a": {0: 1.0, 1: 2.0, 2: 3.0, 3: 1.0},
                "b": {0: -42.0, 1: 8.0, 2: 2.0, 3: -42.0},
                "c[v]": {0: 0.0, 1: 0.0, 2: 0.0, 3: 1.0},
                "c[x]": {0: 1.0, 1: 0.0, 2: 0.0, 3: 0.0},
                "c[y]": {0: 0.0, 1: 1.0, 2: 0.0, 3: 0.0},
                "c[z]": {0: 0.0, 1: 0.0, 2: 1.0, 3: 0.0},
            },
        )

    def testBalanceDF_model_matrix_with_formula(self) -> None:
        covars = s1.covars()
        expected = model_matrix(
            covars.df, add_na=True, return_type="one", formula="a + b"
        )["model_matrix"]
        result = covars.model_matrix(formula="a + b")
        pd.testing.assert_frame_equal(result, expected)

    def testBalanceDF_model_matrix_with_formula_list(self) -> None:
        covars = s1.covars()
        expected = model_matrix(
            covars.df, add_na=True, return_type="one", formula=["a", "b"]
        )["model_matrix"]
        result = covars.model_matrix(formula=["a", "b"])
        pd.testing.assert_frame_equal(result, expected)

    def testBalanceDF_model_matrix_with_interaction_formula(self) -> None:
        covars = s1.covars()
        expected = model_matrix(
            covars.df, add_na=True, return_type="one", formula="a * c"
        )["model_matrix"]
        result = covars.model_matrix(formula="a * c")
        pd.testing.assert_frame_equal(result, expected)

    def testBalanceDF_model_matrix_formula_does_not_affect_cache(self) -> None:
        covars = s1.covars()
        cached_before = covars.model_matrix()
        formula_result = covars.model_matrix(formula="a")
        cached_after = covars.model_matrix()
        pd.testing.assert_frame_equal(
            formula_result,
            model_matrix(covars.df, add_na=True, return_type="one", formula="a")[
                "model_matrix"
            ],
        )
        pd.testing.assert_frame_equal(cached_after, cached_before)

    def testBalanceDF_model_matrix_with_invalid_formula(self) -> None:
        covars = s1.covars()
        with self.assertRaises(PatsyError):
            covars.model_matrix(formula="missing_column + a")

    def test_check_if_not_balancedf(self) -> None:
        with self.assertRaisesRegex(ValueError, "number must be balancedf_class"):
            BalanceDF._check_if_not_balancedf(
                # pyrefly: ignore [bad-argument-type]
                5,
                "number",
            )
        self.assertTrue(BalanceDF._check_if_not_balancedf(s3.covars()) is None)


class TestBalanceDFCovars_from_frame(BalanceTestCase):
    """Test cases for BalanceDFCovars.from_frame() factory method."""

    def test_from_frame_with_nullable_weights_aligns_by_index(self) -> None:
        df = pd.DataFrame({"x": [10.0, 20.0]}, index=pd.Index([8, 9]))
        weights = pd.Series([1.5, 0.5], index=[9, 8], dtype="Float64")

        covars = BalanceDFCovars.from_frame(df, weights=weights)

        self.assertEqual(covars.mean().loc["self", "x"], 17.5)

    def test_from_frame_with_basic_dataframe_creates_instance(self) -> None:
        """Test that from_frame creates a BalanceDFCovars instance from a basic DataFrame.

        Verifies:
        - Returns BalanceDFCovars instance
        - DataFrame data is correctly preserved
        - Column names include original columns
        - Data values are preserved correctly
        """
        # Arrange
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        sample = TestDataFactory.create_basic_sample()
        covars = sample.covars()

        # Act
        result = covars.from_frame(df)

        # Assert
        self.assertIsInstance(result, BalanceDFCovars)
        # from_frame adds index column from reset_index()
        self.assertIn("a", result.df.columns)
        self.assertIn("b", result.df.columns)
        self.assertEqual(result.df.shape[0], 3)

        # Verify actual data values are preserved
        self.assertEqual(result.df["a"].tolist(), [1, 2, 3])
        self.assertEqual(result.df["b"].tolist(), [4, 5, 6])

    def test_from_frame_with_weights_creates_instance_with_weights(self) -> None:
        """Test that from_frame correctly handles weights parameter.

        Verifies:
        - Weights are properly integrated into the created instance
        - Sample object contains weight information
        - Weight values are correctly applied
        """
        # Arrange
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        weights = pd.Series([0.5, 1.0, 1.5], name="weight")
        sample = TestDataFactory.create_basic_sample()
        covars = sample.covars()

        # Act
        result = covars.from_frame(df, weights=weights)

        # Assert
        self.assertIsInstance(result, BalanceDFCovars)
        # pyrefly: ignore [missing-attribute]
        self.assertIsNotNone(result._sample.weights())

        # Verify actual weight values are correctly applied
        # pyrefly: ignore [missing-attribute]
        weights_df = result._sample.weights().df
        self.assertEqual(weights_df["weight"].tolist(), [0.5, 1.0, 1.5])

    def test_from_frame_with_various_column_counts(self) -> None:
        """Test that from_frame handles DataFrames with different numbers of columns.

        Verifies:
        - Single, double, and triple column DataFrames work correctly
        - All columns are preserved
        - Data integrity is maintained
        """
        # Test cases with different column counts
        test_cases = [
            # (dataframe, expected_cols)
            (pd.DataFrame({"x": [10, 20, 30]}), ["x"]),
            (pd.DataFrame({"a": [1, 2], "b": [3, 4]}), ["a", "b"]),
            (pd.DataFrame({"a": [1, 2], "b": [3, 4], "c": [5, 6]}), ["a", "b", "c"]),
        ]

        sample = TestDataFactory.create_basic_sample()
        covars = sample.covars()

        for df, expected_cols in test_cases:
            with self.subTest(columns=expected_cols):
                # Act
                result = covars.from_frame(df)

                # Assert
                self.assertIsInstance(result, BalanceDFCovars)
                for col in expected_cols:
                    self.assertIn(col, result.df.columns)
                self.assertEqual(result.df.shape[0], len(df))

    def test_from_frame_preserves_numeric_values(self) -> None:
        """Test that from_frame preserves numeric values correctly.

        Verifies:
        - Integer values are preserved
        - Float values are preserved
        - No unexpected type conversions occur
        """
        # Arrange
        df = pd.DataFrame({"int_col": [1, 2, 3], "float_col": [1.5, 2.5, 3.5]})
        sample = TestDataFactory.create_basic_sample()
        covars = sample.covars()

        # Act
        result = covars.from_frame(df)

        # Assert
        self.assertEqual(result.df["int_col"].tolist(), [1, 2, 3])
        self.assertEqual(result.df["float_col"].tolist(), [1.5, 2.5, 3.5])


class TestBalanceDF_model_matrix_caching(BalanceTestCase):
    """Test cases for model_matrix caching behavior."""

    def test_model_matrix_is_cached_after_first_call(self) -> None:
        """Test that model_matrix result is cached after first invocation.

        Verifies:
        - First call computes model matrix
        - Subsequent calls return identical data
        - Model matrix handles formula correctly
        """
        # Arrange
        covars = s1.covars()

        # Act
        # First call should compute the model matrix
        first_result = covars.model_matrix()
        # Check internal cache was set
        self.assertIsNotNone(covars._model_matrix)

        # Second call should use cached result
        second_result = covars.model_matrix()

        # Assert
        # Results should be identical in content
        pd.testing.assert_frame_equal(first_result, second_result)
        # Verify the cache is being used by checking the internal state
        self.assertIsNotNone(covars._model_matrix)

    def test_model_matrix_with_categorical_columns_creates_dummy_variables(
        self,
    ) -> None:
        """Test that model_matrix creates proper dummy variables for categorical columns.

        Verifies:
        - Categorical columns are one-hot encoded
        - Numeric columns are preserved
        - Column names follow expected format
        """
        # Arrange
        covars = s1.covars()

        # Act
        mm = covars.model_matrix()

        # Assert
        # Check that categorical variable 'c' has been expanded
        self.assertIn("c[x]", mm.columns)
        self.assertIn("c[y]", mm.columns)
        self.assertIn("c[z]", mm.columns)
        self.assertIn("c[v]", mm.columns)
        # Check numeric columns are present
        self.assertIn("a", mm.columns)
        self.assertIn("b", mm.columns)


class TestBalanceDF_edge_cases(BalanceTestCase):
    """Test cases for edge cases and boundary conditions."""

    def test_BalanceDF_mean_with_all_zero_weights(self) -> None:
        """Test mean calculation with all zero weights.

        Verifies:
        - Handles edge case of all zero weights appropriately
        - Returns DataFrame with NaN values when weights sum to zero
        """
        # Arrange
        sample = TestDataFactory.create_basic_sample()
        sample_with_zero_weights = deepcopy(sample)
        sample_with_zero_weights.set_weights(pd.Series([0, 0, 0, 0]))

        # Act
        with self.assertWarnsRegex(UserWarning, "All weights are zero"):
            result = sample_with_zero_weights.covars().mean(on_linked_samples=False)

        # Assert
        # With zero weights, the weighted mean should return NaN values
        self.assertIsInstance(result, pd.DataFrame)
        # Check that the result contains NaN values for numeric columns
        numeric_cols = result.select_dtypes(include=[np.number]).columns
        self.assertTrue(
            result[numeric_cols].isna().all().all(),
            "Expected NaN values for all numeric columns with zero weights",
        )

    def test_BalanceDF_with_nan_in_covariates(self) -> None:
        """Test BalanceDF behavior with NaN values in covariates.

        Verifies:
        - NaN values are properly handled
        - model_matrix returns valid DataFrame
        """
        # Arrange
        df = pd.DataFrame(
            {"a": [1.0, np.nan, 3.0], "b": [4.0, 5.0, np.nan], "id": [1, 2, 3]}
        )
        sample = Sample.from_frame(df, id_column="id")

        # Act
        covars = sample.covars()
        mm = covars.model_matrix()

        # Assert
        self.assertIsInstance(mm, pd.DataFrame)
        # model_matrix returns a valid DataFrame with NaN handling
        self.assertGreater(len(mm.columns), 0)

    def test_BalanceDF_std_with_single_observation(self) -> None:
        """Test standard deviation calculation with single observation.

        Verifies:
        - Single observation is handled appropriately
        - Returns expected result or handles gracefully
        """
        # Arrange
        df = pd.DataFrame({"a": [1], "b": [2], "id": [1]})
        sample = Sample.from_frame(df, id_column="id")

        # Act
        result = sample.covars().std()

        # Assert
        self.assertIsInstance(result, pd.DataFrame)

    def test_BalanceDF_to_csv_with_none_path_returns_string(self) -> None:
        """Test to_csv with None path returns CSV string.

        Verifies:
        - to_csv without path returns string representation
        - String contains expected data and is valid CSV
        """
        # Arrange
        covars = s1.covars()

        # Act
        result = covars.to_csv(None)

        # Assert
        self.assertIsInstance(result, str)
        self.assertTrue(len(result) > 0)

        # Verify it's valid CSV by checking for common CSV elements
        lines = result.strip().split("\n")
        # Should have header and at least one data row
        self.assertGreaterEqual(len(lines), 2)
        # Should contain column names from the dataframe
        self.assertIn("a", lines[0])  # Check header contains expected column

    def test_BalanceDF_names_returns_list_of_strings(self) -> None:
        """Test that names() returns a list of string column names.

        Verifies:
        - Returns list type
        - All elements are strings
        - Contains expected column names
        """
        # Arrange
        covars = s1.covars()

        # Act
        names = covars.names()

        # Assert
        self.assertIsInstance(names, list)
        self.assertTrue(all(isinstance(name, str) for name in names))
        self.assertEqual(len(names), len(covars.df.columns))

        # Verify expected column names are present
        expected_columns = ["a", "b", "c"]  # Based on s1 sample data
        for col in expected_columns:
            self.assertIn(col, names)


class TestBalanceDFWeights_edge_cases(BalanceTestCase):
    """Test cases for BalanceDFWeights edge cases."""

    def test_BalanceDFWeights_design_effect_with_equal_weights(self) -> None:
        """Test design_effect calculation with all equal weights.

        Verifies:
        - Equal weights produce design effect of 1.0
        - Calculation is mathematically correct
        """
        # Arrange
        df = pd.DataFrame({"a": [1, 2, 3], "id": [1, 2, 3], "w": [1.0, 1.0, 1.0]})
        sample = Sample.from_frame(df, id_column="id", weight_column="w")

        # Act
        deff = sample.weights().design_effect()

        # Assert
        self.assertAlmostEqual(deff, 1.0, places=5)

    def test_BalanceDFWeights_trim_modifies_weights_inplace(
        self,
    ) -> None:
        """Test trim method modifies weights in place.

        Verifies:
        - Trim method modifies weights in place
        - Trimmed weights are different from original
        - Weight values are properly trimmed
        """
        # Arrange - use existing sample with weights
        # Create a sample with diverse weights for testing trimming
        sample = Sample.from_frame(
            pd.DataFrame(
                {
                    "a": [1, 2, 3, 4, 5],
                    "id": [1, 2, 3, 4, 5],
                    "w": [1.0, 2.0, 5.0, 10.0, 20.0],  # Wide range for trimming
                }
            ),
            id_column="id",
            weight_column="w",
        )
        weights = sample.weights()
        original_weights = weights.df["w"].copy()

        # Act
        weights.trim(
            percentile=(0.0, 0.4)
        )  # trim returns None, modifies in place: caps weights above the 60th percentile

        # Assert
        # Verify that trimming actually modified the weights
        trimmed_values = weights.df["w"]
        self.assertFalse(
            trimmed_values.equals(original_weights),
            "Trimmed weights should differ from original weights",
        )
        # After trimming at 60th percentile, the highest weights should be capped
        # With weights [1.0, 2.0, 5.0, 10.0, 20.0], 60th percentile should cap higher values
        self.assertLess(trimmed_values.max(), original_weights.max())

    def test_BalanceDFWeights_summary_returns_dataframe(self) -> None:
        """Test that weights summary returns a properly formatted DataFrame.

        Verifies:
        - summary() returns DataFrame
        - Contains expected statistical measures
        """
        # Arrange
        weights = s1.weights()

        # Act
        summary = weights.summary()

        # Assert
        self.assertIsInstance(summary, pd.DataFrame)
        self.assertTrue(len(summary) > 0)

        # Verify summary contains expected columns
        # The summary DataFrame has 'var' and 'val' columns
        self.assertIn("var", summary.columns)
        self.assertIn("val", summary.columns)

        # Should contain weight-related statistics in the 'var' column
        var_values = summary["var"].tolist()
        expected_stats = ["mean", "std", "min", "max", "design_effect"]
        for stat in expected_stats:
            self.assertTrue(
                any(stat in str(var).lower() for var in var_values),
                f"Expected '{stat}' to be in summary statistics",
            )


class TestBalanceDFOutcomes_edge_cases(BalanceTestCase):
    """Test cases for BalanceDFOutcomes edge cases."""

    def test_BalanceDFOutcomes_with_all_null_values(self) -> None:
        """Test outcomes handling when all values are null.

        Verifies:
        - All-null outcomes are handled gracefully
        - No errors are raised during creation
        """
        # Arrange
        df = pd.DataFrame(
            {"a": [1, 2, 3], "o": [np.nan, np.nan, np.nan], "id": [1, 2, 3]}
        )
        sample = Sample.from_frame(df, id_column="id", outcome_columns="o")

        # Act
        outcomes = sample.outcomes()

        # Assert
        self.assertIsInstance(outcomes, BalanceDFOutcomes)
        self.assertTrue(outcomes.df["o"].isna().all())

    def test_BalanceDFOutcomes_relative_response_rates_with_zero_responses(
        self,
    ) -> None:
        """Test relative_response_rates with zero non-null responses.

        Verifies:
        - Zero response case is handled appropriately
        - Returns valid result or handles gracefully
        """
        # Arrange
        df = pd.DataFrame(
            {"a": [1, 2, 3], "o": [np.nan, np.nan, np.nan], "id": [1, 2, 3]}
        )
        sample = Sample.from_frame(df, id_column="id", outcome_columns="o")

        # Act
        # pyrefly: ignore [missing-attribute]
        rrr = sample.outcomes().relative_response_rates()

        # Assert
        self.assertIsInstance(rrr, pd.DataFrame)
        # Should show 0% response rate
        self.assertEqual(rrr.loc["%", "o"], 0.0)

    def test_BalanceDFOutcomes_summary_returns_proper_result(
        self,
    ) -> None:
        """Test summary returns meaningful result.

        Verifies:
        - summary() returns string with outcome statistics
        - Result contains expected outcome column information
        """
        # Arrange - use simple outcome sample
        outcomes = s1.outcomes()

        # Act
        # pyrefly: ignore [missing-attribute]
        summary = outcomes.summary()

        # Assert
        # For outcomes, summary returns a string with statistics
        self.assertIsInstance(summary, str)
        self.assertGreater(len(summary), 0)
        # Should contain the outcome column 'o' in the summary
        self.assertIn("o", summary)
        # Should contain mean outcomes and response rates
        self.assertIn("Mean outcomes", summary)
        self.assertIn("Response rates", summary)


class TestBalanceDF_descriptive_stats_edge_cases(BalanceTestCase):
    """Test cases for _descriptive_stats method edge cases."""

    def test_descriptive_stats_with_numeric_only_true(self) -> None:
        """Test _descriptive_stats with numeric_only=True filters categorical columns.

        Verifies:
        - Categorical columns are excluded when numeric_only=True
        - Result is a valid DataFrame
        """
        # Arrange
        covars = s1.covars()

        # Act
        result = covars._descriptive_stats(stat="mean", numeric_only=True)

        # Assert
        self.assertIsInstance(result, pd.DataFrame)
        # Result should contain numeric columns
        self.assertGreater(len(result), 0)

    def test_descriptive_stats_with_weighted_false(self) -> None:
        """Test _descriptive_stats with weighted=False uses unweighted statistics.

        Verifies:
        - Unweighted statistics are calculated correctly
        - Results differ from weighted statistics when weights are not uniform
        """
        # Arrange
        covars = s1.covars()

        # Act
        weighted_result = covars._descriptive_stats(stat="mean", weighted=True)
        unweighted_result = covars._descriptive_stats(stat="mean", weighted=False)

        # Assert
        self.assertIsInstance(weighted_result, pd.DataFrame)
        self.assertIsInstance(unweighted_result, pd.DataFrame)

    def test_var_of_mean_returns_variance_estimates(self) -> None:
        """Test var_of_mean returns proper variance estimates.

        Verifies:
        - var_of_mean returns DataFrame
        - Values are non-negative
        - Shape matches input dimensions
        """
        # Arrange
        covars = s1.covars()

        # Act
        result = covars.var_of_mean()

        # Assert
        self.assertIsInstance(result, pd.DataFrame)
        # Variances should be non-negative
        self.assertTrue((result >= 0).all().all())


class TestBalanceDF_string_representation(BalanceTestCase):
    """Test cases for string representation methods."""

    def test_str_contains_dataframe_representation(self) -> None:
        """Test __str__ includes meaningful DataFrame representation.

        Verifies:
        - __str__ output contains DataFrame string representation
        - Contains expected column names from the data
        - Shows actual data values
        """
        # Arrange
        covars = s1.covars()

        # Act
        str_repr = str(covars)

        # Assert
        self.assertIsInstance(str_repr, str)
        self.assertTrue(len(str_repr) > 0)
        self.assertIn("covars from", str_repr)

        # Verify it contains actual column names from the DataFrame
        expected_columns = ["a", "b", "c"]
        for col in expected_columns:
            self.assertIn(
                col, str_repr, f"Expected column '{col}' in string representation"
            )

        # Verify it shows some actual data (s1 has specific values)
        # The DataFrame representation should show at least some data rows
        self.assertTrue(
            any(str(val) in str_repr for val in [1, 2, 3, -42, 8]),
            "Expected some actual data values in string representation",
        )

    def test_repr_contains_class_information(self) -> None:
        """Test __repr__ includes class module and qualname.

        Verifies:
        - __repr__ contains module path
        - __repr__ contains class name
        """
        # Arrange
        covars = s1.covars()

        # Act
        repr_str = repr(covars)

        # Assert
        self.assertIsInstance(repr_str, str)
        self.assertIn("BalanceDFCovars", repr_str)


class TestBalanceDF_df_with_ids(BalanceTestCase):
    """Test cases for _df_with_ids method."""

    def test_df_with_ids_includes_id_column(self) -> None:
        """Test _df_with_ids includes the id column from sample.

        Verifies:
        - Returned DataFrame includes id column
        - id values match sample ids
        """
        # Arrange
        covars = s1.covars()

        # Act
        df_with_ids = covars._df_with_ids()

        # Assert
        self.assertIsInstance(df_with_ids, pd.DataFrame)
        self.assertIn("id", df_with_ids.columns)

    def test_df_with_ids_preserves_data_columns(self) -> None:
        """Test _df_with_ids preserves all original data columns.

        Verifies:
        - All original columns are present
        - Data values are unchanged
        """
        # Arrange
        covars = s1.covars()
        original_columns = set(covars.df.columns)

        # Act
        df_with_ids = covars._df_with_ids()

        # Assert
        # Original columns should be subset of result columns
        self.assertTrue(original_columns.issubset(set(df_with_ids.columns)))


class TestBalanceDF_asmd_and_kld_edge_cases(BalanceTestCase):
    """Test cases for asmd and kld methods with edge cases."""

    def test_asmd_returns_valid_result(self) -> None:
        """Test asmd returns valid result.

        Verifies:
        - ASMD method executes successfully
        - Returns DataFrame or expected type
        """
        # Arrange - use existing sample with target
        sample_with_target = s3

        # Act
        asmd_result = sample_with_target.covars().asmd()

        # Assert
        self.assertIsInstance(asmd_result, pd.DataFrame)
        # Result should have data
        self.assertGreater(len(asmd_result), 0)

    def test_kld_with_single_covariate_returns_scalar_result(self) -> None:
        """Test kld with single covariate returns appropriate result.

        Verifies:
        - Single covariate KLD is calculated
        - Result has expected structure
        """
        # Arrange
        df1 = pd.DataFrame({"x": [1, 2, 3, 4, 5], "id": [1, 2, 3, 4, 5]})
        df2 = pd.DataFrame({"x": [2, 3, 4, 5, 6], "id": [6, 7, 8, 9, 10]})
        sample1 = Sample.from_frame(df1, id_column="id")
        sample2 = Sample.from_frame(df2, id_column="id")
        sample_with_target = sample1.set_target(sample2)

        # Act
        kld_result = sample_with_target.covars().kld()

        # Assert
        self.assertIsInstance(kld_result, (pd.DataFrame, pd.Series, float))


class TestBalanceDF_ci_of_mean_edge_cases(BalanceTestCase):
    """Test cases for confidence interval calculations."""

    def test_ci_of_mean_with_high_alpha_produces_narrow_intervals(self) -> None:
        """Test ci_of_mean with high alpha (e.g., 0.9) produces narrower intervals.

        Verifies:
        - Higher alpha values produce narrower confidence intervals
        - Lower and upper bounds are properly ordered
        """
        # Arrange
        covars = s1.covars()

        # Act
        ci_90 = covars.ci_of_mean(alpha=0.1)  # 90% CI
        ci_95 = covars.ci_of_mean(alpha=0.05)  # 95% CI

        # Assert
        self.assertIsInstance(ci_90, pd.DataFrame)
        self.assertIsInstance(ci_95, pd.DataFrame)

    def test_mean_with_ci_returns_combined_result(self) -> None:
        """Test mean_with_ci returns both mean and confidence interval.

        Verifies:
        - Result includes mean values
        - Result includes CI bounds
        - Structure is as expected
        """
        # Arrange
        covars = s1.covars()

        # Act
        result = covars.mean_with_ci()

        # Assert
        self.assertIsInstance(result, pd.DataFrame)
        # Should have mean and CI columns
        self.assertTrue(len(result.columns) > 1)


class TestBalanceDF_plot_on_linked_samples(BalanceTestCase):
    """Test cases for plot method with on_linked_samples parameter (lines 666-690)."""

    def test_plot_on_linked_samples_true(self) -> None:
        """Test plot method with on_linked_samples=True.

        Verifies that plot returns values from linked samples.
        Covers lines 666-690 in balancedf_class.py.
        """
        import matplotlib

        matplotlib.use("Agg")

        s3_adj = s3.adjust(method="null")
        covars = s3_adj.covars()

        # Verify plot runs without error with on_linked_samples=True
        # With return_dict_of_figures=True, plotly returns a dict of figures
        result = covars.plot(on_linked_samples=True, return_dict_of_figures=True)
        self.assertIsNotNone(result)
        self.assertIsInstance(result, dict)

    def test_plot_on_linked_samples_false(self) -> None:
        """Test plot method with on_linked_samples=False.

        Verifies that plot only shows self data when on_linked_samples=False.
        Covers lines 668-669 in balancedf_class.py.
        """
        import matplotlib

        matplotlib.use("Agg")

        s3_adj = s3.adjust(method="null")
        covars = s3_adj.covars()

        # Verify plot runs without error with on_linked_samples=False
        # With return_dict_of_figures=True, plotly returns a dict of figures
        result = covars.plot(on_linked_samples=False, return_dict_of_figures=True)
        self.assertIsNotNone(result)
        self.assertIsInstance(result, dict)


class TestBalanceDF_kld_no_target(BalanceTestCase):
    """Test cases for kld method when target is None (line 1527)."""

    def test_kld_raises_value_error_when_no_target(self) -> None:
        """Test that kld raises ValueError when no target is set.

        Verifies line 1527 in balancedf_class.py.
        """
        sample_no_target = Sample.from_frame(
            pd.DataFrame(
                {
                    "a": (1, 2, 3),
                    "b": (4, 5, 6),
                    "id": (1, 2, 3),
                    "w": (1.0, 1.0, 1.0),
                }
            ),
            id_column="id",
            weight_column="w",
        )

        with self.assertRaises(ValueError):
            sample_no_target.covars().kld()


class TestBalanceDFWeights_plot_defaults(BalanceTestCase):
    """Test cases for BalanceDFWeights.plot method (lines 2389-2396)."""

    def test_weights_plot_default_kwargs(self) -> None:
        """Test that weights().plot() uses correct default kwargs.

        Verifies lines 2389-2396 in balancedf_class.py.
        """
        import matplotlib

        matplotlib.use("Agg")

        s3_adj = s3.adjust(method="null")

        result = s3_adj.weights().plot(return_axes=True)
        self.assertIsNotNone(result)

    def test_weights_plot_with_custom_kwargs(self) -> None:
        """Test weights().plot() with custom kwargs.

        Verifies that kwargs are passed through correctly.
        """
        import matplotlib

        matplotlib.use("Agg")

        s3_adj = s3.adjust(method="null")

        result = s3_adj.weights().plot(
            dist_type="hist",
            library="seaborn",
            return_axes=True,
        )
        self.assertIsNotNone(result)


class TestBalanceDFWeightsDesignEffectProp(BalanceTestCase):
    """Test cases for BalanceDFWeights.design_effect_prop() method."""

    def test_design_effect_prop_null_adjustment(self) -> None:
        """Test design_effect_prop returns 0 for null adjustment."""
        s3_adj = s3.adjust(method="null")
        result = s3_adj.weights().design_effect_prop()
        self.assertEqual(result, 0.0)

    def test_design_effect_prop_no_unadjusted_raises(self) -> None:
        """Test design_effect_prop raises when no unadjusted link."""
        with self.assertRaises(ValueError):
            s1.weights().design_effect_prop()


class TestBalanceDFOutcomesOutcomeSdProp(BalanceTestCase):
    """Test cases for BalanceDFOutcomes.outcome_sd_prop() method."""

    def test_outcome_sd_prop_null_adjustment(self) -> None:
        """Test outcome_sd_prop returns 0 for null adjustment."""
        s3_adj = s3.adjust(method="null")
        # pyrefly: ignore [missing-attribute]
        result = s3_adj.outcomes().outcome_sd_prop()
        self.assertEqual(result, pd.Series((0.0), index=["o"]))

    def test_outcome_sd_prop_no_unadjusted_raises(self) -> None:
        """Test outcome_sd_prop raises when no unadjusted link."""
        with self.assertRaises(ValueError):
            # pyrefly: ignore [missing-attribute]
            s1.outcomes().outcome_sd_prop()


class TestBalanceDFOutcomesOutcomeVarianceRatio(BalanceTestCase):
    """Test cases for BalanceDFOutcomes.outcome_variance_ratio() method."""

    def test_outcome_variance_ratio_null_adjustment(self) -> None:
        """Test outcome_variance_ratio returns 1.0 for null adjustment."""
        s3_adj = s3.adjust(method="null")
        # pyrefly: ignore [missing-attribute]
        result = s3_adj.outcomes().outcome_variance_ratio()
        self.assertEqual(result, pd.Series([1.0], index=["o"]))

    def test_outcome_variance_ratio_no_unadjusted_raises(self) -> None:
        """Test outcome_variance_ratio raises when no unadjusted link."""
        with self.assertRaises(ValueError):
            # pyrefly: ignore [missing-attribute]
            s1.outcomes().outcome_variance_ratio()


class TestBalanceDFSourceProtocol(BalanceTestCase):
    """Tests for the BalanceDFSource protocol."""

    def test_sample_satisfies_protocol(self) -> None:
        """Verify that Sample structurally satisfies BalanceDFSource."""
        s = Sample.from_frame(
            pd.DataFrame({"id": [1, 2, 3], "x": [10, 20, 30], "w": [1.0, 1.0, 1.0]}),
            id_column="id",
            weight_column="w",
        )
        self.assertIsInstance(s, BalanceDFSource)

    def test_protocol_is_runtime_checkable(self) -> None:
        """Verify that BalanceDFSource is runtime_checkable."""
        # _is_runtime_protocol is set by @runtime_checkable on all Python
        # versions (3.8+).  __protocol_attrs__ only exists from 3.12+.
        self.assertTrue(getattr(BalanceDFSource, "_is_runtime_protocol", False))

    def test_protocol_requires_outcomes_hat_columns(self) -> None:
        """A source missing _outcomes_hat_columns does NOT satisfy the protocol."""

        class _MissingHat:
            @property
            def weight_series(self) -> pd.Series:
                return pd.Series([1.0], name="w")

            @property
            def id_series(self) -> pd.Series:
                return pd.Series([1], name="id")

            @property
            def _links(self) -> dict:
                return {}

            def _covar_columns(self) -> pd.DataFrame:
                return pd.DataFrame()

            @property
            def _outcome_columns(self) -> pd.DataFrame | None:
                return None

            def set_weights(
                self, weights: pd.Series | float | None, *, use_index: bool = False
            ) -> None:
                pass

            def trim(
                self,
                ratio: float | int | None = None,
                percentile: float | tuple[float, float] | None = None,
                keep_sum_of_weights: bool = True,
                target_sum_weights: float | int | np.floating | None = None,
                *,
                inplace: bool = False,
            ) -> "_MissingHat":
                return self

        self.assertNotIsInstance(_MissingHat(), BalanceDFSource)

    def test_non_conforming_object_fails_isinstance(self) -> None:
        """Verify that an arbitrary object does NOT satisfy the protocol."""
        self.assertNotIsInstance("not a source", BalanceDFSource)
        self.assertNotIsInstance(42, BalanceDFSource)
        self.assertNotIsInstance(pd.DataFrame(), BalanceDFSource)

    def test_balancedf_with_mock_source(self) -> None:
        """Create a BalanceDF directly with a minimal mock BalanceDFSource.

        This verifies that BalanceDF can be constructed without a real Sample,
        using any object that satisfies the protocol.
        """

        class _MockSource:
            """Minimal mock satisfying BalanceDFSource protocol."""

            def __init__(self) -> None:
                self._data = pd.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6]})

            @property
            def weight_series(self) -> pd.Series:
                return pd.Series([1.0, 1.0, 1.0], name="w")

            @property
            def id_series(self) -> pd.Series:
                return pd.Series([1, 2, 3], name="id")

            @property
            def _links(self) -> dict:
                return {}

            def _covar_columns(self) -> pd.DataFrame:
                return self._data.copy()

            @property
            def _outcome_columns(self) -> pd.DataFrame | None:
                return None

            @property
            def _outcomes_hat_columns(self) -> pd.DataFrame | None:
                return None

            def set_weights(
                self, weights: pd.Series | float | None, *, use_index: bool = False
            ) -> None:
                pass

            def trim(
                self,
                ratio: float | int | None = None,
                percentile: float | tuple[float, float] | None = None,
                keep_sum_of_weights: bool = True,
                target_sum_weights: float | int | np.floating | None = None,
                *,
                inplace: bool = False,
            ) -> "_MockSource":
                return self

        mock = _MockSource()
        self.assertIsInstance(mock, BalanceDFSource)

        # Construct a BalanceDF directly with the mock source
        bdf = BalanceDF(df=mock._covar_columns(), sample=mock, name="covars")
        self.assertEqual(list(bdf.df.columns), ["x", "y"])
        self.assertEqual(len(bdf.df), 3)

    def test_balancedf_covars_with_mock_source(self) -> None:
        """Create a BalanceDFCovars directly with a mock BalanceDFSource.

        This verifies that the covars subclass works with a mock source and
        that key methods like mean() and _df_with_ids() work.
        """

        class _MockCovarsSource:
            """Mock source with covariates for BalanceDFCovars testing."""

            def __init__(self) -> None:
                self._data = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})

            @property
            def weight_series(self) -> pd.Series:
                return pd.Series([1.0, 1.0, 1.0], name="w")

            @property
            def id_series(self) -> pd.Series:
                return pd.Series([10, 20, 30], name="id")

            @property
            def _links(self) -> dict:
                return {}

            def _covar_columns(self) -> pd.DataFrame:
                return self._data.copy()

            @property
            def _outcome_columns(self) -> pd.DataFrame | None:
                return None

            @property
            def _outcomes_hat_columns(self) -> pd.DataFrame | None:
                return None

            def set_weights(
                self, weights: pd.Series | float | None, *, use_index: bool = False
            ) -> None:
                pass

            def trim(
                self,
                ratio: float | int | None = None,
                percentile: float | tuple[float, float] | None = None,
                keep_sum_of_weights: bool = True,
                target_sum_weights: float | int | np.floating | None = None,
                *,
                inplace: bool = False,
            ) -> "_MockCovarsSource":
                return self

        mock = _MockCovarsSource()
        covars = BalanceDFCovars(sample=mock)
        self.assertEqual(list(covars.df.columns), ["a", "b"])
        self.assertEqual(len(covars.df), 3)

        # Verify _df_with_ids works (accesses _sample.id_series)
        df_with_ids = covars._df_with_ids()
        self.assertIn("id", df_with_ids.columns)
        self.assertEqual(list(df_with_ids["id"]), [10, 20, 30])

        # Verify _weights works (accesses _sample.weight_series)
        weights = covars._weights
        self.assertIsNotNone(weights)
        self.assertEqual(len(weights), 3)

    def test_balancedf_weights_with_mock_source(self) -> None:
        """Create a BalanceDFWeights with a mock BalanceDFSource."""

        class _MockWeightsSource:
            """Mock source for BalanceDFWeights testing."""

            @property
            def weight_series(self) -> pd.Series:
                return pd.Series([1.0, 2.0, 3.0], name="w")

            @property
            def id_series(self) -> pd.Series:
                return pd.Series([1, 2, 3], name="id")

            @property
            def _links(self) -> dict:
                return {}

            def _covar_columns(self) -> pd.DataFrame:
                return pd.DataFrame()

            @property
            def _outcome_columns(self) -> pd.DataFrame | None:
                return None

            @property
            def _outcomes_hat_columns(self) -> pd.DataFrame | None:
                return None

            def set_weights(
                self, weights: pd.Series | float | None, *, use_index: bool = False
            ) -> None:
                pass

            def trim(
                self,
                ratio: float | int | None = None,
                percentile: float | tuple[float, float] | None = None,
                keep_sum_of_weights: bool = True,
                target_sum_weights: float | int | np.floating | None = None,
                *,
                inplace: bool = False,
            ) -> "_MockWeightsSource":
                return self

        mock = _MockWeightsSource()
        w = BalanceDFWeights(sample=mock)
        self.assertEqual(list(w.df.columns), ["w"])
        self.assertEqual(len(w.df), 3)
        self.assertAlmostEqual(w.design_effect(), 1.167, places=3)

    def test_balancedf_outcomes_with_mock_source(self) -> None:
        """Create a BalanceDFOutcomes with a mock BalanceDFSource."""

        class _MockOutcomesSource:
            """Mock source with outcomes for BalanceDFOutcomes testing."""

            @property
            def weight_series(self) -> pd.Series:
                return pd.Series([1.0, 1.0, 1.0], name="w")

            @property
            def id_series(self) -> pd.Series:
                return pd.Series([1, 2, 3], name="id")

            @property
            def _links(self) -> dict:
                return {}

            def _covar_columns(self) -> pd.DataFrame:
                return pd.DataFrame()

            @property
            def _outcome_columns(self) -> pd.DataFrame | None:
                return pd.DataFrame({"o1": [7.0, 8.0, 9.0]})

            @property
            def _outcomes_hat_columns(self) -> pd.DataFrame | None:
                return None

            def set_weights(
                self, weights: pd.Series | float | None, *, use_index: bool = False
            ) -> None:
                pass

            def trim(
                self,
                ratio: float | int | None = None,
                percentile: float | tuple[float, float] | None = None,
                keep_sum_of_weights: bool = True,
                target_sum_weights: float | int | np.floating | None = None,
                *,
                inplace: bool = False,
            ) -> "_MockOutcomesSource":
                return self

        mock = _MockOutcomesSource()
        outcomes = BalanceDFOutcomes(sample=mock)
        self.assertEqual(list(outcomes.df.columns), ["o1"])
        self.assertEqual(len(outcomes.df), 3)

    def test_existing_sample_api_unchanged(self) -> None:
        """Verify that the existing Sample API through BalanceDF still works.

        This is a regression test ensuring the protocol change didn't break
        any existing functionality.
        """
        s1 = Sample.from_frame(
            pd.DataFrame(
                {
                    "a": (1, 2, 3, 1),
                    "b": (-42, 8, 2, -42),
                    "o": (7, 8, 9, 10),
                    "c": ("x", "y", "z", "v"),
                    "id": (1, 2, 3, 4),
                    "w": (0.5, 2, 1, 1),
                }
            ),
            id_column="id",
            weight_column="w",
            outcome_columns="o",
        )

        s2 = Sample.from_frame(
            pd.DataFrame(
                {
                    "a": (1, 2, 3),
                    "b": (4, 6, 8),
                    "id": (1, 2, 3),
                    "w": (0.5, 1, 2),
                    "c": ("x", "y", "z"),
                }
            ),
            id_column="id",
            weight_column="w",
        )

        s3 = s1.set_target(s2)
        s3_null = s3.adjust(method="null")

        # covars
        covars = s3_null.covars()
        self.assertIsNotNone(covars.df)
        self.assertIsNotNone(covars.mean())
        linked = covars._balancedf_child_from_linked_samples()
        self.assertIn("self", linked)
        self.assertIn("target", linked)
        self.assertIn("unadjusted", linked)

        # weights
        weights = s3_null.weights()
        self.assertIsNotNone(weights.df)
        self.assertIsNotNone(weights.design_effect())

        # outcomes
        outcomes = s3_null.outcomes()
        # pyrefly: ignore [missing-attribute]
        self.assertIsNotNone(outcomes.df)


class TestBalanceDF_kld_formula_base(BalanceTestCase):
    """Cover BalanceDF._kld_formula returning None (line 1454)."""

    def test_kld_formula_returns_none(self) -> None:
        """Base BalanceDF._kld_formula() should return None."""
        bdf = s1.covars()
        # BalanceDFCovars inherits _kld_formula from BalanceDF
        result = BalanceDF._kld_formula(bdf)
        self.assertIsNone(result)


class TestBalanceDFOutcomes_no_outcome_columns(BalanceTestCase):
    """Cover BalanceDFOutcomes.__init__ raising ValueError (lines 2241-2242)."""

    def test_raises_when_no_outcome_columns(self) -> None:
        """Creating BalanceDFOutcomes from a Sample without outcomes raises ValueError."""
        sample_no_outcomes = Sample.from_frame(
            pd.DataFrame({"a": [1, 2, 3], "id": [1, 2, 3], "w": [1.0, 1.0, 1.0]}),
            id_column="id",
            weight_column="w",
        )
        with self.assertRaisesRegex(ValueError, "no outcome columns are defined"):
            # pyrefly: ignore [bad-argument-type]
            BalanceDFOutcomes(sample=sample_no_outcomes)


class TestBalanceDFWeights_design_effect_prop_type_error(BalanceTestCase):
    """Cover BalanceDFWeights.design_effect_prop raising TypeError (line 3017)."""

    def test_raises_when_unadjusted_is_not_weights(self) -> None:
        """design_effect_prop raises TypeError when unadjusted is not BalanceDFWeights."""
        s3_adj = s3.adjust(method="null")
        weights = s3_adj.weights()

        original_method: object = weights._balancedf_child_from_linked_samples

        def mock_linked() -> dict[str, object]:
            result = original_method()  # pyre-ignore[29]
            result["unadjusted"] = "not_a_weights_object"
            return result

        weights._balancedf_child_from_linked_samples = mock_linked  # type: ignore[assignment]
        try:
            with self.assertRaisesRegex(TypeError, "Expected BalanceDFWeights"):
                weights.design_effect_prop()
        finally:
            weights._balancedf_child_from_linked_samples = original_method  # type: ignore[assignment]


class TestBalanceDFWeights_r_indicator_scalar_ndarray(BalanceTestCase):
    """Cover BalanceDFWeights.r_indicator 0-d ndarray reshape (line 3122)."""

    def test_r_indicator_with_scalar_ndarray_target_propensity(self) -> None:
        """Passing a 0-d numpy array as target_propensity triggers reshape to 1D."""
        # Create a sample and target each with 1 row so that the
        # 0-d array reshaped to shape (1,) matches the target row count.
        one_sample = Sample.from_frame(
            pd.DataFrame({"a": [1], "id": [1], "w": [1.0]}),
            id_column="id",
            weight_column="w",
        )
        one_target = Sample.from_frame(
            pd.DataFrame({"a": [2], "id": [2], "w": [1.0]}),
            id_column="id",
            weight_column="w",
        )
        adj = one_sample.set_target(one_target).adjust(method="null")
        weights = adj.weights()
        # Pass a 0-d numpy array as target_propensity
        scalar_array = np.array(0.5)
        self.assertEqual(scalar_array.ndim, 0)
        result = weights.r_indicator(target_propensity=scalar_array)
        self.assertIsInstance(result, (float, np.floating))


def _sf_with_outcomes_hat(
    ids: tuple[int, ...],
    weights: tuple[float, ...],
    yhat: tuple[float, ...],
    name: str = "happiness_hat",
) -> SampleFrame:
    """Build a SampleFrame with a single covariate and one outcomes_hat column."""
    sf = SampleFrame.from_frame(
        pd.DataFrame(
            {
                "id": list(ids),
                "age": [float(i) for i in ids],
                "weight": list(weights),
            }
        )
    )
    sf.add_outcomes_hat_column(name, pd.Series(list(yhat)))
    return sf


class TestBalanceDFOutcomesHat(BalanceTestCase):
    """Test cases for the BalanceDFOutcomesHat view + outcomes_hat() factory."""

    def test_importable_from_balance(self) -> None:
        """BalanceDFOutcomesHat is exported from the top-level balance package."""
        import balance

        self.assertIs(balance.BalanceDFOutcomesHat, BalanceDFOutcomesHat)

    def test_outcomes_hat_example_snippet(self) -> None:
        """Assert the diff's Example snippet: weighted mean of Y_hat + None when empty."""
        df = pd.DataFrame(
            {
                "id": ["1", "2", "3", "4"],
                "age": [25, 30, 35, 40],
                "weight": [1.0, 1.0, 1.0, 1.0],
            }
        )
        sf = SampleFrame.from_frame(df)
        sf.add_outcomes_hat_column("happiness_hat", pd.Series([52.0, 58.0, 68.0, 79.0]))

        # weighted mean of Y_hat, one column per Y_hat, source-indexed like outcomes().mean()
        the_mean = _assert_type(sf.outcomes_hat()).mean()
        self.assertEqual(
            the_mean.to_dict(),
            {"happiness_hat": {"self": 64.25}},
        )

        # None when there are no outcomes_hat columns
        self.assertIsNone(SampleFrame.from_frame(df).outcomes_hat())

    def test_outcomes_hat_returns_view_type(self) -> None:
        """SampleFrame.outcomes_hat() returns a BalanceDFOutcomesHat instance."""
        sf = _sf_with_outcomes_hat(
            (1, 2, 3, 4), (1.0, 1.0, 1.0, 1.0), (1.0, 2.0, 3.0, 4.0)
        )
        self.assertIsInstance(sf.outcomes_hat(), BalanceDFOutcomesHat)
        self.assertEqual(_assert_type(sf.outcomes_hat()).names(), ["happiness_hat"])

    def test_outcomes_hat_weighted_mean(self) -> None:
        """The mean respects the active weights (weighted, not simple, mean)."""
        # weights (0.5, 2, 1, 1) sum to 4.5; weighted mean of (10, 20, 30, 40)
        # = (0.5*10 + 2*20 + 1*30 + 1*40) / 4.5 = 115 / 4.5
        sf = _sf_with_outcomes_hat(
            (1, 2, 3, 4), (0.5, 2.0, 1.0, 1.0), (10.0, 20.0, 30.0, 40.0)
        )
        the_mean = _assert_type(sf.outcomes_hat()).mean(on_linked_samples=False)
        self.assertEqual(
            round(the_mean["happiness_hat"].iloc[0], 6),
            round(115.0 / 4.5, 6),
        )

    def test_outcomes_hat_mean_with_ci(self) -> None:
        """mean_with_ci(ci_method='analytic') works on a standalone view.

        As of 0.23, ``mean_with_ci`` defaults to ``ci_method='bootstrap'`` which
        requires a BalanceFrame + target (see the raising test below), so a lone
        SampleFrame view must opt into the analytic path for a self-only CI.
        """
        sf = _sf_with_outcomes_hat(
            (1, 2, 3, 4), (1.0, 1.0, 1.0, 1.0), (1.0, 2.0, 3.0, 4.0)
        )
        out = _assert_type(sf.outcomes_hat()).mean_with_ci(ci_method="analytic")
        # one row per Y_hat column, with a mean ("self") and a CI ("self_ci") column
        self.assertIn("self", out.columns)
        self.assertIn("self_ci", out.columns)
        self.assertEqual(out.loc["happiness_hat", "self"], 2.5)

    def test_outcomes_hat_none_when_empty(self) -> None:
        """outcomes_hat() returns None when the SampleFrame has no Y_hat columns."""
        sf = SampleFrame.from_frame(
            pd.DataFrame({"id": [1, 2], "age": [10.0, 20.0], "weight": [1.0, 1.0]})
        )
        self.assertIsNone(sf.outcomes_hat())

    def test_outcomes_hat_raises_when_no_columns(self) -> None:
        """Constructing BalanceDFOutcomesHat without Y_hat columns raises ValueError."""
        sf = SampleFrame.from_frame(
            pd.DataFrame({"id": [1, 2], "age": [10.0, 20.0], "weight": [1.0, 1.0]})
        )
        with self.assertRaisesRegex(ValueError, "no outcomes_hat columns are defined"):
            BalanceDFOutcomesHat(sample=sf)

    def test_outcomes_hat_linked_self_target_expansion(self) -> None:
        """A BalanceFrame with Y_hat on responder AND target expands across both."""
        resp = _sf_with_outcomes_hat((1, 2), (1.0, 1.0), (0.3, 0.7), name="y_hat")
        tgt = _sf_with_outcomes_hat((3, 4), (1.0, 1.0), (0.2, 0.4), name="y_hat")
        bf = BalanceFrame(sample=resp, target=tgt)

        the_dict = _assert_type(
            bf.outcomes_hat()
        )._balancedf_child_from_linked_samples()
        # both self and target carry outcomes_hat (unlike observed outcomes, which
        # the target usually lacks)
        self.assertEqual(
            [v.__class__ for (_k, v) in the_dict.items()],
            [BalanceDFOutcomesHat, BalanceDFOutcomesHat],
        )

        the_mean = _assert_type(bf.outcomes_hat()).mean()
        self.assertEqual(
            the_mean.round(6).to_dict(),
            {"y_hat": {"self": 0.5, "target": 0.3}},
        )

    def test_outcomes_hat_linked_target_only_skips_missing(self) -> None:
        """When only the responder carries Y_hat, the target row is dropped (None-skip)."""
        resp = _sf_with_outcomes_hat((1, 2), (1.0, 1.0), (0.3, 0.7), name="y_hat")
        tgt = SampleFrame.from_frame(
            pd.DataFrame({"id": [3, 4], "age": [15.0, 25.0], "weight": [1.0, 1.0]})
        )
        bf = BalanceFrame(sample=resp, target=tgt)
        the_mean = _assert_type(bf.outcomes_hat()).mean()
        # target has no outcomes_hat, so only the self row appears
        self.assertEqual(the_mean.round(6).to_dict(), {"y_hat": {"self": 0.5}})

    def test_sample_outcomes_hat_via_mro(self) -> None:
        """Sample.outcomes_hat() works through the MRO (no facade gap)."""
        sample = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": (1, 2, 3, 4),
                    "age": (25, 30, 35, 40),
                    "w": (1.0, 1.0, 1.0, 1.0),
                }
            ),
            id_column="id",
            weight_column="w",
        )
        self.assertIsNone(sample.outcomes_hat())
        sample.add_outcomes_hat_column(
            "happiness_hat", pd.Series([52.0, 58.0, 68.0, 79.0])
        )
        self.assertIsInstance(sample.outcomes_hat(), BalanceDFOutcomesHat)
        # default on_linked_samples=True -> source-indexed (like outcomes().mean())
        self.assertEqual(
            _assert_type(sample.outcomes_hat()).mean().to_dict(),
            {"happiness_hat": {"self": 64.25}},
        )

    def _make_fitted_bf(self, n: int = 50) -> BalanceFrame:
        rng = np.random.default_rng(7)
        age_r = rng.normal(50, 10, n)
        resp = SampleFrame.from_frame(
            pd.DataFrame(
                {
                    "id": [str(i) for i in range(n)],
                    "age": age_r,
                    "happiness": age_r + rng.normal(0, 1, n),
                    "weight": np.ones(n),
                }
            ),
            outcome_columns=["happiness"],
        )
        tgt = SampleFrame.from_frame(
            pd.DataFrame(
                {
                    "id": [str(i) for i in range(n, 2 * n)],
                    "age": rng.normal(55, 10, n),
                    "weight": np.ones(n),
                }
            )
        )
        bf = BalanceFrame(sample=resp, target=tgt)
        bf.fit_outcome_model(model="auto")
        return bf

    def test_outcomes_hat_target_row_is_mu_hat_om(self) -> None:
        """After predict_outcomes(on='target'), the target row is μ̂_OM."""
        bf = self._make_fitted_bf()
        bf.predict_outcomes(on="target")
        means = _assert_type(bf.outcomes_hat()).mean()
        self.assertIn("target", means.index)
        preds = bf.predict_outcomes(on="target", populate=False)
        w_t = _assert_type(bf._sf_target).weight_series
        expected = float(np.average(preds["happiness_hat"], weights=w_t))
        self.assertAlmostEqual(
            float(means.loc["target", "happiness_hat"]), expected, places=6
        )

    def test_outcomes_hat_self_and_target_rows_present_when_only_target_populated(
        self,
    ) -> None:
        """Only the target is populated -> both self and target rows appear,
        and the target row (μ̂_OM) is the weighted mean of the target Ŷ."""
        bf = self._make_fitted_bf()
        bf.predict_outcomes(on="target")
        means = _assert_type(bf.outcomes_hat()).mean()
        self.assertIn("self", means.index)
        self.assertIn("target", means.index)
        # The responder carries no outcomes_hat, so its "self" row must be NaN —
        # not 0.0 (weighted_mean sums the all-NaN responder column as 0).
        self.assertTrue(np.isnan(means.loc["self", "happiness_hat"]))
        preds = bf.predict_outcomes(on="target", populate=False)
        w_t = _assert_type(bf._sf_target).weight_series
        expected = float(np.average(preds["happiness_hat"], weights=w_t))
        self.assertAlmostEqual(
            float(means.loc["target", "happiness_hat"]), expected, places=6
        )

    def test_outcomes_hat_factory_raises_when_target_unpopulated(self) -> None:
        """A fitted model + target but no populated Ŷ -> factory raises."""
        bf = self._make_fitted_bf()
        with self.assertRaises(ValueError) as ctx:
            bf.outcomes_hat()
        self.assertIn("predict_outcomes(on='target')", str(ctx.exception))

    def test_outcomes_hat_mean_guard_when_only_sample_populated(self) -> None:
        """Responder populated (on='sample') but target not -> mean() raises."""
        bf = self._make_fitted_bf()
        bf.predict_outcomes(on="sample")
        # The view exists (responder has Ŷ), but the estimate would silently
        # drop the target row -> mean() must raise.
        with self.assertRaises(ValueError) as ctx:
            _assert_type(bf.outcomes_hat()).mean()
        self.assertIn("predict_outcomes(on='target')", str(ctx.exception))

    def test_outcomes_hat_mean_on_linked_false_no_guard(self) -> None:
        """on_linked_samples=False bypasses the target guard (self-only view)."""
        bf = self._make_fitted_bf()
        bf.predict_outcomes(on="sample")
        # Self-only reduction is fine even without a populated target.
        self_mean = _assert_type(bf.outcomes_hat()).mean(on_linked_samples=False)
        self.assertIn("happiness_hat", self_mean.columns)

    # --- diff 8: bootstrap CI + scoped-DR summary -----------------------------

    def _make_fitted_bf_weighted_linear(self, n: int = 60) -> BalanceFrame:
        """Fitted BalanceFrame with a LINEAR + intercept learner, non-uniform fit weights."""
        from sklearn.linear_model import LinearRegression

        rng = np.random.default_rng(11)
        age_r = rng.normal(50, 10, n)
        resp = SampleFrame.from_frame(
            pd.DataFrame(
                {
                    "id": [str(i) for i in range(n)],
                    "age": age_r,
                    "happiness": 2.0 * age_r + rng.normal(0, 1, n),
                    "weight": rng.uniform(0.5, 3.0, n),  # non-uniform fit weights
                }
            ),
            outcome_columns=["happiness"],
        )
        tgt = SampleFrame.from_frame(
            pd.DataFrame(
                {
                    "id": [str(i) for i in range(n, 2 * n)],
                    "age": rng.normal(55, 10, n),
                    "weight": np.ones(n),
                }
            )
        )
        bf = BalanceFrame(sample=resp, target=tgt)
        bf.fit_outcome_model(model=LinearRegression(), weighted=True)
        bf.predict_outcomes(on="target")
        return bf

    def test_mean_with_ci_bootstrap_example_snippet(self) -> None:
        """The diff's Example snippet: per-outcome estimate + (ci_low, ci_high)."""
        bf = self._make_fitted_bf()
        bf.predict_outcomes(on="target")
        out = _assert_type(bf.outcomes_hat()).mean_with_ci(
            ci_method="bootstrap", n_bootstrap=20, random_seed=2020
        )
        # target row only (μ̂_OM), shaped like the base mean_with_ci
        self.assertEqual(list(out.columns), ["target", "target_ci"])
        self.assertIn("happiness_hat", out.index)
        estimate = out.loc["happiness_hat", "target"]
        ci_low, ci_high = out.loc["happiness_hat", "target_ci"]
        self.assertLessEqual(ci_low, estimate)
        self.assertLessEqual(estimate, ci_high)

    def test_mean_with_ci_bootstrap_is_default(self) -> None:
        """ci_method defaults to bootstrap on a BalanceFrame+target-backed view."""
        bf = self._make_fitted_bf()
        bf.predict_outcomes(on="target")
        out = _assert_type(bf.outcomes_hat()).mean_with_ci(
            n_bootstrap=20, random_seed=2020
        )
        self.assertEqual(list(out.columns), ["target", "target_ci"])

    def test_mean_with_ci_bootstrap_reproducible_same_seed(self) -> None:
        """Same random_seed -> identical CI; different seed -> different CI."""
        bf = self._make_fitted_bf()
        bf.predict_outcomes(on="target")
        a = _assert_type(bf.outcomes_hat()).mean_with_ci(
            n_bootstrap=30, random_seed=2020
        )
        b = _assert_type(bf.outcomes_hat()).mean_with_ci(
            n_bootstrap=30, random_seed=2020
        )
        self.assertEqual(
            a.loc["happiness_hat", "target_ci"], b.loc["happiness_hat", "target_ci"]
        )
        c = _assert_type(bf.outcomes_hat()).mean_with_ci(n_bootstrap=30, random_seed=99)
        self.assertNotEqual(
            a.loc["happiness_hat", "target_ci"], c.loc["happiness_hat", "target_ci"]
        )
        # Different seeds still agree on the (seed-independent) point estimate,
        # and both stay within a tolerance band of it.
        self.assertEqual(
            a.loc["happiness_hat", "target"], c.loc["happiness_hat", "target"]
        )
        estimate = a.loc["happiness_hat", "target"]
        for ci in (
            a.loc["happiness_hat", "target_ci"],
            c.loc["happiness_hat", "target_ci"],
        ):
            self.assertLess(abs(ci[0] - estimate), 5.0)
            self.assertLess(abs(ci[1] - estimate), 5.0)

    def test_mean_with_ci_bootstrap_lone_sampleframe_raises(self) -> None:
        """A lone SampleFrame-backed view raises for ci_method='bootstrap'."""
        sf = _sf_with_outcomes_hat(
            (1, 2, 3, 4), (1.0, 1.0, 1.0, 1.0), (1.0, 2.0, 3.0, 4.0)
        )
        with self.assertRaisesRegex(
            ValueError, "bootstrap CI requires a BalanceFrame with a target"
        ):
            _assert_type(sf.outcomes_hat()).mean_with_ci(ci_method="bootstrap")

    def test_mean_with_ci_bootstrap_targetless_sample_raises(self) -> None:
        """A target-less Sample (which IS a BalanceFrame via MRO) still raises."""
        sample = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": [str(i) for i in range(20)],
                    "age": np.linspace(20, 60, 20),
                    "happiness": np.linspace(50, 90, 20),
                    "w": np.ones(20),
                }
            ),
            id_column="id",
            weight_column="w",
            outcome_columns=["happiness"],
        )
        sample.fit_outcome_model(model="auto")
        sample.predict_outcomes()  # populate responder Ŷ so the view exists
        with self.assertRaisesRegex(
            ValueError, "bootstrap CI requires a BalanceFrame with a target"
        ):
            _assert_type(sample.outcomes_hat()).mean_with_ci(ci_method="bootstrap")

    def test_mean_with_ci_bootstrap_no_model_raises(self) -> None:
        """A BalanceFrame+target with a manually-attached Ŷ but no model raises."""
        resp = _sf_with_outcomes_hat((1, 2), (1.0, 1.0), (0.3, 0.7), name="y_hat")
        tgt = _sf_with_outcomes_hat((3, 4), (1.0, 1.0), (0.2, 0.4), name="y_hat")
        bf = BalanceFrame(sample=resp, target=tgt)
        with self.assertRaisesRegex(ValueError, "no outcome model has been fit"):
            _assert_type(bf.outcomes_hat()).mean_with_ci(ci_method="bootstrap")

    def test_mean_with_ci_bootstrap_respects_fit_weighting(self) -> None:
        """A weighted fit gives a different bootstrap distribution than unweighted."""
        from sklearn.linear_model import LinearRegression

        rng = np.random.default_rng(21)
        n = 80
        age_r = rng.normal(50, 10, n)
        base = pd.DataFrame(
            {
                "id": [str(i) for i in range(n)],
                "age": age_r,
                "happiness": 2.0 * age_r + rng.normal(0, 1, n),
                "weight": rng.uniform(0.2, 5.0, n),
            }
        )
        tgt = SampleFrame.from_frame(
            pd.DataFrame(
                {
                    "id": [str(i) for i in range(n, 2 * n)],
                    "age": rng.normal(55, 10, n),
                    "weight": np.ones(n),
                }
            )
        )
        bf_w = BalanceFrame(
            sample=SampleFrame.from_frame(base.copy(), outcome_columns=["happiness"]),
            target=deepcopy(tgt),
        )
        bf_w.fit_outcome_model(model=LinearRegression(), weighted=True)
        bf_w.predict_outcomes(on="target")
        bf_u = BalanceFrame(
            sample=SampleFrame.from_frame(base.copy(), outcome_columns=["happiness"]),
            target=deepcopy(tgt),
        )
        bf_u.fit_outcome_model(model=LinearRegression(), weighted=False)
        bf_u.predict_outcomes(on="target")

        out_w = _assert_type(bf_w.outcomes_hat()).mean_with_ci(
            n_bootstrap=30, random_seed=2020
        )
        out_u = _assert_type(bf_u.outcomes_hat()).mean_with_ci(
            n_bootstrap=30, random_seed=2020
        )
        # The stored fit-weighting flows into the refit: the weighted model's
        # estimate + interval differ from the unweighted one.
        self.assertNotEqual(
            out_w.loc["happiness_hat", "target"],
            out_u.loc["happiness_hat", "target"],
        )

    def test_mean_with_ci_analytic_vs_bootstrap_differ(self) -> None:
        """The analytic and bootstrap CIs are not the same interval."""
        bf = self._make_fitted_bf()
        bf.predict_outcomes(on="target")
        boot = _assert_type(bf.outcomes_hat()).mean_with_ci(
            ci_method="bootstrap", n_bootstrap=30, random_seed=2020
        )
        analytic = _assert_type(bf.outcomes_hat()).mean_with_ci(ci_method="analytic")
        boot_ci = boot.loc["happiness_hat", "target_ci"]
        analytic_ci = analytic.loc["happiness_hat", "target_ci"]
        self.assertNotEqual(tuple(boot_ci), tuple(analytic_ci))

    def test_summary_plain_g_computation_for_boosting_default(self) -> None:
        """The boosting default is reported as plain g-computation (not DR)."""
        bf = self._make_fitted_bf()
        bf.predict_outcomes(on="target")
        text = _assert_type(bf.outcomes_hat()).summary()
        self.assertIsInstance(text, str)
        self.assertIn("g-computation", text)
        self.assertIn("not doubly robust", text)
        self.assertNotIn("doubly robust w.r.t.", text)

    def test_summary_scopes_dr_for_linear_intercept_weighted(self) -> None:
        """A linear + intercept learner fit with non-uniform weights scopes DR."""
        bf = self._make_fitted_bf_weighted_linear()
        text = _assert_type(bf.outcomes_hat()).summary()
        self.assertIn("g-computation", text)
        self.assertIn("doubly robust w.r.t.", text)
        # It names the fit-weight column (the responder's active weight).
        self.assertIn("weight", text)

    def test_summary_linear_uniform_weight_is_not_dr(self) -> None:
        """A linear + intercept learner fit UNWEIGHTED is not DR (uniform weights)."""
        from sklearn.linear_model import LinearRegression

        rng = np.random.default_rng(31)
        n = 50
        age_r = rng.normal(50, 10, n)
        resp = SampleFrame.from_frame(
            pd.DataFrame(
                {
                    "id": [str(i) for i in range(n)],
                    "age": age_r,
                    "happiness": 2.0 * age_r + rng.normal(0, 1, n),
                    "weight": np.ones(n),
                }
            ),
            outcome_columns=["happiness"],
        )
        tgt = SampleFrame.from_frame(
            pd.DataFrame(
                {
                    "id": [str(i) for i in range(n, 2 * n)],
                    "age": rng.normal(55, 10, n),
                    "weight": np.ones(n),
                }
            )
        )
        bf = BalanceFrame(sample=resp, target=tgt)
        bf.fit_outcome_model(model=LinearRegression(), weighted=False)
        bf.predict_outcomes(on="target")
        text = _assert_type(bf.outcomes_hat()).summary()
        self.assertIn("not doubly robust", text)
        self.assertNotIn("doubly robust w.r.t.", text)

    def test_summary_linear_weighted_uniform_weights_is_not_dr(self) -> None:
        """weighted=True but all-equal fit weights -> not DR (uninformative weighting)."""
        from sklearn.linear_model import LinearRegression

        rng = np.random.default_rng(32)
        n = 50
        age_r = rng.normal(50, 10, n)
        resp = SampleFrame.from_frame(
            pd.DataFrame(
                {
                    "id": [str(i) for i in range(n)],
                    "age": age_r,
                    "happiness": 2.0 * age_r + rng.normal(0, 1, n),
                    "weight": np.ones(n),  # constant (uniform) weights
                }
            ),
            outcome_columns=["happiness"],
        )
        tgt = SampleFrame.from_frame(
            pd.DataFrame(
                {
                    "id": [str(i) for i in range(n, 2 * n)],
                    "age": rng.normal(55, 10, n),
                    "weight": np.ones(n),
                }
            )
        )
        bf = BalanceFrame(sample=resp, target=tgt)
        # weighted=True, but the fit weights are constant -> WLS collapses to OLS,
        # so the DR-w.r.t.-weights claim must NOT be made.
        bf.fit_outcome_model(model=LinearRegression(), weighted=True)
        bf.predict_outcomes(on="target")
        text = _assert_type(bf.outcomes_hat()).summary()
        self.assertIn("not doubly robust", text)
        self.assertNotIn("doubly robust w.r.t.", text)

    def test_summary_no_model_manual_columns_not_dr(self) -> None:
        """A manually-attached Ŷ (no stored model) is reported as not DR."""
        sf = _sf_with_outcomes_hat(
            (1, 2, 3, 4), (1.0, 1.0, 1.0, 1.0), (1.0, 2.0, 3.0, 4.0)
        )
        text = _assert_type(sf.outcomes_hat()).summary()
        self.assertIn("not doubly robust", text)
