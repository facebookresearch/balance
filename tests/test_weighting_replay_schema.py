# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import pickle
import unittest

import numpy as np
import pandas as pd
from balance import Sample
from balance.util import _assert_type


def _frames() -> tuple[Sample, Sample]:
    sample_groups = ["a", "b", "c"] + ["a"] * 17 + ["b"] * 9 + ["c"] * 9
    target_groups = ["a", "b", "c"] + ["a"] * 9 + ["b"] * 17 + ["c"] * 9
    sample = Sample.from_frame(
        pd.DataFrame(
            {
                "id": [f"s{i}" for i in range(len(sample_groups))],
                "group": sample_groups,
                "x": np.linspace(0, 1, len(sample_groups)),
            }
        )
    )
    target = Sample.from_frame(
        pd.DataFrame(
            {
                "id": [f"t{i}" for i in range(len(target_groups))],
                "group": target_groups,
                "x": np.linspace(0, 1, len(target_groups)),
            }
        )
    )
    return sample, target


def _subset(sample: Sample, target: Sample, rows: list[int]) -> Sample:
    return Sample.from_frame(sample.df.iloc[rows]).set_target(
        Sample.from_frame(target.df.iloc[rows])
    )


class WeightingReplaySchemaTest(unittest.TestCase):
    def test_ipw_reuses_training_encoding_when_a_category_is_absent(self) -> None:
        sample, target = _frames()
        fitted = sample.set_target(target).fit(
            method="ipw", transformations=None, one_hot_encoding=True, num_lambdas=1
        )
        subset = _subset(sample, target, [0, 1])
        expected = fitted.design_matrix(on="sample").iloc[:2]
        actual = fitted.design_matrix(on="sample", data=subset)

        self.assertEqual(actual.columns.tolist(), expected.columns.tolist())
        np.testing.assert_allclose(actual.to_numpy(), expected.to_numpy())
        np.testing.assert_allclose(
            fitted.predict_proba(on="sample", data=subset).to_numpy(),
            fitted.predict_proba(on="sample").iloc[:2].to_numpy(),
        )

    def test_ipw_replay_survives_pickle_round_trip(self) -> None:
        sample, target = _frames()
        fitted = sample.set_target(target).fit(
            method="ipw", transformations=None, one_hot_encoding=True, num_lambdas=1
        )
        # @lint-ignore PYTHONPICKLEISBAD - Trusted synthetic model created in this test.
        restored = pickle.loads(pickle.dumps(fitted))
        subset = _subset(sample, target, [0, 1])

        self.assertIsNotNone(_assert_type(restored.model)["preprocessing_state"])
        np.testing.assert_allclose(
            restored.predict_proba(on="sample", data=subset).to_numpy(),
            fitted.predict_proba(on="sample").iloc[:2].to_numpy(),
        )

    def test_cbps_replay_preserves_weights_when_reference_level_is_absent(self) -> None:
        sample, target = _frames()
        fitted = sample.set_target(target).fit(method="cbps", transformations=None)
        subset = _subset(sample, target, [1, 2])
        expected = _assert_type(fitted.weight_series).iloc[[1, 2]]
        expected = (
            expected / expected.sum() * _assert_type(subset.target).weight_series.sum()
        )
        actual = fitted.predict_weights(data=subset)

        self.assertEqual(actual.index.tolist(), expected.index.tolist())
        np.testing.assert_allclose(actual.to_numpy(), expected.to_numpy(), rtol=1e-5)

    def test_cbps_replay_transforms_only_the_selected_input_covariates(self) -> None:
        sample, target = _frames()
        target.set_weights(pd.Series(np.linspace(1.0, 4.0, len(target.df))))
        original = sample.set_target(target)
        fitted = original.fit(
            method="cbps",
            variables=["x"],
            transformations={"group": lambda frame: frame["x"]},
            inplace=False,
        )
        expected = _assert_type(fitted.weight_series)

        for actual in (fitted.predict_weights(), fitted.predict_weights(data=original)):
            pd.testing.assert_series_equal(actual, expected, rtol=1e-5)

    def test_adjust_drops_incomplete_rows_by_position_with_duplicate_labels(
        self,
    ) -> None:
        sample = pd.DataFrame(
            {
                "id": ["s1", "s2", "s3", "s4"],
                "x": [1.0, np.nan, 2.0, 4.0],
                "weight": [1.0, 10.0, 2.0, 4.0],
            }
        )
        target = Sample.from_frame(
            pd.DataFrame(
                {
                    "id": ["t1", "t2", "t3", "t4"],
                    "x": [1.0, 2.0, 3.0, 4.0],
                    "weight": [1.0, 1.0, 1.0, 1.0],
                }
            )
        )
        for method, fit_options in (("ipw", {"num_lambdas": 1}), ("cbps", {})):
            for labels in ([2, 2, 1, 3], [2, 2, 2, 3]):
                with self.subTest(method=method, labels=labels):
                    frame = Sample.from_frame(sample.set_axis(labels))
                    adjusted = frame.set_target(target).adjust(
                        method=method,
                        transformations=None,
                        na_action="drop",
                        **fit_options,
                    )
                    weights = _assert_type(adjusted.weight_series)

                    pd.testing.assert_index_equal(weights.index, frame.df.index)
                    self.assertEqual(
                        weights.isna().tolist(), [False, True, False, False]
                    )
                    self.assertAlmostEqual(weights.sum(), 4.0)
                    pd.testing.assert_series_equal(
                        adjusted.responders.df["weight_adjusted_1"],
                        weights.rename("weight_adjusted_1"),
                    )

    def test_adjustment_history_aligns_reordered_weights_with_responders(self) -> None:
        sample, target = _frames()

        def adjust_weights(
            sample_df: pd.DataFrame,
            sample_weights: pd.Series,
            target_df: pd.DataFrame,
            target_weights: pd.Series,
        ) -> dict[str, pd.Series]:
            weights = pd.Series(
                np.arange(1.0, len(sample_df) + 1), index=sample_df.index
            )
            return {"weight": weights.iloc[::-1]}

        adjusted = sample.set_target(target).adjust(method=adjust_weights)
        weights = _assert_type(adjusted.weight_series)

        np.testing.assert_array_equal(
            weights.to_numpy(), np.arange(1.0, len(sample.df) + 1)
        )
        pd.testing.assert_series_equal(
            adjusted.responders.df["weight_adjusted_1"],
            weights.rename("weight_adjusted_1"),
        )

    def test_ipw_replay_reports_missing_fit_time_covariates(self) -> None:
        sample, target = _frames()
        fitted = sample.set_target(target).fit(method="ipw", num_lambdas=1)
        _assert_type(fitted.model)["variables_before_transformations"] = [
            "group",
            "x",
            "absent",
        ]

        with self.assertRaisesRegex(
            ValueError,
            r"IPW design matrix is missing fitted covariates: \['absent'\]",
        ):
            fitted.predict_weights(data=sample.set_target(target))

    def test_default_ipw_transfer_reports_data_dependent_transformations(self) -> None:
        sample, target = _frames()
        fitted = sample.set_target(target).fit(method="ipw", num_lambdas=1)
        subset = _subset(sample, target, [0, 1])

        with self.assertRaisesRegex(ValueError, "data-dependent.*not replayable"):
            fitted.predict_weights(data=subset)

    def test_default_cbps_transfer_reports_data_dependent_transformations(self) -> None:
        sample, target = _frames()
        fitted = sample.set_target(target).fit(method="cbps")
        subset = _subset(sample, target, [0, 1])

        with self.assertRaisesRegex(ValueError, "data-dependent.*not replayable"):
            fitted.predict_weights(data=subset)

    def test_default_same_data_replay_remains_available(self) -> None:
        sample, target = _frames()
        original = sample.set_target(target)
        fitted = original.fit(method="ipw", num_lambdas=1, inplace=False)

        predicted = fitted.predict_weights(data=original)
        self.assertEqual(len(predicted), len(sample.df))
        np.testing.assert_allclose(
            predicted.to_numpy(), _assert_type(fitted.weight_series).to_numpy()
        )

    def test_attach_default_ipw_fit_to_matching_covariates(self) -> None:
        sample, target = _frames()
        fitted = sample.set_target(target).fit(method="ipw", num_lambdas=1)
        expected = _assert_type(fitted.weight_series).copy()

        for inplace in (False, True):
            with self.subTest(inplace=inplace):
                receiver = sample.set_target(target)
                design_weights = _assert_type(receiver.weight_series).copy()

                scored = receiver.set_fitted_model(fitted, inplace=inplace)

                self.assertEqual(scored is receiver, inplace)
                self.assertTrue(scored.is_adjusted)
                pd.testing.assert_series_equal(
                    _assert_type(scored.weight_series), expected
                )
                if not inplace:
                    self.assertIsNone(receiver.model)
                    pd.testing.assert_series_equal(
                        _assert_type(receiver.weight_series), design_weights
                    )

    def test_attach_default_ipw_fit_rejects_changed_covariates(self) -> None:
        sample, target = _frames()
        fitted = sample.set_target(target).fit(method="ipw", num_lambdas=1)
        changed_sample = Sample.from_frame(sample.df.assign(x=sample.df["x"] + 1))
        changed_target = Sample.from_frame(target.df.assign(x=target.df["x"] + 1))

        for receiver in (
            sample.set_target(changed_target),
            changed_sample.set_target(target),
        ):
            with self.assertRaisesRegex(ValueError, "data-dependent.*not replayable"):
                receiver.set_fitted_model(fitted)
            self.assertIsNone(receiver.model)
