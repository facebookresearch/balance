# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from balance import Sample
from balance.util import _assert_type
from balance.weighting_methods.ipw import weights_from_link


def _frame(prefix: str, start: int) -> Sample:
    return Sample.from_frame(
        pd.DataFrame(
            {
                "id": [f"{prefix}{row}" for row in range(50)],
                "x": np.arange(start, start + 50, dtype=float),
                "weight": np.linspace(1.0, 2.0, 50),
            },
            index=[row % 3 for row in range(50)],
        ),
        id_column="id",
        weight_column="weight",
    )


class TestFilteredIpwReplay(unittest.TestCase):
    def test_default_ipw_filter_keeps_fit_time_artifacts_by_position(self) -> None:
        sample = _frame("sample", 0)
        target = _frame("target", 30)
        fitted = sample.set_target(target).fit(
            method="ipw", num_lambdas=1, lambda_min=0.1, lambda_max=0.1
        )
        sample_matrix, target_matrix = fitted.design_matrix(on="both")
        sample_probability, target_probability = fitted.predict_proba(on="both")
        sample_link, target_link = fitted.predict_proba(on="both", output="link")

        filtered = fitted.keep_only_some_rows_columns(rows_to_keep="x >= 20")
        filtered = filtered.keep_only_some_rows_columns(rows_to_keep="x < 65")
        sample_mask = sample.df["x"].ge(20) & sample.df["x"].lt(65)
        target_mask = target.df["x"].ge(20) & target.df["x"].lt(65)

        actual_sample, actual_target = filtered.design_matrix(on="both")
        for actual, expected, mask in (
            (actual_sample, sample_matrix, sample_mask),
            (actual_target, target_matrix, target_mask),
        ):
            pd.testing.assert_frame_equal(actual, expected.iloc[mask.to_numpy()])

        for output, expected_sample, expected_target in (
            ("probability", sample_probability, target_probability),
            ("link", sample_link, target_link),
        ):
            with self.subTest(output=output):
                actual_sample, actual_target = filtered.predict_proba(
                    on="both", output=output
                )
                pd.testing.assert_series_equal(
                    actual_sample, expected_sample.iloc[sample_mask.to_numpy()]
                )
                pd.testing.assert_series_equal(
                    actual_target, expected_target.iloc[target_mask.to_numpy()]
                )

        expected = weights_from_link(
            sample_link.iloc[sample_mask.to_numpy()].to_numpy(),
            True,
            _assert_type(sample.weight_series).iloc[sample_mask.to_numpy()],
            _assert_type(target.weight_series).iloc[target_mask.to_numpy()],
            20.0,
        ).rename("weight")
        actual = filtered.predict_weights()
        pd.testing.assert_series_equal(actual, expected)
        self.assertAlmostEqual(
            actual.sum(),
            _assert_type(target.weight_series).iloc[target_mask.to_numpy()].sum(),
        )

    def test_filter_preserves_positions_dropped_by_the_formula(self) -> None:
        sample = _frame("sample", 0)
        target = _frame("target", 30)
        with self.assertLogs("balance", level="WARNING"):
            fitted = sample.set_target(target).fit(
                method="ipw",
                transformations=None,
                formula="I(np.where(x % 4 == 0, np.nan, x))",
                num_lambdas=1,
                lambda_min=0.1,
                lambda_max=0.1,
            )
        filtered = fitted.keep_only_some_rows_columns(rows_to_keep="x >= 20 & x < 65")
        matrices = filtered.design_matrix(on="both")
        probabilities = filtered.predict_proba(on="both")

        for frame, matrix, probability in zip(
            (filtered.responders, _assert_type(filtered.target)),
            matrices,
            probabilities,
        ):
            retained = frame.df["x"].mod(4).ne(0).to_numpy()
            pd.testing.assert_index_equal(matrix.index, frame.df.index[retained])
            pd.testing.assert_index_equal(probability.index, frame.df.index)
            np.testing.assert_array_equal(probability.notna().to_numpy(), retained)

        target_x = target.df["x"]
        target_mask = target_x.lt(65) & target_x.mod(4).ne(0)
        predicted = filtered.predict_weights()
        np.testing.assert_array_equal(
            predicted.notna().to_numpy(), probabilities[0].notna().to_numpy()
        )
        self.assertAlmostEqual(
            predicted.sum(),
            _assert_type(target.weight_series).iloc[target_mask.to_numpy()].sum(),
        )

    def test_filter_keeps_only_artifacts_enabled_at_fit(self) -> None:
        for with_matrix in (False, True):
            with self.subTest(with_matrix=with_matrix):
                sample = _frame("sample", 0)
                target = _frame("target", 30)
                fitted = sample.set_target(target).fit(
                    method="ipw",
                    num_lambdas=1,
                    store_fit_matrices=with_matrix,
                    store_fit_metadata=not with_matrix,
                )
                filtered = fitted.keep_only_some_rows_columns(rows_to_keep="x >= 20")
                retained = sample.df["x"].ge(20).to_numpy()

                if with_matrix:
                    pd.testing.assert_frame_equal(
                        filtered.design_matrix(on="sample"),
                        fitted.design_matrix(on="sample").iloc[retained],
                    )
                    with self.assertRaisesRegex(
                        ValueError, "missing fit-time.*predictions"
                    ):
                        filtered.predict_proba(on="sample")
                else:
                    pd.testing.assert_series_equal(
                        filtered.predict_proba(on="sample"),
                        fitted.predict_proba(on="sample").iloc[retained],
                    )
                    with self.assertRaisesRegex(ValueError, "missing fit-time.*matrix"):
                        filtered.design_matrix(on="sample")

    def test_attach_replaces_partial_ipw_cache_on_matching_labels(self) -> None:
        for with_matrix in (False, True):
            with self.subTest(with_matrix=with_matrix):
                fitted = (
                    _frame("sample", 0)
                    .set_target(_frame("target", 30))
                    .fit(
                        method="ipw",
                        transformations=None,
                        num_lambdas=1,
                        lambda_min=0.1,
                        lambda_max=0.1,
                        store_fit_matrices=with_matrix,
                        store_fit_metadata=not with_matrix,
                    )
                )
                holdout = _frame("sample", 5).set_target(_frame("target", 35))
                scored = holdout.set_fitted_model(fitted, inplace=False)

                if with_matrix:
                    pd.testing.assert_frame_equal(
                        scored.design_matrix(on="sample"),
                        fitted.design_matrix(on="sample", data=holdout),
                    )
                    with self.assertRaisesRegex(
                        ValueError, "missing fit-time.*predictions"
                    ):
                        scored.predict_proba(on="sample")
                else:
                    pd.testing.assert_series_equal(
                        scored.predict_proba(on="sample"),
                        fitted.predict_proba(on="sample", data=holdout),
                    )
                    with self.assertRaisesRegex(ValueError, "missing fit-time.*matrix"):
                        scored.design_matrix(on="sample")
