# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd
from balance.cli import BalanceCLI, make_parser


class CLIReadInputFileTest(unittest.TestCase):
    def _run_cli(self, input_path: Path, *options: str) -> None:
        args = make_parser().parse_args(
            [
                "--input_file",
                str(input_path),
                "--output_file",
                str(input_path.with_name("weights.csv")),
                "--diagnostics_output_file",
                str(input_path.with_name("diagnostics.csv")),
                "--covariate_columns",
                "x",
                "--method",
                "null",
                *options,
            ]
        )
        cli = BalanceCLI(args)
        cli.update_attributes_for_main_used_by_adjust()
        cli.main()

    def test_read_input_file_matches_pandas_read_csv(self) -> None:
        csv = "id,x,country\n1,1.5,US\n2,NA,NA\n3,,ZA\n4,null,NULL\n"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.csv"
            path.write_text(csv)
            args = make_parser().parse_args(
                [
                    "--input_file",
                    str(path),
                    "--output_file",
                    str(Path(directory) / "weights.csv"),
                    "--covariate_columns",
                    "x",
                ]
            )
            cli = BalanceCLI(args)
            expected = pd.read_csv(path)

            pd.testing.assert_frame_equal(cli.read_input_file(), expected)
            pd.testing.assert_frame_equal(cli.load_and_check_input(), expected)
            self.assertEqual(
                expected["country"].isna().tolist(), [False, True, False, True]
            )

    def test_no_responders_still_write_requested_weight_columns(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.csv"
            path.write_text("id,x,weight,is_respondent\n1,2,1,0\n")

            self._run_cli(path, "--keep_columns", "weight,id")

            weights = pd.read_csv(path.with_name("weights.csv"))
            diagnostics = pd.read_csv(path.with_name("diagnostics.csv"))
        self.assertTrue(weights.empty)
        self.assertEqual(weights.columns.tolist(), ["weight", "id"])
        failure_reason = diagnostics.loc[
            diagnostics["metric"] == "adjustment_failure_reason", "val"
        ]
        self.assertEqual(failure_reason.tolist(), ["No input data"])

    def test_empty_batched_input_writes_both_csv_schemas(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.csv"
            path.write_text("id,x,weight,is_respondent,metric\n")

            self._run_cli(path, "--batch_columns", "metric")

            weights = pd.read_csv(path.with_name("weights.csv"))
            diagnostics = pd.read_csv(path.with_name("diagnostics.csv"))
        self.assertTrue(weights.empty)
        self.assertEqual(
            weights.columns.tolist(), ["id", "x", "weight", "is_respondent", "metric"]
        )
        self.assertTrue(diagnostics.empty)
        self.assertEqual(
            diagnostics.columns.tolist(), ["metric", "var", "val", "batch_metric"]
        )

    def test_missing_keep_row_column_uses_input_validation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.csv"
            path.write_text("id,x,weight,is_respondent\n1,2,1,0\n")

            with self.assertRaisesRegex(AssertionError, "keep not in input columns"):
                self._run_cli(path, "--keep_row_column", "keep")

    def test_diagnostic_covariates_must_be_adjustment_covariates(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.csv"
            path.write_text("id,x,other,weight,is_respondent\n1,2,3,1,1\n2,4,5,1,0\n")

            with self.assertRaisesRegex(ValueError, "covariate_columns.*other"):
                self._run_cli(path, "--covariate_columns_for_diagnostics", "other")

    def test_diagnostic_covariates_outside_adjustment_covariates_are_ignored(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.csv"
            path.write_text("id,x,other,weight,is_respondent\n1,2,3,1,1\n2,4,5,1,0\n")

            with self.assertLogs("balance", level="WARNING") as logs:
                self._run_cli(path, "--covariate_columns_for_diagnostics", "x,other")
            diagnostics = pd.read_csv(path.with_name("diagnostics.csv"))

        reported = set(diagnostics["var"].dropna())
        self.assertIn("x", reported)
        self.assertNotIn("other", reported)
        notices = [
            record.getMessage()
            for record in logs.records
            if "covariate_columns_for_diagnostics" in record.getMessage()
        ]
        self.assertEqual(len(notices), 1, notices)
        self.assertIn("other", notices[0])

    def test_failed_batch_writes_missing_weights_only_for_that_batch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.csv"
            path.write_text(
                "id,x,weight,is_respondent,batch\n"
                "good1,a,1,1,good\n"
                "good2,a,3,1,good\n"
                "good_target,a,8,0,good\n"
                "failed1,a,2,1,failed\n"
                "failed2,a,9,1,failed\n"
                "failed_target,b,8,0,failed\n"
            )

            self._run_cli(
                path,
                "--method",
                "poststratify",
                "--transformations",
                "None",
                "--batch_columns",
                "batch",
                "--succeed_on_weighting_failure",
                "--return_df_with_original_dtypes",
            )

            weights = pd.read_csv(path.with_name("weights.csv")).set_index("id")
            diagnostics = pd.read_csv(path.with_name("diagnostics.csv"))
        self.assertEqual(weights.loc[["good1", "good2"], "weight"].tolist(), [2, 6])
        self.assertTrue(weights.loc[["failed1", "failed2"], "weight"].isna().all())
        failures = diagnostics.loc[diagnostics["metric"] == "adjustment_failure"]
        self.assertEqual(
            failures.set_index("batch")["val"].astype(float).to_dict(),
            {"failed": 1.0, "good": 0.0},
        )
