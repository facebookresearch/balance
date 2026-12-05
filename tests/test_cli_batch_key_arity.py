# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from balance.cli import BalanceCLI, make_parser


def _input() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": range(16),
            "x": [0.0, 1.0] * 8,
            "weight": [1.0] * 16,
            "is_respondent": [1, 1, 0, 0] * 4,
            "batch": ["a"] * 8 + ["b"] * 8,
            "region": (["north"] * 4 + ["south"] * 4) * 2,
        }
    )


def _cli(
    input_path: Path,
    output_path: Path,
    diagnostics_path: Path,
    batch_columns: str = "batch,region",
) -> BalanceCLI:
    args = make_parser().parse_args(
        [
            "--input_file",
            str(input_path),
            "--output_file",
            str(output_path),
            "--diagnostics_output_file",
            str(diagnostics_path),
            "--covariate_columns",
            "x",
            "--method",
            "null",
            "--batch_columns",
            batch_columns,
        ]
    )
    cli = BalanceCLI(args)
    cli.update_attributes_for_main_used_by_adjust()
    return cli


class CLIBatchKeyArityTest(unittest.TestCase):
    def test_categorical_batches_only_process_observed_levels(self) -> None:
        frame = _input()
        frame["batch"] = pd.Categorical(frame["batch"], categories=["a", "b", "unused"])
        cli = _cli(
            Path("unused.csv"),
            Path("unused_weights.csv"),
            Path("unused_diagnostics.csv"),
            batch_columns="batch",
        )
        with (
            patch.object(cli, "load_and_check_input", return_value=frame),
            patch.object(cli, "write_outputs") as output,
        ):
            cli.main()

        diagnostics = output.call_args.args[1]
        self.assertEqual(set(diagnostics["batch"]), {"a", "b"})

    def test_single_column_batch_preserves_tuple_values_without_warning(self) -> None:
        frame = _input()
        first_key = ("a", 1)
        second_key = ("b", 2)
        frame["batch"] = [first_key] * 8 + [second_key] * 8
        cli = _cli(
            Path("unused.csv"),
            Path("unused_weights.csv"),
            Path("unused_diagnostics.csv"),
            batch_columns="batch",
        )
        with (
            patch.object(cli, "load_and_check_input", return_value=frame),
            patch.object(cli, "write_outputs") as output,
            warnings.catch_warnings(),
        ):
            warnings.simplefilter("error", FutureWarning)
            cli.main()

        output.assert_called_once()
        diagnostics = output.call_args.args[1]
        batch_values = diagnostics.loc[
            diagnostics["metric"] == "adjustment_failure", "batch"
        ]
        self.assertEqual(batch_values.tolist(), [first_key, second_key])

    def test_public_two_column_cli_preserves_complete_batch_keys(self) -> None:
        frame = _input()
        keys = list(frame.groupby(["batch", "region"]).groups)
        self.assertTrue(all(isinstance(key, tuple) and len(key) == 2 for key in keys))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            frame.to_csv(path / "input.csv", index=False)
            cli = _cli(
                path / "input.csv", path / "weights.csv", path / "diagnostics.csv"
            )
            cli.main()
            diagnostics = pd.read_csv(path / "diagnostics.csv")
        actual = diagnostics.loc[
            diagnostics["metric"] == "adjustment_failure", ["batch", "region"]
        ]
        self.assertEqual(
            set(actual.itertuples(index=False, name=None)),
            {("a", "north"), ("a", "south"), ("b", "north"), ("b", "south")},
        )

    def test_malformed_external_group_key_fails_before_output(self) -> None:
        frame = _input()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            cli = _cli(
                path / "unused.csv",
                path / "unused_weights.csv",
                path / "unused_diagnostics.csv",
            )
            # Inject a malformed group key to exercise the defensive arity check;
            # leave batch processing and the validation under test unchanged.
            with (
                patch.object(cli, "load_and_check_input", return_value=frame),
                patch.object(frame, "groupby", return_value=[("a", frame)]),
                patch.object(cli, "write_outputs") as output,
            ):
                with self.assertRaisesRegex(
                    ValueError, "Batch key arity.*expected 2.*got 1"
                ):
                    cli.main()
            output.assert_not_called()
            self.assertFalse((path / "unused_weights.csv").exists())
            self.assertFalse((path / "unused_diagnostics.csv").exists())
