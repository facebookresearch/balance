# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import gzip
import io
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from balance import Sample
from balance.csv_utils import to_csv_with_defaults


class CSVDestinationRegressionTest(unittest.TestCase):
    def test_append_preserves_existing_rows(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "out.csv"
            to_csv_with_defaults(pd.DataFrame({"x": [1]}), path)
            to_csv_with_defaults(pd.DataFrame({"x": [2]}), path, mode="a", header=False)
            self.assertEqual(path.read_text(), "x\n1\n2\n")

    def test_compression_inference_uses_filename(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "out.csv.gz"
            to_csv_with_defaults(pd.DataFrame({"x": [1]}), path)
            with gzip.open(path, "rt") as stream:
                self.assertEqual(stream.read(), "x\n1\n")

    def test_balancedf_accepts_legacy_positional_separator(self) -> None:
        sample = Sample.from_frame(
            pd.DataFrame({"id": ["a"], "x": [1.0], "weight": [1.0]}),
            id_column="id",
            weight_column="weight",
        )

        self.assertEqual(sample.covars().to_csv(None, "|"), "id|x\na|1.0\n")

    def test_library_accepts_positional_index_with_a_binary_buffer(self) -> None:
        frame = pd.DataFrame({"x": [1]}, index=pd.Index(["row"]))
        with io.BytesIO() as buffer:
            result = to_csv_with_defaults(
                frame, buffer, "|", "", None, None, True, True, lineterminator="\r\n"
            )
            self.assertIsNone(result)
            self.assertEqual(buffer.getvalue(), b"|x\r\nrow|1\r\n")

    def test_rejects_duplicate_options(self) -> None:
        with self.assertRaisesRegex(TypeError, "multiple values.*'sep'"):
            to_csv_with_defaults(pd.DataFrame({"x": [1]}), None, "|", sep=",")

    def test_legacy_line_terminator_keyword(self) -> None:
        self.assertEqual(
            to_csv_with_defaults(
                pd.DataFrame({"x": [1]}), None, line_terminator="\r\n"
            ),
            "x\r\n1\r\n",
        )
