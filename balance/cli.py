# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.


from __future__ import annotations

import inspect
import json
import logging
import math
import os
import stat
from argparse import ArgumentParser, ArgumentTypeError, Namespace
from functools import partial
from numbers import Integral
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type

import balance
import numpy as np
import pandas as pd
from balance import __version__  # @manual
from balance.adjustment import BALANCE_WEIGHTING_METHODS
from balance.sample_class import Sample as balance_sample_cls  # @manual
from balance.util import _float_or_none
from pandas._libs.parsers import STR_NA_VALUES
from sklearn.base import ClassifierMixin
from sklearn.linear_model import LogisticRegression

logger: logging.Logger = logging.getLogger(__package__)

SUPPORTED_WEIGHTING_METHODS: Tuple[str, ...] = tuple(BALANCE_WEIGHTING_METHODS)

# Match the CSV parser defaults for the installed pandas version.
PANDAS_DEFAULT_NA_VALUES: frozenset[str] = frozenset(STR_NA_VALUES)


def _non_empty_str_arg(value: Any, arg_name: str) -> str:
    """Parse a required string CLI argument and reject empty values."""
    if not isinstance(value, str):
        raise ArgumentTypeError(f"{arg_name} must be a non-empty string")
    stripped = value.strip()
    if not stripped:
        raise ArgumentTypeError(f"{arg_name} must be a non-empty string")
    return stripped


def _path_arg(value: Any, arg_name: str) -> Path:
    """Parse a path CLI argument and reject empty values."""
    return Path(_non_empty_str_arg(value, arg_name))


def _stat_or_none(path: str | os.PathLike[str]) -> os.stat_result | None:
    """Return the status of an existing path, or None if it cannot be read."""
    try:
        return os.stat(path)
    except OSError:
        return None


def _same_output_destination(output: Any, diagnostics: Any) -> bool:
    """Return whether two output paths would write the same regular file.

    Devices and pipes, such as ``/dev/null`` or ``/dev/stdout`` connected to
    a terminal, can receive both outputs. File objects are not compared.
    """
    if not isinstance(output, (str, os.PathLike)) or not isinstance(
        diagnostics, (str, os.PathLike)
    ):
        return False

    # pandas expands "~" when it opens a path, so compare the expanded paths.
    output_path = os.path.expanduser(os.fsdecode(output))
    diagnostics_path = os.path.expanduser(os.fsdecode(diagnostics))
    output_stat = _stat_or_none(output_path)
    diagnostics_stat = _stat_or_none(diagnostics_path)
    if output_stat is None and diagnostics_stat is None:
        # Neither file exists yet: equal resolved paths would create one file.
        try:
            return Path(output_path).resolve() == Path(diagnostics_path).resolve()
        except (OSError, RuntimeError):
            return False
    return (
        output_stat is not None
        and diagnostics_stat is not None
        and os.path.samestat(output_stat, diagnostics_stat)
        and stat.S_ISREG(output_stat.st_mode)
    )


def _supported_methods_help() -> str:
    """Return the supported weighting methods as CLI help text."""
    return ", ".join(SUPPORTED_WEIGHTING_METHODS)


def _method_arg(value: Any) -> str:
    """Parse and validate the CLI weighting method."""
    method = _non_empty_str_arg(value, "--method")
    if method not in SUPPORTED_WEIGHTING_METHODS:
        raise ArgumentTypeError(f"--method must be one of: {_supported_methods_help()}")
    return method


def _csv_columns_arg(value: Any, arg_name: str) -> str:
    """Parse a comma-separated column argument and preserve validation details."""
    parsed = _non_empty_str_arg(value, arg_name)
    try:
        _parse_csv_columns_arg(parsed, arg_name)
    except ValueError as exc:
        raise ArgumentTypeError(str(exc)) from exc
    return parsed


def _single_character_arg(value: Any, arg_name: str) -> str:
    """Parse a delimiter argument and ensure it is exactly one character."""
    if not isinstance(value, str):
        raise ArgumentTypeError(f"{arg_name} must be exactly one character")
    if len(value) != 1:
        raise ArgumentTypeError(f"{arg_name} must be exactly one character")
    return value


def _positive_int_arg(value: Any) -> int:
    """Parse an argparse value as a strictly positive integer.

    Args:
        value: Raw argument value supplied by argparse or tests.

    Returns:
        The parsed positive integer.

    Raises:
        ArgumentTypeError: If the value is not an integer greater than zero.
    """
    if isinstance(value, bool):
        raise ArgumentTypeError("must be an integer greater than 0")

    if isinstance(value, Integral):
        parsed = int(value)
    elif isinstance(value, str):
        stripped = value.strip()
        digits = stripped[1:] if stripped.startswith(("+", "-")) else stripped
        if not digits or not digits.isdecimal():
            raise ArgumentTypeError("must be an integer greater than 0")
        parsed = int(stripped)
    else:
        raise ArgumentTypeError("must be an integer greater than 0")

    if parsed < 1:
        raise ArgumentTypeError("must be an integer greater than 0")

    return parsed


def _validate_formula_list(value: list[Any]) -> list[str]:
    """Validate and normalize a JSON/list formula argument."""
    if not value:
        raise ArgumentTypeError(
            "--formula JSON list must contain at least one formula string"
        )

    normalized: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise ArgumentTypeError(
                "--formula JSON list must contain only non-empty formula strings"
            )
        stripped_item = item.strip()
        if not stripped_item:
            raise ArgumentTypeError(
                "--formula JSON list must contain only non-empty formula strings"
            )
        normalized.append(stripped_item)

    return normalized


def _formula_arg(value: str | list[str] | None) -> str | list[str] | None:
    """Parse a CLI formula value as a string formula or JSON list of formulas.

    Args:
        value: Raw formula argument supplied by argparse or tests.

    Returns:
        A formula string, a list of formula strings, or ``None``.

    Raises:
        ArgumentTypeError: If a formula string is empty, or if a JSON/list
            formula is malformed.
    """
    if value is None:
        return None
    if isinstance(value, list):
        return _validate_formula_list(value)
    if not isinstance(value, str):
        raise ArgumentTypeError(
            "--formula must be a formula string, 'None', or a JSON list of formula strings"
        )

    stripped = value.strip()
    if stripped == "None":
        return None
    if not stripped:
        raise ArgumentTypeError("--formula must not be empty")
    if stripped[0] not in "[{":
        return stripped

    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise ArgumentTypeError("--formula JSON list must be valid JSON") from exc

    if not isinstance(parsed, list):
        raise ArgumentTypeError(
            "--formula JSON value must be a list of formula strings"
        )
    return _validate_formula_list(parsed)


def _penalty_factor_arg(value: Any) -> Optional[List[float]]:
    """Parse the CLI penalty-factor value as a list of floats or ``None``.

    The command-line form accepts either JSON lists (for example,
    ``"[0, 1, 1]"``) or comma-separated values (for example, ``"0,1,1"``).
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raw_items = value
    else:
        stripped = value.strip()
        if stripped == "None":
            return None
        if not stripped:
            raise ArgumentTypeError(
                "--penalty_factor must be a non-empty comma-separated or JSON list of numbers"
            )
        if stripped.startswith("["):
            try:
                raw_items = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ArgumentTypeError(
                    "--penalty_factor JSON list must be valid JSON"
                ) from exc
        else:
            raw_items = [item.strip() for item in stripped.split(",")]

    if not isinstance(raw_items, list) or not raw_items:
        raise ArgumentTypeError(
            "--penalty_factor must be a non-empty comma-separated or JSON list of numbers"
        )

    parsed: List[float] = []
    for item in raw_items:
        if isinstance(item, bool) or item is None:
            raise ArgumentTypeError(
                "--penalty_factor values must be finite, numeric, and non-negative"
            )
        try:
            parsed_item = float(item)
        except (TypeError, ValueError) as exc:
            raise ArgumentTypeError(
                "--penalty_factor values must be finite, numeric, and non-negative"
            ) from exc
        if not math.isfinite(parsed_item) or parsed_item < 0:
            raise ArgumentTypeError(
                "--penalty_factor values must be finite, numeric, and non-negative"
            )
        parsed.append(parsed_item)

    return parsed


def _transformations_arg(value: Any) -> str | None:
    """Parse and validate the CLI transformations selector.

    The CLI supports the two non-callable transformation modes that can be
    represented safely on the command line: ``default`` for balance's built-in
    data-driven transformations and ``None`` to disable transformations.
    Callable transformation dictionaries remain a Python API feature because
    arbitrary callables cannot be represented faithfully by argparse.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise ArgumentTypeError("--transformations must be 'default' or 'None'")

    stripped = value.strip()
    if not stripped:
        raise ArgumentTypeError("--transformations must be 'default' or 'None'")

    normalized = stripped.casefold()
    if normalized == "none":
        return None
    if normalized == "default":
        return "default"
    raise ArgumentTypeError("--transformations must be 'default' or 'None'")


def _parse_csv_columns_arg(value: Optional[str], arg_name: str) -> List[str]:
    """Parse a comma-separated CLI columns argument into a validated list.

    Args:
        value: Raw argparse string value.
        arg_name: Argument name used for error context.

    Returns:
        A list of non-empty, trimmed column names.

    Raises:
        ValueError: If the value is missing or contains empty column names.
    """
    if value is None:
        raise ValueError(f"{arg_name} cannot be None")

    columns = [c.strip() for c in value.split(",")]
    if not columns or any(c == "" for c in columns):
        raise ValueError(
            f"{arg_name} must be a comma-separated list of non-empty column names"
        )
    return columns


class BalanceCLI:
    """Helper class that encapsulates CLI argument handling and execution.

    Examples:
        .. code-block:: python

            from argparse import Namespace

            cli = BalanceCLI(Namespace(method="ipw"))
            cli.method()
            # 'ipw'

    Tutorial:
        https://import-balance.org/docs/tutorials/balance_cli_tutorial/
    """

    def __init__(self, args: Namespace) -> None:
        """Initialize CLI helpers and store parsed arguments.

        Args:
            args: Parsed argparse namespace containing CLI configuration.

        Returns:
            None.

        Examples:
            .. code-block:: python

                from argparse import Namespace

                cli = BalanceCLI(Namespace(method="ipw"))
                cli.method()
                # 'ipw'
        """
        self.args: Namespace = args

        # Create attributes (to be populated later, which will be used in main)
        self._transformations: Dict[str, Any] | str | None = None
        self._formula: str | list[str] | None = None
        self._penalty_factor: list[float] | None = None
        self._one_hot_encoding: bool = False
        self._max_de: float | None = None
        self._lambda_min: float | None = None
        self._lambda_max: float | None = None
        self._num_lambdas: int | None = None
        self._weight_trimming_mean_ratio: float | None = 20.0
        # TODO(talgalili): Support BalanceFrame as an alternative entry point to Sample
        self._sample_cls: Type[balance_sample_cls] = balance_sample_cls
        # pyrefly: ignore [bad-assignment]
        self._sample_package_name: str = __package__
        self._sample_package_version: str = __version__

    def check_input_columns(self, columns: List[str] | pd.Index) -> None:
        """Validate the input frame includes required columns.

        Args:
            columns: Available column names in the input data.

        Returns:
            None.

        Examples:
            .. code-block:: python

                from argparse import Namespace

                import pandas as pd

                cli = BalanceCLI(
                    Namespace(
                        sample_column="is_respondent",
                        id_column="id",
                        weight_column="weight",
                        covariate_columns="x",
                        batch_columns=None,
                        keep_columns=None,
                        keep_row_column=None,
                        outcome_columns=None,
                    )
                )
                cli.check_input_columns(
                    pd.Index(["is_respondent", "id", "weight", "x"])
                )
                # None
        """
        covariate_columns = self.covariate_columns()
        needed_columns = [
            self.sample_column(),
            self.id_column(),
            self.weight_column(),
            *covariate_columns,
        ]
        if self.has_batch_columns():
            needed_columns.extend(self.batch_columns())
        if self.has_keep_columns():
            keep_cols = self.keep_columns()
            if keep_cols is not None:
                needed_columns.extend(keep_cols)
        keep_row_column = self.keep_row_column()
        if keep_row_column is not None:
            needed_columns.append(keep_row_column)
        if self.has_outcome_columns():
            outcome_columns = self.outcome_columns()
            if outcome_columns is not None:
                needed_columns.extend(outcome_columns)

        for nc in needed_columns:
            if nc not in columns:
                raise AssertionError(f"{nc} not in input columns")

        diagnostic_columns = set(self.covariate_columns_for_diagnostics() or ())
        unexpected = sorted(diagnostic_columns - set(covariate_columns))
        if unexpected and len(unexpected) == len(diagnostic_columns):
            raise ValueError(
                "--covariate_columns_for_diagnostics must include at least one "
                f"column from --covariate_columns. Unexpected columns: {unexpected}"
            )
        if unexpected:
            logger.warning(
                "Ignoring --covariate_columns_for_diagnostics columns that are not "
                "in --covariate_columns: %s",
                unexpected,
            )

    # TODO: decide if to explicitly mention/check here the option of methods or not
    def method(self) -> str:
        """Return the adjustment method name.

        Returns:
            The adjustment method string (for example, ``"ipw"``).

        Examples:
            .. code-block:: python

                from argparse import Namespace
                BalanceCLI(Namespace(method="ipw")).method()
                # 'ipw'
        """
        return _method_arg(self.args.method)

    def sample_column(self) -> str:
        """Return the column indicating sample membership.

        Returns:
            Name of the sample indicator column.

        Examples:
            .. code-block:: python

                from argparse import Namespace
                BalanceCLI(Namespace(sample_column="is_respondent")).sample_column()
                # 'is_respondent'
        """
        return _non_empty_str_arg(self.args.sample_column, "--sample_column")

    def id_column(self) -> str:
        """Return the identifier column name.

        Returns:
            Name of the ID column.

        Examples:
            .. code-block:: python

                from argparse import Namespace
                BalanceCLI(Namespace(id_column="id")).id_column()
                # 'id'
        """
        return _non_empty_str_arg(self.args.id_column, "--id_column")

    def weight_column(self) -> str:
        """Return the weight column name.

        Returns:
            Name of the weight column.

        Examples:
            .. code-block:: python

                from argparse import Namespace
                BalanceCLI(Namespace(weight_column="weight")).weight_column()
                # 'weight'
        """
        return _non_empty_str_arg(self.args.weight_column, "--weight_column")

    def covariate_columns(self) -> List[str]:
        """Return the list of covariate column names.

        Returns:
            Covariate column names parsed from the CLI argument.

        Examples:
            .. code-block:: python

                from argparse import Namespace
                BalanceCLI(Namespace(covariate_columns="x,y")).covariate_columns()
                # ['x', 'y']
        """
        return _parse_csv_columns_arg(
            self.args.covariate_columns, "--covariate_columns"
        )

    def covariate_columns_for_diagnostics(self) -> List[str] | None:
        """Return covariate columns used for diagnostics reporting.

        Returns:
            List of columns to keep in diagnostics or ``None``.

        Examples:
            .. code-block:: python

                from argparse import Namespace
                BalanceCLI(
                    Namespace(covariate_columns_for_diagnostics="x,y")
                ).covariate_columns_for_diagnostics()
                # ['x', 'y']
        """
        out = getattr(self.args, "covariate_columns_for_diagnostics", None)
        return (
            None
            if out is None
            else _parse_csv_columns_arg(out, "--covariate_columns_for_diagnostics")
        )

    def rows_to_keep_for_diagnostics(self) -> str | None:
        """Return the diagnostics row-filter expression.

        Returns:
            The pandas expression string used to filter rows.

        Examples:
            .. code-block:: python

                from argparse import Namespace
                BalanceCLI(
                    Namespace(rows_to_keep_for_diagnostics="age >= 18")
                ).rows_to_keep_for_diagnostics()
                # 'age >= 18'
        """
        return self.args.rows_to_keep_for_diagnostics

    def weights_impact_on_outcome_method(self) -> str | None:
        """Return the outcome weight impact method for diagnostics.

        Returns:
            The method name or ``None`` if disabled.

        Examples:
            .. code-block:: python

                from argparse import Namespace
                BalanceCLI(
                    Namespace(weights_impact_on_outcome_method="t_test")
                ).weights_impact_on_outcome_method()
                # 't_test'
        """
        method = getattr(self.args, "weights_impact_on_outcome_method", None)
        if method is None or method.lower() == "none":
            return None
        return method

    def has_batch_columns(self) -> bool:
        """Return True when batch columns are supplied.

        Returns:
            ``True`` if batch columns are set, otherwise ``False``.

        Examples:
            .. code-block:: python

                from argparse import Namespace
                BalanceCLI(Namespace(batch_columns="region")).has_batch_columns()
                # True
        """
        return self.args.batch_columns is not None

    def batch_columns(self) -> List[str]:
        """Return the list of batch column names.

        Returns:
            Batch column names parsed from the CLI argument.

        Examples:
            .. code-block:: python

                from argparse import Namespace
                BalanceCLI(Namespace(batch_columns="region,team")).batch_columns()
                # ['region', 'team']
        """
        return _parse_csv_columns_arg(self.args.batch_columns, "--batch_columns")

    def has_keep_columns(self) -> bool:
        """Return True when output keep columns are supplied.

        Keep columns control which columns appear in the final output CSV.
        After adjustment, the output DataFrame is subsetted to contain
        **only** these columns (see :meth:`adapt_output`).

        Note that keep columns that are not the id, weight, a covariate,
        or an explicit outcome column will be placed into
        ``ignored_columns`` by :meth:`process_batch`.  They are still
        carried through the ``Sample`` and available in the output.

        Returns:
            ``True`` if keep columns are set, otherwise ``False``.

        Examples:
            .. code-block:: python

                from argparse import Namespace
                BalanceCLI(Namespace(keep_columns="id,weight")).has_keep_columns()
                # True
        """
        return self.args.keep_columns is not None

    def keep_columns(self) -> List[str] | None:
        """Return the subset of columns to keep in outputs.

        These columns are used to filter the final output DataFrame.
        Keep columns that are not the id, weight, a covariate, or an
        explicit outcome column will be placed into ``ignored_columns``
        during processing but are still retained by the ``Sample`` and
        included in the output.

        Returns:
            List of columns to keep or ``None`` if unspecified.

        Examples:
            .. code-block:: python

                from argparse import Namespace
                BalanceCLI(Namespace(keep_columns="id,weight")).keep_columns()
                # ['id', 'weight']
        """
        if self.args.keep_columns is not None:
            return _parse_csv_columns_arg(self.args.keep_columns, "--keep_columns")
        return None

    def has_keep_row_column(self) -> bool:
        """Return True when a keep-row column is supplied.

        Returns:
            ``True`` if a keep-row column is set, otherwise ``False``.

        Examples:
            .. code-block:: python

                from argparse import Namespace
                BalanceCLI(Namespace(keep_row_column="keep")).has_keep_row_column()
                # True
        """
        return self.args.keep_row_column is not None

    def keep_row_column(self) -> str | None:
        """Return the keep-row indicator column name.

        Returns:
            Name of the keep-row indicator column.

        Examples:
            .. code-block:: python

                from argparse import Namespace
                BalanceCLI(Namespace(keep_row_column="keep")).keep_row_column()
                # 'keep'
        """
        if self.args.keep_row_column is not None:
            return _non_empty_str_arg(self.args.keep_row_column, "--keep_row_column")
        return None

    def has_outcome_columns(self) -> bool:
        """Return True when outcome columns are explicitly supplied.

        Returns:
            ``True`` if outcome columns are set, otherwise ``False``.

        Examples:
            .. code-block:: python

                from argparse import Namespace
                BalanceCLI(Namespace(outcome_columns="y")).has_outcome_columns()
                # True
        """
        return self.args.outcome_columns is not None

    def outcome_columns(self) -> List[str] | None:
        """Return the list of outcome columns if provided.

        Returns:
            List of outcome columns or ``None`` if unset.

        Examples:
            .. code-block:: python

                from argparse import Namespace
                BalanceCLI(Namespace(outcome_columns="y,z")).outcome_columns()
                # ['y', 'z']
        """
        if self.args.outcome_columns is not None:
            return _parse_csv_columns_arg(
                self.args.outcome_columns, "--outcome_columns"
            )
        return None

    def na_values(self) -> list[str] | None:
        """Return the strings that ``--na_values`` reads as missing.

        Returns:
            Missing-value strings from ``--na_values``, or ``None`` to keep
            pandas' default missing-value strings.

        Examples:
            .. code-block:: python

                from argparse import Namespace
                BalanceCLI(Namespace(na_values="NULL, null")).na_values()
                # ['NULL', 'null']
        """
        na_values = getattr(self.args, "na_values", None)
        if na_values is None:
            return None
        return [value.strip() for value in na_values.split(",")]

    def na_values_columns(self) -> list[str] | None:
        """Return the columns that use ``--na_values``.

        Returns:
            Column names from ``--na_values_columns``, or ``None`` when
            ``--na_values`` applies to every column. An empty list (from a
            subclass) applies it to no column.

        Examples:
            .. code-block:: python

                from argparse import Namespace
                BalanceCLI(Namespace(na_values_columns="country")).na_values_columns()
                # ['country']
        """
        na_values_columns = getattr(self.args, "na_values_columns", None)
        if na_values_columns is None:
            return None
        return _parse_csv_columns_arg(na_values_columns, "--na_values_columns")

    def max_de(self) -> float | None:
        """Return the max design effect setting.

        Returns:
            Maximum design effect or ``None`` if unset.

        Examples:
            .. code-block:: python

                from argparse import Namespace
                BalanceCLI(Namespace(max_de=1.5)).max_de()
                # 1.5
        """
        return self.args.max_de

    def lambda_min(self) -> float | None:
        """Return the minimum L1 penalty setting.

        Returns:
            Minimum L1 penalty value or ``None``.

        Examples:
            .. code-block:: python

                from argparse import Namespace
                BalanceCLI(Namespace(lambda_min=1e-5)).lambda_min()
                # 1e-05
        """
        return self.args.lambda_min

    def lambda_max(self) -> float | None:
        """Return the maximum L1 penalty setting.

        Returns:
            Maximum L1 penalty value or ``None``.

        Examples:
            .. code-block:: python

                from argparse import Namespace
                BalanceCLI(Namespace(lambda_max=10.0)).lambda_max()
                # 10.0
        """
        return self.args.lambda_max

    def num_lambdas(self) -> int | None:
        """Return the number of lambda values to search over.

        Returns:
            Number of lambdas as an integer or ``None``.

        Examples:
            .. code-block:: python

                from argparse import Namespace
                BalanceCLI(Namespace(num_lambdas=250)).num_lambdas()
                # 250
        """
        if self.args.num_lambdas is None:
            return None
        return _positive_int_arg(self.args.num_lambdas)

    def transformations(self) -> str | None:
        """Return the transformations config for adjustment.

        Returns:
            Transformations setting or ``None`` if disabled.

        Examples:
            .. code-block:: python

                from argparse import Namespace
                BalanceCLI(Namespace(transformations="default")).transformations()
                # 'default'
        """
        return _transformations_arg(self.args.transformations)

    def formula(self) -> str | list[str] | None:
        """Return the formula string or formula list used for model matrices.

        Returns:
            Formula string, formula list, or ``None`` if unset.

        Examples:
            .. code-block:: python

                from argparse import Namespace
                BalanceCLI(Namespace(formula="age + gender")).formula()
                # 'age + gender'
        """
        return _formula_arg(self.args.formula)

    def one_hot_encoding(self) -> bool | None:
        """Return the parsed one-hot encoding flag.

        Returns:
            ``True``/``False`` for one-hot encoding, or ``None`` if unset.

        Examples:
            .. code-block:: python

                from argparse import Namespace
                BalanceCLI(Namespace(one_hot_encoding="False")).one_hot_encoding()
                # False
        """
        return balance.util._true_false_str_to_bool(self.args.one_hot_encoding)

    def standardize_types(self) -> bool:
        """Return whether to standardize input types in Sample.from_frame.

        Returns:
            ``True`` if standardization is enabled, otherwise ``False``.

        Examples:
            .. code-block:: python

                from argparse import Namespace
                BalanceCLI(Namespace(standardize_types="True")).standardize_types()
                # True
        """
        return balance.util._true_false_str_to_bool(self.args.standardize_types)

    def weight_trimming_mean_ratio(self) -> float | None:
        """Return the mean ratio used for trimming weights.

        Returns:
            Weight trimming ratio or ``None`` if unset.

        Examples:
            .. code-block:: python

                from argparse import Namespace
                BalanceCLI(Namespace(weight_trimming_mean_ratio=20.0)).weight_trimming_mean_ratio()
                # 20.0
        """
        return self.args.weight_trimming_mean_ratio

    def penalty_factor(self) -> Optional[List[float]]:
        """Return the parsed IPW penalty-factor list.

        Returns:
            Penalty factors as floats, or ``None`` if unset.
        """
        return _penalty_factor_arg(getattr(self.args, "penalty_factor", None))

    def logistic_regression_kwargs(self) -> Dict[str, Any] | None:
        """Parse JSON keyword arguments for the IPW logistic regression model.

        Returns:
            Parsed keyword arguments dictionary or ``None``.

        Examples:
            .. code-block:: python

                from argparse import Namespace
                cli = BalanceCLI(
                    Namespace(ipw_logistic_regression_kwargs='{\"max_iter\": 100}')
                )
                cli.logistic_regression_kwargs()
                # {'max_iter': 100}
        """
        raw_kwargs = self.args.ipw_logistic_regression_kwargs
        if raw_kwargs is None:
            return None
        if isinstance(raw_kwargs, dict):
            return raw_kwargs
        try:
            parsed = json.loads(raw_kwargs)
        except json.JSONDecodeError as exc:
            raise ValueError(
                "--ipw_logistic_regression_kwargs must be a JSON object string"
            ) from exc
        if not isinstance(parsed, dict):
            raise ValueError(
                "--ipw_logistic_regression_kwargs must decode to a JSON object"
            )
        return parsed

    def logistic_regression_model(self) -> ClassifierMixin | None:
        """Build a LogisticRegression model when IPW kwargs are supplied.

        Returns:
            Configured LogisticRegression instance or ``None``.

        Examples:
            .. code-block:: python

                from argparse import Namespace
                cli = BalanceCLI(
                    Namespace(ipw_logistic_regression_kwargs='{\"max_iter\": 100}')
                )
                cli.logistic_regression_model().__class__.__name__
                # 'LogisticRegression'
        """
        kwargs = self.logistic_regression_kwargs()
        if kwargs is None:
            return None
        return LogisticRegression(**kwargs)

    def split_sample(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Split the input frame into sample and target partitions.

        Args:
            df: Input DataFrame containing sample and target rows.

        Returns:
            A tuple of (sample_df, target_df).

        Examples:
            .. code-block:: python

                import pandas as pd
                from argparse import Namespace
                cli = BalanceCLI(Namespace(sample_column="is_respondent"))
                frame = pd.DataFrame({"is_respondent": [1, 0], "x": [1, 2]})
                sample_df, target_df = cli.split_sample(frame)
                len(sample_df), len(target_df)
                # (1, 1)
        """
        in_sample = df[self.sample_column()] == 1
        sample_positions = in_sample.to_numpy(dtype=bool, na_value=False)
        target_positions = (~in_sample).to_numpy(dtype=bool, na_value=False)
        sample_df = df.iloc[sample_positions]
        target_df = df.iloc[target_positions]

        return sample_df, target_df

    def process_batch(
        self,
        batch_df: pd.DataFrame,
        transformations: Dict[str, Any] | str | None = "default",
        formula: str | list[str] | None = None,
        penalty_factor: Optional[List[float]] = None,
        one_hot_encoding: bool = False,
        max_de: float | None = 1.5,
        lambda_min: float | None = 1e-05,
        lambda_max: float | None = 10,
        num_lambdas: int | None = 250,
        weight_trimming_mean_ratio: float | None = 20,
        sample_cls: Type[balance_sample_cls] = balance_sample_cls,
        # pyrefly: ignore [bad-function-definition]
        sample_package_name: str = __package__,
    ) -> Dict[str, pd.DataFrame]:
        """Run adjustment for a batch of data and return outputs.

        Args:
            batch_df: Input data for the current batch.
            transformations: Transformations argument for Sample.adjust.
            formula: Optional formula for model matrices.
            penalty_factor: Optional penalty factor passed to adjust.
            one_hot_encoding: Whether to one-hot encode categorical features.
            max_de: Maximum design effect constraint.
            lambda_min: Minimum penalty value for IPW.
            lambda_max: Maximum penalty value for IPW.
            num_lambdas: Number of penalty values to search.
            weight_trimming_mean_ratio: Mean ratio for trimming weights.
            sample_cls: Sample implementation used to build sample/target.
            sample_package_name: Name used in logging.

        Returns:
            Dict with adjusted data and diagnostics frames.

        Examples:
            .. code-block:: python

                import pandas as pd
                from argparse import Namespace

                cli = BalanceCLI(
                    Namespace(
                        method="ipw",
                        sample_column="is_respondent",
                        id_column="id",
                        weight_column="weight",
                        covariate_columns="x",
                        covariate_columns_for_diagnostics=None,
                        rows_to_keep_for_diagnostics=None,
                        weights_impact_on_outcome_method="t_test",
                        batch_columns=None,
                        keep_columns=None,
                        keep_row_column=None,
                        outcome_columns=None,
                        max_de=1.5,
                        lambda_min=1e-5,
                        lambda_max=10.0,
                        num_lambdas=250,
                        transformations="default",
                        formula=None,
                        one_hot_encoding="True",
                        standardize_types="True",
                        weight_trimming_mean_ratio=20.0,
                        ipw_logistic_regression_kwargs=None,
                        succeed_on_weighting_failure=True,
                        return_df_with_original_dtypes=False,
                    )
                )
                frame = pd.DataFrame(
                    {
                        "is_respondent": [1, 0],
                        "id": [1, 2],
                        "weight": [1.0, 1.0],
                        "x": [0.1, 0.2],
                    }
                )
                result = cli.process_batch(frame)
                set(result.keys()) == {"adjusted", "diagnostics"}
                # True
        """
        sample_df, target_df = self.split_sample(batch_df)

        if sample_df.shape[0] == 0:
            return {
                "adjusted": pd.DataFrame(),
                "diagnostics": pd.DataFrame(
                    {
                        "metric": ("adjustment_failure", "adjustment_failure_reason"),
                        "var": (None, None),
                        "val": (1, "No input data"),
                    }
                ),
            }

        # Build the set of explicitly mentioned columns.  Any column not in
        # this set is placed into ignored_columns so it is carried through
        # the Sample but does not participate in the adjustment.
        outcome_columns = self.outcome_columns()
        explicitly_mentioned: set[str] = {
            self.id_column(),
            self.weight_column(),
            *self.covariate_columns(),
        }
        if outcome_columns is not None:
            explicitly_mentioned.update(outcome_columns)

        ignored_columns = [
            column for column in batch_df.columns if column not in explicitly_mentioned
        ]
        outcome_columns = tuple(outcome_columns) if outcome_columns else None

        # definitions for diagnostics
        covariate_columns_for_diagnostics = self.covariate_columns_for_diagnostics()
        rows_to_keep_for_diagnostics = self.rows_to_keep_for_diagnostics()
        weights_impact_on_outcome_method = self.weights_impact_on_outcome_method()

        sample = sample_cls.from_frame(
            sample_df,
            id_column=self.id_column(),
            weight_column=self.weight_column(),
            outcome_columns=outcome_columns,
            ignored_columns=ignored_columns,
            check_id_uniqueness=False,
            standardize_types=self.standardize_types(),
        )
        logger.info("%s sample object: %s" % (sample_package_name, str(sample)))

        target = sample_cls.from_frame(
            target_df,
            id_column=self.id_column(),
            weight_column=self.weight_column(),
            outcome_columns=outcome_columns,
            ignored_columns=ignored_columns,
            check_id_uniqueness=False,
            standardize_types=self.standardize_types(),
        )
        logger.info("%s target object: %s" % (sample_package_name, str(target)))

        try:
            method = self.method()
            model = self.logistic_regression_model() if method == "ipw" else None

            adjusted_kwargs: Dict[str, Any] = {
                "method": method,
                "transformations": transformations,
                "formula": formula,
                "weight_trimming_mean_ratio": weight_trimming_mean_ratio,
            }
            # poststratify raises TypeError on keyword arguments it does not
            # take, so the model options are passed to the other methods only.
            if method != "poststratify":
                adjusted_kwargs.update(
                    {
                        "penalty_factor": penalty_factor,
                        "one_hot_encoding": one_hot_encoding,
                        "max_de": max_de,
                        "lambda_min": lambda_min,
                        "lambda_max": lambda_max,
                        "num_lambdas": num_lambdas,
                    }
                )

            if model is not None:
                adjusted_kwargs["model"] = model

            adjusted = sample.set_target(target).adjust(**adjusted_kwargs)
            logger.info("Succeeded with adjusting sample to target")
            logger.info("%s adjusted object: %s" % (sample_package_name, str(adjusted)))

            logger.info(
                "Condition on which rows to keep for diagnostics: %s "
                % rows_to_keep_for_diagnostics
            )
            logger.info(
                "Names of columns to keep for diagnostics: %s "
                % covariate_columns_for_diagnostics
            )

            diagnostics = adjusted.keep_only_some_rows_columns(
                rows_to_keep=rows_to_keep_for_diagnostics,
                columns_to_keep=covariate_columns_for_diagnostics,
            ).diagnostics(
                weights_impact_on_outcome_method=weights_impact_on_outcome_method
            )
            logger.info(
                "%s diagnostics object: %s" % (sample_package_name, str(diagnostics))
            )

            df_to_return = self._output_frame(adjusted, "df_after_adjust")
            rval = {"adjusted": df_to_return, "diagnostics": diagnostics}
        except Exception as e:
            if self.args.succeed_on_weighting_failure:
                logger.error(
                    "Adjustment failed. Because '--succeed_on_weighting_failure' was set: returning empty weights."
                )
                sample.set_weights(np.nan)
                module = inspect.getmodule(inspect.trace()[-1][0])
                module_name = module.__name__ if module is not None else None
                error_message = f"{module_name}: {e}"
                logger.exception("The error message is: " + error_message)
                df_to_return = self._output_frame(sample, "df_without_adjusting")
                rval = {
                    "adjusted": df_to_return,
                    "diagnostics": pd.DataFrame(
                        {
                            "metric": (
                                "adjustment_failure",
                                "adjustment_failure_reason",
                            ),
                            "var": (None, None),
                            "val": (1, error_message),
                        }
                    ),
                }
            else:
                raise
        return rval

    def _output_frame(
        self, sample: balance_sample_cls, frame_name: str
    ) -> pd.DataFrame:
        """Return the output frame, restoring requested dtypes without losing weights."""
        df = sample.df
        if not self.args.return_df_with_original_dtypes:
            return df
        original_dtypes = sample._df_dtypes
        if original_dtypes is None:
            return df

        weight_column = self.weight_column()
        restored_weights = None
        if weight_column in df.columns and weight_column in original_dtypes.index:
            weights = df[weight_column]
            weight_dtype = original_dtypes[weight_column]
            original_dtypes = original_dtypes.drop(weight_column)
            try:
                # Pandas can truncate fractions or overflow when casting weights.
                with np.errstate(over="raise", under="raise", invalid="raise"):
                    candidate = weights.astype(weight_dtype)
                    if weights.equals(candidate.astype(weights.dtype)):
                        restored_weights = candidate
            except (FloatingPointError, OverflowError, TypeError, ValueError):
                pass
            if restored_weights is None:
                logger.warning(
                    "Weight column '%s' keeps dtype %s: its original dtype %s "
                    "cannot hold every output weight exactly.",
                    weight_column,
                    weights.dtype,
                    weight_dtype,
                )

        restored = balance.util._astype_in_df_from_dtypes(df, original_dtypes)
        if restored_weights is not None:
            restored[weight_column] = restored_weights
        balance.util._warn_of_df_dtypes_change(
            df.dtypes, restored.dtypes, frame_name, "df_returned_by_the_cli"
        )
        return restored

    def adapt_output(self, output_df: pd.DataFrame) -> pd.DataFrame:
        """Filter raw output dataframe to user's requested rows/columns.

        - First we filter to the rows we are supposed to keep.
        - Next we select the columns that need to be returned.

        Args:
            output_df: DataFrame produced by the adjustment step.

        Returns:
            Filtered DataFrame containing requested rows and columns.

        Examples:
            .. code-block:: python

                import pandas as pd
                from argparse import Namespace

                cli = BalanceCLI(
                    Namespace(
                        keep_row_column="keep",
                        keep_columns="id,weight",
                    )
                )
                frame = pd.DataFrame(
                    {"id": [1, 2], "weight": [1.0, 2.0], "keep": [1, 0]}
                )
                cli.adapt_output(frame).to_dict(orient="list")
                # {'id': [1], 'weight': [1.0]}
        """
        if output_df.columns.empty:
            return output_df

        if self.has_keep_row_column():
            keep_rows = output_df[self.keep_row_column()] == 1
            output_df = output_df[keep_rows]

        if self.has_keep_columns():
            output_df = output_df[self.keep_columns()]

        return output_df

    def read_input_file(self) -> pd.DataFrame:
        """Read the input CSV file into a DataFrame.

        By default, pandas' missing-value strings (such as ``NA``, ``NULL``
        and ``N/A``) are read as missing. With ``--na_values``, the columns
        in ``--na_values_columns`` (or every column) read only those strings
        and empty fields as missing; other columns keep pandas' defaults.

        Returns:
            DataFrame parsed from ``--input_file`` with ``--sep_input_file``.

        Raises:
            ValueError: If ``--na_values_columns`` is set without
                ``--na_values``, or names columns that are not in the file.

        Examples:
            .. code-block:: python

                import pandas as pd
                import tempfile
                from argparse import Namespace
                with tempfile.NamedTemporaryFile(suffix=".csv") as tmp_file:
                    pd.DataFrame({"country": ["NA"], "x": [1.0]}).to_csv(
                        tmp_file.name, index=False
                    )
                    cli = BalanceCLI(
                        Namespace(
                            input_file=tmp_file.name,
                            sep_input_file=",",
                            na_values="NULL",
                            na_values_columns="country",
                        )
                    )
                    cli.read_input_file()["country"].tolist()
                    # ['NA']
        """
        input_file, sep = self.args.input_file, self.args.sep_input_file
        na_values = self.na_values()
        if na_values is None:
            if getattr(self.args, "na_values_columns", None) is not None:
                raise ValueError("--na_values_columns requires --na_values.")
            return pd.read_csv(input_file, sep=sep)
        na_values_columns = self.na_values_columns()
        if na_values_columns == []:
            return pd.read_csv(input_file, sep=sep)

        columns = [str(c) for c in pd.read_csv(input_file, sep=sep, nrows=0).columns]
        selected = set(columns if na_values_columns is None else na_values_columns)
        not_in_file = sorted(selected.difference(columns))
        if not_in_file:
            raise ValueError(
                f"Columns selected for --na_values are not in the input file: "
                f"{not_in_file}. Input file columns: {columns}"
            )
        selected_na_values = {""} | set(na_values)
        return pd.read_csv(
            input_file,
            sep=sep,
            keep_default_na=False,
            na_values={
                column: (
                    selected_na_values
                    if column in selected
                    else PANDAS_DEFAULT_NA_VALUES
                )
                for column in columns
            },
        )

    def load_and_check_input(self) -> pd.DataFrame:
        """Read the input file and log basic information.

        Returns:
            DataFrame loaded from the input file.

        Examples:
            .. code-block:: python

                import pandas as pd
                import tempfile
                from argparse import Namespace
                with tempfile.NamedTemporaryFile(suffix=".csv") as tmp_file:
                    df = pd.DataFrame({"x": [1], "y": [2]})
                    df.to_csv(tmp_file.name, index=False)
                    cli = BalanceCLI(
                        Namespace(
                            input_file=tmp_file.name,
                            sep_input_file=",",
                            keep_row_column=None,
                        )
                    )
                    loaded = cli.load_and_check_input()
                    loaded.shape
                    # (1, 2)
        """
        # Load and check input
        input_df = self.read_input_file()
        logger.info("Number of rows in input file: %d" % input_df.shape[0])
        keep_row_column = self.keep_row_column()
        if keep_row_column is not None and keep_row_column in input_df.columns:
            logger.info(
                "Number of rows to keep in input file: %d"
                % (input_df[keep_row_column] == 1).sum()
            )
        logger.info("Number of columns in input file: %d" % input_df.shape[1])
        return input_df

    def _check_output_destinations(self) -> None:
        """Raise ValueError if the weights and diagnostics share one file."""
        diagnostics_file = getattr(self.args, "diagnostics_output_file", None)
        if diagnostics_file is not None and _same_output_destination(
            self.args.output_file, diagnostics_file
        ):
            raise ValueError(
                "--output_file and --diagnostics_output_file must refer to different files."
            )

    def write_outputs(
        self, output_df: pd.DataFrame, diagnostics_df: pd.DataFrame
    ) -> None:
        """Write adjusted output and diagnostics CSV files.

        Args:
            output_df: Adjusted output DataFrame to write.
            diagnostics_df: Diagnostics DataFrame to write.

        Returns:
            None.

        Raises:
            ValueError: If both outputs share a destination.

        Examples:
            .. code-block:: python

                import pandas as pd
                from argparse import Namespace
                from pathlib import Path
                output_df = pd.DataFrame({"id": [1], "weight": [1.0]})
                diagnostics_df = pd.DataFrame({"metric": ["size"], "var": ["sample"], "val": [1]})
                cli = BalanceCLI(
                    Namespace(
                        output_file=Path("tmp_cli_out.csv"),
                        diagnostics_output_file=Path("tmp_cli_diag.csv"),
                        no_output_header=False,
                        sep_output_file=",",
                        sep_diagnostics_output_file=",",
                    )
                )
                cli.write_outputs(output_df, diagnostics_df)
        """
        output_file = self.args.output_file
        diagnostics_file = self.args.diagnostics_output_file
        self._check_output_destinations()

        output_df.to_csv(
            path_or_buf=output_file,
            index=False,
            header=(not self.args.no_output_header),
            sep=self.args.sep_output_file,
        )

        if diagnostics_file is not None:
            # Check again now that the weights file exists: on case-insensitive
            # file systems, names that differ only by case are one file.
            self._check_output_destinations()
            diagnostics_df.to_csv(
                path_or_buf=diagnostics_file,
                index=False,
                header=(not self.args.no_output_header),
                sep=self.args.sep_diagnostics_output_file,
            )

    def update_attributes_for_main_used_by_adjust(self) -> None:
        """Prepare cached attributes for main to use in adjustment.

        Returns:
            None.

        Examples:
            .. code-block:: python

                from argparse import Namespace
                cli = BalanceCLI(
                    Namespace(
                        method="ipw",
                        transformations="default",
                        formula=None,
                        lambda_min=1e-5,
                        lambda_max=10.0,
                        num_lambdas=250,
                        one_hot_encoding="True",
                        max_de=1.5,
                        weight_trimming_mean_ratio=20.0,
                    )
                )
                cli.update_attributes_for_main_used_by_adjust()
        """
        # TODO: future version might include conditional control over these attributes based on some input
        transformations = self.transformations()
        formula = self.formula()
        penalty_factor = self.penalty_factor()
        lambda_min = self.lambda_min()
        lambda_max = self.lambda_max()
        num_lambdas = self.num_lambdas()
        one_hot_encoding_result = self.one_hot_encoding()
        one_hot_encoding = (
            one_hot_encoding_result if one_hot_encoding_result is not None else False
        )
        max_de = self.max_de()
        weight_trimming_mean_ratio = self.weight_trimming_mean_ratio()
        sample_cls, sample_package_name, sample_package_version = (
            balance_sample_cls,
            __package__,
            __version__,
        )

        # update all attributes (to be later used in main)
        (
            self._transformations,
            self._formula,
            self._penalty_factor,
            self._one_hot_encoding,
            self._max_de,
            self._lambda_min,
            self._lambda_max,
            self._num_lambdas,
            self._weight_trimming_mean_ratio,
            self._sample_cls,
            # pyrefly: ignore [bad-assignment]
            self._sample_package_name,
            self._sample_package_version,
        ) = (
            transformations,
            formula,
            penalty_factor,
            one_hot_encoding,
            max_de,
            lambda_min,
            lambda_max,
            num_lambdas,
            weight_trimming_mean_ratio,
            sample_cls,
            sample_package_name,
            sample_package_version,
        )

    @staticmethod
    def _with_batch_columns(
        diagnostics: pd.DataFrame,
        batch_columns: list[str],
        batch_values: tuple[Any, ...],
    ) -> pd.DataFrame:
        """Attach batch provenance without replacing existing diagnostic columns."""
        if len(batch_values) != len(batch_columns):
            raise ValueError(
                "Batch key arity mismatch: "
                f"expected {len(batch_columns)} values, got {len(batch_values)}. "
                "Cannot attach complete batch provenance."
            )

        result = diagnostics.copy()
        for column, value in zip(batch_columns, batch_values):
            while column in result.columns:
                column = f"batch_{column}"
            result[column] = [value] * len(result)
        return result

    def main(self) -> None:
        """Run the CLI workflow from input loading to output writing.

        Returns:
            None.

        Examples:
            .. code-block:: python

                from argparse import Namespace
                cli = BalanceCLI(Namespace(method="ipw"))
                callable(cli.main)
                # True
        """
        # update all the objects from self attributes
        (
            transformations,
            formula,
            penalty_factor,
            one_hot_encoding,
            max_de,
            lambda_min,
            lambda_max,
            num_lambdas,
            weight_trimming_mean_ratio,
            sample_cls,
            sample_package_name,
            sample_package_version,
        ) = (
            self._transformations,
            self._formula,
            self._penalty_factor,
            self._one_hot_encoding,
            self._max_de,
            self._lambda_min,
            self._lambda_max,
            self._num_lambdas,
            self._weight_trimming_mean_ratio,
            self._sample_cls,
            self._sample_package_name,
            self._sample_package_version,
        )

        logger.info(
            "Running cli.main() using %s version %s"
            % (sample_package_name, sample_package_version)
        )

        # Logging arguments used by main:
        keys = (
            "transformations",
            "formula",
            "penalty_factor",
            "one_hot_encoding",
            "max_de",
            "lambda_min",
            "lambda_max",
            "num_lambdas",
            "weight_trimming_mean_ratio",
            "sample_cls",
            "sample_package_name",
            "sample_package_version",
        )
        values = (
            transformations,
            formula,
            penalty_factor,
            one_hot_encoding,
            max_de,
            lambda_min,
            lambda_max,
            num_lambdas,
            weight_trimming_mean_ratio,
            sample_cls,
            sample_package_name,
            sample_package_version,
        )
        main_config = dict(zip(keys, values))
        logger.info("Attributes used by main() for running adjust: %s" % main_config)

        # Fail before weighting rather than after it.
        self._check_output_destinations()

        # Load and check input
        input_df = self.load_and_check_input()
        self.check_input_columns(input_df.columns)

        # Run process_batch on input_df, and adjustment arguments
        if self.has_batch_columns():
            results = []
            diagnostics = []
            batch_columns = self.batch_columns()
            missing_batch_columns = (
                input_df[batch_columns]
                .columns[input_df[batch_columns].isna().any()]
                .tolist()
            )
            if missing_batch_columns:
                raise ValueError(
                    f"batch columns contain missing values: {missing_batch_columns}. "
                    "Fill batch keys before weighting."
                )
            single_batch_column = len(batch_columns) == 1
            grouper = batch_columns[0] if single_batch_column else batch_columns
            for batch_name, batch_df in input_df.groupby(grouper, observed=True):
                logger.info("Running weighting for batch = %s " % str(batch_name))
                processed = self.process_batch(
                    batch_df,
                    transformations,
                    formula,
                    penalty_factor,
                    one_hot_encoding,
                    max_de,
                    lambda_min,
                    lambda_max,
                    num_lambdas,
                    weight_trimming_mean_ratio,
                    sample_cls,
                    sample_package_name,
                )
                results.append(processed["adjusted"])
                # A tuple can be the value of a single grouping column.
                batch_values = (
                    (batch_name,)
                    if single_batch_column or not isinstance(batch_name, tuple)
                    else batch_name
                )
                diagnostics.append(
                    self._with_batch_columns(
                        processed["diagnostics"], batch_columns, batch_values
                    )
                )
                logger.info("Done processing batch %s" % str(batch_name))

            if results:
                output_df = pd.concat(results)
                diagnostics_df = pd.concat(diagnostics)
            else:
                output_df = input_df.iloc[:0]
                diagnostics_df = self._with_batch_columns(
                    pd.DataFrame(columns=["metric", "var", "val"]),
                    batch_columns,
                    (None,) * len(batch_columns),
                )
        else:
            processed = self.process_batch(
                input_df,
                transformations,
                formula,
                penalty_factor,
                one_hot_encoding,
                max_de,
                lambda_min,
                lambda_max,
                num_lambdas,
                weight_trimming_mean_ratio,
                sample_cls,
                sample_package_name,
            )
            output_df = processed["adjusted"]
            diagnostics_df = processed["diagnostics"]

        logger.info("Done fitting the model, writing output")
        # Remove unneeded rows and columns
        if output_df.columns.empty:
            output_df = input_df.iloc[:0]
        output_df = self.adapt_output(output_df)

        # Write output
        self.write_outputs(output_df, diagnostics_df)


def add_arguments_to_parser(parser: ArgumentParser) -> ArgumentParser:
    """Register CLI arguments on an argparse parser.

    Args:
        parser: Parser to add arguments to.

    Returns:
        The parser instance with CLI arguments registered.

    Examples:
        .. code-block:: python

            from argparse import ArgumentParser
            parser = add_arguments_to_parser(ArgumentParser())
            isinstance(parser, ArgumentParser)
            # True
    """
    parser.add_argument(
        "--input_file",
        type=partial(_path_arg, arg_name="--input_file"),
        required=True,
        help="Path to input sample/target",
    )
    parser.add_argument(
        "--output_file",
        type=partial(_path_arg, arg_name="--output_file"),
        required=True,
        help="Path to write output weights",
    )
    parser.add_argument(
        "--diagnostics_output_file",
        type=partial(_path_arg, arg_name="--diagnostics_output_file"),
        required=False,
        help="Path to write adjustment diagnostics",
    )
    parser.add_argument(
        "--method",
        type=_method_arg,
        default="ipw",
        help=f"Method to use for weighting: {_supported_methods_help()} [default=ipw]",
    )
    parser.add_argument(
        "--sample_column",
        type=partial(_non_empty_str_arg, arg_name="--sample_column"),
        default="is_respondent",
        help="Column indicating sample membership [default=is_respondent]",
    )
    parser.add_argument(
        "--id_column",
        type=partial(_non_empty_str_arg, arg_name="--id_column"),
        default="id",
        help="Column that identifies units [default=id]",
    )
    parser.add_argument(
        "--weight_column",
        type=partial(_non_empty_str_arg, arg_name="--weight_column"),
        default="weight",
        help="Column that identifies weights of samples [default=weight]",
    )
    parser.add_argument(
        "--covariate_columns",
        type=partial(_csv_columns_arg, arg_name="--covariate_columns"),
        required=True,
        help="Set of columns used for adjustment",
    )
    parser.add_argument(
        "--outcome_columns",
        type=partial(_csv_columns_arg, arg_name="--outcome_columns"),
        required=False,
        default=None,
        help=(
            "Comma-separated columns used as outcomes. If not supplied, "
            "columns that are not id, weight, or covariates are placed into "
            "ignored_columns (carried through but not used in adjustment)."
        ),
    )
    parser.add_argument(
        "--covariate_columns_for_diagnostics",
        type=partial(_csv_columns_arg, arg_name="--covariate_columns_for_diagnostics"),
        required=False,
        default=None,
        help="Set of columns used for diagnostics reporting (if not supplied the default is None, which means to use all columns from --covariate_columns)",
    )
    parser.add_argument(
        "--rows_to_keep_for_diagnostics",
        required=False,
        default=None,
        help="A string with a condition for filtering rows (to be used for diagnostics reporting). \
             The condition should be based on the list of covariate_columns and result in a bool pd.Series \
             (e.g.: 'is_married' or 'is_married & age >= 18', etc.) \
             (if not supplied the default is None, which means to use all rows without filtering",
    )
    parser.add_argument(
        "--weights_impact_on_outcome_method",
        required=False,
        default="t_test",
        help=(
            "Method for outcome-weight impact diagnostics (default: t_test). "
            "Set to 'none' to disable or 't_test' to compare y*w0 vs y*w1."
        ),
    )
    parser.add_argument(
        "--batch_columns",
        type=partial(_csv_columns_arg, arg_name="--batch_columns"),
        required=False,
        help="Set of columns used to indicate batches of data",
    )
    parser.add_argument(
        "--keep_columns",
        type=partial(_csv_columns_arg, arg_name="--keep_columns"),
        required=False,
        help=(
            "Comma-separated columns to include in the output csv file. "
            "The output will be subsetted to only these columns."
        ),
    )
    parser.add_argument(
        "--keep_row_column",
        type=partial(_non_empty_str_arg, arg_name="--keep_row_column"),
        required=False,
        help="Column indicating which rows we include in the output csv file",
    )
    parser.add_argument(
        "--sep_input_file",
        type=partial(_single_character_arg, arg_name="--sep_input_file"),
        required=False,
        default=",",
        help="A 1 character for indicating the delimiter for the input file. If not supplied it defaults to a comma (,)",
    )
    parser.add_argument(
        "--na_values",
        required=False,
        default=None,
        help=(
            "Comma-separated strings to read as missing in the input file, "
            "replacing pandas' default list (which includes NA, NULL, NaN, "
            "and N/A). Empty fields are always missing. The list applies "
            "to --na_values_columns, or to every column if that is not set. "
            "For example, --na_values NULL,null --na_values_columns country "
            "keeps the country code NA (Namibia) as a value. 'None' here is a "
            "string to read as missing, not a way to unset this option. If "
            "not supplied, pandas' defaults apply to every column."
        ),
    )
    parser.add_argument(
        "--na_values_columns",
        type=partial(_csv_columns_arg, arg_name="--na_values_columns"),
        required=False,
        default=None,
        help=(
            "Comma-separated columns that use --na_values; other columns keep "
            "pandas' default missing-value strings. Requires --na_values. If "
            "not supplied, --na_values applies to every column."
        ),
    )
    parser.add_argument(
        "--sep_output_file",
        type=partial(_single_character_arg, arg_name="--sep_output_file"),
        required=False,
        default=",",
        help="A 1 character for indicating the delimiter for the output file. If not supplied it defaults to a comma (,)",
    )
    parser.add_argument(
        "--sep_diagnostics_output_file",
        type=partial(_single_character_arg, arg_name="--sep_diagnostics_output_file"),
        required=False,
        default=",",
        help="A 1 character for indicating the delimiter for the diagnostics output file. If not supplied it defaults to a comma (,)",
    )
    parser.add_argument(
        "--no_output_header",
        default=False,
        action="store_true",
        help="Turn off header in the output csv file",
    )
    # TODO: Identify conditions for weighting failure or remove this argument entirely
    parser.add_argument(
        "--succeed_on_weighting_failure",
        action="store_true",
        help=(
            "If adjustment fails (e.g. because the input data has too few "
            "rows), then do not fail, but instead return the input data with "
            "all weights null"
        ),
    )
    parser.add_argument(
        "--max_de",
        type=_float_or_none,
        required=False,
        default=1.5,
        help=(
            "Upper bound for the design effect of the computed weights. "
            "If not supplied it defaults to 1.5. If set to 'None', then it uses 'lambda_1se'. "
            "Only used if method is ipw or CBPS."
        ),
    )
    parser.add_argument(
        "--lambda_min",
        type=float,
        required=False,
        default=1e-05,
        help=(
            "Lower bound (least penalized) for the L1 penalty range searched over in ipw."
            "Only used if method is ipw."
            "If not supplied it defaults to 1e-05."
        ),
    )
    parser.add_argument(
        "--lambda_max",
        type=float,
        required=False,
        default=10,
        help=(
            "Upper bound (most penalized) for the L1 penalty range searched over in ipw."
            "Only used if method is ipw."
            "If not supplied it defaults to 10."
        ),
    )
    parser.add_argument(
        "--num_lambdas",
        type=_positive_int_arg,
        required=False,
        default=250,
        help=(
            "Number of elements searched over in the L1 penalty range in ipw."
            "Only used if method is ipw."
            "If not supplied it defaults to 250."
        ),
    )
    parser.add_argument(
        "--penalty_factor",
        type=_penalty_factor_arg,
        required=False,
        default=None,
        help=(
            "Penalty factors used by IPW model-matrix regularization. "
            "Accepts either a comma-separated list (for example '0,1,1') "
            "or a JSON list (for example '[0, 1, 1]'). The number of values "
            "must match the formula list when formula is supplied as a list. "
            "If omitted, all terms use the default penalty."
        ),
    )
    parser.add_argument(
        "--ipw_logistic_regression_kwargs",
        required=False,
        help=(
            "A valid JSON object string of keyword arguments forwarded to sklearn.linear_model.LogisticRegression "
            'when using the ipw method. For example: \'{"solver": "liblinear", "max_iter": 500}\'. '
            "Ignored for other methods."
        ),
    )
    parser.add_argument(
        "--weight_trimming_mean_ratio",
        type=_float_or_none,
        required=False,
        default=20.0,
        help=(
            "The ratio according to which weights are trimmed from above by mean(weights) * ratio. "
            "Defaults to 20. "
            "Used only for CBPS and ipw."
            "For ipw this is only used if max_de is set to 'None',otherwise, the trimming ratio is chosen by the algorithm."
        ),
    )
    parser.add_argument(
        "--one_hot_encoding",
        type=str,
        default="True",
        required=False,
        help=(
            "Set the value of the one_hot_encoding parameter. Accepts a string with one a value of 'True' or 'False' (treats it as a bool). Default is 'True'"
        ),
    )
    parser.add_argument(
        "--transformations",
        type=_transformations_arg,
        default="default",
        required=False,
        help=(
            "Define the transformations for the covariates. Use 'None' for no "
            "transformations or 'default' for default transformations."
        ),
    )
    parser.add_argument(
        "--formula",
        type=_formula_arg,
        default=None,
        required=False,
        help=(
            "The formula of the model matrix (in ipw or cbps). If None "
            "(default), the formula is set to an additive formula using all "
            'covariates. Pass a JSON list (for example, \'["age", "gender"]\') '
            "to build and concatenate multiple model-matrix formula terms."
        ),
    )
    parser.add_argument(
        "--return_df_with_original_dtypes",
        action="store_true",
        help=(
            "Attempt to restore the original input column dtypes in the output. "
            "The weight column keeps its computed dtype, with a warning, if the "
            "original dtype cannot represent all output weights exactly."
        ),
    )
    parser.add_argument(
        "--standardize_types",
        type=str,
        default="True",
        required=False,
        help=(
            "Control the standardize_types argument in Sample.from_frame (which is used on the files read by the cli)"
            "The default is True. It is generally not advised to use False since this step is needed to deal with converting input types that are not supported by various functions."
            "For example, if a column of Int64 has pandas.NA, it could fail on various functions. Current default (True) will turn that column into float64"
            "(the pandas.NA will be converted into numpy.nan)."
            "Setting the current flag to 'False' might lead to failures. The advantage is that it would keep most columns dtype as is"
            " (which might be helpful for some downstream operations that assume the output dtypes are the same as the input dtypes)."
            "NOTE: regardless if this flag is set to true or false, the weight column will be turned into a float64 type anyway."
        ),
    )

    return parser


def make_parser() -> ArgumentParser:
    """Create and return the CLI argument parser.

    Returns:
        A configured ``ArgumentParser`` for the balance CLI.

    Examples:
        .. code-block:: python

            parser = make_parser()
            isinstance(parser, ArgumentParser)
            # True
    """
    parser = ArgumentParser()
    parser = add_arguments_to_parser(parser)
    return parser


def main() -> None:
    """Entry point for the balance CLI.

    Returns:
        None.

    Examples:
        .. code-block:: python

            callable(main)
            # True
    """
    parser: ArgumentParser = make_parser()
    args: Namespace = parser.parse_args()
    cli = BalanceCLI(args)
    cli.update_attributes_for_main_used_by_adjust()
    cli.main()


if __name__ == "__main__":
    main()
