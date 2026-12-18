# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.


from __future__ import annotations

import ast
import io
import logging
import re
import tokenize
from typing import Any, cast, Collection, Dict, List, Mapping, Optional, Tuple, Union

import numpy as np
import numpy.typing as npt
import pandas as pd
from balance.utils.data_transformation import (
    add_na_indicator,
    add_na_indicator_to_combined,
    NA_INDICATOR_PREFIX,
    NA_INDICATOR_TOKEN_PATTERN,
)
from balance.utils.input_validation import (
    _assert_type,
    _isinstance_sample,
    choose_variables,
)
from balance.utils.pandas_utils import (
    _concat_rows,
    _make_df_column_names_unique,
    _sorted_unique_categories,
)
from pandas.api.types import (
    is_bool_dtype,
    is_numeric_dtype,
    is_object_dtype,
    is_string_dtype,
)
from patsy.builtins import C
from patsy.contrasts import ContrastMatrix
from patsy.eval import EvalFactor
from patsy.highlevel import dmatrix, ModelDesc
from patsy.missing import NAAction
from scipy.sparse import csc_matrix, diags, hstack, spmatrix
from sklearn.preprocessing import StandardScaler

logger: logging.Logger = logging.getLogger(__package__)


def _ordered_unique_missing_columns(
    requested_columns: list[str], existing_columns: pd.Index
) -> list[str]:
    """Return missing requested columns (deduplicated, original order preserved)."""
    existing_set = set(existing_columns)
    return [col for col in dict.fromkeys(requested_columns) if col not in existing_set]


def formula_generator(variables: List[str], formula_type: str = "additive") -> str:
    """Create a formula for the model matrix.

    Args:
        variables: list with names of variables (as strings) to combine into a formula
        formula_type (str, optional): how to construct the formula. Currently only "additive" is supported. Defaults to "additive".

    Raises:
        Exception: "This formula type is not supported.'" "Please provide a string formula"

    Returns:
        str: A string representing the formula
    """
    if formula_type == "additive":
        rhs_formula = " + ".join(sorted(variables, reverse=True))
    else:
        raise ValueError(
            "This formula type is not supported.'Please provide a string formula"
        )

    logger.debug(f"Model default formula: {rhs_formula}")
    return rhs_formula


def dot_expansion(formula: str, variables: List[str]) -> str:
    """Build a formula string by replacing "." with "summing" all the variables,
    If no dot appears, returns the formula as is.

    This function is named for the 'dot' operators in R, where a formula given
    as ' ~ .' means "use all variables in dataframe.

    Args:
        formula: The formula to expand.
        variables (List): List of all variables in the dataframe we build the formula for.

    Raises:
        TypeError: If variables is None or is not a list.
        ValueError: If formula tokenization fails, or a standalone dot requires
            expansion but no variables are supplied.

    Returns:
        A string formula replacing the '.'' with all variables in variables.
        If no '.' is present, then the original formula is returned as is.
    """
    if variables is None:
        raise TypeError(
            "Variables should not be empty. Please provide a list of strings."
        )

    if not isinstance(variables, list):
        raise TypeError(
            "Variables should be a list of strings and have to be included."
            "Please provide a list of your variables. If you would like to use all variables in"
            "a dataframe, insert variables = list(df.columns)"
        )
    if formula.find(".") == -1:
        return formula
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(formula).readline))
    except (tokenize.TokenError, IndentationError) as exc:
        raise ValueError(
            f"Invalid formula {formula!r}: tokenization failed. "
            "Check quotes, brackets, and indentation."
        ) from exc
    lines = formula.splitlines(keepends=True)
    positions = [
        sum(len(line) for line in lines[: token.start[0] - 1]) + token.start[1]
        for index, token in enumerate(tokens[:-1])
        if token.type == tokenize.OP
        and token.string == "."
        and (
            index == 0
            or (
                tokens[index - 1].type
                not in (tokenize.NAME, tokenize.NUMBER, tokenize.STRING)
                and tokens[index - 1].string not in (")", "]", "}")
            )
        )
        and tokens[index + 1].type
        not in (tokenize.NAME, tokenize.NUMBER, tokenize.STRING)
        and tokens[index + 1].string not in ("(", "[", "{")
    ]
    if positions and not variables:
        raise ValueError(
            "Cannot expand a standalone '.' without variables. "
            "Provide a non-empty list of variables or use an explicit formula."
        )
    dot = "(" + "+".join(variables) + ")"
    for position in reversed(positions):
        formula = formula[:position] + dot + formula[position + 1 :]
    return formula


class one_hot_encoding_greater_2:
    """
    This class creates a special encoding for factor variable to be used in a LASSO model.
    For variables with exactly two levels using this in dmatrix will only keep one level, i.e.
    will create one column with a 0 or 1 indicator for one of the levels. The level kept will
    be the second one, based on loxicographical order of the levels.
    For variables with more than 2 levels, using this in dmatrix will keep all levels
    as columns of the matrix.

    References:
    1. More about this encoding:
    # https://stats.stackexchange.com/questions/69804/group-categorical-variables-in-glmnet/107958#107958
    3. Source code: adaptation of
    # https://patsy.readthedocs.io/en/latest/categorical-coding.html
    """

    def __init__(self, reference: int = 0) -> None:
        self.reference = reference

    def code_with_intercept(self, levels: List[Any]) -> ContrastMatrix:
        if len(levels) == 2:
            eye = np.eye(len(levels) - 1)
            contrasts = np.vstack(
                (
                    eye[: self.reference, :],
                    np.zeros((1, len(levels) - 1)),
                    eye[self.reference :, :],
                )
            )
            suffixes = [
                f"[{level}]"
                for level in levels[: self.reference] + levels[self.reference + 1 :]
            ]
            contrasts_mat = ContrastMatrix(contrasts, suffixes)
        else:
            contrasts_mat = ContrastMatrix(
                np.eye(len(levels)), [f"[{level}]" for level in levels]
            )
        return contrasts_mat

    def code_without_intercept(self, levels: List[Any]) -> ContrastMatrix:
        return self.code_with_intercept(levels)


def process_formula(
    formula: str, variables: list[str], factor_variables: list[str] | None = None
) -> ModelDesc:
    """Prepare a formula to build a model matrix.

    1. Expand ``.`` notation using ``dot_expansion``.
    2. Remove the intercept. For IPW, scikit-learn adds it during fitting.
    3. If ``factor_variables`` is provided, apply ``one_hot_encoding_greater_2``
       to those variables.

    Args:
        formula: A string representing the formula
        variables (List): list of all variables to include (usually all variables in data)
        factor_variables: list of names of factor variables that we use
            one_hot_encoding_greater_2 for. Note that these should be also
            part of variables.
            Default is None, in which case no special contrasts are
            applied (using patsy defaults). one_hot_encoding_greater_2
            creates one-hot-encoding for all categorical variables with
            more than 2 categories (i.e. the number of columns will
            be equal to the number of categories), and only 1
            column for variables with 2 levels (treatment contrast).

    Raises:
        Exception: "Not all factor variables are contained in variables"

    Returns:
        a ModelDesc object to build a model matrix using patsy.dmatrix.
    """
    # Check all factor variables are in variables:
    if (factor_variables is not None) and (not set(factor_variables) <= set(variables)):
        raise ValueError("Not all factor variables are contained in variables")

    formula = dot_expansion(formula, variables)
    # Remove the intercept since it is added by sklearn/cbps
    formula = formula + " -1"
    desc = ModelDesc.from_formula(formula)

    if factor_variables is not None:
        # We use one_hot_encoding_greater_2 for building the model matrix for factor_variables
        # Reference: https://patsy.readthedocs.io/en/latest/categorical-coding.html
        for i, term_i in enumerate(desc.rhs_termlist):
            for j, factor_j in enumerate(term_i.factors):
                if factor_j.code in factor_variables:
                    var = desc.rhs_termlist[i].factors[j].code
                    desc.rhs_termlist[i].factors[
                        j
                    ].code = f"C({var}, one_hot_encoding_greater_2)"

    return desc


def _stringify_categorical_values(series: pd.Series) -> pd.Series:
    """Return a categorical series with string labels for patsy.

    ``patsy`` uses ``repr``-like labels for some non-string categorical levels
    (notably pandas ``Interval`` objects), which can make downstream column
    names unnecessarily verbose and inconsistent with equivalent object/string
    inputs. Converting the observed values to strings before ``dmatrix`` keeps
    level labels stable.

    The return value keeps categorical dtype so patsy can still see unused
    levels after row filtering. When stringification is one-to-one, categories
    are renamed directly. When distinct Python objects stringify to the same
    value (for example ``1`` and ``"1"``), the values are stringified and then
    rebuilt as a categorical series with the de-duplicated string category list;
    this avoids pandas' category-uniqueness constraint while preserving the
    intended level set as far as string labels can represent it.

    Args:
        series: A pandas Series with ``CategoricalDtype``. Missing values,
            index, name, category order, and the categorical ``ordered`` flag
            are preserved.

    Returns:
        A categorical Series whose category labels are strings. If multiple
        original categories share the same string representation, the returned
        categories are the first-seen de-duplicated string labels.

    Examples:
        >>> import pandas as pd
        >>> intervals = pd.cut(pd.Series([0.1, 0.4]), [0, 0.25, 0.5])
        >>> print("before:", type(intervals.cat.categories[0]).__name__)
        before: Interval
        >>> out = _stringify_categorical_values(intervals)
        >>> print("after:", type(out.cat.categories[0]).__name__)
        after: str
        >>> out.cat.categories.tolist() == [str(x) for x in intervals.cat.categories]
        True
        >>> duplicate = pd.Series(
        ...     pd.Categorical([1, "1"], categories=[1, "1", 2], ordered=True)
        ... )
        >>> out = _stringify_categorical_values(duplicate)
        >>> out.cat.categories.tolist()
        ['1', '2']
        >>> out.cat.ordered
        True
    """
    if not isinstance(series.dtype, pd.CategoricalDtype):
        raise TypeError(
            "_stringify_categorical_values expects a pandas Series with "
            "CategoricalDtype"
        )

    stringified_categories = [str(category) for category in series.cat.categories]
    if len(set(stringified_categories)) == len(stringified_categories):
        return series.cat.rename_categories(stringified_categories)

    values = series.astype(object)
    missing = values.isna()
    values.loc[~missing] = values.loc[~missing].map(str)
    deduped_categories = list(dict.fromkeys(stringified_categories))
    return pd.Series(
        pd.Categorical(
            values, categories=deduped_categories, ordered=series.cat.ordered
        ),
        index=series.index,
        name=series.name,
    )


class _FrozenCategoricalFactor(EvalFactor):
    """Apply frozen category levels after evaluating the original expression."""

    def __init__(self, factor: EvalFactor, levels: list[Any]) -> None:
        super().__init__(factor.code, factor.origin)
        self.levels = levels

    def eval(self, memorize_state: dict[str, Any], data: Any) -> Any:
        return C(super().eval(memorize_state, data), levels=self.levels)


def _freeze_factor_levels(model_desc: ModelDesc, levels: dict[str, list[Any]]) -> None:
    for term in model_desc.rhs_termlist:
        term.factors = tuple(
            (
                _FrozenCategoricalFactor(factor, levels[factor.code])
                if factor.code in levels
                else factor
            )
            for factor in term.factors
        )


def _schema_factor_levels(
    model_desc: ModelDesc, state: dict[str, Any] | None, data: pd.DataFrame
) -> dict[str, list[Any]]:
    if state is None:
        return {}
    if "factor_levels" in state:
        return state["factor_levels"]
    levels: dict[str, list[Any]] = {}
    for term in model_desc.rhs_termlist:
        for factor in term.factors:
            expression = ast.parse(factor.code, mode="eval").body
            column = expression.id if isinstance(expression, ast.Name) else None
            if (
                isinstance(expression, ast.Call)
                and isinstance(expression.func, ast.Name)
                and expression.func.id == "C"
                and expression.args
                and not any(keyword.arg == "levels" for keyword in expression.keywords)
            ):
                argument = expression.args[0]
                if isinstance(argument, ast.Name):
                    column = argument.id
            if column in state["category_levels"] and not is_bool_dtype(data[column]):
                levels[factor.code] = [
                    value.item() if isinstance(value, np.generic) else value
                    for value in state["category_levels"][column]
                ]
    return levels


class _RecordFormulaDrops(NAAction):
    """Record positional omission masks and factor diagnostics before patsy drops."""

    def __init__(self) -> None:
        super().__init__(on_NA="drop")
        self.missing_rows: np.ndarray | None = None
        self.missing_factors: list[dict[str, Any]] = []

    def handle_NA(
        self, values: list[np.ndarray], is_NAs: list[np.ndarray], origins: list[Any]
    ) -> list[np.ndarray]:
        if is_NAs:
            self.missing_rows = np.logical_or.reduce(is_NAs)
        self.missing_factors = [
            {
                "factor": (
                    origin.relevant_code()[:200] if origin is not None else "unknown"
                ),
                "count": int(mask.sum()),
                "positions": np.flatnonzero(mask)[:5].tolist(),
                "evaluated_values": [
                    repr(value[i])[:100] for i in np.flatnonzero(mask)[:5]
                ],
            }
            for value, mask, origin in zip(values, is_NAs, origins)
            if mask.any()
        ]
        return super().handle_NA(values, is_NAs, origins)


def _warn_formula_drops(
    df: pd.DataFrame, formula: str, columns: list[str], action: _RecordFormulaDrops
) -> None:
    """Log counts and bounded row/column/input diagnostics for formula omissions."""
    missing_rows = _assert_type(action.missing_rows)
    positions = np.flatnonzero(missing_rows)
    examples = [
        {
            "position": int(position),
            "index": repr(df.index[position])[:100],
            "input_values": {
                str(column)[:80]: repr(value)[:100]
                for column, value in df.iloc[position, :8].items()
            },
        }
        for position in positions[:5]
    ]
    logger.warning(
        "Formula %r dropped %d of %d rows due to missing values. "
        "Missing factors (%d; first 8): %s. Matrix columns (%d; first 20): %s. "
        "Dropped row examples (first 5; positions are zero-based; first 8 input columns): %s.",
        formula[:500],
        len(positions),
        len(df),
        len(action.missing_factors),
        action.missing_factors[:8],
        len(columns),
        [column[:100] for column in columns[:20]],
        examples,
    )


def build_model_matrix(
    df: pd.DataFrame,
    formula: str = ".",
    factor_variables: List[str] | None = None,
    return_sparse: bool = False,
    preprocessing_state: dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Build a model matrix from a formula (using patsy.dmatrix).

    Formula-generated missing values drop rows, with a logged warning identifying
    missing factors, matrix columns, original row labels and positions, and
    bounded input/evaluated-value examples. ``row_positions`` identifies retained
    rows positionally, including duplicate labels. Callers combining formula
    blocks must use their common retained rows and filter weights/outcomes using
    the same positions. No caller input is changed.

    For example, ``build_model_matrix(pd.DataFrame({"x": [-1., 4.]}),
    formula="I(x ** (1/2))")`` warns about row 0 and returns value 2 with
    ``row_positions=[1]``.

    Args:
        df (pd.DataFrame): The data from which to create the model matrix (pandas dataframe)
        formula (str, optional): a string representing the formula to use for building the model matrix.
                Default is additive formula with all variables in df. Defaults to ".".
        factor_variables (LisOptional[List]t, optional): list of names of factor variables that we use
                         one_hot_encoding_greater_2 for.
                         Default is None, in which case no special contrasts are applied
                         (uses patsy defaults).
                         one_hot_encoding_greater_2 creates one-hot-encoding for all
                         categorical variables with more than 2 categories (i.e. the
                         number of columns will be equal to the number of categories), and only 1
                         column for variables with 2 levels (treatment contrast).
        return_sparse (bool, optional): whether to return a sparse matrix using scipy.sparse.csc_matrix. Defaults to False.
        preprocessing_state: Optional fit-time schema supplied by ``model_matrix``
            after preparing replay data. It preserves which categorical columns
            were stringified at fit time. For example, ``model_matrix`` forwards
            ``training["preprocessing_state"]`` here when reusing a fitted schema.

    Raises:
        Exception: "Variable names cannot contain characters '[' or ']'"
        Exception: "Not all factor variables are contained in df"

    Returns:
        Dict[str, Any]: A dictionary with the encoded matrix and row metadata.

        * ``model_matrix`` is a DataFrame or ``csc_matrix`` depending on
          ``return_sparse``. Its columns are sorted by name.
        * ``model_matrix_columns`` lists the column names separately because
          sparse matrices do not retain them.
        * ``row_positions`` records retained positions in the input DataFrame
          for aligning formula blocks, weights, and outcomes.

        See the `discussion of sparse matrix column names
        <https://stackoverflow.com/questions/35086940/how-can-i-give-row-and-column-names-to-scipys-csr-matrix>`_.
    """
    variables = list(df.columns)

    bracket_variables = [v for v in variables if ("[" in v) or ("]" in v)]
    if len(bracket_variables) > 0:
        raise ValueError(
            "Variable names cannot contain characters '[' or ']'"
            f"because patsy uses them to denote one-hot encoded categoricals: ({bracket_variables})"
        )

    # Check all factor variables are in variables:
    if factor_variables is not None:
        if not (set(factor_variables) <= set(variables)):
            raise ValueError("Not all factor variables are contained in df")

    model_desc = process_formula(formula, variables, factor_variables)
    # Keep patsy-specific dtype coercions local to this call. ``model_matrix``
    # may be called repeatedly with Sample-backed frames, and leaking the
    # conversions below back to the caller can drop unused categorical levels
    # needed by later calls (for example after ``add_na=False`` row drops).
    coerced_columns: Dict[str, pd.Series] = {}
    for x in df.columns:
        values = df[x]
        if is_numeric_dtype(values) and not is_bool_dtype(values):
            # dmatrix cannot get Int64Dtype as data type.
            # Hence converting all numeric columns to float64.
            coerced_columns[x] = values.astype("float64")
        elif isinstance(values.dtype, pd.CategoricalDtype):
            if (
                preprocessing_state is None
                or x in preprocessing_state["stringify_categoricals"]
            ):
                coerced_columns[x] = _stringify_categorical_values(values)
        elif (
            is_bool_dtype(values)
            and values.dtype != np.dtype(bool)
            and not values.hasnans
        ):
            # Patsy needs a NumPy dtype while formulas still need Boolean operands.
            coerced_columns[x] = values.astype(bool)

    if coerced_columns:
        df = df.assign(**coerced_columns)

    frozen_levels = _schema_factor_levels(model_desc, preprocessing_state, df)
    _freeze_factor_levels(model_desc, frozen_levels)
    na_action = _RecordFormulaDrops()
    X_matrix = dmatrix(
        model_desc, data=df, return_type="dataframe", NA_action=na_action
    )
    categorical_infos = {
        factor.code: info.categories
        for factor, info in X_matrix.design_info.factor_infos.items()
        if info.type == "categorical"
    }
    factor_levels = {
        code: [
            value.item() if isinstance(value, np.generic) else value for value in levels
        ]
        for code, levels in categorical_infos.items()
    }
    if any(
        isinstance(value, np.generic)
        for levels in categorical_infos.values()
        for value in levels
    ):
        _freeze_factor_levels(model_desc, factor_levels)
        X_matrix = dmatrix(
            model_desc, data=df, return_type="dataframe", NA_action=na_action
        )
    unsupported_stateful_formulas = [
        factor.code
        for factor, info in X_matrix.design_info.factor_infos.items()
        if info.state.get("transforms")
    ]
    # Sorting the output in order to eliminate edge cases that cause column order to be stochastic
    X_matrix = X_matrix.sort_index(axis=1)
    logger.debug(f"X_matrix shape: {X_matrix.shape}")
    X_matrix_columns = list(X_matrix.columns)
    row_positions = (
        np.arange(len(df))
        if na_action.missing_rows is None
        else np.flatnonzero(~na_action.missing_rows)
    )
    if len(row_positions) != len(df):
        _warn_formula_drops(df, formula, X_matrix_columns, na_action)
    if return_sparse:
        X_matrix = csc_matrix(X_matrix)

    return {
        "model_matrix": X_matrix,
        "model_matrix_columns": X_matrix_columns,
        "row_positions": row_positions,
        "unsupported_stateful_formulas": unsupported_stateful_formulas,
        "factor_levels": factor_levels,
    }


def _concat_frames(
    sample_df: pd.DataFrame, target_df: pd.DataFrame | None
) -> pd.DataFrame:
    """Return a combined DataFrame from sample/target, skipping empty inputs.

    Args:
        sample_df: The sample DataFrame.
        target_df: The optional target DataFrame.

    Returns:
        A DataFrame containing the concatenated rows or a copy of the single
        non-empty frame. When both are empty, the sample's schema is preserved.
    """
    if target_df is None or target_df.empty:
        return sample_df.copy()
    if sample_df.empty:
        return target_df.copy()
    return _concat_rows((sample_df, target_df))


def _prepare_input_model_matrix(
    sample: pd.DataFrame | Any,
    target: pd.DataFrame | Any | None = None,
    variables: List[str] | None = None,
    add_na: bool = True,
    fix_columns_names: bool = True,
    preserve_raw_values: bool = False,
    categorical_na_markers: Mapping[str, str] | None = None,
    preprocessing_state: dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Helper function to model_matrix. Prepare and check input of sample and target:
        - Choose joint variables to sample and target (or by given variables)
        - Extract sample and target dataframes
        - Concat dataframes together
        - Add na indicator if required.

    Args:
        sample (pd.DataFrame | Any): Input sample data as either a
            ``pandas.DataFrame`` or a ``Sample`` object from
            ``balance.sample_class`` (recognized via ``_isinstance_sample``).
        target (pd.DataFrame | Any | None, optional): Optional target data as
            either a ``DataFrame`` or a ``Sample`` object. If provided, the
            model-matrix inputs are prepared from a sample/target union of
            variables and rows. Defaults to None.
        variables (List[str] | None, optional): Variables to use from both
            inputs. If provided, `choose_variables` validates that each
            requested variable exists in both sample and target (when target is
            supplied), otherwise it raises ``ValueError``. For ``Sample``
            inputs, this validation/inference is based on covariate names
            (``sample.covars().names()``), not all raw ``._df`` columns. If
            None, variables are inferred by `choose_variables`.
        add_na (bool, optional): If True, add NA indicator columns before
            model-matrix creation. If False, drop rows containing missing
            values; this can raise ``ValueError`` if dropping rows empties the
            sample or target. Defaults to True.
        fix_columns_names (bool, optional): Whether to sanitize column names by
            replacing non-word characters with ``_`` and making duplicate names
            unique. Defaults to True.
        categorical_na_markers (Mapping[str, str] | None, optional): Labels for
            missing values by categorical column. Defaults to labels chosen from
            the data, which keep a literal ``"_NA"`` value separate from missing
            values.
        preprocessing_state (dict[str, Any] | None, optional): Fit-time state
            for replay. Its stored raw column order reproduces the fit-time
            suffixes when sanitized names collide. Defaults to None.

    Raises:
        ValueError: If requested ``variables`` are not present in the
            provided input frame(s) (and in both sample and target when target
            is supplied), if variables contain ``[`` or ``]``, or if
            ``add_na=False`` drops all rows from sample/target, or if
            sample has zero rows.

    Returns:
        Dict[str, Any]: Prepared data and positional maps. 'all_data' contains the
            retained sample rows followed by target rows; 'sample_n' gives the
            retained sample count. 'sample_rows' and 'target_rows' identify those
            rows in their original caller frames, including raw-NA omissions.
    """
    variables = choose_variables(sample, target, variables=variables)
    fitted_state = preprocessing_state or {}
    fitted_raw_column_order = fitted_state.get("raw_column_order")
    fitted_add_na = fitted_state.get("add_na")
    if fitted_raw_column_order is not None and fix_columns_names:
        fitted_names = set(fitted_raw_column_order)
        missing_covariates = [
            col
            for col in _ordered_unique_missing_columns(
                fitted_raw_column_order, pd.Index(variables)
            )
            if fitted_add_na is False or not col.startswith(NA_INDICATOR_PREFIX)
        ]
        if missing_covariates:
            raise ValueError(
                f"Replay data is missing fit-time variables: {missing_covariates}."
            )
        # Replay must ignore unused inputs before detecting missing rows or
        # assigning suffixes to sanitization collisions.
        variables = [variable for variable in variables if variable in fitted_names]

    bracket_variables = [v for v in variables if ("[" in v) or ("]" in v)]
    if len(bracket_variables) > 0:
        raise ValueError(
            "Variable names cannot contain characters '[' or ']'"
            f"because patsy uses them to denote one-hot encoded categoricals: ({bracket_variables})"
        )

    if _isinstance_sample(sample):
        sample_df = sample._df
    else:
        sample_df = sample
    if sample_df.shape[0] == 0:
        raise ValueError("sample must have more than zero rows")
    # NOTE: .copy() not needed as it is copied anyway in _concat_frames
    sample_n = sample_df.shape[0]
    sample_df = sample_df.loc[:, variables]

    if target is None:
        target_df = None
    elif _isinstance_sample(target):
        target_df = target._df.loc[:, variables]
    else:
        target_df = target.loc[:, variables]

    sample_rows = np.arange(len(sample_df))
    target_rows = np.arange(0 if target_df is None else len(target_df))
    category_levels: Dict[str, List[Any]] = {}
    if add_na:
        # Build a combined frame so NA indicators reflect sample/target union
        # (target-only missingness should still add NA indicator columns).
        if categorical_na_markers is None:
            categorical_na_markers = _fit_categorical_na_markers(
                sample_df, target_df, ()
            )
        if preprocessing_state is not None:
            _reject_categorical_na_aliases(sample_df, target_df, categorical_na_markers)
        all_data = _concat_frames(sample_df, target_df)
        if preprocessing_state is not None and fitted_raw_column_order is None:
            _check_legacy_na_indicator_collisions(all_data, preprocessing_state)
        all_data = add_na_indicator(
            all_data,
            categorical_na_markers=categorical_na_markers,
            replace_val_bool=(
                False if preprocessing_state is None or fitted_add_na else None
            ),
        )
    else:
        sample_complete = sample_df.notna().all(axis=1).to_numpy()
        target_complete = (
            target_df.notna().all(axis=1).to_numpy()
            if target_df is not None
            else np.empty(0, dtype=bool)
        )
        if not (sample_complete.all() and target_complete.all()):
            logger.warning("Dropping all rows with NAs")
        target_was_all_na = False
        if target_df is not None and target_df.dropna(how="all").empty:
            target_was_all_na = True
            target_df = None
        all_data = _concat_frames(sample_df, target_df)
        if target_was_all_na:
            raise ValueError(
                "Dropping rows led to empty target. Consider using add_na=True to add "
                "NA indicator columns instead of dropping rows."
            )
        for column in all_data.columns:
            column_series = all_data[column]
            if isinstance(column_series.dtype, pd.CategoricalDtype):
                category_levels[column] = list(column_series.cat.categories)
            elif is_object_dtype(column_series) or is_string_dtype(column_series):
                category_levels[column] = list(column_series.dropna().unique())

        sample_rows = sample_rows[sample_complete]
        sample_df = sample_df.iloc[sample_complete]
        if sample_df.empty:
            raise ValueError(
                "Dropping rows led to empty sample. Consider using add_na=True to add "
                "NA indicator columns instead of dropping rows."
            )
        sample_n = sample_df.shape[0]
        if target_df is not None:
            target_rows = target_rows[target_complete]
            target_df = target_df.iloc[target_complete]
            if target_df.empty:
                raise ValueError(
                    "Dropping rows led to empty target. Consider using add_na=True to add "
                    "NA indicator columns instead of dropping rows."
                )
        if category_levels:
            for column, levels in category_levels.items():
                if preserve_raw_values and not isinstance(
                    all_data[column].dtype, pd.CategoricalDtype
                ):
                    continue
                if column in sample_df.columns:
                    sample_df = sample_df.assign(
                        **{column: pd.Categorical(sample_df[column], categories=levels)}
                    )
                if target_df is not None and column in target_df.columns:
                    target_df = target_df.assign(
                        **{column: pd.Categorical(target_df[column], categories=levels)}
                    )
        all_data = _concat_frames(sample_df, target_df)

    raw_column_order = None
    if fix_columns_names:
        if fitted_raw_column_order is not None:
            missing = _ordered_unique_missing_columns(
                fitted_raw_column_order, all_data.columns
            )
            all_data = all_data.assign(**dict.fromkeys(missing, False))
            all_data = all_data.loc[:, fitted_raw_column_order]
        raw_column_order = all_data.columns.tolist()
        all_data.columns = all_data.columns.str.replace(r"[^\w]", "_", regex=True)
        all_data = _make_df_column_names_unique(all_data)
        category_levels = {
            name: category_levels[raw_name]
            for raw_name, name in zip(raw_column_order, all_data.columns)
            if raw_name in category_levels
        }

    result = {
        "all_data": all_data,
        "sample_n": sample_n,
        "sample_rows": sample_rows,
        "target_rows": target_rows,
    }
    if preserve_raw_values and not add_na:
        result["category_levels"] = category_levels
    if categorical_na_markers:
        result["categorical_na_markers"] = categorical_na_markers
    if raw_column_order is not None:
        result["raw_column_order"] = raw_column_order
    return result


def _freeze_preprocessing_state(
    data: pd.DataFrame,
    formula: list[str],
    one_hot_encoding: bool,
    unsupported: list[str],
    *,
    stringify_categoricals: bool = True,
) -> dict[str, Any]:
    """Freeze pickle-safe labels/schema without retaining Patsy objects."""
    category_levels: dict[str, list[Any]] = {}
    stringified: list[str] = []
    for column in data.columns:
        values = data[column]
        if isinstance(values.dtype, pd.CategoricalDtype):
            levels = values.cat.categories.tolist()
            if stringify_categoricals:
                levels = list(dict.fromkeys(str(level) for level in levels))
                stringified.append(column)
            category_levels[column] = levels
        elif (
            is_object_dtype(values) or is_string_dtype(values) or is_bool_dtype(values)
        ):
            category_levels[column] = _sorted_unique_categories(values)
    return {
        "version": 1,
        "variables": data.columns.tolist(),
        "category_levels": category_levels,
        "stringify_categoricals": stringified,
        "formula": list(formula),
        "one_hot_encoding": one_hot_encoding,
        "unsupported_stateful_formulas": sorted(set(unsupported)),
    }


def _apply_preprocessing_state(
    data: pd.DataFrame,
    state: dict[str, Any],
    *,
    allow_unknown_categories: bool = False,
    preserve_raw_values: bool = False,
) -> pd.DataFrame:
    """Replay frozen labels; reject unknown schemas/categories and stateful fits."""
    if state.get("version") != 1:
        raise ValueError("Unsupported model-matrix preprocessing_state version.")
    if state.get("unsupported_stateful_formulas"):
        raise ValueError(
            "Cannot replay stateful formulas with pickle-safe preprocessing_state: "
            f"{state['unsupported_stateful_formulas']}. Use stateless formulas or refit."
        )
    data = data.copy()
    if state.get("add_na") is not False:
        for column in state["variables"]:
            if column.startswith(NA_INDICATOR_PREFIX) and column not in data.columns:
                if column[len(NA_INDICATOR_PREFIX) :] in data.columns:
                    data[column] = False
    missing = _ordered_unique_missing_columns(state["variables"], data.columns)
    if missing:
        raise ValueError(f"Replay data is missing fit-time variables: {missing}.")
    data = data.loc[:, state["variables"]].copy()
    for column, levels in state["category_levels"].items():
        values = data[column].astype(object)
        if column in state["stringify_categoricals"]:
            values = values.where(values.isna(), values.map(str))
        unknown = values.notna() & ~values.isin(levels)
        if unknown.any():
            if not allow_unknown_categories:
                raise ValueError(
                    f"Replay variable {column!r} has unseen categories: "
                    f"{values.loc[unknown].unique().tolist()}. Refit with these levels."
                )
            values = values.mask(unknown)
        if preserve_raw_values and column not in state["stringify_categoricals"]:
            continue
        data[column] = pd.Categorical(values, categories=levels)
    return data


def model_matrix(
    sample: pd.DataFrame | Any,
    target: pd.DataFrame | Any | None = None,
    variables: List[str] | None = None,
    add_na: bool = True,
    return_type: str = "two",
    return_var_type: str = "dataframe",
    formula: str | List[str] | None = None,
    penalty_factor: List[float] | None = None,
    one_hot_encoding: bool = False,
    preprocessing_state: dict[str, Any] | None = None,
    categorical_na_markers: Mapping[str, str] | None = None,
) -> Dict[
    str, List[Any] | np.ndarray | pd.DataFrame | csc_matrix | dict[str, Any] | None
]:
    """Create a model matrix from a sample (and target).
    The default is to use an additive formula for all variables (or the ones specified).
    Can also create a custom model matrix if a formula is provided.

    Formula-generated missing rows are dropped with diagnostic warnings. Multiple
    formula blocks use their common retained rows before the sample/target split.
    ``sample_rows`` and ``target_rows`` give retained positions in the original
    caller frames, including prior raw-NA omissions. Separate weights/outcomes
    must use those same positions. Warnings include original labels and caller
    positions, missing factors/columns, and bounded input/evaluated examples.

    ``preprocessing_state`` reuses the pickle-safe schema returned by a training
    call. Unknown categories and fitted stateful transforms are rejected on
    replay; training/statistics with stateful formulas remain supported.
    For example, pass ``preprocessing_state=training['preprocessing_state']``
    and the same ``one_hot_encoding`` setting when scoring new rows.

    With ``add_na=True``, a literal ``"_NA"`` category stays separate from
    missing values: missing values get a different label. ``categorical_na_markers``
    maps columns to those labels; by default they are read from
    ``preprocessing_state`` or chosen from the data.
    """
    logger.debug("Starting building the model matrix")
    if add_na and preprocessing_state is not None and categorical_na_markers is None:
        categorical_na_markers = _replay_categorical_na_markers(
            preprocessing_state, use_model_matrix=True
        )
    input_data = _prepare_input_model_matrix(
        sample,
        target,
        variables,
        add_na,
        preserve_raw_values=True,
        categorical_na_markers=categorical_na_markers,
        preprocessing_state=preprocessing_state,
    )
    all_data = input_data["all_data"]
    sample_n = input_data["sample_n"]
    if preprocessing_state is not None:
        all_data = _apply_preprocessing_state(
            all_data, preprocessing_state, preserve_raw_values=True
        )
        if one_hot_encoding != preprocessing_state["one_hot_encoding"]:
            raise ValueError("Replay one_hot_encoding must match the fit-time setting.")
        if formula is None:
            formula = preprocessing_state["formula"]

    # Arrange formula
    if formula is None:
        # if no formula is provided, we create an additive formula from available columns
        formula = formula_generator(list(all_data.columns), formula_type="additive")
    if not isinstance(formula, list):
        formula = [formula]
    logger.debug(f"The formula used to build the model matrix: {formula}")
    if preprocessing_state is not None and formula != preprocessing_state["formula"]:
        raise ValueError("Replay formula must match the fit-time formula.")
    # If formula is given we rely on patsy formula checker to check it.

    training_state = None
    if preprocessing_state is None:
        training_state = _freeze_preprocessing_state(
            all_data, formula, one_hot_encoding, []
        )
        # Older fits lack this field and used numeric zero for nullable Booleans.
        training_state["add_na"] = bool(add_na)
        if input_data.get("categorical_na_markers"):
            training_state["categorical_na_markers"] = dict(
                input_data["categorical_na_markers"]
            )
        if "raw_column_order" in input_data:
            training_state["raw_column_order"] = input_data["raw_column_order"]
        category_levels: dict[str, list[Any]] = input_data.get("category_levels", {})
        for column, levels in category_levels.items():
            if column in training_state["stringify_categoricals"]:
                levels = list(dict.fromkeys(str(level) for level in levels))
            training_state["category_levels"][column] = levels
        all_data = _apply_preprocessing_state(
            all_data, training_state, preserve_raw_values=True
        )

    # Arrange penalty factor
    if penalty_factor is None:
        penalty_factor = [1] * len(formula)
    assert len(formula) == len(
        penalty_factor
    ), "penalty factor and formula must have the same length"

    # Arrange factor variables
    if one_hot_encoding:
        factor_variables = list(
            all_data.select_dtypes(["category", "string", "bool", "object"]).columns
        )
        logger.debug(
            f"These variables will be encoded using one-hot encoding: {factor_variables}"
        )
    else:
        factor_variables = None

    X_matrix = []
    X_matrix_columns = []
    pf = []
    unsupported: list[str] = []
    factor_levels: dict[str, list[Any]] = {}
    block_rows: list[np.ndarray] = []
    common_rows = np.arange(len(all_data))
    for idx, formula_item in enumerate(formula):
        logger.debug(f"Building model matrix for formula item {formula_item}")

        model_matrix_result = build_model_matrix(
            all_data,
            formula_item,
            factor_variables=factor_variables,
            return_sparse=(return_var_type == "sparse"),
            preprocessing_state=preprocessing_state or training_state,
        )
        unsupported.extend(model_matrix_result["unsupported_stateful_formulas"])
        factor_levels.update(model_matrix_result["factor_levels"])
        X_matrix_columns = (
            X_matrix_columns + model_matrix_result["model_matrix_columns"]
        )
        X_matrix.append(model_matrix_result["model_matrix"])
        rows = cast(
            npt.NDArray[np.intp],
            _assert_type(model_matrix_result["row_positions"], np.ndarray),
        )
        block_rows.append(rows)
        common_rows = np.intersect1d(common_rows, rows, assume_unique=True)
        pf.append(
            np.repeat(
                penalty_factor[idx],
                model_matrix_result["model_matrix"].shape[1],
                axis=0,
            )
        )

    for idx, rows in enumerate(block_rows):
        keep = np.searchsorted(rows, common_rows)
        if return_var_type == "sparse":
            X_matrix[idx] = X_matrix[idx][keep, :]
        else:
            X_matrix[idx] = X_matrix[idx].iloc[keep]
    if len(common_rows) != len(all_data):
        dropped = np.ones(len(all_data), dtype=bool)
        dropped[common_rows] = False
        example_positions = np.concatenate(
            (
                np.flatnonzero(dropped[:sample_n])[:5],
                sample_n + np.flatnonzero(dropped[sample_n:])[:5],
            )
        )
        examples = [
            {
                "population": "sample" if position < sample_n else "target",
                "original_position": (
                    int(input_data["sample_rows"][position])
                    if position < sample_n
                    else int(input_data["target_rows"][position - sample_n])
                ),
                "index": repr(all_data.index[position])[:100],
            }
            for position in example_positions
        ]
        logger.warning(
            "Common formula-row filtering dropped %d sample rows and %d target rows. "
            "Original caller-row examples (first 5 per population): %s. "
            "Returned sample_rows/target_rows identify the retained original positions.",
            int(dropped[:sample_n].sum()),
            int(dropped[sample_n:].sum()),
            examples,
        )
    sample_rows = _assert_type(input_data["sample_rows"], np.ndarray)[
        common_rows[common_rows < sample_n]
    ]
    target_rows = _assert_type(input_data["target_rows"], np.ndarray)[
        common_rows[common_rows >= sample_n] - sample_n
    ]
    sample_n = len(sample_rows)
    penalty_factor_updated = np.concatenate(pf, axis=0)
    if return_var_type == "sparse":
        X_matrix = hstack(X_matrix, format="csc")
    elif return_var_type == "matrix":
        X_matrix = pd.concat(X_matrix, axis=1).values
    else:
        X_matrix = pd.concat(X_matrix, axis=1)
    logger.debug("The number of columns in the model matrix: {X_matrix.shape[1]}")
    logger.debug("The number of rows in the model matrix: {X_matrix.shape[0]}")

    result: dict[
        str, list[Any] | np.ndarray | pd.DataFrame | csc_matrix | dict[str, Any] | None
    ] = {
        "model_matrix_columns_names": X_matrix_columns,
        "sample_rows": sample_rows,
        "target_rows": target_rows,
        "penalty_factor": penalty_factor_updated,
        "formula": formula,
        "preprocessing_state": preprocessing_state
        or {
            **_assert_type(training_state, dict),
            "unsupported_stateful_formulas": sorted(set(unsupported)),
            "factor_levels": factor_levels,
        },
    }
    if return_type == "one":
        result["model_matrix"] = X_matrix
    elif return_type == "two":
        sample_matrix = X_matrix[0:sample_n]
        if target is None:
            target_matrix = None
        else:
            target_matrix = X_matrix[sample_n:]
        result["sample"] = sample_matrix
        result["target"] = target_matrix

    logger.debug("Finished building the model matrix")
    return result


# ---------------------------------------------------------------------------
# Shared design-matrix builder for IPW (training & holdout paths)
# ---------------------------------------------------------------------------


# NOTE: Use typing.Tuple/Optional here (not builtin tuple/|) because this is
# a module-level type alias evaluated at runtime. `from __future__ import
# annotations` only defers evaluation inside function signatures, not here.
# Python 3.9 raises TypeError for `list[float] | None` at module level.
_MatrixBuildResult = Tuple[
    Union[pd.DataFrame, np.ndarray, csc_matrix],  # combined_matrix
    List[str],  # columns
    Optional[List[float]],  # penalty_factor_expanded
    Optional[Union[str, List[str]]],  # resolved_formula
    Dict[str, Any],  # pickle-safe preprocessing_state
    np.ndarray,  # retained sample positions
    np.ndarray,  # retained target positions
]


def _check_legacy_na_indicator_collisions(
    covariates: pd.DataFrame, preprocessing_state: dict[str, Any]
) -> None:
    """Fail when a legacy schema cannot resolve two different indicator masks."""
    raw_columns = covariates.columns
    fitted_columns = set(preprocessing_state.get("variables", ()))
    if len(raw_columns) < 2 or not any(
        name.startswith(NA_INDICATOR_PREFIX) for name in fitted_columns
    ):
        return
    sanitized = raw_columns.str.replace(r"[^\w]", "_", regex=True)
    for name in sanitized[sanitized.duplicated()].unique():
        if f"{NA_INDICATOR_PREFIX}{name}" not in fitted_columns:
            continue
        candidates = raw_columns[sanitized == name]
        missing = covariates.loc[:, candidates].isna().to_numpy()
        if np.any(missing != missing[:, :1]):
            raise ValueError(
                f"Legacy preprocessing cannot align NA indicators for {candidates.tolist()}, "
                f"which sanitize to {name!r}. Refit the model to store the original column order."
            )


def _build_projected_model_matrix(
    sample_covars: pd.DataFrame,
    target_covars: pd.DataFrame,
    *,
    formula: str | list[str] | None,
    one_hot_encoding: bool,
    na_action: str,
    project_to_columns: list[str],
    preprocessing_state: dict[str, Any] | None = None,
    categorical_na_markers: Mapping[str, str] | None = None,
) -> _MatrixBuildResult:
    """Holdout path: build model matrix and project to stored fit-time columns."""
    if na_action == "drop":
        raise ValueError(
            "Recomputing stored IPW artifacts for design_matrix/predict_proba is "
            "unsupported when na_action='drop' because row dropping can "
            "change sample/target boundaries. Re-fit with "
            "na_action='add_indicator' or score using matching fit-time rows."
        )

    if preprocessing_state is None and any("[" in col for col in project_to_columns):
        raise ValueError(
            "Categorical replay requires fit-time preprocessing_state. Refit the model."
        )
    if preprocessing_state is not None and preprocessing_state.get(
        "unsupported_stateful_formulas"
    ):
        raise ValueError(
            "Cannot replay stateful formulas; use stateless formulas or refit."
        )
    fitted_raw_order = (preprocessing_state or {}).get("raw_column_order")
    if fitted_raw_order is not None:
        sample_covars = sample_covars.loc[
            :, sample_covars.columns.isin(fitted_raw_order)
        ]
        target_covars = target_covars.loc[
            :, target_covars.columns.isin(fitted_raw_order)
        ]
    combined = _concat_frames(sample_covars, target_covars)
    if preprocessing_state is not None and fitted_raw_order is None:
        _check_legacy_na_indicator_collisions(combined, preprocessing_state)

    # Pre-add NA indicators so the model matrix sees the same columns
    # that were present at fit time.
    combined = add_na_indicator_to_combined(
        combined,
        categorical_na_markers=categorical_na_markers,
        replace_val_bool=(False if (preprocessing_state or {}).get("add_na") else None),
    )
    formula_items: List[str] = (
        [formula]
        if isinstance(formula, str)
        else formula if isinstance(formula, list) else []
    )
    expected_na_indicators: set[str] = {
        token
        for formula_item in formula_items
        for token in re.findall(NA_INDICATOR_TOKEN_PATTERN, formula_item)
    }
    if expected_na_indicators and fitted_raw_order is None:
        # The formula uses sanitized names, while newly generated indicators
        # still carry the original covariate spelling.
        sanitized_columns = combined.columns.str.replace(r"[^\w]", "_", regex=True)
        for indicator in sorted(expected_na_indicators.difference(sanitized_columns)):
            combined[indicator] = False

    model_matrix_out = model_matrix(
        combined,
        return_type="one",
        return_var_type="sparse",
        formula=formula,
        one_hot_encoding=one_hot_encoding,
        add_na=False,
        preprocessing_state=preprocessing_state,
    )
    stored_state = _assert_type(model_matrix_out["preprocessing_state"], dict)
    if stored_state["unsupported_stateful_formulas"]:
        raise ValueError(
            "Cannot replay stateful formulas; use stateless formulas or refit."
        )
    sparse_matrix: csc_matrix = _assert_type(
        model_matrix_out["model_matrix"], csc_matrix
    )
    sparse_columns: list[str] = _assert_type(
        model_matrix_out["model_matrix_columns_names"], list
    )
    if preprocessing_state is not None:
        missing_columns = sorted(set(project_to_columns) - set(sparse_columns))
        if missing_columns:
            raise ValueError(
                "Fit-time columns are absent after frozen preprocessing replay: "
                f"{missing_columns}. Refit the model to refresh its preprocessing_state."
            )

    # Project to the stored column set.
    sparse_col_to_idx = {col: i for i, col in enumerate(sparse_columns)}
    target_idx = np.array(
        [sparse_col_to_idx.get(col, -1) for col in project_to_columns]
    )
    present_mask = target_idx >= 0
    if present_mask.any():
        projection = csc_matrix(
            (
                np.ones(int(present_mask.sum()), dtype=float),
                (target_idx[present_mask], np.flatnonzero(present_mask)),
            ),
            shape=(sparse_matrix.shape[1], len(project_to_columns)),
        )
        combined_matrix: Union[pd.DataFrame, np.ndarray, csc_matrix] = (
            sparse_matrix @ projection
        )
    else:
        combined_matrix = csc_matrix((sparse_matrix.shape[0], len(project_to_columns)))

    # In the projection path, penalty_factor_expanded is not used downstream
    # (fit_penalties_skl is applied separately), but we return a correctly-
    # sized vector for consistency.
    penalty_factor_expanded: Optional[List[float]] = [1.0] * len(project_to_columns)
    resolved_formula: str | list[str] | None = cast(
        Optional[Union[str, List[str]]], model_matrix_out.get("formula")
    )
    rows = _assert_type(model_matrix_out["sample_rows"], np.ndarray)
    original_sample_n = len(sample_covars)
    return (
        combined_matrix,
        project_to_columns,
        penalty_factor_expanded,
        resolved_formula,
        stored_state,
        rows[rows < original_sample_n],
        rows[rows >= original_sample_n] - original_sample_n,
    )


def _build_training_model_matrix(
    sample_covars: pd.DataFrame,
    target_covars: pd.DataFrame,
    *,
    formula: str | list[str] | None,
    one_hot_encoding: bool,
    na_action: str,
    penalty_factor: list[float] | None,
    preprocessing_state: dict[str, Any] | None = None,
    categorical_na_markers: Mapping[str, str] | None = None,
) -> _MatrixBuildResult:
    """Training path: build model matrix via formula expansion."""
    formula_list: list[str] | None = [formula] if isinstance(formula, str) else formula
    model_matrix_output = model_matrix(
        sample_covars,
        target_covars,
        add_na=(na_action == "add_indicator"),
        return_type="one",
        return_var_type="sparse",
        formula=formula_list,
        penalty_factor=penalty_factor,
        one_hot_encoding=one_hot_encoding,
        preprocessing_state=preprocessing_state,
        categorical_na_markers=categorical_na_markers,
    )
    combined_matrix: Union[pd.DataFrame, np.ndarray, csc_matrix] = cast(
        Union[pd.DataFrame, np.ndarray, csc_matrix],
        model_matrix_output["model_matrix"],
    )
    # `_assert_type(..., list)` narrows to `list` without element typing, so
    # cast to `List[str]` to preserve the expected element type for downstream
    # callers and for strict Pyre `len()`/iteration checks.
    columns: list[str] = cast(
        List[str],
        _assert_type(model_matrix_output["model_matrix_columns_names"], list),
    )
    # model_matrix() stores `penalty_factor` as a 1D np.ndarray of floats; fall
    # back to a uniform vector when the key is absent. Narrowing via cast is
    # required because `model_matrix_output` has a broad union value type.
    penalty_factor_raw = model_matrix_output.get("penalty_factor")
    penalty_factor_expanded: Optional[List[float]] = (
        [1.0] * len(columns)
        if penalty_factor_raw is None
        else list(cast(np.ndarray, penalty_factor_raw))
    )
    resolved_formula: str | list[str] | None = cast(
        Optional[Union[str, List[str]]], model_matrix_output.get("formula")
    )
    return (
        combined_matrix,
        columns,
        penalty_factor_expanded,
        resolved_formula,
        _assert_type(model_matrix_output["preprocessing_state"], dict),
        _assert_type(model_matrix_output["sample_rows"], np.ndarray),
        _assert_type(model_matrix_output["target_rows"], np.ndarray),
    )


def _build_raw_covariates(
    sample_covars: pd.DataFrame,
    target_covars: pd.DataFrame,
    *,
    na_action: str,
    unfilled_na_columns: Collection[str] = (),
    categorical_na_markers: Mapping[str, str] | None = None,
) -> _MatrixBuildResult:
    """Raw covariates path: concat DataFrames without model matrix encoding."""
    combined_matrix = _concat_frames(sample_covars, target_covars)
    if na_action == "add_indicator":
        combined_matrix = add_na_indicator_to_combined(
            combined_matrix,
            unfilled_columns=unfilled_na_columns,
            categorical_na_markers=categorical_na_markers,
        )

    categorical_cols = combined_matrix.select_dtypes(
        ["string", "bool", "object"]
    ).columns
    for col in categorical_cols:
        combined_matrix[col] = pd.Categorical(combined_matrix[col])

    columns = combined_matrix.columns.tolist()
    return (
        combined_matrix,
        columns,
        [1.0] * len(columns),
        None,
        _freeze_preprocessing_state(
            combined_matrix, [], False, [], stringify_categoricals=False
        ),
        np.arange(len(sample_covars)),
        np.arange(len(target_covars)),
    )


def _alternate_categorical_na_marker(levels: Collection[Any]) -> str:
    marker = "__balance_na__"
    while marker in levels:
        marker = "_" + marker
    return marker


def _fit_categorical_na_markers(
    sample: pd.DataFrame, target: pd.DataFrame | None, unfilled_columns: Collection[str]
) -> dict[str, str]:
    """Choose missing labels absent from the original categorical values."""
    markers = {}
    for column in sample.columns:
        if column in unfilled_columns:
            continue
        values = (
            (sample[column], target[column])
            if target is not None and column in target
            else (sample[column],)
        )
        if not any(
            pd.api.types.is_object_dtype(series.dtype)
            or pd.api.types.is_string_dtype(series.dtype)
            or isinstance(series.dtype, pd.CategoricalDtype)
            for series in values
        ):
            continue
        if any(series.eq("_NA").any() for series in values):
            observed = {
                value
                for series in values
                for value in (
                    series.cat.categories
                    if isinstance(series.dtype, pd.CategoricalDtype)
                    else series.unique()
                )
                if isinstance(value, str)
            }
            markers[column] = _alternate_categorical_na_marker(observed)
        elif any(series.isna().any() for series in values):
            markers[column] = "_NA"
    return markers


def _replay_categorical_na_markers(
    state: dict[str, Any], use_model_matrix: bool
) -> Mapping[str, str]:
    """Use stored markers or recover their meaning from a legacy schema."""
    fitted_markers = state.get("categorical_na_markers")
    if fitted_markers is not None:
        return fitted_markers
    variables = set(state.get("variables", ()))
    markers = {}
    for column, levels in state.get("category_levels", {}).items():
        if "_NA" not in levels:
            continue
        if f"{NA_INDICATOR_PREFIX}{column}" not in variables:
            markers[column] = _alternate_categorical_na_marker(levels)
        elif use_model_matrix:
            # Encoded training rejected caller-supplied indicators, so the
            # fitted indicator proves this label represented missing values.
            markers[column] = "_NA"
    return markers


def _reject_categorical_na_aliases(
    sample: pd.DataFrame,
    target: pd.DataFrame | None,
    markers: Mapping[str, str],
    unfilled_columns: Collection[str] = (),
) -> None:
    for column, marker in markers.items():
        if column in unfilled_columns:
            continue
        if any(
            frame is not None and column in frame and frame[column].eq(marker).any()
            for frame in (sample, target)
        ):
            unused_level = (
                ", and any '_NA' category the fit data declared but never used,"
                if marker == "_NA"
                else ""
            )
            raise ValueError(
                f"Replay variable '{column}' has unseen categories: {[marker]}. "
                f"The fitted model encodes missing values{unused_level} as "
                f"{marker!r}, so this value would alias them. Refit with data that "
                "contains this literal value to score it separately from missing values."
            )


def build_design_matrix(
    sample_covars: pd.DataFrame,
    target_covars: pd.DataFrame,
    *,
    use_model_matrix: bool = True,
    formula: str | list[str] | None = None,
    one_hot_encoding: bool = False,
    na_action: str = "add_indicator",
    penalty_factor: list[float] | None = None,
    project_to_columns: list[str] | None = None,
    fit_scaler: StandardScaler | None = None,
    scaler_weights: np.ndarray | None = None,
    fit_penalties_skl: list[float] | None = None,
    matrix_type: str | None = None,
    preprocessing_state: dict[str, Any] | None = None,
    raw_unfilled_na_columns: Collection[str] = (),
) -> dict[str, Any]:
    """Build the combined design matrix used by IPW weighting.

    This function consolidates the preprocessing pipeline shared by the
    ``ipw()`` training path and the ``_compute_ipw_matrices()``
    holdout path.  It performs (in order):

    1. Model-matrix construction (formula expansion, one-hot encoding, NA
       indicators) **or** raw-covariate passthrough when
       ``use_model_matrix=False``.
    2. Optional column projection to align holdout matrices with columns
       stored at fit time (``project_to_columns``).
    3. Optional standardisation via :class:`~sklearn.preprocessing.StandardScaler`.
    4. Optional per-column penalty rescaling.
    5. Conversion to the requested matrix type (sparse / dense / dataframe).

    Parameters
    ----------
    sample_covars:
        Sample covariate DataFrame (rows = sample units).
    target_covars:
        Target covariate DataFrame (rows = target units).
    use_model_matrix:
        If ``True`` (default), construct a model matrix via
        :func:`model_matrix`.  If ``False``, concatenate the raw DataFrames
        and treat categorical columns as ``pd.Categorical``.
    formula:
        Formula string(s) forwarded to :func:`model_matrix`.  Ignored when
        ``use_model_matrix=False``.
    one_hot_encoding:
        Whether to apply one-hot encoding for categorical variables.
        Ignored when ``use_model_matrix=False``.
    na_action:
        How to handle missing values.  ``"add_indicator"`` (default) adds
        boolean NA-indicator columns; ``"drop"`` is **not** supported in the
        holdout path and will raise ``ValueError`` when
        ``project_to_columns`` is set.
    penalty_factor:
        Per-formula penalty factors forwarded to :func:`model_matrix`.
        Ignored when ``use_model_matrix=False``.
    project_to_columns:
        When provided (holdout path), the model-matrix columns are projected
        / reindexed to match this list.  Missing columns are filled with
        zeros.
    fit_scaler:
        An already-fitted ``StandardScaler``.  When provided, the function
        calls ``.transform()`` (holdout path).  When ``None`` **and**
        ``scaler_weights`` is provided, a *new* scaler is created and
        ``fit_transform()`` is called (training path).
    scaler_weights:
        Sample weights passed to ``StandardScaler.fit_transform()`` during
        training.  Ignored when ``fit_scaler`` is provided.
    fit_penalties_skl:
        Pre-computed per-column penalty multipliers.  Each column *i* of the
        matrix is multiplied by ``fit_penalties_skl[i]``.
    matrix_type:
        Desired output type: ``"sparse"`` (:class:`csc_matrix`) or
        ``"dense"`` (:class:`numpy.ndarray`).  ``None`` leaves the
        matrix as-is (may be sparse, dense, or DataFrame depending on
        the path).

    preprocessing_state:
        Optional pickle-safe fit-time schema returned under the same result key.
        Pass ``preprocessing_state=training["preprocessing_state"]`` with stored
        columns, scaler and penalties on replay. Unseen categories and fitted
        stateful formulas raise actionable errors instead of being re-encoded.
        Raw native-categorical replay maps novel categories to missing values,
        preserving the estimator's existing missing-category policy.
    raw_unfilled_na_columns:
        Raw-path columns whose missing values remain for the native learner.
        Missing-value indicators are still generated for these columns.

    Returns
    -------
    dict[str, Any]
        ``"combined_matrix"`` -- the preprocessed combined (sample + target)
        matrix.

        ``"sample_n"`` -- number of retained sample rows (for splitting).

        ``"sample_rows"`` and ``"target_rows"`` -- retained positions in the
        original input frames. Use them to align design weights and outputs.
        Formula-generated missing rows are dropped with diagnostic warnings;
        scaler weights are subset using the same positions before fitting.

        ``"columns"`` -- column names of the model matrix.

        ``"penalty_factor_expanded"`` -- expanded penalty factor (one entry
        per column), or ``None``.

        ``"resolved_formula"`` -- the formula(s) actually used, or ``None``.

        ``"fit_scaler"`` -- the ``StandardScaler`` that was used (either the
        one passed in or the newly created one), or ``None``.

        ``"fit_penalties_skl"`` -- the per-column penalty multipliers that
        were applied, or ``None``.
    """
    sample_n = sample_covars.shape[0]
    categorical_na_markers = None
    if na_action == "add_indicator":
        if preprocessing_state is not None:
            categorical_na_markers = _replay_categorical_na_markers(
                preprocessing_state, use_model_matrix
            )
            _reject_categorical_na_aliases(
                sample_covars,
                target_covars,
                categorical_na_markers,
                raw_unfilled_na_columns,
            )
        elif not use_model_matrix and project_to_columns is None:
            # Without a stored state, a replay cannot know which label the fit
            # used for missing values, so it keeps the legacy "_NA" label.
            categorical_na_markers = _fit_categorical_na_markers(
                sample_covars, target_covars, raw_unfilled_na_columns
            )

    # -- Step 1: Build the combined matrix via one of three paths ----------
    if use_model_matrix and project_to_columns is not None:
        (
            combined_matrix,
            columns,
            penalty_factor_expanded,
            resolved_formula,
            out_state,
            sample_rows,
            target_rows,
        ) = _build_projected_model_matrix(
            sample_covars,
            target_covars,
            formula=formula,
            one_hot_encoding=one_hot_encoding,
            na_action=na_action,
            project_to_columns=project_to_columns,
            preprocessing_state=preprocessing_state,
            categorical_na_markers=categorical_na_markers,
        )
    elif use_model_matrix:
        (
            combined_matrix,
            columns,
            penalty_factor_expanded,
            resolved_formula,
            out_state,
            sample_rows,
            target_rows,
        ) = _build_training_model_matrix(
            sample_covars,
            target_covars,
            formula=formula,
            one_hot_encoding=one_hot_encoding,
            na_action=na_action,
            penalty_factor=penalty_factor,
            preprocessing_state=preprocessing_state,
            categorical_na_markers=categorical_na_markers,
        )
    else:
        (
            combined_matrix,
            columns,
            penalty_factor_expanded,
            resolved_formula,
            out_state,
            sample_rows,
            target_rows,
        ) = _build_raw_covariates(
            sample_covars,
            target_covars,
            na_action=na_action,
            unfilled_na_columns=raw_unfilled_na_columns,
            categorical_na_markers=categorical_na_markers,
        )

    if preprocessing_state is None and categorical_na_markers:
        out_state["categorical_na_markers"] = categorical_na_markers

    sample_n = len(sample_rows)
    if scaler_weights is not None:
        original_n = len(sample_covars) + len(target_covars)
        if len(scaler_weights) != original_n:
            raise ValueError(
                f"scaler_weights length ({len(scaler_weights)}) must match "
                f"the original combined rows ({original_n})."
            )
        retained_rows = np.concatenate((sample_rows, len(sample_covars) + target_rows))
        scaler_weights = scaler_weights[retained_rows]
        if len(retained_rows) < original_n and len(scaler_weights) > 0:
            retained_mass = float(scaler_weights.sum())
            if not np.isfinite(retained_mass) or retained_mass <= 0:
                raise ValueError(
                    "Formula row dropping left no finite positive scaler weight mass; "
                    "fitting requires retained positive-weight rows."
                )

    if not use_model_matrix and preprocessing_state is not None:
        combined_matrix = _apply_preprocessing_state(
            _assert_type(combined_matrix, pd.DataFrame),
            preprocessing_state,
            allow_unknown_categories=True,
        )
        out_state = preprocessing_state
        columns = combined_matrix.columns.tolist()

    # -- Step 2: Reindex DataFrame to stored columns (raw holdout path) ----
    if isinstance(combined_matrix, pd.DataFrame) and project_to_columns is not None:
        missing_projection_columns = _ordered_unique_missing_columns(
            project_to_columns, combined_matrix.columns
        )
        if missing_projection_columns:
            logger.warning(
                "build_design_matrix: holdout data is missing %d fit-time "
                "column(s); zero-filling unseen columns: %s",
                len(missing_projection_columns),
                missing_projection_columns,
            )
        combined_matrix = combined_matrix.reindex(
            columns=project_to_columns, fill_value=0
        )
        columns = project_to_columns

    # -- Step 3: Scaler ----------------------------------------------------
    out_scaler: StandardScaler | None = fit_scaler
    if fit_scaler is not None and combined_matrix.shape[0] > 0:
        combined_matrix = fit_scaler.transform(combined_matrix)
    elif scaler_weights is not None and combined_matrix.shape[0] > 0:
        scaler = StandardScaler(with_mean=False)
        combined_matrix = scaler.fit_transform(
            combined_matrix, sample_weight=scaler_weights
        )
        out_scaler = scaler

    # -- Step 4: Penalty rescaling -----------------------------------------
    out_penalties: list[float] | None = fit_penalties_skl
    if fit_penalties_skl is not None:
        penalties_arr = np.asarray(fit_penalties_skl, dtype=float)
        n_cols = combined_matrix.shape[1] if hasattr(combined_matrix, "shape") else len(combined_matrix.columns)  # type: ignore[union-attr]
        if len(penalties_arr) != n_cols:
            raise ValueError(
                f"fit_penalties_skl length ({len(penalties_arr)}) does not match "
                f"the number of matrix columns ({n_cols})."
            )
        if isinstance(combined_matrix, spmatrix):
            penalty_diag = diags(penalties_arr, format="csc")
            combined_matrix = combined_matrix @ penalty_diag  # pyre-ignore[58]
        else:
            combined_matrix = np.asarray(combined_matrix) * penalties_arr

    # -- Step 5: Matrix type conversion ------------------------------------
    if matrix_type == "dense":
        if isinstance(combined_matrix, spmatrix):
            combined_matrix = combined_matrix.toarray()  # pyre-ignore[16]
        elif isinstance(combined_matrix, pd.DataFrame):
            combined_matrix = np.asarray(combined_matrix)
    elif matrix_type == "sparse":
        if isinstance(combined_matrix, np.ndarray):
            combined_matrix = csc_matrix(combined_matrix)
        elif isinstance(combined_matrix, pd.DataFrame):
            combined_matrix = csc_matrix(np.asarray(combined_matrix))

    return {
        "combined_matrix": combined_matrix,
        "sample_n": sample_n,
        "sample_rows": sample_rows,
        "target_rows": target_rows,
        "columns": columns,
        "penalty_factor_expanded": penalty_factor_expanded,
        "resolved_formula": resolved_formula,
        "preprocessing_state": out_state,
        "fit_scaler": out_scaler,
        "fit_penalties_skl": out_penalties,
    }
