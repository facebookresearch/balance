# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.


from __future__ import annotations

import collections
import logging
from functools import reduce
from typing import (
    Any,
    Callable,
    Iterable,
    List,
    Optional,
    overload,
    Sequence,
    Tuple,
    Type,
    TypeVar,
    Union,
)

import numpy as np
import pandas as pd
from balance.utils.pandas_utils import _process_series_for_missing_mask

logger: logging.Logger = logging.getLogger(__package__)

T = TypeVar("T")


@overload
def _assert_type(  # noqa: E704
    optional: Optional[Any],
    expected_type: Type[T],
) -> T: ...


@overload
def _assert_type(  # noqa: E704
    optional: Optional[T],
    expected_type: None = None,
) -> T: ...


def _assert_type(
    optional: Optional[T],
    expected_type: Optional[Union[Type[Any], Tuple[Type[Any], ...]]] = None,
) -> T:
    """Assert that optional value is not None and return it.

    Args:
        optional: The optional value to check
        expected_type: Optional type or tuple of types to check with isinstance()

    Returns:
        The non-None value

    Raises:
        ValueError: If optional is None
        TypeError: If expected_type is provided and isinstance check fails
    """
    if optional is None:
        raise ValueError("Unexpected None value")
    if expected_type is not None and not isinstance(optional, expected_type):
        raise TypeError(f"Expected type {expected_type}, got {type(optional).__name__}")
    return optional


def _float_or_none(value: float | int | str | None) -> float | None:
    """Return a float (if float or int) or None if it's None or "None".

    This helper keeps argument parsing explicit about optional float inputs.
    """

    if value is None or value == "None":
        return None
    return float(value)


def _extract_series_and_weights(
    series: pd.Series, weights: np.ndarray, label: str
) -> tuple[pd.Series, np.ndarray]:
    """
    Validate and extract non-null series values aligned with weights.

    Args:
        series (pd.Series): Input series to filter.
        weights (np.ndarray): Weights aligned to the full series.
        label (str): Label for error messages.

    Returns:
        Tuple[pd.Series, np.ndarray]: Filtered series and weights with matching indices.

    Raises:
        ValueError: If weights length mismatches or filtered series is empty.

    Examples:
    .. code-block:: python

            import numpy as np
            import pandas as pd
            from balance.utils.input_validation import _extract_series_and_weights

            series, w = _extract_series_and_weights(
                pd.Series([1.0, None, 2.0]),
                np.array([1.0, 1.0, 2.0]),
                "example",
            )
            series.tolist()
            # [1.0, 2.0]
            w.tolist()
            # [1.0, 2.0]
    """
    if weights.shape[0] != series.shape[0]:
        raise ValueError("Weights must match the number of observations.")
    mask = series.notna().to_numpy()
    filtered_series = series[mask]
    filtered_weights = weights[mask]
    if filtered_series.empty:
        raise ValueError(f"{label} must contain at least one non-null value.")
    return filtered_series, filtered_weights


def _coerce_to_numeric_and_validate(
    series: pd.Series,
    weights: np.ndarray,
    label: str,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert series to numeric, drop NaN values, and validate non-empty.

    This function handles series that may contain values that cannot be
    converted to numeric (e.g., non-numeric strings in an object dtype series).
    It coerces such values to NaN and drops them, then validates that at least
    one valid numeric value remains.

    Args:
        series (pd.Series): Input series to convert to numeric.
        weights (np.ndarray): Weights aligned to the series by position.
        label (str): Label for error messages.

    Returns:
        Tuple[np.ndarray, np.ndarray]: Numeric values and corresponding weights.

    Raises:
        ValueError: If no valid numeric values remain after conversion.

    Examples:
    .. code-block:: python

            import numpy as np
            import pandas as pd
            from balance.utils.input_validation import _coerce_to_numeric_and_validate

            vals, w = _coerce_to_numeric_and_validate(
                pd.Series([1.0, 2.0, 3.0]),
                np.array([1.0, 1.0, 2.0]),
                "example",
            )
            vals.tolist()
            # [1.0, 2.0, 3.0]
            w.tolist()
            # [1.0, 1.0, 2.0]
    """
    numeric_series = pd.to_numeric(series, errors="coerce")
    valid = numeric_series.notna().to_numpy()
    if not valid.any():
        raise ValueError(
            f"{label} must contain at least one valid numeric value after conversion."
        )
    return numeric_series.iloc[valid].to_numpy(), weights[valid]


def _is_discrete_series(series: pd.Series) -> bool:
    """
    Determine whether a series should be treated as discrete for comparisons.

    Args:
        series (pd.Series): Input series to classify.

    Returns:
        bool: True if the series is binary, object, categorical, or boolean.

    Examples:
    .. code-block:: python

            import pandas as pd
            from balance.utils.input_validation import _is_discrete_series

            _is_discrete_series(pd.Series([0, 1, 1, 0]))
            # True
    """
    uniques = pd.unique(series.dropna())
    is_binary_indicator = len(uniques) <= 2 and set(uniques).issubset({0, 1})
    return (
        is_binary_indicator
        or pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
        or isinstance(series.dtype, pd.CategoricalDtype)
        or pd.api.types.is_bool_dtype(series)
    )


def _check_weighting_methods_input(
    df: pd.DataFrame,
    weights: pd.Series,
    object_name: str,
) -> None:
    """
    This is a helper function fo weighting methods functions.
    It checks the inputs are of the correct type and shapes.

    Args:
        df (pd.DataFrame):
        weights (pd.Series):
        object_name (str):

    Raises:
        TypeError: if df is not a DataFrame
        TypeError: if weights is not a pd.Series
        ValueError: {object_name}_weights must be the same length as {object_name}_df
        ValueError: {object_name}_df index must be the same as {object_name}_weights index
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{object_name}_df must be a pandas DataFrame, is {type(df)}")
    if not isinstance(weights, pd.Series):
        raise TypeError(
            f"{object_name}_weights must be a pandas Series, is {type(weights)}"
        )
    if df.shape[0] != weights.shape[0]:
        raise ValueError(
            f"{object_name}_weights must be the same length as {object_name}_df: "
            f"{df.shape[0]}, {weights.shape[0]}"
        )
    if not df.index.equals(weights.index):
        raise ValueError(
            f"{object_name}_df index must be the same as {object_name}_weights index"
        )


# This is so to avoid various cyclic imports (since various files call sample_class, and then sample_class also calls these files)
# TODO: (p2) move away from this method once we restructure Sample and BalanceDF objects...
def _isinstance_sample(obj: Any) -> bool:
    """Check if an object is an instance of Sample, BalanceFrame, or SampleFrame.

    The import is done inside the function to avoid circular import issues at
    module load time. Since this module is part of the balance package, the
    import will always succeed when the function is called.

    Args:
        obj: The object to check.

    Returns:
        bool: True if obj has a ``covars()`` method (Sample, BalanceFrame,
            or SampleFrame), False otherwise.
    """
    return hasattr(obj, "covars") and callable(getattr(obj, "covars", None))


def guess_id_column(
    dataset: pd.DataFrame,
    column_name: str | None = None,
    possible_id_columns: Sequence[str] | str | None = None,
) -> str:
    """
    Guess the id column of a given dataset.

    Args:
        dataset (pd.DataFrame): dataset to guess id column
        column_name (str, optional): Given id column name. Defaults to None,
            which will guess the id column or raise exception.
        possible_id_columns (Sequence[str] | str, optional): Candidate ID column
            names to consider when guessing. Defaults to None, which falls back
            to ["id"].

    Returns:
        str: name of guessed id column
    """
    columns = list(dataset.columns)
    if column_name is not None:
        if column_name in columns:
            return column_name
        else:
            raise ValueError(f"Dataframe does not have column '{column_name}'")
    else:
        if possible_id_columns is None:
            candidate_columns = ["id"]
        elif isinstance(possible_id_columns, str):
            candidate_columns = [possible_id_columns]
        elif isinstance(possible_id_columns, collections.abc.Sequence):
            candidate_columns = list(possible_id_columns)
        else:
            raise TypeError(
                "possible_id_columns must be a string or a sequence of strings"
            )

        if not candidate_columns:
            raise ValueError(
                "Cannot guess id column name for this DataFrame. "
                "Please provide a value in column_name or possible_id_columns"
            )

        unique_candidates: list[str] = []
        seen_candidates: set[str] = set()
        for candidate in candidate_columns:
            if not isinstance(candidate, str):
                raise TypeError(
                    "possible_id_columns must contain only string column names"
                )
            if candidate == "":
                raise ValueError("possible_id_columns cannot contain empty values")
            if candidate not in seen_candidates:
                unique_candidates.append(candidate)
                seen_candidates.add(candidate)

        possible_columns = [i for i in unique_candidates if i in columns]
        if len(possible_columns) == 0:
            raise ValueError(
                "Cannot guess id column name for this DataFrame. None of the "
                f"possible_id_columns candidates {unique_candidates} were found in "
                f"the DataFrame columns {columns}. Please provide a value in "
                "column_name or update possible_id_columns to match an existing column."
            )
        if len(possible_columns) > 1:
            raise ValueError(
                "Multiple candidate id columns found in the DataFrame. "
                f"Matched columns: {possible_columns}. These were derived from "
                f"possible_id_columns candidates {unique_candidates}. Please "
                "provide a value in column_name to disambiguate."
            )
        column_name = possible_columns[0]
        logger.warning(f"Guessed id column name {column_name} for the data")
        return column_name


def _is_arraylike(o: Any) -> bool:
    """Test (returns True) if an object is an array-ish type (a numpy array, or
    a sequence, but not a string). Not the same as numpy's arraylike,
    which also applies to scalars which can be turned into arrays.

    Args:
        o: Object to test.

    Returns:
        bool: returns True if an object is an array-ish type.
    """
    return (
        isinstance(o, np.ndarray)
        or isinstance(o, pd.Series)
        or isinstance(o, pd.api.extensions.ExtensionArray)
        or (
            hasattr(pd.arrays, "NumpyExtensionArray")
            and isinstance(o, pd.arrays.NumpyExtensionArray)
        )
        or isinstance(o, pd.arrays.StringArray)
        or isinstance(o, pd.arrays.IntegerArray)
        or isinstance(o, pd.arrays.BooleanArray)
        or "pandas.core.arrays" in str(type(o))  # support any pandas array type.
        or (isinstance(o, collections.abc.Sequence) and not isinstance(o, str))
    )


def rm_mutual_nas(*args: Any) -> List[Any]:
    """
    Remove matched entries when any of them is missing or infinite.

    When all participating inputs are pandas Series, match by index label.
    When any input is an unlabeled array or sequence, match by row position.
    Series retain their original labels and order. None values pass through.

    Raises:
        ValueError: If any argument is not array-like. (see: :func:`_is_arraylike`)
        ValueError: If arguments include arrays of different lengths.

    Returns:
        A filtered array-like for one input, or a list of filtered inputs.
    """
    if any(not (a is None or _is_arraylike(a)) for a in args):
        raise ValueError("All arguments must be arraylike")
    arrays = [arg for arg in args if arg is not None]
    if not arrays:
        return args[0] if len(args) == 1 else list(args)
    if len({len(arg) for arg in arrays}) > 1:
        raise ValueError("All arrays must be of same length")

    masks = [
        _process_series_for_missing_mask(pd.Series(arg, dtype="object"))
        for arg in arrays
    ]
    if all(isinstance(arg, pd.Series) for arg in arrays):
        nonmissing_mask = ~reduce(lambda left, right: left | right, masks)
    else:
        nonmissing_mask = ~np.logical_or.reduce(
            [mask.to_numpy(dtype=bool) for mask in masks]
        )

    def _return_type_creation_function(x: Any) -> Callable | Any:
        # The numpy.ndarray constructor doesn't take the same arguments as np.array
        if isinstance(x, np.ndarray):
            return lambda obj: np.array(obj, dtype=x.dtype)
        # same with pd.arrays.PandasArray, pd.arrays.StringArray, etc.
        elif isinstance(x, pd.api.extensions.ExtensionArray) or (
            "pandas.core.arrays" in str(type(x))
        ):
            return lambda obj: pd.array(obj, dtype=x.dtype)
        else:
            return type(x)

    result = []
    for arg in args:
        if arg is None:
            result.append(None)
        elif isinstance(arg, pd.Series):
            result.append(arg[nonmissing_mask])
        else:
            values = pd.Series(arg)[nonmissing_mask].tolist()
            result.append(_return_type_creation_function(arg)(values))
    # pyrefly: ignore [bad-return]
    return result[0] if len(args) == 1 else result


# TODO: (p2) create choose_variables_df that only works with pd.DataFrames as input, and wrap it with something that deals with Sample.
#       This would help clarify the logic of each function.
def choose_variables(
    *dfs: pd.DataFrame | Any,
    variables: List[str] | set[str] | None = None,
    df_for_var_order: int = 0,
) -> List[str]:
    """Choose variables shared by all the input frames.

    A list passed as ``variables`` determines the order of the result. For a
    set or ``None``, use the column order of the frame at ``df_for_var_order``.

    Args:
        *dfs: One or more pandas DataFrames or balance Samples.
        variables: Variables to choose from. Defaults to ``None``, which selects
            all shared variables.
        df_for_var_order: Zero-based index of the frame that determines the
            column order when ``variables`` is a set or ``None``. Defaults to 0.

    Raises:
        ValueError: If any requested variable is missing from an input frame.

    Returns:
        The shared variable names, restricted to ``variables`` when supplied.
    """

    if (variables is not None) and (len(variables) == 0):
        variables = None

    # This is a list of lists with the variable names of the input dataframes
    dfs_variables = [
        d.covars().names() if _isinstance_sample(d) else d.columns.values.tolist()
        for d in dfs
        if d is not None
    ]

    var_list_for_order = (
        variables if (isinstance(variables, list)) else dfs_variables[df_for_var_order]
    )

    intersection_variables = set(
        reduce(lambda x, y: set(x).intersection(set(y)), dfs_variables)
    )

    union_variables = reduce(lambda x, y: set(x).union(set(y)), dfs_variables)

    if len(set(union_variables).symmetric_difference(intersection_variables)) > 0:
        logger.warning(
            # pyrefly: ignore [missing-attribute]
            f"Ignoring variables not present in all Samples: {union_variables.difference(intersection_variables)}"
        )

    if variables is None:
        variables = intersection_variables
    else:
        variables = set(variables)
        variables_not_in_df = variables.difference(intersection_variables)

        if len(variables_not_in_df) > 0:
            logger.warning(
                f"These variables are not included in the dataframes: {variables_not_in_df}"
            )
            raise ValueError(
                f"{len(variables_not_in_df)} requested variables are not in all Samples: "
                f"{variables_not_in_df}"
            )
        variables = intersection_variables.intersection(variables)
    logger.debug(f"Joint variables in all dataframes: {list(variables)}")

    if (variables is None) or (len(variables) == 0):
        logger.warning("Sample and target have no variables in common")
        return []

    ordered_variables = []
    for val in var_list_for_order:
        if val in variables and val not in ordered_variables:
            ordered_variables.append(val)
    # NOTE: the above is just like:
    # seen = set()
    # ordered_variables = [val for val in dfs_variables[df_for_var_order] if val in variables and val not in seen and not seen.add(val)]

    # TODO: consider changing the return form list to a tuple. But doing so would require to deal with various edge cases around the codebase.
    return ordered_variables


def _coerce_equality_result(equal: Any) -> Optional[bool]:
    """Coerce scalar or vectorized equality results to bool when unambiguous."""
    if isinstance(equal, (bool, np.bool_)):
        return bool(equal)
    if isinstance(equal, np.ndarray):
        array_equal = np.asarray(equal)
        if array_equal.size == 0 or array_equal.dtype.kind != "b":
            return None
        try:
            return bool(array_equal.all())
        except (TypeError, ValueError):
            return None
    if isinstance(equal, (list, tuple)):
        if not equal:
            return None
        coerced_values = [_coerce_equality_result(value) for value in equal]
        if any(value is None for value in coerced_values):
            return None
        return all(bool(value) for value in coerced_values)
    return None


def _values_equal(left: Any, right: Any) -> bool:
    """Return scalar equality for arbitrary list items."""
    if left is right:
        return True
    if isinstance(left, pd.DataFrame) or isinstance(right, pd.DataFrame):
        return (
            isinstance(left, pd.DataFrame)
            and isinstance(right, pd.DataFrame)
            and left.equals(right)
        )
    if isinstance(left, pd.Series) or isinstance(right, pd.Series):
        return (
            isinstance(left, pd.Series)
            and isinstance(right, pd.Series)
            and left.equals(right)
        )
    if isinstance(left, pd.Index) or isinstance(right, pd.Index):
        if not (isinstance(left, pd.Index) and isinstance(right, pd.Index)):
            return False
        if left.equals(right):
            return True
        try:
            return list(left) == list(right)
        except (TypeError, ValueError):
            return False
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        try:
            return bool(np.array_equal(left, right))
        except (TypeError, ValueError):
            return False
    try:
        equal = left == right
    except (TypeError, ValueError):
        try:
            return bool(np.array_equal(left, right))
        except (TypeError, ValueError):
            return False
    coerced_equal = _coerce_equality_result(equal)
    if coerced_equal is not None:
        return coerced_equal
    return False


def _is_safe_hashable_lookup_key(item: Any) -> bool:
    """Return whether item can be safely used for dict lookup."""
    if isinstance(item, (np.ndarray, pd.Index, pd.Series, pd.DataFrame)):
        return False
    try:
        hash(item)
        equal_to_self = item == item
    except (TypeError, ValueError):
        return False
    return isinstance(equal_to_self, (bool, np.bool_))


def _remember_first_item_index(
    first_index_by_hashable_item: dict[Any, int],
    fallback_items: list[tuple[int, Any]],
    item: Any,
    index: int,
) -> None:
    """Store item/index in the fast dict path or the equality-scan fallback."""
    if not _is_safe_hashable_lookup_key(item):
        fallback_items.append((index, item))
        return
    try:
        first_index_by_hashable_item.setdefault(item, index)
    except (TypeError, ValueError):
        fallback_items.append((index, item))


def _find_first_item_index(
    a_list: list[Any],
    first_index_by_hashable_item: dict[Any, int],
    fallback_items: list[tuple[int, Any]],
    item: Any,
) -> Optional[int]:
    """Return the earliest equal item across the dictionary and fallback scans."""
    hashable_index = None
    candidates: Iterable[tuple[int, Any]] = enumerate(a_list)
    if _is_safe_hashable_lookup_key(item):
        try:
            hashable_index = first_index_by_hashable_item.get(item)
        except (TypeError, ValueError):
            pass
        else:
            candidates = fallback_items
    for index, candidate in candidates:
        if hashable_index is not None and index >= hashable_index:
            break
        if _values_equal(item, candidate):
            return index
    return hashable_index


def find_items_index_in_list(a_list: List[Any], items: List[Any]) -> List[int]:
    """Find the first index in a_list for each matching item in items.

    Helpful references:
        - https://stackoverflow.com/a/48898363
        - https://stackoverflow.com/a/176921

    Args:
        a_list (List[Any]): Source items to search.
        items (List[Any]): Items to look up, in the order of the results.

    Returns:
        List[int]: First matching indices, omitting items with no match.
    """
    first_index_by_hashable_item: dict[Any, int] = {}
    fallback_items: list[tuple[int, Any]] = []
    for index, item in enumerate(a_list):
        _remember_first_item_index(
            first_index_by_hashable_item, fallback_items, item, index
        )

    indices: list[int] = []
    for item in items:
        index = _find_first_item_index(
            a_list, first_index_by_hashable_item, fallback_items, item
        )
        if index is not None:
            indices.append(index)
    return indices


def get_items_from_list_via_indices(a_list: List[Any], indices: List[int]) -> List[Any]:
    """Gets a subset of items from a list via indices

    Source code (there doesn't seem to be a better solution): https://stackoverflow.com/a/6632209

    Args:
        a_list (List[Any]): a list of items to extract a list from
        indices (List[int]): a list of indexes of items to get

    Returns:
        List[Any]: a list of extracted items
    """
    return [a_list[i] for i in indices]


def _true_false_str_to_bool(x: str) -> bool:
    """Changes strings such as 'false' to False and 'true' to True.

    Args:
        x (str): String to be converted (ideally 'true' or 'false' - case is ignored).

    Raises:
        ValueError: If x is not 'true' or 'false'.

    Returns:
        bool: True if x is 'true', False if x is 'false'.
    """
    if x.lower() == "false":
        return False
    elif x.lower() == "true":
        return True
    else:
        raise ValueError(
            f"{x} is not an accepted value, please pass either 'True' or 'False' (lower/upper case is ignored)"
        )
