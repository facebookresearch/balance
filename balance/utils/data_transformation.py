# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.


from __future__ import annotations

import copy
import logging
import re
import warnings
from itertools import combinations
from typing import Any, Collection, List, Mapping, Tuple

import numpy as np
import pandas as pd
from balance.utils.input_validation import choose_variables
from balance.utils.pandas_utils import (
    _integer_values_lose_precision,
    _safe_fillna_and_infer,
)

logger: logging.Logger = logging.getLogger(__package__)

NA_INDICATOR_PREFIX: str = "_is_na_"
NA_INDICATOR_TOKEN_PATTERN: str = (
    rf"(?<![A-Za-z0-9_]){re.escape(NA_INDICATOR_PREFIX)}[A-Za-z0-9_]+(?![A-Za-z0-9_])"
)
_REAL_NUMERIC_OBJECT_KINDS = {"floating", "integer", "mixed-integer-float"}


def _fill_missing_for_na_action(df: pd.DataFrame, value: Any) -> pd.DataFrame:
    """Fill missing values while preserving index, columns, and categories."""
    result = _safe_fillna_and_infer(df, value)
    if not isinstance(result, pd.DataFrame):
        raise TypeError("Expected DataFrame fill result")
    return result


def _apply_na_action_to_frame_pair(
    sample_df: pd.DataFrame,
    sample_weights: pd.Series,
    target_df: pd.DataFrame,
    target_weights: pd.Series,
    na_action: str,
    *,
    add_indicator_value: Any = "__NaN__",
    error_prefix: str = "`na_action`",
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Apply a weighting-method NA policy to sample and target inputs.

    Args:
        sample_df: Sample covariates.
        sample_weights: Sample design weights aligned to ``sample_df``.
        target_df: Target covariates.
        target_weights: Target design weights aligned to ``target_df``.
        na_action: Missing-value policy. ``"drop"`` drops missing rows from
            both frames and their corresponding weights. ``"add_indicator"``
            fills missing values in both frames with ``add_indicator_value``.
        add_indicator_value: Fill value used when ``na_action`` is
            ``"add_indicator"``.
        error_prefix: Prefix used in the invalid-policy error message.

    Returns:
        The transformed ``sample_df``, ``sample_weights``, ``target_df``, and
        ``target_weights``.

    Raises:
        ValueError: If ``na_action`` is not ``"add_indicator"`` or ``"drop"``.
    """
    if na_action == "drop":
        sample_clean, sample_weights_clean = drop_na_rows(
            sample_df, sample_weights, "sample"
        )
        target_clean, target_weights_clean = drop_na_rows(
            target_df, target_weights, "target"
        )
        return sample_clean, sample_weights_clean, target_clean, target_weights_clean

    if na_action == "add_indicator":
        sample_filled = _fill_missing_for_na_action(sample_df, add_indicator_value)
        target_filled = _fill_missing_for_na_action(target_df, add_indicator_value)
        return sample_filled, sample_weights, target_filled, target_weights

    raise ValueError(f"{error_prefix} must be 'add_indicator' or 'drop'")


def add_na_indicator(
    df: pd.DataFrame,
    replace_val_obj: str = "_NA",
    replace_val_num: int = 0,
    *,
    unfilled_columns: Collection[str] = (),
    categorical_na_markers: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """If a column in the DataFrame contains NAs, replace these with 0 for
    numerical columns or "_NA" for non-numerical columns,
    and add another column of an indicator variable for which rows were NA.

    Args:
        df (pd.DataFrame): The input DataFrame
        replace_val_obj (str, optional): The value to put instead of nulls for object columns. Defaults to "_NA".
        replace_val_num (int, optional): The value to put instead of nulls for numeric columns. Defaults to 0.
        unfilled_columns: Columns whose missing values remain for a native learner.
            Indicators are still added for these columns.
        categorical_na_markers: Optional fitted replacement labels by column.

    Raises:
        Exception: Can't add NA indicator to DataFrame which contains columns which start with '_is_na_'
        Exception: Can't add NA indicator to columns containing NAs and the value '{replace_val_obj}',

    Returns:
        pd.DataFrame: New dataframe with additional columns
    """
    already_na_cols = [c for c in df.columns if c.startswith(NA_INDICATOR_PREFIX)]
    if len(already_na_cols) > 0:
        raise ValueError(
            "Can't add NA indicator to DataFrame which contains"
            f"columns which start with '{NA_INDICATOR_PREFIX}': {already_na_cols}"
        )

    df = df.copy()
    na = df.isnull()
    na_cols = list(df.columns[na.any(axis="index")])
    na_indicators = na.loc[:, na_cols]
    na_indicators.columns = (NA_INDICATOR_PREFIX + c for c in na_indicators.columns)

    categorical_cols = list(df.columns[df.dtypes == "category"])
    non_numeric_cols = list(
        df.columns[(df.dtypes == "object") | (df.dtypes == "string")]
    )

    for c in list(na_cols):
        if c in unfilled_columns:
            continue
        marker = (categorical_na_markers or {}).get(c, replace_val_obj)
        if marker in set(df[c]):
            raise ValueError(
                f"Can't add NA indicator to columns containing NAs and the value '{marker}', "
                f"i.e. column: {c}"
            )
        if c in categorical_cols or c in non_numeric_cols:
            df[c] = _safe_fillna_and_infer(df[c], marker)
        else:
            df[c] = _safe_fillna_and_infer(df[c], replace_val_num)

    return pd.concat((df, na_indicators), axis=1)


def add_na_indicator_to_combined(
    df: pd.DataFrame,
    *,
    unfilled_columns: Collection[str] = (),
    categorical_na_markers: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Add NA indicator columns to a DataFrame, handling pre-existing ``_is_na_*`` columns.

    :func:`add_na_indicator` raises when the input already contains columns whose
    names start with ``_is_na_``.  This wrapper splits those columns out first,
    applies :func:`add_na_indicator` to the remaining base columns, and then
    re-attaches the original indicator columns so that nothing is duplicated.

    Args:
        df (pd.DataFrame): The input DataFrame, which may or may not already
            contain ``_is_na_*`` columns.
        unfilled_columns: Columns to mark with indicators while leaving their
            missing values for a native learner.
        categorical_na_markers: Optional fitted replacement labels by column.

    Returns:
        pd.DataFrame: The DataFrame with NA indicator columns added for every
            base column that contains missing values.

    Examples:
        Basic usage on a DataFrame without pre-existing indicators:

        >>> import pandas as pd
        >>> from balance.utils.data_transformation import add_na_indicator_to_combined
        >>> df = pd.DataFrame({"x": [1.0, None, 3.0], "y": [0, 1, 2]})
        >>> result = add_na_indicator_to_combined(df)
        >>> result.columns.tolist()
        ['x', 'y', '_is_na_x']

        When the input already contains ``_is_na_*`` columns, they are preserved
        and not duplicated:

        >>> df2 = pd.DataFrame(
        ...     {
        ...         "x": [1.0, None, 3.0],
        ...         "_is_na_y": [0, 1, 0],
        ...     }
        ... )
        >>> result2 = add_na_indicator_to_combined(df2)
        >>> result2.columns.tolist()
        ['x', '_is_na_x', '_is_na_y']
    """
    existing_indicator_cols = [
        col
        for col in df.columns
        if isinstance(col, str) and col.startswith(NA_INDICATOR_PREFIX)
    ]
    if not existing_indicator_cols:
        return add_na_indicator(
            df,
            unfilled_columns=unfilled_columns,
            categorical_na_markers=categorical_na_markers,
        )

    base_cols = [col for col in df.columns if col not in existing_indicator_cols]
    combined_base = add_na_indicator(
        df[base_cols],
        unfilled_columns=unfilled_columns,
        categorical_na_markers=categorical_na_markers,
    )
    # add_na_indicator will create "_is_na_<col>" for every base column that has
    # NAs.  If the input already carried a matching indicator (e.g. "_is_na_foo"
    # exists and "foo" still has NAs), the newly created column would clash with
    # the pre-existing one.  Drop the duplicates so the original indicators are
    # preserved unchanged when we re-attach them below.
    overlapping = [c for c in existing_indicator_cols if c in combined_base.columns]
    if overlapping:
        logger.debug(
            "add_na_indicator_to_combined: dropping %d newly created indicator "
            "column(s) that overlap with pre-existing ones: %s",
            len(overlapping),
            overlapping,
        )
    combined_base = combined_base.drop(columns=overlapping, errors="ignore")
    return pd.concat([combined_base, df[existing_indicator_cols]], axis=1)


def drop_na_rows(
    sample_df: pd.DataFrame, sample_weights: pd.Series, name: str = "sample object"
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Drop rows with missing values in sample_df and their corresponding weights, and the same in target_df.

    Args:
        sample_df (pd.DataFrame): a dataframe representing the sample or target
        sample_weights (pd.Series): design weights for sample or target
        name (str, optional): name of object checked (used for warnings prints). Defaults to "sample object".

    Raises:
        ValueError: Dropping rows led to empty {name}. Maybe try na_action='add_indicator'?

    Returns:
        Tuple[pd.DataFrame, pd.Series]: sample_df, sample_weights without NAs rows
    """
    sample_n = sample_df.shape[0]
    keep = np.asarray(sample_df.notna().all(axis=1))
    sample_df = sample_df.loc[keep]
    sample_weights = sample_weights.iloc[keep]
    sample_n_after = sample_df.shape[0]

    _sample_rate = f"{sample_n - sample_n_after}/{sample_n}"
    logger.warning(f"Dropped {_sample_rate} rows of {name}")
    if sample_n_after == 0:
        raise ValueError(
            f"Dropping rows led to empty {name}. Maybe try na_action='add_indicator'?"
        )
    return (sample_df, sample_weights)


def _restore_weights_at_retained_rows(
    weights: pd.Series, index: pd.Index, kept_rows: np.ndarray
) -> pd.Series:
    """Restore dropped rows as missing weights at their original positions."""
    kept = np.asarray(kept_rows)
    if (
        kept.dtype.kind != "b"
        or kept.shape != (len(index),)
        or np.count_nonzero(kept) != len(weights)
    ):
        raise ValueError("Retained-row mask does not align with the weight rows.")
    restored = np.full(len(index), np.nan)
    restored[kept] = weights.to_numpy()
    return pd.Series(restored, index=index, name=weights.name)


def qcut(
    s: np.ndarray | pd.Series,
    q: int | float,
    duplicates: str = "drop",
    **kwargs: Any,
) -> np.ndarray | pd.Series:
    """Discretize variable into equal-sized buckets based quantiles.
    This is a wrapper to pandas qcut function.

    Args:
        s (_type_): 1d ndarray or Series.
        q (_type_): Number of quantiles (int or float).
        duplicates (str, optional): whether to drop non unique bin edges or raise error ("raise" or "drop").
            Defaults to "drop".

    Returns:
        Series of type object with intervals.

    Raises:
        ValueError: If an integer is too large to convert to float64.
    """
    if s.shape[0] < float(q):
        logger.warning("Not quantizing, too few values")
        return s
    if pd.api.types.is_integer_dtype(s.dtype) or pd.api.types.is_object_dtype(s.dtype):
        values = s if isinstance(s, pd.Series) else pd.Series(s)
        if _integer_values_lose_precision(values, np.dtype("float64")):
            logger.warning(
                "quantize computes bin edges in float64, which rounds integers "
                "larger than 2**53. A value next to a bin edge can fall in the "
                "neighboring bin. Supply a custom transformation for exact groups."
            )
        if pd.api.types.is_object_dtype(s.dtype) and (
            pd.api.types.infer_dtype(values) in _REAL_NUMERIC_OBJECT_KINDS
        ):
            try:
                s = pd.to_numeric(s)
            except OverflowError as error:
                raise ValueError(
                    "quantize cannot bin integers that are too large for float64. "
                    "Supply a custom transformation to define the groups."
                ) from error
    # pyrefly: ignore [missing-attribute]
    return pd.qcut(s, q, duplicates=duplicates, **kwargs).astype("O")


def quantize(
    df: pd.DataFrame | pd.Series,
    q: int = 10,
    variables: List[str] | None = None,
) -> pd.DataFrame | np.ndarray | pd.Series:
    """Cut numeric variables of a DataFrame into quantiles buckets

    Args:
        df (Union[pd.DataFrame, pd.Series]): a DataFrame to transform
        q (int, optional): Number of buckets to create for each variable. Defaults to 10.
        variables (optional): variables to transform.
                    If None, all numeric variables are transformed. Defaults to None.

    Returns:
        pd.DataFrame: DataFrame after quantization. numpy.nan values are kept as is.
    """
    if not (isinstance(df, pd.Series) or isinstance(df, pd.DataFrame)):
        # Necessary because pandas calls the function on the first item on its own
        #  https://stackoverflow.com/questions/21635915/
        df = pd.Series(df)

    if isinstance(df, pd.Series):
        numeric_object = (
            pd.api.types.is_object_dtype(df.dtype)
            and pd.api.types.infer_dtype(df) in _REAL_NUMERIC_OBJECT_KINDS
        )
        if not pd.api.types.is_numeric_dtype(df.dtype) and not numeric_object:
            raise TypeError("series must be numeric")
        return qcut(df, q, duplicates="drop")

    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")

    variables = choose_variables(df, variables=variables)
    numeric_columns = list(df.select_dtypes(include=[np.number]).columns)

    variables = [v for v in variables if v in numeric_columns]

    original_columns = list(df.columns)
    transformed_data = df.loc[:, variables].transform(
        lambda c: qcut(c, q, duplicates="drop")
    )
    untransformed_columns = df.columns.difference(variables)
    transformed_data = pd.concat(
        (df.loc[:, untransformed_columns], transformed_data), axis=1
    )
    return transformed_data.loc[:, original_columns]


# Types that hold every difference of two unsigned values, Python integers for 64 bits.
_SIGNED_FOR_DIFFS = {
    "uint8": "int16",
    "uint16": "int32",
    "uint32": "int64",
    "uint64": "object",
    "UInt8": "Int16",
    "UInt16": "Int32",
    "UInt32": "Int64",
    "UInt64": "object",
}


def _signed_row(row: pd.Series) -> pd.Series:
    """Returns an unsigned integer row in a type in which differences do not wrap."""
    signed = _SIGNED_FOR_DIFFS.get(str(row.dtype))
    return row if signed is None else row.astype(signed)


def row_pairwise_diffs(df: pd.DataFrame) -> pd.DataFrame:
    """Produce the differences between every pair of rows of df

    Unsigned integer values are subtracted in a signed type, so a negative
    difference does not wrap around.

    Args:
        df (pd.DataFrame): DataFrame

    Returns:
        pd.DataFrame: DataFrame with differences between all combinations of rows
    """
    positions = sorted(range(len(df)), key=df.index.__getitem__)
    diffs = []
    for j, i in combinations(positions, 2):
        d = _signed_row(df.iloc[i]) - _signed_row(df.iloc[j])
        source = f"{df.index[i]} - {df.index[j]}"
        # Label the row through the index so a column named "source" is kept.
        diffs.append(d.to_frame(name=source).T.rename_axis(index="source"))
    return pd.concat([df] + diffs)


def auto_spread(
    data: pd.DataFrame, features: List[str] | None = None, id_: str = "id"
) -> pd.DataFrame:
    """Automatically transform a 'long' DataFrame into a 'wide' DataFrame
    by guessing which column should be used as a key, treating all
    other columns as values. At the moment, this will only find a single key column

    Args:
        data (pd.DataFrame):
        features (Optional[list], optional): Defaults to None.
        id_ (str, optional): Defaults to "id".

    Returns:
        pd.DataFrame
    """
    if features is None:
        features = [c for c in data.columns.values if c != id_]

    # Pivot treats a missing key as a distinct label, so include it in pair checks.
    is_unique = {
        column: not data.duplicated([id_, column]).any() for column in features
    }

    unique_groupings = [k for k, v in is_unique.items() if v]
    if len(unique_groupings) < 1:
        logger.warning(f"no unique groupings {is_unique}")
        return data
    elif len(unique_groupings) > 1:
        logger.warning(
            f"{len(unique_groupings)} possible groupings: {unique_groupings}"
        )

    # Always chooses the first unique grouping
    unique_grouping = unique_groupings[0]
    logger.warning(f"Grouping by {unique_grouping}")

    data = data.loc[:, features + [id_]].pivot(index=id_, columns=unique_grouping)
    data.columns = [
        "_".join(map(str, ((unique_grouping,) + c[-1:] + c[:-1])))
        for c in data.columns.values
    ]
    data = data.reset_index()
    return data


def auto_aggregate(
    data: pd.DataFrame,
    features: None = None,
    _id: str = "id",
    # NOTE: we use str as default since using a lambda function directly would make this argument mutable -
    # so if one function call would change it, another function call would get the revised aggfunc argument.
    # Thus, using str is important so to keep our function idempotent.
    aggfunc: str | Any = "sum",
) -> pd.DataFrame:
    # The default aggregation function is a lambda around sum(x), because as of
    # Pandas 0.22.0, Series.sum of an all-na Series is 0, not nan

    if features is not None:
        warnings.warn(
            "features argument is unused, it will be removed in the future",
            DeprecationWarning,
            stacklevel=2,
        )

    if isinstance(aggfunc, str):
        if aggfunc == "sum":

            def _f(x: Any) -> int:
                return sum(x)

            aggfunc = _f
        else:
            raise ValueError(
                f"unknown aggregate function name {aggfunc}, accepted values are ('sum',)."
            )

    try:
        data_without_id = data.drop(columns=[_id])
    except KeyError:
        raise ValueError(f"data must have a column named {_id}")

    all_columns = data_without_id.columns.to_list()

    numeric_columns = data_without_id.select_dtypes(
        include=[np.number]
    ).columns.to_list()

    if set(all_columns) != set(numeric_columns):
        raise ValueError(
            "Not all covariates are numeric. The function will not aggregate automatically."
        )

    return pd.pivot_table(data, index=_id, aggfunc=aggfunc).reset_index()


def fct_lump(s: pd.Series, prop: float = 0.05) -> pd.Series:
    """Lumps infrequent levels into '_lumped_other'.
    Note that all values with proportion less than prop output the same value '_lumped_other'.

    Args:
        s (pd.Series): pd.series to lump, with dtype of integer, numeric, object, or category (category will be converted to object)
        prop (float, optional): the proportion of infrequent levels to lump. Defaults to 0.05.

    Returns:
        pd.Series: pd.series (with category dtype converted to object, if applicable)
    """
    # Handle value_counts with object-dtype to maintain consistent behavior
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="The behavior of value_counts with object-dtype is deprecated.*",
            category=FutureWarning,
        )
        props = s.value_counts() / s.shape[0]

    small_categories = props[props < prop].index.tolist()

    remainder_category_name = "_lumped_other"
    while remainder_category_name in props.index:
        remainder_category_name = remainder_category_name * 2

    # Convert to object dtype unless already string dtype
    s = s.copy() if pd.api.types.is_string_dtype(s.dtype) else s.astype("object")

    # Replace small categories with the remainder category name
    mask = s.isin(small_categories).fillna(False)
    s.loc[mask] = remainder_category_name
    return s


def fct_lump_by(s: pd.Series, by: pd.Series, prop: float = 0.05) -> pd.Series:
    """Lumps infrequent levels into '_lumped_other, only does so per
    value of the grouping variable `by`. Useful, for example, for keeping the
    most important interactions in a model.

    Args:
        s (pd.Series): pd.series to lump
        by (pd.Series): pd.series according to which group the data
        prop (float, optional): the proportion of infrequent levels to lump. Defaults to 0.05.

    Returns:
        pd.Series: pd.series, we keep the index of s as the index of the result.
    """
    res = copy.deepcopy(s)
    # pandas groupby doesnt preserve order
    for subgroup in pd.unique(by):
        mask = by == subgroup
        grouped_res = fct_lump(res.loc[mask], prop=prop)
        # Ensure dtype compatibility before assignment
        if not pd.api.types.is_string_dtype(res.dtype):
            res = res.astype("object")
        res.loc[mask] = grouped_res
    return res
