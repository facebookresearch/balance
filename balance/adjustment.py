# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.


from __future__ import annotations

import functools
import logging
import math
import sys
from typing import Any, Callable, cast, Dict, Literal, Tuple

import numpy as np
import numpy.typing as npt
import pandas as pd
from balance import util as balance_util
from balance.utils.pandas_utils import _concat_rows, _integer_values_lose_precision
from balance.weighting_methods import (
    adjust_null as balance_adjust_null,
    cbps as balance_cbps,
    ipw as balance_ipw,
    poststratify as balance_poststratify,
    rake as balance_rake,
)
from pandas.api.types import (
    is_bool_dtype,
    is_complex_dtype,
    is_float_dtype,
    is_numeric_dtype,
)

logger: logging.Logger = logging.getLogger(__package__)


BALANCE_WEIGHTING_METHODS: Dict[str, Callable[..., Any]] = {
    "ipw": balance_ipw.ipw,
    "cbps": balance_cbps.cbps,
    "null": balance_adjust_null.adjust_null,
    "poststratify": balance_poststratify.poststratify,
    "rake": balance_rake.rake,
}


def _validate_limit(limit: float | int | None, n_weights: int) -> float | None:
    """Validate and adjust a percentile limit for use when clipping percentiles.

    This function prepares percentile limits for winsorization by:
    1. Validating that finite limits are within valid bounds (0-1)
    2. Adding a small adjustment to finite, non-zero limits to ensure at least
       one value gets winsorized at the boundary percentile

    The adjustment prevents edge cases where the exact percentile value might not
    trigger winsorization due to floating-point precision or discrete data distributions.
    The adjustment is the minimum of (2/n_weights, limit/10), capped at 1.0.

    Special cases:
    - None: Returns None unchanged (no winsorization on this side)
    - 0: Returns 0.0 (no winsorization on this side)
    - Non-finite (inf): Returns as-is without validation or adjustment

    Args:
        limit (Union[float, int, None]): The percentile limit to validate.
            For finite values, should be between 0 and 1.
        n_weights (int): The number of weights in the dataset. Used to calculate
            an adjustment factor that scales inversely with sample size.

    Returns:
        Union[float, None]: The validated and adjusted limit, or None if the
            input limit was None.

    Raises:
        ValueError: If the limit is finite and not between 0 and 1.
    """
    if limit is None:
        return None
    limit = float(limit)
    if limit == 0:
        return 0.0
    # Check for non-finite values before validating range
    if not np.isfinite(limit):
        return limit
    # Validate range only for finite values
    if limit < 0 or limit > 1:
        raise ValueError("Percentile limits must be between 0 and 1")
    # Apply adjustment for finite values within valid range
    extra = min(2.0 / max(n_weights, 1), limit / 10.0)
    adjusted = min(limit + extra, 1.0)
    return adjusted


def _quantile_with_method(
    data: pd.Series | npt.NDArray, q: float, method: str
) -> float:
    """Compute a quantile with explicit method selection.

    Args:
        data: Array-like input that can be consumed by ``np.asarray``.
        q: Quantile to compute in the inclusive range ``[0, 1]``.
        method: Quantile algorithm to use. Typical values include
            ``"higher"``/``"lower"`` (step functions) and ``"linear"``
            (default continuous interpolation). The value is forwarded to
            ``np.quantile`` via the ``method`` argument when available.

    Returns:
        ``float``: The computed quantile value converted to ``float``.

    Examples:
    .. code-block:: python

        _quantile_with_method([1, 2, 3, 4], 0.25, "higher")
        2.0
        _quantile_with_method([1, 2, 3, 4], 0.75, "lower")
        3.0
    """

    array_data = np.asarray(data, dtype=np.float64)
    # NumPy's type stubs cover the keyword for the installed version only.
    quantile = cast(Callable[..., np.float64], np.quantile)
    try:
        return float(quantile(array_data, q, method=method))
    except TypeError:
        # Older NumPy versions (<1.22) use the ``interpolation`` kwarg.
        return float(quantile(array_data, q, interpolation=method))


def _rescale_weights(
    weights: pd.Series, source: float, target: float, *, source_exponent: int = 0
) -> pd.Series:
    """Apply a ratio without rounding away small weights before the final scale."""
    if source_exponent == 0:
        if source == target and 0.0 < abs(source) < math.inf:
            return weights
        scale = target / source
        if math.isfinite(scale) and (
            target == 0.0
            or (
                abs(scale) >= sys.float_info.min
                and abs(target) < sys.float_info.max / 2
            )
        ):
            return weights * scale
        if not (math.isfinite(source) and math.isfinite(target)):
            return (weights / source) * target

    # The optional exponent accounts for a source total that could not be
    # represented directly. Combine exponents before rounding the row weights.
    source_mantissa, mantissa_exponent = math.frexp(source)
    target_mantissa, target_exponent = math.frexp(target)
    mantissas, exponents = np.frexp(weights.to_numpy(dtype=np.float64))
    with np.errstate(over="ignore", under="ignore"):
        scaled = np.ldexp(
            (mantissas / source_mantissa) * target_mantissa,
            exponents + (target_exponent - mantissa_exponent - source_exponent),
        )
    return pd.Series(scaled, index=weights.index, name=weights.name)


def _weight_mean(weights: pd.Series) -> float:
    """Compute the mean when the finite weights have an overflowing sum."""
    with np.errstate(over="ignore", invalid="ignore"):
        mean = float(weights.mean())
    if not math.isfinite(mean):
        magnitude = float(weights.abs().max())
        if 0 < magnitude < math.inf:
            mean = float((weights / magnitude).mean()) * magnitude
    return mean


def _weight_total(weights: pd.Series) -> tuple[float, int]:
    """Return the sum and a power-of-two scale for a sum outside float64."""
    with np.errstate(over="ignore", invalid="ignore"):
        total = float(weights.sum())
    if math.isfinite(total):
        return total, 0

    values = weights.to_numpy(dtype=np.float64)
    if np.isinf(values).any():
        return total, 0

    # Scale only the sum computation. Scaling the rows themselves could
    # erase tiny weights that are representable after final normalization.
    exponent = len(weights).bit_length()
    with np.errstate(under="ignore"):
        return float(np.nansum(np.ldexp(values, -exponent))), exponent


def _apply_weight_ratios(
    weights: np.ndarray, numerators: np.ndarray, denominators: np.ndarray
) -> np.ndarray:
    """Multiply row weights by ratios without overflowing an intermediate."""
    supported = (weights != 0) & (numerators != 0) & (denominators != 0)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        ratios = np.divide(
            numerators,
            denominators,
            out=np.zeros_like(weights, dtype=float),
            where=supported,
        )
        result = np.multiply(
            weights, ratios, out=np.zeros_like(weights, dtype=float), where=supported
        )
        unstable = supported & (
            (np.abs(ratios) < sys.float_info.min) | ~np.isfinite(result)
        )
        if unstable.any():
            weight_mantissa, weight_exponent = np.frexp(weights[unstable])
            numerator_mantissa, numerator_exponent = np.frexp(numerators[unstable])
            denominator_mantissa, denominator_exponent = np.frexp(
                denominators[unstable]
            )
            result[unstable] = np.ldexp(
                weight_mantissa * (numerator_mantissa / denominator_mantissa),
                weight_exponent + numerator_exponent - denominator_exponent,
            )
    return result


def trim_weights(
    weights: pd.Series | npt.NDArray | list[float] | tuple[float, ...],
    weight_trimming_mean_ratio: float | int | None = None,
    weight_trimming_percentile: float | Tuple[float, float] | None = None,
    verbose: bool = False,
    keep_sum_of_weights: bool = True,
    target_sum_weights: float | int | np.floating | None = None,
) -> pd.Series:
    """Trim extreme weights using mean ratio clipping or percentile-based winsorization.

    The user cannot supply both weight_trimming_mean_ratio and weight_trimming_percentile.
    If neither is supplied, the original weights are returned unchanged.

    **Mean Ratio Trimming (weight_trimming_mean_ratio)**:
    When specified, weights are clipped from above at mean(weights) * ratio, then
    renormalized to preserve the original mean. This is a hard upper bound.
    Note: Final weights may slightly exceed the trimming ratio due to renormalization
    redistributing the clipped weight mass across all observations.

    **Percentile-Based Winsorization (weight_trimming_percentile)**:
    When specified, extreme weights are replaced with less extreme values using
    percentile clipping. By default, winsorization affects both tails of the
    distribution symmetrically, unlike mean ratio trimming which only clips from
    above.

    Behavior:

    - A single value of 0.1 winsorizes below the 10th and above the 90th percentile.
    - A tuple specifies the lower and upper tails independently.
    - The tuple ``(0.1, 0)`` winsorizes only below the 10th percentile.
    - The tuple ``(0, 0.1)`` winsorizes only above the 90th percentile.
    - The tuple ``(0.01, 0.05)`` winsorizes below the 1st and above the 95th percentile.

    Important implementation detail: Percentile limits are automatically adjusted
    upward slightly (via _validate_limit) to ensure at least one value gets
    winsorized at boundary percentiles. This prevents edge cases where discrete
    distributions or floating-point precision might prevent winsorization at the
    exact percentile value. The adjustment is min(2/n_weights, limit/10), capped at 1.0.

    After trimming/winsorization, if keep_sum_of_weights=True (default), weights
    are rescaled to preserve the original sum of weights.  Alternatively, pass a
    ``target_sum_weights`` to rescale the trimmed weights so their sum matches a
    desired total.

    Args:
        weights (pd.Series | np.ndarray | list[float] | tuple[float, ...]): Weights to trim.
            Arrays and sequences will be converted to pd.Series internally.
        weight_trimming_mean_ratio (float | int | None, optional): Ratio for upper bound
            clipping as mean(weights) * ratio. Mutually exclusive with
            weight_trimming_percentile. Defaults to None.
        weight_trimming_percentile (float | tuple[float, float] | None, optional):
            Percentile limits for winsorization. Value(s) must be between 0 and 1.
            A single float applies symmetrically to both tails. A tuple
            ``(lower_percentile, upper_percentile)`` controls each tail independently.
            Mutually exclusive with weight_trimming_mean_ratio. Defaults to None.
        verbose (bool, optional): Whether to log details about the trimming process.
            Defaults to False.
        keep_sum_of_weights (bool, optional): Whether to rescale weights after trimming
            to preserve the original sum of weights. Defaults to True.
        target_sum_weights (float | int | np.floating | None, optional): If
            provided, rescale the trimmed weights so their sum equals this
            target. ``None`` (default) leaves the post-trimming sum unchanged.

    Raises:
        TypeError: If weights is not np.array or pd.Series.
        ValueError: If both weight_trimming_mean_ratio and weight_trimming_percentile
            are specified, if weight_trimming_percentile tuple has length != 2,
            or if both tails are requested and their limits sum to 1 or more
            (so the lower winsorization bound would exceed the upper one).

    Returns:
        pd.Series (of type float64): Trimmed weights with the same index as input

    Examples:
        .. code-block:: python

            import pandas as pd
            from balance.adjustment import trim_weights
            weights = pd.Series(range(1, 101))
            symmetric = trim_weights(
                weights,
                weight_trimming_percentile=0.01,
                keep_sum_of_weights=False,
            )
            symmetric.equals(pd.Series(range(1, 101)).clip(3, 98).astype(float))
            # True
            upper = trim_weights(
                weights,
                weight_trimming_percentile=(0.0, 0.05),
                keep_sum_of_weights=False,
            )
            upper.equals(pd.Series(range(1, 101)).clip(upper=94).astype(float))
            # True
    """

    original_name = getattr(weights, "name", None)

    if isinstance(weights, pd.Series):
        weights = weights.astype(np.float64)
    elif isinstance(weights, (np.ndarray, list, tuple)):
        weights = pd.Series(
            np.asarray(weights, dtype=np.float64), dtype=np.float64, name=original_name
        )
    else:
        raise TypeError(
            "weights must be np.array, list, tuple, or pd.Series, are of type: "
            f"{type(weights)}"
        )
    weights_index = weights.index

    n_weights = len(weights)
    if n_weights == 0:
        return pd.Series(dtype=np.float64)

    if (weight_trimming_mean_ratio is not None) and (
        weight_trimming_percentile is not None
    ):
        raise ValueError(
            "Only one of weight_trimming_mean_ratio and "
            "weight_trimming_percentile can be set"
        )

    original_mean = _weight_mean(weights)

    if weight_trimming_mean_ratio is not None:
        max_val = float(weight_trimming_mean_ratio) * original_mean
        percent_trimmed = weights[weights > max_val].count() / weights.count()
        weights = weights.clip(upper=max_val)
        if verbose:
            if percent_trimmed > 0:
                logger.debug("Clipping weights to %s (before renormalizing)" % max_val)
                logger.debug("Clipped %s of the weights" % percent_trimmed)
            else:
                logger.debug("No extreme weights were trimmed")

        weights = pd.Series(
            np.asarray(weights, dtype=np.float64),
            index=weights_index,
            name=original_name,
        )
    elif weight_trimming_percentile is not None:
        # Winsorize using percentile clipping
        percentile = weight_trimming_percentile
        if isinstance(percentile, (list, tuple, np.ndarray)):
            if len(percentile) != 2:
                raise ValueError(
                    "weight_trimming_percentile must be a single value or a length-2 iterable"
                )
            lower_limit, upper_limit = percentile
        else:
            lower_limit = upper_limit = percentile

        # Treat 0 or None as "no winsorization" for that side before applying
        # validation adjustments that guarantee at least one affected value.
        normalized_limits = (
            None if (lower_limit is None or lower_limit == 0) else float(lower_limit),
            None if (upper_limit is None or upper_limit == 0) else float(upper_limit),
        )
        adjusted_limits = (
            _validate_limit(normalized_limits[0], n_weights),
            _validate_limit(normalized_limits[1], n_weights),
        )
        lower_requested = normalized_limits[0] or 0.0
        upper_requested = normalized_limits[1] or 0.0
        if (
            normalized_limits[0] is not None
            and normalized_limits[1] is not None
            and np.isfinite(lower_requested)
            and np.isfinite(upper_requested)
            and lower_requested + upper_requested >= 1
        ):
            raise ValueError(
                "weight_trimming_percentile limits must satisfy lower + upper < 1 "
                f"(got lower={lower_requested}, upper={upper_requested}). A single "
                "value winsorizes both tails, so it must be below 0.5. Use 0.05 "
                "to winsorize 5% at each tail, or (0.0, 0.05) for only the top 5%."
            )

        lower_limit_adjusted = adjusted_limits[0]
        upper_limit_adjusted = adjusted_limits[1]

        lower_bound = (
            None
            if lower_limit_adjusted is None
            else _quantile_with_method(weights, lower_limit_adjusted, "higher")
        )
        upper_bound = (
            None
            if upper_limit_adjusted is None
            else _quantile_with_method(weights, 1 - upper_limit_adjusted, "lower")
        )

        if verbose:
            logger.debug(
                "Winsorizing weights to %s percentile" % str(weight_trimming_percentile)
            )

        if (
            lower_bound is not None
            and upper_bound is not None
            and lower_bound > upper_bound
        ):
            raise ValueError(
                "weight_trimming_percentile limits are too wide for these weights: "
                f"the lower bound ({lower_bound}) exceeds the upper bound "
                f"({upper_bound}). Use smaller percentile limits."
            )

        weights = balance_util._assert_type(
            weights.clip(lower=lower_bound, upper=upper_bound), pd.Series
        )

    if keep_sum_of_weights:
        trimmed_mean = _weight_mean(weights)
        if trimmed_mean == 0.0:
            if original_mean != 0.0:
                raise ValueError(
                    "Trimming removed all weight mass; cannot preserve the original sum."
                )
        elif target_sum_weights is None or not (
            abs(original_mean) > sys.float_info.max / n_weights
            and math.isfinite(original_mean)
        ):
            weights = _rescale_weights(weights, trimmed_mean, original_mean)

    if target_sum_weights is not None:
        target_total = float(target_sum_weights)
        current_total, source_exponent = _weight_total(weights)
        if current_total == 0.0:
            raise ValueError("Cannot normalise weights because their sum is zero.")
        weights = _rescale_weights(
            weights, current_total, target_total, source_exponent=source_exponent
        )

    return weights.rename(original_name)


def _trim_weights_on_support(
    weights: pd.Series, supported: np.ndarray, **options: Any
) -> pd.Series:
    """Trim and normalize only the ``supported`` weights; the rest stay at 0."""
    if supported.all():
        return trim_weights(weights, **options)
    if not supported.any():
        raise ValueError("Cannot normalise weights because their sum is zero.")

    trimmed = trim_weights(weights.iloc[supported], **options)
    restored = pd.Series(0.0, index=weights.index, name=weights.name)
    restored.iloc[supported] = trimmed.to_numpy()
    return restored


def _trim_propensity_weights(
    weights: pd.Series, supported: np.ndarray, **options: Any
) -> pd.Series:
    """Keep zero design weights at zero when trimming propensity weights."""
    if options.get("weight_trimming_percentile") is not None:
        return _trim_weights_on_support(weights, supported, **options)
    # The mean-ratio cap uses the full sample mean, including zero weights.
    if not supported.all():
        weights = weights.where(supported, 0.0)
    return trim_weights(weights, **options)


def _check_single_trimming_option(
    method_name: str,
    weight_trimming_mean_ratio: float | int | None,
    weight_trimming_percentile: float | Tuple[float, float] | None,
) -> None:
    """Fail fast when a weighting method gets both trimming options.

    ``ipw`` and ``cbps`` default to ``weight_trimming_mean_ratio=20``, so a
    caller who only passes ``weight_trimming_percentile`` must also pass
    ``weight_trimming_mean_ratio=None``.

    Raises:
        ValueError: If both trimming options are set.
    """
    if (
        weight_trimming_mean_ratio is not None
        and weight_trimming_percentile is not None
    ):
        raise ValueError(
            f"{method_name}() got both weight_trimming_mean_ratio="
            f"{weight_trimming_mean_ratio} and weight_trimming_percentile="
            f"{weight_trimming_percentile}, but only one trimming option can be "
            "used. weight_trimming_mean_ratio defaults to 20; pass "
            "weight_trimming_mean_ratio=None to winsorize with "
            "weight_trimming_percentile."
        )


_CELL_MISSING_LABEL = "__NaN__"
_CELL_LITERAL_PREFIX = "__balance_cell_literal__"


def _escape_cell_literal(value: Any) -> Any:
    """Reserve a label for missing cells while keeping literal labels distinct."""
    if isinstance(value, str) and (
        value == _CELL_MISSING_LABEL or value.startswith(_CELL_LITERAL_PREFIX)
    ):
        return _CELL_LITERAL_PREFIX + value
    return value


def _reject_ambiguous_legacy_cells(
    sample: pd.DataFrame,
    target: pd.DataFrame,
    columns: list[str],
    is_transfer: bool,
) -> None:
    """Reject rows that an older artifact's missing-cell label cannot identify.

    Older artifacts store missing values and the literal ``"__NaN__"`` in one
    cell. Missing values still map to that cell, as they did when the model was
    fitted. New data with the literal label is rejected, and so is in-place
    replay of data that held both kinds of value.
    """
    for column in columns:
        if column not in sample or column not in target:
            continue
        sample_has_literal = bool(sample[column].eq(_CELL_MISSING_LABEL).any())
        if is_transfer:
            ambiguous = sample_has_literal
        else:
            ambiguous = (
                sample_has_literal or target[column].eq(_CELL_MISSING_LABEL).any()
            ) and (sample[column].isna().any() or target[column].isna().any())
        if ambiguous:
            raise ValueError(
                f"Legacy weighting model has ambiguous missing-cell labels for "
                f"'{column}'. Re-fit to distinguish missing values from "
                f"the literal '{_CELL_MISSING_LABEL}'."
            )


def default_transformations(
    dfs: tuple[pd.DataFrame, ...] | list[pd.DataFrame],
) -> Dict[str, Callable[..., Any]]:
    """
    Apply default transformations to dfs, i.e.
    quantize to numeric columns and fct_lump to non-numeric and boolean

    Args:
        dfs (tuple[pd.DataFrame, ...] | list[pd.DataFrame]): A list or tuple of dataframes

    Returns:
        Dict[str, Callable]: Dict of transformations

    Examples:
    .. code-block:: python

        import pandas as pd
        from balance.adjustment import default_transformations
        df = pd.DataFrame({"age": [20, 30], "gender": ["f", "m"]})
        transformations = default_transformations((df,))
        sorted(transformations.keys())
        # ['age', 'gender']
    """
    dtypes = {}
    for d in dfs:
        dtypes.update(d.dtypes.to_dict())

    transformations = {}
    for k, v in dtypes.items():
        # Notice that in pandas: pd.api.types.is_numeric_dtype(pd.Series([True, False])) == True
        # Hence, we need to explicitly check that not is_bool_dtype(v)
        # see: https://github.com/pandas-dev/pandas/issues/38378
        if (is_numeric_dtype(v)) and (not is_bool_dtype(v)):
            transformations[k] = balance_util.quantize
        else:
            # pyrefly: ignore [unsupported-operation]
            transformations[k] = balance_util.fct_lump
    return transformations


def _concat_for_transformations(dfs: Tuple[pd.DataFrame, ...]) -> pd.DataFrame:
    """Combine frames by position, boxing integer columns only when promotion is lossy."""
    combined = _concat_rows(dfs, ignore_index=True)
    if not combined.columns.is_unique:
        return combined
    for column, dtype in combined.dtypes.items():
        if not (is_float_dtype(dtype) or is_complex_dtype(dtype)):
            continue
        numpy_dtype = np.dtype(
            getattr(dtype, "numpy_dtype", getattr(dtype, "subtype", dtype))
        )
        if any(
            column in frame
            and _integer_values_lose_precision(frame[column], numpy_dtype)
            for frame in dfs
        ):
            combined[column] = np.concatenate(
                [
                    (
                        frame[column].to_numpy(dtype=object)
                        if column in frame
                        else np.full(len(frame), np.nan, dtype=object)
                    )
                    for frame in dfs
                ]
            )
    return combined


def apply_transformations(
    dfs: Tuple[pd.DataFrame, ...],
    transformations: Dict[str, Callable[..., Any]] | str | None,
    drop: bool = True,
) -> Tuple[pd.DataFrame, ...]:
    """Apply the specified transformations to all input DataFrames.

    - A column specified in ``transformations`` is added if it is absent from the inputs.
    - Columns outside ``transformations`` are dropped unless ``drop=False``.
    - DataFrames are concatenated first, so functions such as ``max`` operate on
      values from all inputs. Columns use object dtype when numeric promotion
      would round their integer values.
    - Series results align to the concatenated input by index. Array results
      align by position. Each returned DataFrame gets back its original index.
    - Each variable can be transformed once. To transform a new variable,
      include the transformation in its definition.
    - If data types mismatch, use ``_set_warnings("DEBUG")`` to check whether
      missing input columns caused transformations to be treated as additions.

    Args:
        dfs (Tuple[pd.DataFrame, ...]): The DataFrames on which to operate
        transformations (Dict[str, Callable[..., Any]] | str | None): Mapping from column name to function to apply.
            Transformations of existing columns should be specified as functions
            of those columns (e.g. `lambda x: x*2`), whereas additions of new
            columns should be specified as functions of the DataFrame
            (e.g. `lambda x: x.column_a + x.column_b`).
        drop (bool, optional): Whether to drop columns which are
              not specified in `transformations`. Defaults to True.

    Raises:
        NotImplementedError: When passing an unknown "transformations" argument.

    Returns:
        Tuple[pd.DataFrame, ...]: tuple of pd.DataFrames

    Examples:
        .. code-block:: python

            from balance.adjustment import apply_transformations
            import pandas as pd
            import numpy as np

            apply_transformations(
                (pd.DataFrame({'d': [1, 2, 3], 'e': [4, 5, 6]}),),
                {'d': lambda x: x*2, 'f': lambda x: x.d+x.e}
            )

            # (   f  d
            #  0  5  2
            #  1  7  4
            #  2  9  6,)

    """
    if not isinstance(dfs, tuple):
        raise TypeError("'dfs' argument must be a tuple of DataFrames")
    if not all(isinstance(x, pd.DataFrame) for x in dfs):
        raise TypeError("'dfs' must contain DataFrames")

    if transformations is None:
        return dfs
    elif isinstance(transformations, str):
        if transformations == "default":
            transformations = default_transformations(dfs)
        else:
            raise NotImplementedError(f"Unknown transformations {transformations}")

    ns = [0] + list(np.cumsum([x.shape[0] for x in dfs]))
    boundaries = [(ns[i], ns[i + 1]) for i in range(0, len(ns) - 1)]
    indices = [x.index for x in dfs]

    # Use positional labels for transformations over frames with overlapping indexes.
    all_data = _concat_for_transformations(dfs)

    # additions is new columns to add to data. i.e.: column names that appear in transformations
    #   but are not present in all_data.
    additions = {k: v for k, v in transformations.items() if k not in all_data.columns}
    transformations = {
        k: v for k, v in transformations.items() if k in all_data.columns
    }
    logger.info(f"Adding the variables: {list(additions.keys())}")
    logger.info(f"Transforming the variables: {list(transformations.keys())}")
    logger.debug(
        f"Total number of added or transformed variables: {len(additions) + len(transformations)}"
    )

    if len(additions) + len(transformations) == 0:
        raise ValueError("No transformations or additions passed")

    if len(additions) > 0:
        added = all_data.assign(**additions).loc[:, list(additions.keys())]
    else:
        added = None

    if len(transformations) > 0:
        # NOTE: .copy(deep=False) is used to avoid a false alarm that sometimes happen.
        # When we take a slice of the DataFrame (all_data[k]), it is passed to a function
        # inside v from transformations (e.g.: fct_lump), it would then sometimes raise:
        # SettingWithCopyWarning: A value is trying to be set on a copy of a slice from a DataFrame.
        # Adding .copy(deep=False) solves this.
        # See: https://stackoverflow.com/a/54914752
        transformed = pd.DataFrame(
            {k: v(all_data.copy(deep=False)[k]) for k, v in transformations.items()},
            index=all_data.index,
        )
    else:
        transformed = None

    # pyrefly: ignore [no-matching-overload]
    out = pd.concat((added, transformed), axis=1)

    dropped_columns = list(set(all_data.columns.values) - set(out.columns.values))

    if len(dropped_columns) > 0:
        if drop:
            logger.warning(f"Dropping the variables: {dropped_columns}")
        else:
            out = pd.concat((out, all_data.loc[:, dropped_columns]), axis=1)
    logger.info(f"Final variables in output: {list(out.columns)}")

    if logger.isEnabledFor(logging.DEBUG):
        for column, values in out.items():
            # Count levels without sorting or promoting mixed scalars.
            keys = pd.Index(values, dtype=object, tupleize_cols=False)
            try:
                codes, levels = pd.factorize(keys, use_na_sentinel=False)
            except TypeError:
                logger.debug(
                    "Skipping frequency table for unhashable values in %s", column
                )
                continue
            frequencies = pd.Series(np.bincount(codes), index=levels)
            logger.debug("Frequency table of column %s:\n%s", column, frequencies)
            logger.debug("Number of levels of column %s:\n%d", column, len(levels))

    return tuple(
        out.iloc[start:stop].set_axis(index, axis="index")
        for (start, stop), index in zip(boundaries, indices)
    )


# Sentinel for ``_reject_data_dependent_transfer`` to distinguish
# "caller did not supply transformations_effective" from "caller
# explicitly passed None" (the latter is a valid value: it means the
# fit-time effective transformations dict was filtered down to an empty
# dict and stored as None, e.g. when every user-supplied transform key
# was out of scope for the selected variables).
_UNSET_EFFECTIVE_TRANSFORMATIONS: Any = object()


def _unwrap_partial(fn: Any) -> Any:
    """Return the base callable wrapped by one or more ``functools.partial``s.

    ``functools.partial`` is available as a concrete type on Python 3.9, so
    ``isinstance(..., functools.partial)`` is both compatible with the minimum
    supported runtime and more precise than checking for a ``func`` attribute
    that unrelated objects may define. Non-partial values are returned
    unchanged so callers can safely pass arbitrary transformation values.
    """
    while isinstance(fn, functools.partial):
        fn = fn.func
    return fn


def _reject_data_dependent_transfer(
    transformations_origin: Any,
    *,
    method_name: str,
    transformations_effective: Any = _UNSET_EFFECTIVE_TRANSFORMATIONS,
) -> None:
    """Guard ``predict_weights(data=...)`` against unsafe transformation replay.

    Shared by ``rake._predict_weights_from_model`` and
    ``poststratify._predict_weights_from_model``. ``cbps`` and ``ipw``
    have their own ``predict_weights(data=...)`` paths in
    :class:`BalanceFrame` but do not currently persist
    ``transformations_origin`` or invoke this guard; they may adopt both
    if they need protection against replaying fit-time data-dependent
    transformations on a different scoring sample.

    Raises if the fitted model's ``transformations`` argument is
    data-dependent and therefore unsafe to replay across a different
    scoring sample, namely:

    - ``transformations='default'``: the default-transformations dispatcher
      computes bin edges / kept levels from the fit-time data, so the
      stored transformed cells do not generalize.
    - An explicit ``dict`` whose values include direct references to
      balance's known data-dependent helpers (``quantize`` or
      ``fct_lump``), or ``functools.partial(...)`` wrappers around those
      helpers: same hazard, just user-supplied.

    Offender detection runs against ``transformations_effective`` (the
    filtered dict actually applied at fit time, ``model['transformations']``)
    when callers supply it, so a ``quantize`` / ``fct_lump`` reference
    for an out-of-scope variable that was filtered out at fit time does
    not falsely block transfer scoring. ``None`` is a valid value here
    (it means the filtered effective dict was empty) and yields no
    rejection. The ``'default'`` check still runs against
    ``transformations_origin`` so the user's literal intent is what gets
    rejected.

    Best-effort: this guard catches direct references and
    ``functools.partial(...)`` wrappers around balance's known
    data-dependent helpers, but it cannot detect arbitrary top-level wrapper
    functions or user-defined data-dependent transformations. The
    general invariant is: any callable whose output for a row depends on
    other rows in the input is unsafe to replay on a different sample.
    Users supplying such transformations are responsible for either (a)
    wrapping them as deterministic functions of stored fit-time
    parameters (e.g. a wrapper that closes over pre-computed bin edges
    or kept-level lists, not over the input frame) or (b) re-fitting the
    method on the scoring data.

    Args:
        transformations_origin: The ``transformations`` argument the user
            passed at fit time, stored in ``model['transformations_origin']``.
            Used for the ``'default'`` rejection.
        method_name: Weighting-method name for the error messages (e.g.
            ``'rake'``, ``'poststratify'``).
        transformations_effective: The effective ``transformations`` dict
            actually applied at fit time (typically ``model['transformations']``).
            Used for the data-dependent-helper rejection. Passing
            ``None`` is meaningful (the empty/filtered case and yields
            no rejection); omitting the argument entirely falls back to
            inspecting ``transformations_origin`` so direct unit tests
            can supply a single dict.

    Raises:
        ValueError: If ``transformations_origin`` is ``'default'`` or
            the effective transformations dict references
            ``quantize``/``fct_lump`` directly or via ``functools.partial``.
    """
    method_label = method_name.capitalize()
    fit_call_hint = f"BalanceFrame.fit(method='{method_name}')"

    if transformations_origin == "default":
        raise ValueError(
            f"{method_label} predict_weights(data=...) is unsupported for "
            "models fitted with transformations='default' because those "
            "transformations are data-dependent and not replayable across "
            f"new samples. {fit_call_hint} uses transformations='default' "
            "out of the box; to enable transfer scoring, pass deterministic "
            "transformations explicitly at fit time (a custom function that "
            "closes over fit-time-computed parameters such as bin edges or "
            "kept-level lists, not over the input frame) or re-fit "
            f"{method_name} on the scoring data."
        )
    inspect = (
        transformations_effective
        if transformations_effective is not _UNSET_EFFECTIVE_TRANSFORMATIONS
        else transformations_origin
    )
    if isinstance(inspect, dict):
        from balance.utils.data_transformation import fct_lump, quantize

        data_dependent_helpers = {quantize, fct_lump}

        offenders = sorted(
            {
                getattr(unwrapped_fn, "__name__", repr(unwrapped_fn))
                for unwrapped_fn in (_unwrap_partial(fn) for fn in inspect.values())
                if unwrapped_fn in data_dependent_helpers
            }
        )
        if offenders:
            raise ValueError(
                f"{method_label} predict_weights(data=...) is unsupported "
                "for models fitted with data-dependent transformations "
                f"({', '.join(offenders)}). These recompute bins/levels "
                "from the scoring data, so stored cell ratios no longer "
                "line up with the transformed scoring cells. To enable "
                "transfer scoring, replace each data-dependent helper with "
                "a deterministic wrapper that closes over fit-time-computed "
                "parameters (e.g. pre-computed bin edges or kept-level "
                "lists), not over the input frame — or re-fit "
                f"{method_name} on the scoring data."
            )


def _warn_default_transformations_not_transferable(method_name: str) -> None:
    """Log a shared warning for fit metadata with default transformations.

    Weighting methods that persist fit metadata can replay fitted weights on the
    original data when ``transformations='default'`` because they also persist
    the fit-time transformed design. Transfer scoring on new data is different:
    default transformations choose bins/levels from the current input, so they
    are intentionally rejected by :func:`_reject_data_dependent_transfer`.

    Args:
        method_name: Weighting-method name for the warning message.

    Raises:
        TypeError: If ``method_name`` is not a string.
        ValueError: If ``method_name`` is empty or only whitespace.
    """
    if not isinstance(method_name, str):
        raise TypeError("method_name must be a string")
    method_name = method_name.strip()
    if not method_name:
        raise ValueError("method_name must be a non-empty string")

    logger.warning(
        "%s(store_fit_metadata=True) is being used together with "
        "transformations='default'. The fitted model can be replayed "
        "in-place via BalanceFrame.predict_weights(), but transfer "
        "scoring via predict_weights(data=...) will raise. Pass "
        "deterministic transformations at fit time to enable transfer.",
        method_name,
    )


def _find_adjustment_method(
    method: Literal["cbps", "ipw", "null", "poststratify", "rake"],
    WEIGHTING_METHODS: Dict[str, Callable[..., Any]] = BALANCE_WEIGHTING_METHODS,
) -> Callable[..., Any]:
    """This function translates a string method argument to the function itself.

    Args:
        method (Literal["cbps", "ipw", "null", "poststratify", "rake"]): method for adjustment: cbps, ipw, null, poststratify
        WEIGHTING_METHODS (Dict[str, Callable]): A dict where keys are strings of function names, and the values are
            the functions themselves.

    Returns:
        Callable: The function for adjustment
    """
    if method in WEIGHTING_METHODS.keys():
        adjustment_function = WEIGHTING_METHODS[method]
    else:
        raise ValueError(f"Unknown adjustment method: '{method}'")

    return adjustment_function
