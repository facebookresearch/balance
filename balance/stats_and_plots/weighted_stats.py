# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.


from __future__ import annotations

import logging
import math
from fractions import Fraction
from typing import Any, cast, Literal, Optional, Tuple, Union

import numpy as np
import numpy.typing as npt
import pandas as pd
from balance.stats_and_plots.weights_stats import (
    _check_weights_are_valid,
    _promote_weights_for_arithmetic,
)
from balance.util import model_matrix, rm_mutual_nas
from balance.utils.input_validation import _assert_type
from scipy.stats import norm
from statsmodels.stats.weightstats import DescrStatsW

logger: logging.Logger = logging.getLogger(__package__)


##########################################
# Weighted statistics
##########################################


def _prepare_weighted_stat_args(
    v: list[Any] | pd.Series | pd.DataFrame | npt.NDArray | np.matrix,
    w: list[Any] | pd.Series | npt.NDArray | None = None,
    inf_rm: bool = False,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Checks that the values (v) and weights (w) are of the supported types and of the same length. Can also replace np.Inf to np.nan.

    Args:
        v (Union[List, pd.Series, pd.DataFrame, np.ndarray, np.matrix,]): a series of values. Notice that pd.DataFrame and np.matrix should store the Series/np.ndarry as columns (not rows).
        w (Union[List, pd.Series, np.ndarray, None]): a series of weights to be used with v (could also be none). Defaults to None.
        inf_rm (bool, optional): should np.inf values be replaced by np.nan? Defaults to False.

    Returns:
        Tuple[pd.DataFrame, pd.Series]: the original v and w after they have been validated, and turned to pd.DataFrame and pd.Series (if needed).
        The values might be int64 or float64, depending on the input.
    """

    supported_types = (
        list,
        pd.Series,
        np.ndarray,
    )

    tmp_supported_types = supported_types + (
        pd.DataFrame,
        np.matrix,
    )
    if type(v) not in tmp_supported_types:
        raise TypeError(f"argument must be {tmp_supported_types}, is {type(v)}")

    tmp_supported_types = supported_types + (type(None),)
    if type(w) not in supported_types + (type(None),):
        raise TypeError(f"argument must be {tmp_supported_types}, is {type(w)}")

    # NOTE: np.matrix is an instance of np.ndarray, so we must turn it to pd.Dataframe before moving forward.
    if isinstance(v, np.matrix):
        v = pd.DataFrame(v)
    if isinstance(v, np.ndarray):
        # Check if it's a 2D array (matrix-like)
        if v.ndim == 2:
            v = pd.DataFrame(v)
        else:
            v = pd.Series(v)
    elif isinstance(v, list):
        v = pd.Series(v)
    if isinstance(v, pd.Series):
        v = v.to_frame()
    if isinstance(w, np.ndarray) or isinstance(w, list):
        w = pd.Series(w)
    if w is None:
        w = pd.Series(np.ones(len(v)), index=v.index)

    if v.shape[0] != w.shape[0]:
        raise ValueError(
            f"weights (w) and data (v) must have same number of rows, ({v.shape[0]}, {w.shape[0]})"
        )

    dtypes = v.dtypes if hasattr(v.dtypes, "__iter__") else [v.dtypes]

    if not all(pd.api.types.is_numeric_dtype(x) for x in dtypes):
        raise TypeError("all columns must be numeric")

    if inf_rm:
        from balance.util import _safe_replace_and_infer

        # Since v is guaranteed to be DataFrame and w is guaranteed to be Series at this point,
        # we can safely cast the results
        v = _safe_replace_and_infer(v)
        # pyrefly: ignore [bad-assignment]
        w = _safe_replace_and_infer(w)

    v = v.reset_index(drop=True)
    # pyrefly: ignore [missing-attribute]
    w = w.reset_index(drop=True)

    _check_weights_are_valid(w)

    # Type cast to satisfy pyre - we know these are correct types based on the function logic
    return pd.DataFrame(v), pd.Series(w)


_Moment = Literal[
    "mean", "variance", "standard_deviation", "variance_of_mean", "standard_error"
]


def _exact_fraction(
    value: int | float | np.integer | np.floating | np.bool_,
) -> Fraction:
    """Convert a finite Python or NumPy scalar without rounding integers."""
    if isinstance(value, (int, np.integer, np.bool_)):
        return Fraction(int(value))
    return Fraction(*value.as_integer_ratio())


def _exact_weighted_moment(
    values: pd.Series, weights: pd.Series, moment: _Moment
) -> float | None:
    """Recompute a finite column without overflow or cancellation."""
    observed = values.notna() & (weights > 0).fillna(False)
    values, weights = values.loc[observed], weights.loc[observed]
    if values.empty or not (np.isfinite(values).all() and np.isfinite(weights).all()):
        return None
    if moment != "mean" and len(values) > 1 and (values == values.iloc[0]).all():
        return 0.0

    exact_values = [_exact_fraction(value) for value in values.tolist()]
    exact_weights = [_exact_fraction(weight) for weight in weights.tolist()]
    zero = Fraction(0)
    total = sum(exact_weights, zero)
    mean = sum((x * w for x, w in zip(exact_values, exact_weights)), zero) / total
    if moment == "variance" or moment == "standard_deviation":
        correction = total - sum((w**2 for w in exact_weights), zero) / total
        if correction == 0:
            return float("nan")
        result = (
            sum(
                (w * (x - mean) ** 2 for x, w in zip(exact_values, exact_weights)), zero
            )
            / correction
        )
    elif moment in ("variance_of_mean", "standard_error"):
        result = (
            sum(
                ((w * (x - mean)) ** 2 for x, w in zip(exact_values, exact_weights)),
                zero,
            )
            / total**2
        )
    else:
        result = mean
    if moment in ("standard_deviation", "standard_error") and result > 0:
        # Bring the variance into floating-point range before taking its root.
        exponent = (
            int(result.numerator).bit_length() - int(result.denominator).bit_length()
        ) // 2
        scaled_variance = result / Fraction(4) ** exponent
        try:
            return math.ldexp(math.sqrt(float(scaled_variance)), exponent)
        except OverflowError:
            return math.inf
    try:
        return float(result)
    except OverflowError:
        return math.inf if result > 0 else -math.inf


def _promote_values_for_arithmetic(values: pd.DataFrame) -> pd.DataFrame:
    """Hold real columns in at least double precision for vectorized moments.

    Subtracting a float64 mean from a float32 column can keep float32
    residuals (NumPy 1.x does for NumPy columns, and pandas does for nullable
    ``Float32`` columns), and their squares overflow above about 1.8e19.
    """
    narrow = [
        i
        for i, dtype in enumerate(values.dtypes)
        if not pd.api.types.is_complex_dtype(dtype)
        and not (
            pd.api.types.is_float_dtype(dtype) and getattr(dtype, "itemsize", 8) >= 8
        )
    ]
    if not narrow:
        return values
    promoted = values.copy()
    for i in narrow:
        column = values.iloc[:, i]
        nullable = pd.api.types.is_extension_array_dtype(column.dtype)
        promoted.isetitem(i, column.astype("Float64" if nullable else np.float64))
    return promoted


def _weighted_moment(
    values: pd.DataFrame, weights: pd.Series, moment: _Moment
) -> pd.Series:
    """Compute a weighted moment using the positive observed mass of each column."""
    arithmetic_weights = _promote_weights_for_arithmetic(weights)
    arithmetic_values = _promote_values_for_arithmetic(values)
    mean_uncertainty = moment in ("variance_of_mean", "standard_error")
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        observed_weights = values.notna().multiply(arithmetic_weights, axis="index")
        totals = observed_weights.sum()
        weighted_values = arithmetic_values.multiply(arithmetic_weights, axis="index")
        weighted_sums = weighted_values.sum()
        means = weighted_sums / totals
        squares_sum = None
        if moment == "variance" or moment == "standard_deviation":
            correction = totals**2 - observed_weights.pow(2).sum()
            weighted_squares = (
                (arithmetic_values - means)
                .pow(2)
                .multiply(arithmetic_weights, axis="index")
            )
            squares_sum = weighted_squares.sum()
            result = (totals / correction) * squares_sum
        elif mean_uncertainty:
            weighted_residuals = (arithmetic_values - means).multiply(
                arithmetic_weights, axis="index"
            )
            squares_sum = weighted_residuals.pow(2).sum()
            result = squares_sum / totals**2
        else:
            result = means
        unrooted = result
        if moment in ("standard_deviation", "standard_error"):
            result = np.sqrt(result)

    # The vectorized formula works at ordinary scales. Recompute real columns
    # when powers can overflow or underflow, or subtracting squared weight
    # sums or centering values can lose a material part of the result.
    if (
        pd.api.types.is_float_dtype(weights.dtype)
        and getattr(weights.dtype, "itemsize", 8) > 8
    ):
        return result
    positive_weights = weights[(weights > 0) & np.isfinite(weights)]
    if positive_weights.empty:
        return result
    # One tiny weight is harmless (its square stays representable or adds a
    # negligible term); only an overall weight scale this extreme can overflow
    # or underflow the vectorized formula.
    largest_weight = float(positive_weights.max())
    extreme_weights = largest_weight >= 2.0**256 or largest_weight <= 2.0**-256
    real_positions = [
        i
        for i, dtype in enumerate(values.dtypes)
        if not pd.api.types.is_complex_dtype(dtype)
        and not (pd.api.types.is_float_dtype(dtype) and dtype.itemsize > 8)
    ]
    # Total weight over the weight outside the largest one: precision is lost
    # when one weight dominates a column, not when weights merely vary widely.
    observed_maxima = observed_weights.max()
    with np.errstate(divide="ignore", invalid="ignore"):
        dominance = (
            (totals / (totals - observed_maxima))
            .iloc[real_positions]
            .to_numpy(dtype=float, na_value=np.nan)
        )
    if extreme_weights:
        affected_positions = real_positions
    else:
        real_values = (
            values
            if len(real_positions) == values.shape[1]
            else values.iloc[:, real_positions]
        )
        if len(positive_weights) != len(values):
            real_values = real_values.loc[positive_weights.index]
        column_maximum = real_values.max()
        column_minimum = real_values.min()
        maximum = column_maximum.to_numpy(dtype=float, na_value=np.nan)
        minimum = column_minimum.to_numpy(dtype=float, na_value=np.nan)
        magnitude = np.maximum(np.abs(maximum), np.abs(minimum))
        is_integer = np.array(
            [pd.api.types.is_integer_dtype(dtype) for dtype in real_values.dtypes],
            dtype=bool,
        )
        with np.errstate(over="ignore", invalid="ignore"):
            spread = maximum - minimum
            # The heaviest residual of the variance of the mean shrinks with the
            # dominance, so its centering error grows with it.
            centering = magnitude * dominance if mean_uncertainty else magnitude
        # Converting integers above 2**53 to floats can merge distinct values,
        # so take their spread without a mixed-dtype DataFrame reduction.
        for i in np.flatnonzero(is_integer & (magnitude >= 2.0**53)):
            column = real_values.iloc[:, i]
            spread[i] = float(int(column.max()) - int(column.min()))
        narrow = (spread > 0) & (spread <= np.ldexp(centering, -24))
        # Floats keep about 16 significant digits of every value, including
        # large integers such as nanosecond timestamps, so the exact path is
        # needed only when squared residuals could overflow or underflow, one
        # weight dominates, or values are close together relative to their size.
        affected = (
            (magnitude >= 2.0**200)
            | ((magnitude > 0) & (magnitude <= 2.0**-256))
            | (dominance >= 2.0**24)
        )
        observed_scale = observed_maxima.iloc[real_positions].to_numpy(
            dtype=float, na_value=np.nan
        )
        affected |= (observed_scale > 0) & (observed_scale <= 2.0**-256)
        if moment == "mean":
            # Merged large integers can move a float mean by a unit in the last
            # place, so recompute close-together large integers exactly.
            affected |= is_integer & (magnitude >= 2.0**53) & narrow
            # Opposite-signed products can cancel enough to lose contributions
            # that matter to the mean even at ordinary scales.
            mixed_signs = np.flatnonzero(~affected & (minimum < 0) & (maximum > 0))
            if mixed_signs.size:
                positions = [real_positions[i] for i in mixed_signs]
                sum_magnitudes = weighted_sums.iloc[positions].abs()
                absolute_sums = weighted_values.iloc[:, positions].abs().sum()
                cancellation = sum_magnitudes <= absolute_sums * 2.0**-24
                affected[mixed_signs] = cancellation.fillna(False).to_numpy(dtype=bool)
        else:
            estimates = result.iloc[real_positions]
            zero_estimates = estimates.eq(0).fillna(False).to_numpy(dtype=bool)
            # A subnormal variance has already lost precision before a square
            # root, even when the standard deviation or error is representable.
            near_underflow = unrooted.iloc[real_positions].abs().lt(2.0**-1000)
            if squares_sum is not None:
                near_underflow |= squares_sum.iloc[real_positions].abs().lt(2.0**-1000)
            affected |= narrow | (
                (spread > 0) & near_underflow.fillna(False).to_numpy(dtype=bool)
            )
            affected |= (spread == 0) & ~zero_estimates & estimates.notna().to_numpy()
        affected_positions = [
            position
            for position, needs_exact in zip(real_positions, affected)
            if needs_exact
        ]

    for position in affected_positions:
        exact = _exact_weighted_moment(
            values.iloc[:, position], weights, cast(_Moment, moment)
        )
        if exact is not None:
            result.iloc[position] = exact
    return result


def weighted_mean(
    v: list[Any] | pd.Series | pd.DataFrame | npt.NDArray | np.matrix,
    w: list[Any] | pd.Series | npt.NDArray | None = None,
    inf_rm: bool = False,
) -> pd.Series:
    """
    Computes the weighted average of a pandas Series or DataFrame.

    If no weights are supplied, it just computes the simple arithmetic mean.

    See:
    https://en.wikipedia.org/wiki/Weighted_arithmetic_mean

    Uses :func:`_prepare_weighted_stat_args`.

    Args:
        v (Union[List, pd.Series, pd.DataFrame, np.ndarray, np.matrix]): values to average.
            Missing values (None, np.nan, or pd.NA) and their weights are omitted
            separately for each column. Real zeros remain observations.
        w (Union[ List, pd.Series], optional): weights. Defaults to None.
            Rows with missing weights are omitted from every column.
        inf_rm (bool, optional): whether to remove infinite (from weights or values) from the computation. Defaults to False.

    Returns:
        pd.Series: The weighted mean of each column, as ``np.float64``.
            With ``inf_rm=False``, infinite values in ``v`` produce ``Inf``
            and infinite weights in ``w`` produce ``np.nan``.

    Examples:
        .. code-block:: python

            from balance.stats_and_plots.weighted_stats import weighted_mean

            weighted_mean(pd.Series((1, 2, 3, 4)))
                # 0    2.5
                # dtype: float64

            weighted_mean(pd.Series((1, 2, 3, 4)), pd.Series((1, 2, 3, 4)))
                # 0    3.0
                # dtype: float64

            df = pd.DataFrame(
                {"a": [1,2,3,4], "b": [1,1,1,1]}
            )
            w = pd.Series((1, 2, 3, 4))
            weighted_mean(df, w)
                # a    3.0
                # b    1.0
                # dtype: float64
    """
    v, w = _prepare_weighted_stat_args(v, w, inf_rm)
    return _weighted_moment(v, w, "mean")


def var_of_weighted_mean(
    v: list[Any] | pd.Series | pd.DataFrame | np.matrix,
    w: list[Any] | pd.Series | npt.NDArray | None = None,
    inf_rm: bool = False,
) -> pd.Series:
    """
    Computes the variance of the weighted average (pi estimator for ratio-mean) of a list of values and their corresponding weights.

    If no weights are supplied, it assumes that all values have equal weights of 1.0.

    See: https://en.wikipedia.org/wiki/Weighted_arithmetic_mean#Variance_of_the_weighted_mean_(%CF%80-estimator_for_ratio-mean)

    Uses :func:`_prepare_weighted_stat_args`.

    Args:
        v (Union[List, pd.Series, pd.DataFrame, np.matrix]): A series of values.
            Missing values and their weights are omitted separately for each
            column, using the same observed rows as :func:`weighted_mean`.
            Real zeros are retained.
        w (Optional[Union[List, pd.Series, np.ndarray]]): Weights for ``v``.
            Missing weights are omitted. If None, all values are weighted equally.
        inf_rm (bool, optional): Whether to omit infinite values and weights.
            Defaults to False.

    Returns:
        pd.Series: The variance of the weighted mean of each column, as
            ``np.float64``. With ``inf_rm=False``, infinite values in ``v``
            produce ``Inf`` and infinite weights in ``w`` produce ``np.nan``.

    Examples:
        .. code-block:: python

            from balance.stats_and_plots.weighted_stats import var_of_weighted_mean

            #  In R: sum((1:4 - mean(1:4))^2 / 4) / (4)
            #  [1] 0.3125
            var_of_weighted_mean(pd.Series((1, 2, 3, 4)))
                # pd.Series(0.3125)

            #  For a reproducible R example, see: https://gist.github.com/talgalili/b92cd8cdcbfc287e331a8f27db265c00
            var_of_weighted_mean(pd.Series((1, 2, 3, 4)), pd.Series((1, 2, 3, 4)))
                # pd.Series(0.24)

            df = pd.DataFrame(
                {"a": [1,2,3,4], "b": [1,1,1,1]}
            )
            w = pd.Series((1, 2, 3, 4))
            var_of_weighted_mean(df, w)

                # a    0.24
                # b    0.00
                # dtype: float64
    """
    v, w = _prepare_weighted_stat_args(v, w, inf_rm)
    return _weighted_moment(v, w, "variance_of_mean")


def ci_of_weighted_mean(
    v: list[float] | pd.Series | pd.DataFrame | npt.NDArray,
    w: list[float] | pd.Series | npt.NDArray | None = None,
    conf_level: float = 0.95,
    round_ndigits: int | None = None,
    inf_rm: bool = False,
) -> pd.Series:
    """
    Computes the confidence interval of the weighted mean of a list of values and their corresponding weights.

    The center and standard error omit missing values and missing weights for
    each column. A column without observed positive weight returns a pair of NaNs.

    If no weights are supplied, it assumes that all values have equal weights of 1.0.

    Args:
        v (Union[List[float], pd.Series, pd.DataFrame, np.ndarray]): Values to
            summarize. For a DataFrame, each column uses the same weights ``w``.
        w (Optional[Union[List[float], pd.Series, np.ndarray]]): Weights for
            ``v``. If None, all values are weighted equally.
        conf_level (float, optional): Confidence level between 0 and 1.
            Defaults to 0.95.
        round_ndigits (Optional[int], optional): Number of decimal places to
            round the interval to. None keeps full precision. Defaults to None.
        inf_rm (bool, optional): Whether to omit infinite values and weights.
            Defaults to False.

    Returns:
        pd.Series: A confidence interval for the weighted mean of each column,
            given as a tuple of two ``np.float64`` values. With ``inf_rm=False``,
            infinite values in ``v`` produce ``Inf`` and infinite weights in
            ``w`` produce ``np.nan``.

    Examples:
        .. code-block:: python

            from balance.stats_and_plots.weighted_stats import ci_of_weighted_mean

            ci_of_weighted_mean(pd.Series((1, 2, 3, 4)))
                # 0    (1.404346824279273, 3.5956531757207273)
                # dtype: object

            ci_of_weighted_mean(pd.Series((1, 2, 3, 4)), round_ndigits = 3).to_list()
                # [(1.404, 3.596)]

            ci_of_weighted_mean(pd.Series((1, 2, 3, 4)), pd.Series((1, 2, 3, 4)))
                # 0    (2.039817664728938, 3.960182335271062)
                # dtype: object

            ci_of_weighted_mean(pd.Series((1, 2, 3, 4)), pd.Series((1, 2, 3, 4)), round_ndigits = 3).to_list()
                # [(2.04, 3.96)]

            df = pd.DataFrame(
                {"a": [1,2,3,4], "b": [1,1,1,1]}
            )
            w = pd.Series((1, 2, 3, 4))
            ci_of_weighted_mean(df, w, conf_level = 0.99, round_ndigits = 3)
                # a    (1.738, 4.262)
                # b        (1.0, 1.0)
                # dtype: object
            ci_of_weighted_mean(df, w, conf_level = 0.99, round_ndigits = 3).to_dict()
                # {'a': (1.738, 4.262), 'b': (1.0, 1.0)}
    """
    v, w = _prepare_weighted_stat_args(v, w, inf_rm)
    means = _weighted_moment(v, w, "mean")
    standard_errors = _weighted_moment(v, w, "standard_error")
    z_value = float(norm.ppf((1 + conf_level) / 2))
    with np.errstate(over="ignore", invalid="ignore"):
        margins = z_value * standard_errors
        lower, upper = means - margins, means + margins
        overflowed = margins.abs().eq(np.inf) & standard_errors.abs().lt(np.inf)
        if math.isfinite(z_value) and overflowed.any():
            # A margin can overflow even when subtracting it from the mean
            # can give a finite endpoint. Scale the intermediate terms first.
            exponent = math.frexp(abs(z_value))[1]
            centers = np.ldexp(means.loc[overflowed], -exponent)
            radii = math.ldexp(z_value, -exponent) * standard_errors.loc[overflowed]
            lower.loc[overflowed] = np.ldexp(centers - radii, exponent)
            upper.loc[overflowed] = np.ldexp(centers + radii, exponent)
    ci = pd.Series(list(zip(lower.array, upper.array)), index=v.columns)

    if round_ndigits is not None:
        # Apply a lambda function to round a pd.Series of tuples to x decimal places
        ci = ci.apply(lambda t: tuple(round(x, round_ndigits) for x in t))

    return _assert_type(ci, pd.Series)


def weighted_var(
    v: list[Any] | pd.Series | pd.DataFrame | npt.NDArray | np.matrix,
    w: list[Any] | pd.Series | npt.NDArray | None = None,
    inf_rm: bool = False,
) -> pd.Series:
    """
    Calculate the sample weighted variance (a.k.a 'reliability weights').
    This is described here:
    https://en.wikipedia.org/wiki/Weighted_arithmetic_mean#Reliability_weights_2
    And also used in SDMTools, see:
    https://www.gnu.org/software/gsl/doc/html/statistics.html#weighted-samples

    Uses :func:`weighted_mean` and :func:`_prepare_weighted_stat_args`.

    Args:
        v (Union[ List, pd.Series, pd.DataFrame, np.matrix, ]): values to get the weighted variance for.
            Missing values and their weights are omitted separately for each
            column, using the same observed rows as weighted_mean. Real zeros
            are retained.
        w (Union[ List, pd.Series], optional): weights. Defaults to None.
            Rows with missing weights are omitted from every column.
        inf_rm (bool, optional): whether to remove infinite (from weights or values) from the computation. Defaults to False.

    Returns:
        pd.Series: The weighted variance of each column, as ``np.float64``.
            With ``inf_rm=False``, infinite values in ``v`` produce ``Inf`` and
            infinite weights in ``w`` produce ``np.nan``.

    Examples:
        .. code-block:: python

            import pandas as pd
            from balance.stats_and_plots.weighted_stats import weighted_var
            weighted_var(pd.DataFrame({"x": [1, 2, 3]}), [1, 1, 1]).tolist()
            # [1.0]
    """
    v, w = _prepare_weighted_stat_args(v, w, inf_rm)
    return _weighted_moment(v, w, "variance")


def weighted_sd(
    v: list[Any] | pd.Series | pd.DataFrame | np.matrix,
    w: list[Any] | pd.Series | npt.NDArray | None = None,
    inf_rm: bool = False,
) -> pd.Series:
    """Calculate the sample weighted standard deviation

    See :func:`weighted_var` for details.

    Args:
        v (Union[ List, pd.Series, pd.DataFrame, np.matrix, ]): Values.
        w (Union[ List, pd.Series, np.ndarray, None, ], optional): Weights. Defaults to None.
        inf_rm (bool, optional): Remove inf. Defaults to False.

    Returns:
        pd.Series: The square root of the sample weighted variance. The result
            can be representable even when :func:`weighted_var` overflows or underflows.

    Examples:
        .. code-block:: python

            import pandas as pd
            from balance.stats_and_plots.weighted_stats import weighted_sd
            weighted_sd(pd.DataFrame({"x": [1, 2, 3]}), [1, 1, 1]).tolist()
            # [1.0]
    """
    v, w = _prepare_weighted_stat_args(v, w, inf_rm)
    return _weighted_moment(v, w, "standard_deviation")


def _weighted_r2_vector(
    values: list[Any] | pd.Series | npt.NDArray,
) -> tuple[npt.NDArray, npt.NDArray]:
    """Keep original integer values while converting inputs for finite checks."""
    if isinstance(values, pd.Series) and not pd.api.types.is_extension_array_dtype(
        values.dtype
    ):
        # NumPy-backed columns already hold exact values without pd.NA.
        values = values.to_numpy()
    original = np.asarray(
        values, dtype=None if isinstance(values, np.ndarray) else object
    )
    if original.ndim != 1:
        raise ValueError("R² inputs must be one-dimensional.")
    numeric = (
        np.where(pd.isna(original), np.nan, original)
        if original.dtype.kind == "O"
        else original
    )
    return original, numeric.astype(float, copy=False)


def _has_large_integer(original: npt.NDArray, numeric: npt.NDArray) -> bool:
    """Whether converting an integer input to floats can merge distinct values."""
    return original.dtype.kind in "iuO" and any(
        isinstance(value, (int, np.integer))
        for value in original[np.abs(numeric) >= 2.0**53]
    )


def _subtract_integer(values: npt.NDArray, shift: int) -> npt.NDArray:
    """Subtract an integer that floats represent exactly, then convert to floats.

    Integers are subtracted exactly before rounding, so neighboring large
    integers stay distinct when the result is small.
    """
    if values.dtype.kind in "iu":
        lowest, highest = int(values.min()), int(values.max())
        if -(2**63) <= lowest - shift and highest - shift < 2**63:
            # Wrapping 64-bit subtraction is exact when every result fits.
            differences = values.astype(np.uint64) - np.uint64(shift % 2**64)
            return differences.view(np.int64).astype(float)
        return (values.astype(object) - shift).astype(float)
    if values.dtype.kind == "O":
        return np.array(
            [
                (
                    int(value) - shift
                    if isinstance(value, (int, np.integer))
                    else float(value) - float(shift)
                )
                for value in values
            ],
            dtype=float,
        )
    return values.astype(float) - float(shift)


def _weighted_r2_from_floats(
    observed: npt.NDArray, predicted: npt.NDArray, weights: npt.NDArray
) -> float | None:
    """Compute the score after exact power-of-two rescaling.

    The total and residual sums of squares are rescaled separately, so each
    stays finite and precise even when the predictions are far larger than
    the spread of the observed values. Terms that underflow are negligible
    unless the total sum of squares is tiny; in that case, return None so the
    caller can use exact arithmetic.
    """
    _, weight_exponent = np.frexp(weights.max())
    _, observed_exponent = np.frexp(np.abs(observed).max())
    _, joint_exponent = np.frexp(max(np.abs(observed).max(), np.abs(predicted).max()))
    weights = np.ldexp(weights, -weight_exponent)
    with np.errstate(under="ignore"):
        scaled = np.ldexp(observed, -observed_exponent)
        # Center near the weighted mean before averaging to preserve small
        # differences between large or closely spaced observations.
        centered = scaled - scaled[np.argmax(weights)]
        mean = np.average(centered, weights=weights)
        ss_total = float(np.sum(weights * (centered - mean) ** 2))
        residuals = np.ldexp(observed, -joint_exponent) - np.ldexp(
            predicted, -joint_exponent
        )
        ss_residual = float(np.sum(weights * residuals**2))
    # Each underflowed term changes a sum by less than 2**-1074, so a total
    # far above n * 2**-1074 keeps full precision.
    if ss_total < len(weights) * 2.0**-960:
        return None
    try:
        ratio = math.ldexp(
            ss_residual / ss_total, 2 * (int(joint_exponent) - int(observed_exponent))
        )
    except OverflowError:
        ratio = math.inf
    return 1.0 - ratio


def _exact_weighted_r2(
    observed: npt.NDArray, predicted: npt.NDArray, weights: npt.NDArray
) -> float:
    """Compute the score with exact rational arithmetic."""

    def fractions(values: npt.NDArray) -> list[Fraction]:
        return [_exact_fraction(value) for value in values]

    exact_observed = fractions(observed)
    exact_predicted = fractions(predicted)
    exact_weights = fractions(weights)
    mean = sum(
        (w * y for w, y in zip(exact_weights, exact_observed)), Fraction(0)
    ) / sum(exact_weights, Fraction(0))
    residual = sum(
        w * (y - predicted_y) ** 2
        for w, y, predicted_y in zip(exact_weights, exact_observed, exact_predicted)
    )
    if residual == 0:
        return 1.0
    total = sum(w * (y - mean) ** 2 for w, y in zip(exact_weights, exact_observed))
    if total == 0:
        return 0.0
    try:
        return float(1 - residual / total)
    except OverflowError:
        return -math.inf


def weighted_r2(
    y_true: list[Any] | pd.Series | npt.NDArray,
    y_pred: list[Any] | pd.Series | npt.NDArray,
    w: list[Any] | pd.Series | npt.NDArray | None = None,
    inf_rm: bool = False,
) -> float:
    """Computes the weighted coefficient of determination (weighted R²).

    Defined as ``1 - SS_res / SS_tot`` where
    ``SS_res = Σ wᵢ (yᵢ − ŷᵢ)²`` (weighted residual sum of squares) and
    ``SS_tot = Σ wᵢ (yᵢ − ȳ_w)²`` (weighted total sum of squares), with
    ``ȳ_w`` the :func:`weighted_mean` of ``y_true``.

    For a Gaussian/regression target this is also the (weighted) fraction of
    deviance explained. For a nonconstant target with uniform weights, this
    uses the same formula as :func:`sklearn.metrics.r2_score`.

    See: https://en.wikipedia.org/wiki/Coefficient_of_determination

    Rows that are missing or infinite in any of ``y_true``, ``y_pred``, or
    ``w`` are dropped by position before the computation.
    The score uses only positive-weight rows.

    Args:
        y_true (Union[List, pd.Series, np.ndarray]): the observed target values.
        y_pred (Union[List, pd.Series, np.ndarray]): the predicted target values, aligned with ``y_true``.
        w (Union[List, pd.Series, np.ndarray, None], optional): weights to apply. If None, all rows are weighted equally (uniform weights of 1.0). Defaults to None.
        inf_rm (bool, optional): kept for signature parity with the other weighted-stats helpers. Infinite values in the inputs are always removed together with NaNs regardless of this flag. Defaults to False.

    Returns:
        float: the weighted R². For constant observed values, returns ``1.0``
        when the predictions are perfect and ``0.0`` otherwise. Returns NaN
        when no positive-weight rows remain.

    Examples:
        .. code-block:: python

            import pandas as pd
            from balance.stats_and_plots.weighted_stats import weighted_r2

            weighted_r2(
                pd.Series([1.0, 2.0, 3.0]),
                pd.Series([1.1, 1.9, 3.2]),
                w=pd.Series([1.0, 1.0, 2.0]),
            )
                # 0.9636363636363636

            # Without weights it matches sklearn.metrics.r2_score:
            weighted_r2(pd.Series([1.0, 2.0, 3.0]), pd.Series([1.1, 1.9, 3.2]))
                # 0.97
    """
    del inf_rm  # infinite values are always removed together with NaNs below
    if w is None:
        w = np.ones(len(y_true))

    inputs = tuple(_weighted_r2_vector(values) for values in (y_true, y_pred, w))
    (original_true, y_true), (original_pred, y_pred), (_, w) = inputs
    if not len(y_true) == len(y_pred) == len(w):
        raise ValueError("All arrays must be of same length")

    finite = np.isfinite(y_true) & np.isfinite(y_pred) & np.isfinite(w)
    if not finite.any():
        return float("nan")
    _check_weights_are_valid(pd.Series(w[finite]))
    contributing = finite & (w > 0)
    if not contributing.any():
        return float("nan")

    # Distinct integers at this scale can round to the same binary64 value.
    # The score is unchanged when outcomes and predictions shift by the same
    # amount, so subtract an integer near the outcomes before rounding.
    original_true, original_pred = (
        original_true[contributing],
        original_pred[contributing],
    )
    y_true, y_pred, w = y_true[contributing], y_pred[contributing], w[contributing]
    if _has_large_integer(original_true, y_true) or _has_large_integer(
        original_pred, y_pred
    ):
        # int() of a float is exact, so floats also hold this shift exactly.
        shift = int(y_true[np.argmax(w)])
        y_true = _subtract_integer(original_true, shift)
        y_pred = _subtract_integer(original_pred, shift)

    if np.array_equal(y_true, y_pred):
        return 1.0
    if np.all(y_true == y_true[0]):
        return 0.0

    score = _weighted_r2_from_floats(y_true, y_pred, w)
    if score is not None:
        return score
    return _exact_weighted_r2(y_true, y_pred, w)


def _weighted_quantile_column(
    values: npt.NDArray, weights: npt.NDArray, quantiles: npt.NDArray
) -> npt.NDArray:
    """Evaluate type-2 quantiles on observed values with finite positive weights."""
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    starts = np.flatnonzero(np.r_[True, sorted_values[1:] != sorted_values[:-1]])
    distinct_values = sorted_values[starts]
    scaled_weights = weights[order] / weights.max()
    cumulative_weight = np.cumsum(np.add.reduceat(scaled_weights, starts))
    cdf = np.asarray(cumulative_weight / cumulative_weight[-1], dtype=float)

    upper = np.searchsorted(cdf, quantiles)
    lower = np.maximum(upper - 1, 0)
    nearest = np.where(quantiles - cdf[lower] < cdf[upper] - quantiles, lower, upper)
    boundary = cdf[nearest]
    # Check both sides of a boundary for floating-point roundoff after scaling.
    at_boundary = (
        (boundary > 0)
        & (boundary < 1)
        & np.isclose(quantiles, boundary, rtol=2 * float(np.finfo(float).eps), atol=0)
    )
    upper[quantiles == 0] = 0
    upper[quantiles == 1] = len(distinct_values) - 1
    result = distinct_values[upper]
    left = distinct_values[nearest[at_boundary]]
    right = distinct_values[nearest[at_boundary] + 1]
    with np.errstate(over="ignore", invalid="ignore"):
        midpoint = (left + right) / 2
    overflowed = np.isinf(midpoint) & np.isfinite(left) & np.isfinite(right)
    midpoint[overflowed] = left[overflowed] / 2 + right[overflowed] / 2
    result[at_boundary] = midpoint
    return result


def weighted_quantile(
    v: list[Any] | pd.Series | pd.DataFrame | npt.NDArray | np.matrix,
    quantiles: float | list[Any] | pd.Series | npt.NDArray,
    w: list[Any] | pd.Series | npt.NDArray | None = None,
    inf_rm: bool = False,
) -> pd.DataFrame:
    """
    Calculates the weighted quantiles (q) of values (v) based on weights (w).

    See :func:`_prepare_weighted_stat_args` for the pre-processing done to v and w.

    Uses the type-2 weighted quantile rule, as in
    :func:`statsmodels.stats.weightstats.DescrStatsW.quantile`. The endpoints are
    the smallest and largest observed values with positive weight. Interior
    quantiles at a cumulative probability boundary average adjacent values.

    Args:
        v (Union[ List, pd.Series, pd.DataFrame, np.array, np.matrix, ]): values to get the weighted quantiles for.
        quantiles (float | list | pd.Series | np.ndarray): Finite probabilities between 0 and 1.
        w (Union[ List, pd.Series, np.array, ] optional): weights. Defaults to None.
        inf_rm (bool, optional): whether to remove infinite (from weights or values) from the computation. Defaults to False.

    Returns:
        pd.DataFrame: The index is named ``p`` and contains the requested quantiles.
            Columns ``col1``, ``col2``, etc. follow the input column order. Each
            column uses its non-missing values with positive, non-missing weights.
            Quantiles are NaN for a column without such observations or with an
            infinite weight on an observed value. Use ``inf_rm=True`` to omit
            infinite weights and values before calculating quantiles.
            When weights contain no positive non-missing entry, every quantile
            is undefined and returned as NaN; weight validation emits a warning.

    Examples:
        .. code-block:: python

            from balance.stats_and_plots.weighted_stats import weighted_quantile
            weighted_quantile([1, 2, 3], [0.5], w=[1, 1, 1]).iloc[0, 0]
            # 2.0
    """

    v, w = _prepare_weighted_stat_args(v, w, inf_rm)
    quantiles = np.atleast_1d(quantiles)
    probabilities = np.asarray(quantiles, dtype=float)
    if (
        probabilities.ndim != 1
        or not (
            np.isfinite(probabilities) & (0 <= probabilities) & (probabilities <= 1)
        ).all()
    ):
        raise ValueError("quantiles must be finite probabilities in [0, 1].")
    contributing = np.asarray(w.notna() & (w > 0), dtype=bool)
    result = np.full((len(probabilities), v.shape[1]), np.nan)
    if contributing.any():
        values = v.iloc[contributing].to_numpy(dtype=float, na_value=np.nan)
        weights = w.iloc[contributing].to_numpy(dtype=np.longdouble)
        for position, column in enumerate(values.T):
            observed = ~np.isnan(column)
            column_weights = weights[observed]
            if column_weights.size and np.isfinite(column_weights).all():
                result[:, position] = _weighted_quantile_column(
                    column[observed], column_weights, probabilities
                )
    return pd.DataFrame(
        result,
        index=pd.Index(quantiles, name="p"),
        columns=[f"col{i + 1}" for i in range(v.shape[1])],
    )


def descriptive_stats(
    df: pd.DataFrame,
    weights: list[Any] | pd.Series | npt.NDArray | None = None,
    stat: str = "mean",
    # relevant only if stat is None
    weighted: bool = True,
    # relevant only if we have non-numeric columns and we want to use model_matrix on them
    numeric_only: bool = False,
    add_na: bool = True,
    formula: Optional[Union[str, list[str]]] = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """Computes weighted statistics (e.g.: mean, std) on a DataFrame

    This function gets a DataFrame + weights and apply some weighted aggregation function (mean, std, or DescrStatsW).
    The main benefit of the function is that if the DataFrame includes non-numeric columns, then descriptive_stats will first
    run :func:`model_matrix` to create some numeric dummary variable that will then be processed.

    Args:
        df (pd.DataFrame): Some DataFrame to get stats (mean, std, etc.) for.
        weights (Union[ List, pd.Series, np.ndarray, ], optional): Weights paired
            by position with the original rows of ``df``. Rows omitted by model
            matrix preprocessing also omit their weights. Defaults to None.
        stat (str, optional): Which statistic to calculate on the data.
            Defaults to ``"mean"``. Supported statistics include:

            - ``"mean"`` via :func:`weighted_mean`
            - ``"std"`` via :func:`weighted_sd`
            - ``"var_of_mean"`` via :func:`var_of_weighted_mean`
            - ``"ci_of_mean"`` via :func:`ci_of_weighted_mean`

            These four statistics use ``inf_rm=True``. Other supported
            statistics, including ``std_mean``, ``sum_weights`` and ``nobs``,
            use :class:`statsmodels.stats.weightstats.DescrStatsW` after
            removing mutual missing values with :func:`rm_mutual_nas`.
        weighted (bool, optional): If stat is not "mean" or "std", if to use the weights with the DescrStatsW function.
            Defaults to True.
        numeric_only (bool, optional): Should the statistics be computed only on numeric columns?
            If True - then non-numeric columns will be omitted.
            If False - then :func:`model_matrix` (with no formula argument) will be used to transfer non-numeric columns to dummy variables.
            Defaults to False.
        add_na (bool, optional): Passed to :func:`model_matrix`.
            Relevant only if numeric_only == False and df has non-numeric columns.
            Defaults to True.
        formula (Optional[Union[str, List[str]]], optional): Formula passed to
            :func:`model_matrix`. When provided, the formula is always applied,
            allowing customization of which columns/dummies are used in the
            statistics (and taking precedence over numeric_only). Defaults to None.
        **kwargs: extra args to be passed to functions (e.g.: ci_of_weighted_mean)

    Returns:
        pd.DataFrame: Returns pd.DataFrame of the output (based on stat argument), for each of the columns in df.

    Examples:
        .. code-block:: python

            import numpy as np
            import pandas as pd
            from balance.stats_and_plots.weighted_stats import descriptive_stats, weighted_mean, weighted_sd

            # Without weights
            x = [1, 2, 3, 4]
            print(descriptive_stats(pd.DataFrame(x), stat="mean"))
            print(np.mean(x))
            print(weighted_mean(x))
                #     0
                # 0  2.5
                # 2.5
                # 0    2.5
                # dtype: float64

            print(descriptive_stats(pd.DataFrame(x), stat="var_of_mean"))
                #         0
                # 0  0.3125

            print(descriptive_stats(pd.DataFrame(x), stat="std"))
            print(weighted_sd(x))
            x2 = pd.Series(x)
            print(np.sqrt( np.sum((x2 - x2.mean())**2) / (len(x)-1) ))
                #         0
                # 0  1.290994
                # 0    1.290994
                # dtype: float64
                # 1.2909944487358056
                # Notice that it is different from
                # print(np.std(x))
                # which gives: 1.118033988749895
                # Which is the MLE (i.e.: biased, dividing by n and not n-1) estimator for std:
                # (np.sqrt( np.sum((x2 - x2.mean())**2) / (len(x)) ))

            x2 = pd.Series(x)
            tmp_sd = np.sqrt(np.sum((x2 - x2.mean()) ** 2) / (len(x) - 1))
            tmp_se = tmp_sd / np.sqrt(len(x))
            print(descriptive_stats(pd.DataFrame(x), stat="std_mean").iloc[0, 0])
            print(tmp_se)
                # 0.6454972243679029
                # 0.6454972243679028

            # Weighted results
            x, w = [1, 2, 3, 4], [1, 2, 3, 4]
            print(descriptive_stats(pd.DataFrame(x), w, stat="mean"))
                #      0
                # 0  3.0
            print(descriptive_stats(pd.DataFrame(x), w, stat="std"))
                #           0
                # 0  1.195229
            print(descriptive_stats(pd.DataFrame(x), w, stat="std_mean"))
                #           0
                # 0  0.333333
            print(descriptive_stats(pd.DataFrame(x), w, stat="var_of_mean"))
                #       0
                # 0  0.24
            print(descriptive_stats(pd.DataFrame(x), w, stat="ci_of_mean", conf_level = 0.99, round_ndigits=3))
                #                 0
                # 0  (1.738, 4.262)

            # Formula examples
            df = pd.DataFrame({"num": [1, 2, 3], "group": ["a", "b", "a"]})
            # Default formula includes all variables and encodes categoricals.
            print(descriptive_stats(df, stat="mean"))
                #    group[a]  group[b]  num
                # 0      0.67      0.33  2.0
            print(descriptive_stats(df, stat="mean", formula="num"))
                #     num
                # 0  2.0
            print(descriptive_stats(df, stat="mean", formula="group"))
                #    group[a]  group[b]
                # 0       0.67      0.33
            print(descriptive_stats(df, stat="mean", formula="num + group"))
                #    group[a]  group[b]  num
                # 0      0.67      0.33  2.0
            print(descriptive_stats(df, stat="mean", formula="num + group + num:group"))
                #    group[a]  group[b]  num  num:group[T.b]
                # 0      0.67      0.33  2.0            0.67

    """
    df = _assert_type(df, pd.DataFrame)
    if formula is not None or (
        not numeric_only and len(df.select_dtypes(np.number).columns) != len(df.columns)
    ):
        if weights is not None and len(weights) != len(df):
            raise ValueError(
                f"weights (w) and data (v) must have same number of rows, ({len(df)}, {len(weights)})"
            )
        model_matrix_result = model_matrix(
            df, add_na=add_na, return_type="one", formula=formula
        )
        sample_rows = _assert_type(model_matrix_result["sample_rows"], np.ndarray)
        if weights is not None and sample_rows.shape[0] != len(df):
            weights = pd.Series(weights).iloc[sample_rows]
        df = _assert_type(model_matrix_result["model_matrix"], pd.DataFrame)
    elif numeric_only:
        df = df.select_dtypes(include=[np.number])

    if stat == "mean":
        return weighted_mean(df, weights, inf_rm=True).to_frame().transpose()
    elif stat == "std":
        return weighted_sd(df, weights, inf_rm=True).to_frame().transpose()
    elif stat == "var_of_mean":
        return var_of_weighted_mean(df, weights, inf_rm=True).to_frame().transpose()
    elif stat == "ci_of_mean":
        conf_level = kwargs.get("conf_level", 0.95)
        round_ndigits = kwargs.get("round_ndigits", None)
        return (
            ci_of_weighted_mean(
                df,
                weights,
                inf_rm=True,
                conf_level=conf_level,
                round_ndigits=round_ndigits,
            )
            .to_frame()
            .transpose()
        )

    # Match the positional pairing used by the other weighted statistics.
    df = df.reset_index(drop=True)
    if weights is not None:
        weights = pd.Series(weights).reset_index(drop=True)
    # TODO: (p2) consider to remove the "weighted" argument, and just use
    #       whatever is passed to "weights" (if None, than make sure it's replaced with 1s)
    #  Fallback to statsmodels function
    _check_weights_are_valid(weights)
    wdf = {}
    for c in df.columns.values:
        df_c, w = rm_mutual_nas(df.loc[:, c], weights)
        wdf[c] = [getattr(DescrStatsW(df_c, w if weighted else None), stat)]
    return pd.DataFrame(wdf)


def relative_frequency_table(
    df: pd.DataFrame | pd.Series,
    column: str | None = None,
    w: pd.Series | None = None,
) -> pd.DataFrame:
    """Creates a relative frequency table by aggregating over a categorical column (`column`) - optionally weighted by `w`.
    I.e.: produce the proportion (or weighted proportion) of rows that appear in each observed category, relative to the total number of rows (or sum of weights).
    See: https://en.wikipedia.org/wiki/Frequency_(statistics)#Types.

    Used in plotting functions.

    Args:
        df (pd.DataFrame): A DataFrame with categorical columns, or a pd.Series of the grouping column.
        column (Optional[str]): The name of the column to be aggregated.
            If None (default), then it takes the first column of df (if pd.DataFrame), or just uses as is (if pd.Series)
        w (Optional[pd.Series], optional): Optional weights to use when aggregating the relative proportions.
            If None than assumes weights is 1 for all rows. The defaults is None.

    Returns:
        pd.DataFrame: a pd.DataFrame with columns:

            - ``column``, the aggregation variable (named ``category`` if it is called ``prop``).
            - ``prop``, the weighted proportion of rows from each group in ``column``.

    Examples:
        .. code-block:: python

            from balance.stats_and_plots.weighted_stats import relative_frequency_table
            import pandas as pd

            df = pd.DataFrame({
                'group': ('a', 'b', 'c', 'c'),
                'v1': (1, 2, 3, 4),
            })
            print(relative_frequency_table(df, 'group'))
                #     group  prop
                #   0     a  0.25
                #   1     b  0.25
                #   2     c  0.50
            print(relative_frequency_table(df, 'group', pd.Series((2, 1, 1, 1),)))
                #     group  prop
                #   0     a   0.4
                #   1     b   0.2
                #   2     c   0.4

            # Using a pd.Series:
            a_series = df['group']
            print(relative_frequency_table(a_series))
                #   group  prop
                # 0     a  0.25
                # 1     b  0.25
                # 2     c  0.50
    """
    if not isinstance(df, (pd.DataFrame, pd.Series)):
        raise TypeError("argument `df` must be a pandas DataFrame or Series")

    if isinstance(df, pd.DataFrame):
        label = df.columns[0] if column is None else column
        values = df[label]
    else:
        if column is not None and column != df.name:
            raise KeyError(column)
        label = "group" if df.name is None else df.name
        values = df

    if label == "prop":
        label = "category"
    return _relative_frequencies(values, w).rename_axis(label).reset_index()


def _relative_frequencies(values: pd.Series, w: pd.Series | None) -> pd.Series:
    """Return proportions indexed by the observed categories."""
    _check_weights_are_valid(w)
    if w is None:
        w = pd.Series(1.0, index=values.index)
    elif not isinstance(w, pd.Series):
        raise TypeError("argument `w` must be a pandas Series or None")
    plot_data = pd.concat((values.rename("category"), w.rename("weight")), axis=1)
    weights = _promote_weights_for_arithmetic(plot_data["weight"])
    largest_weight = weights[plot_data["category"].notna()].max()
    if pd.notna(largest_weight) and np.isfinite(largest_weight):
        # Group totals can otherwise overflow even when all weights are finite.
        if largest_weight >= np.finfo(float).max / len(weights):
            _, exponent = np.frexp(largest_weight)
            weights = cast(pd.Series, np.ldexp(weights, -exponent))
    frequencies = weights.groupby(plot_data["category"], observed=True).sum()
    return (frequencies / sum(frequencies)).rename("prop")
