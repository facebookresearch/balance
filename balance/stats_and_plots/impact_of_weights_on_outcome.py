# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.


from __future__ import annotations

import math
import sys
from fractions import Fraction
from typing import Iterable, TYPE_CHECKING

import numpy as np
import pandas as pd
from balance.stats_and_plots.weighted_stats import weighted_mean
from balance.stats_and_plots.weights_stats import _check_weights_are_valid
from balance.util import _assert_type
from balance.utils.input_validation import _coerce_to_numeric_and_validate
from scipy import stats

if TYPE_CHECKING:
    from balance.sample_class import Sample

# Normalized weights that agree to this relative tolerance are the same weighting.
_SAME_WEIGHTING_RTOL: float = 1e-12


def _normalize_finite_weights(weights: np.ndarray) -> np.ndarray:
    """Normalize nonnegative weights to mean 1 without rounding twice."""
    maximum = weights.max()
    if maximum <= 0:
        raise ValueError(
            "Both weight vectors must contain a positive weight among retained observations."
        )

    with np.errstate(over="ignore", under="ignore"):
        mean = np.mean(weights)
        if np.isfinite(mean) and mean >= np.finfo(float).tiny:
            return weights / mean

        scaled_weights = weights / maximum
        scaled_mean = np.mean(scaled_weights)
        if np.isinf(mean):
            # Recover the finite mean from the scaled sum, then divide the
            # original weights so subnormal results are rounded only once.
            return weights / (maximum * scaled_mean)

        # A subnormal mean can lose significant digits or round to zero.
        return scaled_weights / scaled_mean


def _prepare_outcome_and_weights(
    y: Iterable[float] | pd.Series | np.ndarray,
    w0: Iterable[float] | pd.Series | np.ndarray,
    w1: Iterable[float] | pd.Series | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate and prepare outcome and weight arrays for comparison.

    This function pairs inputs by row position, filters to observations with
    finite values, and normalizes weights so that each weight vector has mean 1.

    Args:
        y: Outcome values.
        w0: Baseline weights.
        w1: Alternative weights.

    Returns:
        Tuple of (y_values, w0_normalized, w1_normalized) arrays with finite values
        and weights normalized to mean 1.

    Raises:
        ValueError: If arrays have different lengths or no finite values, or
            either weight vector has no positive values among retained rows.
    """
    y_series = pd.Series(y)
    w0_series = pd.Series(w0)
    w1_series = pd.Series(w1)

    if (
        y_series.shape[0] != w0_series.shape[0]
        or y_series.shape[0] != w1_series.shape[0]
    ):
        raise ValueError(
            "Outcome and weights must have the same number of observations."
        )

    _check_weights_are_valid(w0_series, require_positive=True)
    _check_weights_are_valid(w1_series, require_positive=True)

    not_null_mask = (
        y_series.notna().to_numpy()
        & w0_series.notna().to_numpy()
        & w1_series.notna().to_numpy()
    )
    y_series = y_series.iloc[not_null_mask]
    w0_series = w0_series.iloc[not_null_mask]
    w1_series = w1_series.iloc[not_null_mask]

    y_numeric, w0_values = _coerce_to_numeric_and_validate(
        y_series, w0_series.to_numpy(dtype=float), "outcome"
    )
    _, w1_values = _coerce_to_numeric_and_validate(
        y_series, w1_series.to_numpy(dtype=float), "outcome"
    )
    y_numeric = np.asarray(y_numeric, dtype=float)

    finite_mask = (
        np.isfinite(w0_values) & np.isfinite(w1_values) & np.isfinite(y_numeric)
    )
    if not np.any(finite_mask):
        raise ValueError("Outcome and weights must contain at least one finite value.")

    return (
        y_numeric[finite_mask],
        _normalize_finite_weights(w0_values[finite_mask]),
        _normalize_finite_weights(w1_values[finite_mask]),
    )


def _exact_paired_mean(
    outcomes: np.ndarray, baseline: np.ndarray, alternative: np.ndarray
) -> Fraction:
    """Average paired products before rounding or applying a common scale."""
    return sum(
        (
            Fraction(float(outcome))
            * (Fraction(float(after)) - Fraction(float(before)))
            for outcome, before, after in zip(outcomes, baseline, alternative)
            if outcome != 0 and before != after
        ),
        Fraction(0),
    ) / len(outcomes)


def _two_sum(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``a + b`` and its exact rounding error (Knuth's TwoSum)."""
    total = a + b
    b_virtual = total - a
    return total, (a - (total - b_virtual)) + (b - b_virtual)


def _two_product(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``a * b`` and its exact error for ``|a|, |b| < 1`` (Dekker)."""
    product = a * b
    a_high = a * 134217729.0 - (a * 134217729.0 - a)
    b_high = b * 134217729.0 - (b * 134217729.0 - b)
    a_low, b_low = a - a_high, b - b_high
    error = (
        (a_high * b_high - product) + a_high * b_low + a_low * b_high
    ) + a_low * b_low
    return product, error


def _exact_scaled_total(
    outcomes: np.ndarray,
    baseline: np.ndarray,
    alternative: np.ndarray,
    common_exponent: int,
) -> float | None:
    """Correctly rounded ``sum(y * (w1 - w0)) / 2**common_exponent``, vectorized.

    Returns ``None`` when a scaled error term would underflow.
    """
    difference, difference_error = _two_sum(alternative, -baseline)
    outcome_fraction, outcome_exponent = np.frexp(outcomes)
    terms = []
    for part in (difference, difference_error):
        part_fraction, part_exponent = np.frexp(part)
        shift = outcome_exponent + part_exponent - common_exponent
        for term in _two_product(outcome_fraction, part_fraction):
            with np.errstate(under="ignore"):
                scaled = np.ldexp(term, shift)
            if np.any((term != 0) & (np.abs(scaled) < sys.float_info.min)):
                return None
            terms.append(scaled)
    return math.fsum(np.concatenate(terms))


def _scaled_paired_differences(
    outcomes: np.ndarray, baseline: np.ndarray, alternative: np.ndarray
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return ``y * (w1 - w0) / 2**e`` for one common binary exponent ``e``.

    Combining the binary exponents before forming the paired differences keeps
    the products and their variance within float64 at very large or small
    scales. Also returns which differences are nonzero before scaling, and
    ``e``.
    """
    outcome_fraction, outcome_exponent = np.frexp(outcomes)
    weight_fraction, weight_exponent = np.frexp(alternative - baseline)
    diff = outcome_fraction * weight_fraction
    diff_exponents = outcome_exponent + weight_exponent
    nonzero = diff != 0
    nonzero_exponents = diff_exponents[nonzero]
    common_exponent = int(nonzero_exponents.max()) if nonzero_exponents.size else 0
    with np.errstate(under="ignore"):
        diff = np.ldexp(diff, diff_exponents - common_exponent)
    return diff, nonzero, common_exponent


def _scaled_paired_mean(
    diff: np.ndarray,
    nonzero: np.ndarray,
    common_exponent: int,
    outcomes: np.ndarray,
    baseline: np.ndarray,
    alternative: np.ndarray,
) -> tuple[float, Fraction | None, Fraction | None]:
    """Mean of the scaled paired differences, summed exactly when they cancel.

    Returns the scaled mean, plus the exact unscaled and scaled means when the
    exact sum was needed (otherwise ``None``).
    """
    n_obs = len(diff)
    scaled_total = math.fsum(diff)
    scaled_mean = scaled_total / n_obs
    if not nonzero.any():
        return scaled_mean, None, None
    # Cancellation can expose terms lost in the common scale or in the rounded
    # products. In those cases sum the original binary64 inputs exactly.
    cancels = abs(scaled_total) <= n_obs * sys.float_info.epsilon
    exact_total = None
    if cancels:
        exact_total = _exact_scaled_total(
            outcomes, baseline, alternative, common_exponent
        )
        if exact_total is not None:
            scaled_mean = exact_total / n_obs
    if np.any(np.abs(diff[nonzero]) < sys.float_info.min) or (
        cancels
        and (
            exact_total is None
            or 0 < abs(math.ldexp(scaled_mean, common_exponent)) < sys.float_info.min
        )
    ):
        exact_mean = _exact_paired_mean(outcomes, baseline, alternative)
        exact_scaled_mean = exact_mean / Fraction(2) ** common_exponent
        return float(exact_scaled_mean), exact_mean, exact_scaled_mean
    return scaled_mean, None, None


def _is_same_weighting(
    outcomes: np.ndarray, baseline: np.ndarray, alternative: np.ndarray
) -> bool:
    """Whether two normalized weightings differ only by rounding.

    Each weight vector is normalized separately, so proportional weightings
    (e.g. w1 = 3 * w0) still differ by a few units in the last place. Do not
    t-test that rounding noise as if it were a weighting effect.
    """
    return bool(
        np.all(
            (
                np.abs(alternative - baseline)
                <= _SAME_WEIGHTING_RTOL * np.maximum(baseline, alternative)
            )
            | (outcomes == 0)
        )
    )


def _paired_t_test(
    diff: np.ndarray,
    scaled_mean: float,
    exact_scaled_mean: Fraction | None,
    same_weighting: bool,
    conf_level: float,
) -> tuple[float, float, float, float]:
    """Return the t statistic, p-value and interval of the scaled differences."""
    n_obs = len(diff)
    if n_obs < 2:
        return np.nan, np.nan, np.nan, np.nan
    # Subtracting the first difference makes exactly constant differences all zero.
    diff_std = float(np.std(diff - diff[0], ddof=1))
    if diff_std == 0.0 or same_weighting:
        return np.nan, np.nan, scaled_mean, scaled_mean
    standard_error = float(diff_std / np.sqrt(n_obs))
    t_stat = (
        float(exact_scaled_mean / Fraction(standard_error))
        if exact_scaled_mean is not None
        else scaled_mean / standard_error
    )
    p_value = 2.0 * stats.t.sf(abs(t_stat), n_obs - 1)
    # The tail probability can round to 0.5, where isf may be slightly negative.
    t_crit = max(stats.t.isf((1 - conf_level) / 2, df=n_obs - 1), 0.0)
    margin = t_crit * standard_error
    return t_stat, p_value, scaled_mean - margin, scaled_mean + margin


def weights_impact_on_outcome_ss(
    y: Iterable[float] | pd.Series | np.ndarray,
    w0: Iterable[float] | pd.Series | np.ndarray,
    w1: Iterable[float] | pd.Series | np.ndarray,
    method: str = "t_test",
    conf_level: float = 0.95,
) -> pd.Series:
    """
    Evaluate whether weighting changes the outcome by testing y*w0 vs y*w1.

    Outcome and weight vectors are paired by position. Weights are normalized
    to mean 1 across the retained observations before computing weighted products.

    Args:
        y: Outcome values.
        w0: Baseline weights.
        w1: Alternative weights.
        method: Statistical test to use ("t_test").
        conf_level: Confidence level for the mean difference interval, strictly
            between 0 and 1.

    Returns:
        pd.Series: Summary statistics for the weighted outcome comparison.

    Examples:
        .. code-block:: python

            import pandas as pd

            from balance.stats_and_plots.impact_of_weights_on_outcome import (
                weights_impact_on_outcome_ss,
            )

            result = weights_impact_on_outcome_ss(
                y=pd.Series([1.0, 2.0, 3.0, 4.0]),
                w0=pd.Series([1.0, 1.0, 1.0, 1.0]),
                w1=pd.Series([1.0, 2.0, 1.0, 2.0]),
                method="t_test",
            )
            print(result.round(3).to_string())

        .. code-block:: text

            mean_yw0         2.500
            mean_yw1         2.667
            mean_diff        0.167
            diff_ci_lower   -1.482
            diff_ci_upper    1.816
            t_stat           0.322
            p_value          0.769
            n                4.000
    """
    if method != "t_test":
        raise ValueError(f"Unsupported method: {method}")
    if not 0 < conf_level < 1:
        raise ValueError("conf_level must be between 0 and 1.")

    y_values, w0_values, w1_values = _prepare_outcome_and_weights(y, w0, w1)

    mean_yw0 = float(weighted_mean(y_values, w0_values).iloc[0])
    mean_yw1 = float(weighted_mean(y_values, w1_values).iloc[0])

    diff, nonzero, common_exponent = _scaled_paired_differences(
        y_values, w0_values, w1_values
    )
    scaled_mean, exact_mean, exact_scaled_mean = _scaled_paired_mean(
        diff, nonzero, common_exponent, y_values, w0_values, w1_values
    )
    t_stat, p_value, ci_lower, ci_upper = _paired_t_test(
        diff,
        scaled_mean,
        exact_scaled_mean,
        _is_same_weighting(y_values, w0_values, w1_values),
        conf_level,
    )

    with np.errstate(over="ignore", under="ignore"):
        mean_diff, ci_lower, ci_upper = np.ldexp(
            [scaled_mean, ci_lower, ci_upper], common_exponent
        )
    if exact_mean is not None:
        try:
            mean_diff = float(exact_mean)
        except OverflowError:
            mean_diff = math.inf if exact_mean > 0 else -math.inf
        if ci_lower == ci_upper:
            ci_lower = ci_upper = mean_diff
    return pd.Series(
        {
            "mean_yw0": mean_yw0,
            "mean_yw1": mean_yw1,
            "mean_diff": mean_diff,
            "diff_ci_lower": ci_lower,
            "diff_ci_upper": ci_upper,
            "t_stat": float(t_stat) if np.isfinite(t_stat) else np.nan,
            "p_value": float(p_value) if np.isfinite(p_value) else np.nan,
            "n": len(diff),
        }
    )


def _validate_adjusted_samples(
    adjusted0: "Sample",
    adjusted1: "Sample",
) -> tuple["pd.DataFrame", "pd.DataFrame"]:
    """Validate adjusted Samples and return their outcome model matrices.

    Args:
        adjusted0: First adjusted Sample.
        adjusted1: Second adjusted Sample.

    Returns:
        Tuple of (outcomes0_model_matrix, outcomes1_model_matrix).

    Raises:
        ValueError: If inputs are not Samples, not adjusted, missing outcomes,
            or have mismatched outcome columns.
    """
    from balance.sample_class import Sample

    if not isinstance(adjusted0, Sample) or not isinstance(adjusted1, Sample):
        raise ValueError("compare_adjusted_weighted_outcome_ss expects Sample inputs.")

    adjusted0._require_adjusted()
    adjusted1._require_adjusted()

    outcomes0 = adjusted0.outcomes()
    outcomes1 = adjusted1.outcomes()
    if outcomes0 is None or outcomes1 is None:
        raise ValueError("Both Samples must include outcomes.")

    y0 = outcomes0.model_matrix()
    y1 = outcomes1.model_matrix()
    if list(y0.columns) != list(y1.columns):
        raise ValueError("Outcome columns must match between adjusted Samples.")

    return y0, y1


def _align_samples_by_id(
    adjusted0: "Sample",
    adjusted1: "Sample",
    y0: "pd.DataFrame",
    y1: "pd.DataFrame",
) -> tuple["pd.DataFrame", np.ndarray, np.ndarray]:
    """Align samples by ID and extract weights for common observations.

    Args:
        adjusted0: First adjusted Sample.
        adjusted1: Second adjusted Sample.
        y0: Outcome model matrix from adjusted0.
        y1: Outcome model matrix from adjusted1.

    Returns:
        Tuple of (y_aligned, weights0_aligned, weights1_aligned) where y_aligned
        is the outcome DataFrame for common IDs with valid weights.

    Raises:
        ValueError: If IDs have duplicates, no common IDs exist, outcome values
            differ, or no valid weights exist.
    """
    id_col0 = _assert_type(adjusted0.id_series)
    id_col1 = _assert_type(adjusted1.id_series)
    ids0 = id_col0.to_numpy()
    ids1 = id_col1.to_numpy()
    if pd.Index(ids0).has_duplicates or pd.Index(ids1).has_duplicates:
        raise ValueError("Samples must have unique ids to compare outcomes.")

    y0_indexed = y0.set_index(id_col0)
    y1_indexed = y1.set_index(id_col1)

    common_ids = y0_indexed.index.intersection(y1_indexed.index)
    if common_ids.empty:
        raise ValueError("Samples do not share any common ids.")

    y0_common = y0_indexed.loc[common_ids]
    y1_common = y1_indexed.loc[common_ids]
    if not y0_common.equals(y1_common):
        raise ValueError(
            "Outcome values differ between adjusted Samples for common ids."
        )

    weights0 = _assert_type(adjusted0.weight_series).to_numpy()
    weights0_series = pd.Series(weights0, index=ids0)
    weights0_aligned = weights0_series.reindex(common_ids).to_numpy()

    weights1_series = pd.Series(
        _assert_type(adjusted1.weight_series).to_numpy(),
        index=ids1,
    ).reindex(common_ids)

    mask = weights1_series.notna().to_numpy()
    if not np.any(mask):
        raise ValueError(
            "Samples do not share any common ids with non-missing weights in adjusted1."
        )

    y_aligned = y0_common.loc[mask]
    weights0_aligned = weights0_aligned[mask]
    weights1_aligned = weights1_series.to_numpy()[mask]

    return y_aligned, weights0_aligned, weights1_aligned


def compare_adjusted_weighted_outcome_ss(
    adjusted0: "Sample",
    adjusted1: "Sample",
    method: str = "t_test",
    conf_level: float = 0.95,
    round_ndigits: int | None = 3,
) -> pd.DataFrame:
    """
    Compare two adjusted Samples by testing outcomes under each set of weights.

    Args:
        adjusted0: First adjusted Sample (w0).
        adjusted1: Second adjusted Sample (w1).
        method: Statistical test to use ("t_test").
        conf_level: Confidence level for the mean difference interval.
        round_ndigits: Optional rounding for numeric outputs.

    Returns:
        pd.DataFrame: Outcome-by-statistic table comparing weighted outcomes.

    Examples:
        .. code-block:: python

            import pandas as pd

            from balance.sample_class import Sample
            from balance.stats_and_plots.impact_of_weights_on_outcome import (
                compare_adjusted_weighted_outcome_ss,
            )

            sample = Sample.from_frame(
                pd.DataFrame(
                    {
                        "id": [1, 2, 3],
                        "x": [0.1, 0.2, 0.3],
                        "weight": [1.0, 1.0, 1.0],
                        "outcome": [1.0, 2.0, 3.0],
                    }
                ),
                id_column="id",
                weight_column="weight",
                outcome_columns=("outcome",),
            )
            target = Sample.from_frame(
                pd.DataFrame(
                    {
                        "id": [4, 5, 6],
                        "x": [0.1, 0.2, 0.3],
                        "weight": [1.0, 1.0, 1.0],
                        "outcome": [1.0, 2.0, 3.0],
                    }
                ),
                id_column="id",
                weight_column="weight",
                outcome_columns=("outcome",),
            )
            adjusted_a = sample.set_target(target).adjust(method="null")
            adjusted_b = sample.set_target(target).adjust(method="null")
            adjusted_b.set_weights(pd.Series([1.0, 2.0, 3.0], index=adjusted_b.df.index))

            impact = compare_adjusted_weighted_outcome_ss(
                adjusted_a, adjusted_b, round_ndigits=3
            )
            print(impact.to_string())

        .. code-block:: text

                    mean_yw0  mean_yw1  mean_diff  diff_ci_lower  diff_ci_upper  t_stat  p_value    n
            outcome
            outcome       2.0     4.667      2.667         -4.922         10.256   1.512     0.27  3.0
    """
    y0, y1 = _validate_adjusted_samples(adjusted0, adjusted1)
    y_aligned, weights0, weights1 = _align_samples_by_id(adjusted0, adjusted1, y0, y1)

    results = {}
    for column in y_aligned.columns:
        results[column] = weights_impact_on_outcome_ss(
            y_aligned[column].to_numpy(),
            w0=weights0,
            w1=weights1,
            method=method,
            conf_level=conf_level,
        )

    impact_df = pd.DataFrame(results).T
    impact_df.index.name = "outcome"
    if round_ndigits is not None:
        numeric_cols = impact_df.select_dtypes(include=["number"]).columns
        impact_df[numeric_cols] = impact_df[numeric_cols].round(round_ndigits)
    return impact_df
