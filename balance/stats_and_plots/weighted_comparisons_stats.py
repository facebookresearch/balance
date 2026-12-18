# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.


from __future__ import annotations

import collections
import logging
import math
import re
from fractions import Fraction
from typing import Any, Callable, cast, List, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
from balance.stats_and_plots.weighted_stats import (
    _exact_fraction,
    _subtract_integer,
    descriptive_stats,
    weighted_mean,
    weighted_var,
)
from balance.stats_and_plots.weights_stats import _check_weights_are_valid
from balance.util import _safe_groupby_apply, _safe_replace_and_infer
from balance.utils.input_validation import (
    _coerce_to_numeric_and_validate,
    _extract_series_and_weights,
    _is_discrete_series,
)
from balance.utils.pandas_utils import _sorted_unique_categories
from scipy.integrate import quad
from scipy.special import rel_entr
from scipy.stats import gaussian_kde, wasserstein_distance

logger: logging.Logger = logging.getLogger(__package__)


def _duplicated_labels_once(columns: pd.Index) -> list[object]:
    """Return duplicate labels once, preserving their first duplicate order."""
    return columns[columns.duplicated()].unique().tolist()


def _duplicate_column_names_error_message(
    duplicate_sample_columns: list[object], duplicate_target_columns: list[object]
) -> str:
    """Format duplicate-column validation errors without empty duplicate lists."""
    parts = ["sample_df and target_df must have unique column names."]
    if duplicate_sample_columns:
        parts.append(f"Duplicate sample_df columns: {duplicate_sample_columns}.")
    if duplicate_target_columns:
        parts.append(f"Duplicate target_df columns: {duplicate_target_columns}.")
    return " ".join(parts)


##########################################
# Weighted comparisons - functions to compare one or two data sources with one or two sources of weights
##########################################


def _coerce_r_indicator_propensities(
    propensities: npt.ArrayLike, input_name: str
) -> np.ndarray:
    """Normalize ``r_indicator`` propensity inputs to a 1D float array."""
    try:
        array = np.asarray(propensities, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"r_indicator requires all {input_name} propensity values to be numeric"
        ) from exc

    if array.ndim == 0:
        return array.reshape(1)

    if array.ndim == 1:
        return array

    if array.ndim == 2 and array.shape[1] == 1:
        return array[:, 0]

    raise ValueError(
        f"r_indicator requires {input_name} to be one-dimensional or single-column"
    )


def r_indicator(
    sample_p: npt.ArrayLike,
    target_p: npt.ArrayLike,
) -> np.float64:
    """Compute the R-indicator from sample and target response propensities.

    Implements Eq. 2.2.2 from *Indicators for the representativeness of survey
    response* (Bethlehem, Cobben, Schouten):
    https://www150.statcan.gc.ca/n1/pub/11-522-x/2008000/article/10976-eng.pdf

    ``R = 1 - 2 * sqrt((1/(N-1)) * sum_i (p_i - mean(p))^2)``

    where ``p`` is the concatenation of response propensities from the sample
    and target populations.

    Args:
        sample_p: Array-like response propensities for sample units.
        target_p: Array-like response propensities for target units.

    Returns:
        np.float64: The R-indicator value. The result is clipped to the
            ``[0, 1]`` interval after computing Eq. 2.2.2 so small-sample
            boundary cases remain within the representativeness scale.

    Raises:
        ValueError: If fewer than two total propensity values are provided,
            if ``sample_p`` or ``target_p`` is not one-dimensional (except for
            single-column 2D inputs),
            if any propensity value is non-numeric,
            if any propensity value is non-finite, or if any propensity value
            falls outside the valid ``[0, 1]`` interval.

    Examples:
        .. code-block:: python

            >>> r_indicator([0.2, 0.4], [0.3, 0.5])
            0.7418011102528389
            >>> r_indicator(np.array([0.5, 0.5]), np.array([0.5]))
            1.0
    """
    sample_propensities = _coerce_r_indicator_propensities(sample_p, "sample_p")
    target_propensities = _coerce_r_indicator_propensities(target_p, "target_p")
    propensities = np.concatenate((sample_propensities, target_propensities))

    n_obs = propensities.size
    if n_obs < 2:
        raise ValueError(
            "r_indicator requires at least two propensity values across sample and target"
        )

    if not np.isfinite(propensities).all():
        raise ValueError("r_indicator requires all propensity values to be finite")

    if ((propensities < 0) | (propensities > 1)).any():
        raise ValueError(
            "r_indicator requires propensity values to be within the [0, 1] range"
        )

    centered = propensities - np.mean(propensities)
    sample_variance = np.sum(centered * centered) / (n_obs - 1)
    r_value = 1 - 2 * np.sqrt(sample_variance)
    return np.float64(np.clip(r_value, 0.0, 1.0))


def _weights_per_covars_names(covar_names: List[str]) -> pd.DataFrame:
    # TODO (p2): consider if to give weights that are proportional to the proportion of this covar in the population
    #           E.g.: if merging varios platforms, maybe if something like windows has very few users, it's impact on the ASMD
    #           should be smaller (similar to how kld works).
    #           The current function structure won't support it, and this would require some extra input (i.e.: baseline target pop proportion)
    """
    Figure out how much weight to give to each column name for ASMD averaging.
    This is meant for post-processing df produced from model_matrix that include
    one-hot categorical variables. This function helps to resolve the needed weight to add
    to columns after they are broken down by the one-hot encoding used in model_matrix.
    Each of these will count for 1/num_levels.
    It's OK to assume that variables with '[]' in the name are one-hot
    categoricals because model_matrix enforces it.

    Args:
        covar_names (List): A list with names of covariate.

    Returns:
        pd.DataFrame: with two columns, one for weights and another for main_covar_names,
        with rows for each of the columns from 'covar_names'

    Examples:
        .. code-block:: python

            asmd_df = pd.DataFrame(
            {
                'age': 0.5,
                'education[T.high_school]': 1,
                'education[T.bachelor]': 1,
                'education[T.masters]': 1,
                'education[T.phd]': 1,
            }, index = ('self', ))

            input = asmd_df.columns.values.tolist()
                # input
                # ['age',
                #  'education[T.high_school]',
                #  'education[T. bachelor]',
                #  'education[T. masters]',
                #  'education[T. phd]']

            _weights_per_covars_names(input).to_dict()
                # Output:
                # {'weight': {'age': 1.0,
                #   'education[T.high_school]': 0.25,
                #   'education[T.bachelor]': 0.25,
                #   'education[T.masters]': 0.25,
                #   'education[T.phd]': 0.25},
                #  'main_covar_names': {'age': 'age',
                #   'education[T.high_school]': 'education',
                #   'education[T.bachelor]': 'education',
                #   'education[T.masters]': 'education',
                #   'education[T.phd]': 'education'}}
    """
    columns_to_original_variable = {v: re.sub(r"\[.*\]$", "", v) for v in covar_names}
    counts = collections.Counter(columns_to_original_variable.values())
    weights = pd.DataFrame(
        {k: 1 / counts[v] for k, v in columns_to_original_variable.items()},
        index=pd.Index(["weight"]),
    )
    _check_weights_are_valid(weights)  # verify nothing odd has occurred.
    main_covar_names = pd.DataFrame.from_dict(
        columns_to_original_variable,
        orient="index",
        columns=[
            "main_covar_names",
        ],
    )
    return pd.concat([weights.transpose(), main_covar_names], axis=1)


def _kl_divergence_discrete(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    """
    Compute the KL divergence between two discrete probability mass functions.

    Args:
        p: 1D array-like, PMF of the sample distribution (must sum to 1).
        q: 1D array-like, PMF of the target distribution (must sum to 1).
        eps: Mass assigned to target categories with zero probability and
            positive sample probability, before target renormalization.

    Returns:
        The KL divergence ``sum_i p[i] * log(p[i] / q[i])``.

    Raises:
        ValueError: If inputs are not 1D arrays, are empty, have different
            lengths, contain invalid values, or sum to zero.
    """
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)

    if p.ndim != 1 or q.ndim != 1:
        raise ValueError("Both p and q must be 1D arrays.")
    if p.size == 0 or q.size == 0:
        raise ValueError("Input PMF arrays must not be empty.")
    if p.size != q.size:
        raise ValueError("Input PMF arrays must have the same length.")
    if np.any(p < 0) or np.any(q < 0):
        raise ValueError("PMF arrays must not contain negative values.")
    if not np.isfinite(p).all() or not np.isfinite(q).all():
        raise ValueError("PMF arrays must not contain NaN or infinite values.")

    p_scale, q_scale = p.max(), q.max()
    if p_scale == 0 or q_scale == 0:
        raise ValueError("PMF arrays must not sum to zero.")
    p, q = p / p_scale, q / q_scale
    p, q = p / p.sum(), q / q.sum()
    unsupported = (p > 0) & (q == 0)
    if unsupported.any():
        q[unsupported] = eps
        q /= q.sum()

    # The correction sums to zero for normalized PMFs and keeps each term
    # nonnegative, avoiding cancellation between common and rare categories.
    terms = rel_entr(p, q) + (q - p)
    return float(np.maximum(terms, 0.0).sum())


def _kl_divergence_continuous_quad(
    p_samples: np.ndarray,
    q_samples: np.ndarray,
    p_weights: np.ndarray | None = None,
    q_weights: np.ndarray | None = None,
    eps: float = 1e-12,
) -> float:
    """
    Estimate the KL divergence between two continuous distributions using KDEs
    integrated with adaptive quadrature.

    Args:
        p_samples: 1D array-like samples from the sample distribution.
        q_samples: 1D array-like samples from the target distribution.
        p_weights: Optional weights for ``p_samples``.
        q_weights: Optional weights for ``q_samples``.
        eps: Small constant to avoid evaluating ``log(0)`` or dividing by zero.

    Returns:
        Estimated KL divergence ``∫ p(x) log(p(x) / q(x)) dx``.

    Raises:
        ValueError: If inputs are not valid 1D arrays, empty, or have
            insufficient samples.
    """

    def _validate_samples(
        samples: np.ndarray, weights: np.ndarray | None, label: str
    ) -> tuple[np.ndarray, np.ndarray | None]:
        samples = np.asarray(samples)
        if samples.ndim != 1:
            raise ValueError(f"{label} must be a 1D array.")
        if samples.size == 0:
            raise ValueError(f"{label} must not be empty.")
        weights_arr = None if weights is None else np.asarray(weights, dtype=float)
        if samples.size < 2:
            raise ValueError(f"{label} must contain at least two samples for KDE.")
        if weights_arr is None:
            return samples, None
        if weights_arr.ndim != 1 or weights_arr.shape != samples.shape:
            raise ValueError(
                f"{label} weights must match the number of samples in a 1D array."
            )
        if not np.isfinite(weights_arr).all():
            raise ValueError(f"{label} weights must be finite.")
        if np.any(weights_arr < 0):
            raise ValueError(f"{label} weights must be non-negative.")

        contributing = weights_arr > 0
        samples, weights_arr = samples[contributing], weights_arr[contributing]
        if samples.size == 0:
            raise ValueError(f"{label} weights must sum to a positive value.")
        if samples.size < 2:
            raise ValueError(
                f"{label} must contain at least two positive-weight samples for KDE."
            )

        # KDE normalizes its weights. Rescale first to keep their sum finite and
        # check that SciPy's weighted covariance still has positive degrees of freedom.
        with np.errstate(under="ignore"):
            weights_arr = weights_arr / weights_arr.max()
            probabilities = weights_arr / weights_arr.sum()
            mass = probabilities.sum()
            degrees_of_freedom = mass - (probabilities**2).sum() / mass
        if degrees_of_freedom <= 0:
            raise ValueError(f"{label} weights leave no effective variation for KDE.")
        return samples, weights_arr

    p_samples, p_weights = _validate_samples(p_samples, p_weights, "p_samples")
    q_samples, q_weights = _validate_samples(q_samples, q_weights, "q_samples")

    kde_constructor = cast(Callable[..., gaussian_kde], gaussian_kde)
    kde_p = kde_constructor(p_samples, weights=p_weights)
    kde_q = kde_constructor(q_samples, weights=q_weights)

    min_support = min(p_samples.min(), q_samples.min())
    max_support = max(p_samples.max(), q_samples.max())

    def integrand(x: float) -> float:
        p_x = float(np.clip(kde_p(x), eps, None)[0])
        q_x = float(np.clip(kde_q(x), eps, None)[0])
        return float(p_x * np.log(p_x / q_x))

    kl, _ = quad(integrand, float(min_support), float(max_support), limit=100)
    return float(max(kl, 0.0))


def _weighted_pmf(series: pd.Series, weights: np.ndarray) -> pd.Series:
    """
    Compute a weighted probability mass function for a categorical series.

    Args:
        series (pd.Series): Input categorical series.
        weights (np.ndarray): Non-negative weights aligned to ``series``.

    Returns:
        pd.Series: Weighted PMF indexed by category values.

    Raises:
        ValueError: If observed weights are non-finite, negative, or sum to zero.

    Examples:
        .. code-block:: python

            import numpy as np
            import pandas as pd
            from balance.stats_and_plots.weighted_comparisons_stats import _weighted_pmf

            _weighted_pmf(pd.Series(["a", "a", "b"]), np.array([1.0, 2.0, 1.0]))
            # a    0.75
            # b    0.25
            # dtype: float64
    """
    df = pd.DataFrame({"value": series, "weight": weights})
    df = df[df["value"].notna()]
    observed_weights = df["weight"]
    if not np.isfinite(observed_weights).all() or (observed_weights < 0).any():
        raise ValueError("PMF weights must be finite and non-negative.")
    if observed_weights.empty or observed_weights.max() == 0:
        raise ValueError("PMF weights must sum to a positive value.")
    scaled_weights = observed_weights / observed_weights.max()
    grouped = scaled_weights.groupby(df["value"], sort=False, observed=False).sum()
    return grouped / grouped.sum()


def _kld_observed_support(
    series: pd.Series, weights: np.ndarray, label: str
) -> tuple[pd.Series, np.ndarray]:
    """Return the observations that determine the KLD distribution and its type."""
    if weights.ndim != 1:
        raise ValueError("KLD weights must be a 1D array.")
    series, weights = _extract_series_and_weights(series, weights, label)
    if not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("KLD weights must be finite and non-negative.")
    contributing = weights > 0
    if not contributing.any():
        raise ValueError("KLD weights must sum to a positive value.")
    return series.iloc[contributing], weights[contributing]


def _validate_distribution_weights(
    weights: np.ndarray, *, metric: str, sample: str
) -> None:
    """Check that observed weights define a finite probability measure."""
    if not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError(f"{metric} {sample} weights must be finite and non-negative.")
    with np.errstate(over="ignore"):
        total_weight = float(weights.sum())
    if not np.isfinite(total_weight) or total_weight <= 0:
        raise ValueError(
            f"{metric} {sample} weights must sum to a positive finite value."
        )


def _weighted_ecdf(
    values: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute a weighted empirical CDF for numeric values.

    Args:
        values (np.ndarray): 1D array of numeric values.
        weights (np.ndarray): 1D array of non-negative weights aligned to ``values``.

    Returns:
        Tuple[np.ndarray, np.ndarray]: Sorted values and their cumulative weights.

    Raises:
        ValueError: If inputs are not 1D, empty, mismatched in length, contain
            negative weights, or have non-positive total weight.

    Examples:
        .. code-block:: python

            import numpy as np
            from balance.stats_and_plots.weighted_comparisons_stats import _weighted_ecdf

            values, cdf = _weighted_ecdf(
                np.array([2.0, 1.0, 3.0]), np.array([1.0, 1.0, 2.0])
            )
            values
            # array([1., 2., 3.])
            cdf
            # array([0.25, 0.5 , 1.  ])
    """
    if values.ndim != 1 or weights.ndim != 1:
        raise ValueError("values and weights must be 1D arrays.")
    if values.size == 0:
        raise ValueError("values must not be empty.")
    if weights.shape[0] != values.shape[0]:
        raise ValueError("weights must match the number of values.")
    if np.any(weights < 0):
        raise ValueError("weights must be non-negative.")
    total = weights.sum()
    if total <= 0:
        raise ValueError("weights must sum to a positive value.")
    order = np.argsort(values)
    values_sorted = values[order]
    weights_sorted = weights[order]
    cdf = np.cumsum(weights_sorted) / total
    return values_sorted, cdf


def _evaluate_ecdf(
    values_sorted: np.ndarray, cdf: np.ndarray, points: np.ndarray
) -> np.ndarray:
    """
    Evaluate a weighted ECDF at given points.

    Args:
        values_sorted (np.ndarray): Sorted values used to define the ECDF.
        cdf (np.ndarray): Cumulative weights aligned to ``values_sorted``.
        points (np.ndarray): Points at which to evaluate the ECDF.

    Returns:
        np.ndarray: ECDF values at the requested points.

    Examples:
        .. code-block:: python

            import numpy as np
            from balance.stats_and_plots.weighted_comparisons_stats import _evaluate_ecdf

            values_sorted = np.array([1.0, 2.0, 3.0])
            cdf = np.array([0.2, 0.6, 1.0])
            _evaluate_ecdf(values_sorted, cdf, np.array([0.5, 2.5, 3.0]))
            # array([0. , 0.6, 1. ])
    """
    indices = np.searchsorted(values_sorted, points, side="right") - 1
    out = np.zeros(points.shape[0], dtype=float)
    valid = indices >= 0
    out[valid] = cdf[indices[valid]]
    return out


def _combined_weights(
    values: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Combine duplicate numeric values and normalize their weights.

    Args:
        values (np.ndarray): 1D array of numeric values.
        weights (np.ndarray): 1D array of weights aligned to ``values``.

    Returns:
        Tuple[np.ndarray, np.ndarray]: Unique values (sorted) and normalized weights.

    Raises:
        ValueError: If total weight is not positive.

    Examples:
        .. code-block:: python

            import numpy as np
            from balance.stats_and_plots.weighted_comparisons_stats import _combined_weights

            _combined_weights(np.array([1.0, 1.0, 2.0]), np.array([1.0, 2.0, 1.0]))
            # (array([1., 2.]), array([0.75, 0.25]))
    """
    df = pd.DataFrame({"value": values, "weight": weights})
    grouped = df.groupby("value", sort=True, observed=False)["weight"].sum()
    total = grouped.sum()
    if total <= 0:
        raise ValueError("Combined weights must sum to a positive value.")
    return grouped.index.to_numpy(), (grouped / total).to_numpy()


# TODO: add memoization
def asmd(
    sample_df: pd.DataFrame,
    target_df: pd.DataFrame,
    sample_weights: list[float] | pd.Series | npt.NDArray | None = None,
    target_weights: list[float] | pd.Series | npt.NDArray | None = None,
    std_type: Literal["target", "sample", "pooled"] = "target",
    aggregate_by_main_covar: bool = False,
) -> pd.Series:
    """
    Calculate the Absolute Standardized Mean Deviation (ASMD) between the columns of two DataFrames (or BalanceDFs).
    It uses weighted average and std for the calculations.
    This is the same as taking the absolute value of Cohen's d statistic,
    with a specific choice of the standard deviation (std).

    https://en.wikipedia.org/wiki/Effect_size#Cohen's_d

    As opposed to Cohen's d, the current asmd implementation has several options of std calculation,
    see the arguments section for details.

    Unlike in R package {cobalt}, in the current implementation of asmd:

    - the absolute value is taken
    - un-represented levels of categorical variables are treated as missing,
      not as 0.
    - differences for categorical variables are also weighted by default

    The function omits columns that starts with the name "_is_na_"

    If column names of sample_df and target_df are different, it will only calculate asmd for
    the overlapping columns. The rest will be np.nan.
    The mean(asmd) will be calculated while treating the nan values as 0s.

    Both sample_df and target_df must have unique column labels. Duplicate labels are
    ambiguous in the per-column ASMD calculation and will raise ValueError.

    Args:
        sample_df (pd.DataFrame): source group of the asmd comparison
        target_df (pd.DataFrame): target group of the asmd comparison.
            The column names should be the same as the ones from sample_df.
        sample_weights (Union[ List, pd.Series, np.ndarray, ], optional): weights to use.
            The default is None.
            If no weights are passed (None), it will use an array of 1s.
        target_weights (Union[ List, pd.Series, np.ndarray, ], optional): weights to use.
            The default is None.
            If no weights are passed (None), it will use an array of 1s.
        std_type (Literal["target", "sample", "pooled"], optional):
            Reference for the standard deviation. Defaults to ``"target"``.

            - ``"target"`` uses the target standard deviation.
            - ``"sample"`` uses the sample standard deviation.
            - ``"pooled"`` uses the square root of the arithmetic mean of the
              sample and target variances. It gives both sources equal weight
              regardless of their sizes, unlike the pooled standard deviation
              used in Cohen's d.
        aggregate_by_main_covar (bool):
            If to use :func:`_aggregate_statistic_by_main_covar` to aggregate (average) the asmd based on variable name.
            Default is False.
    Returns:
        pd.Series: ASMD values of type ``np.float64`` indexed by the input
            column names. The last element, ``mean(asmd)``, contains their
            average.

    Examples:
        .. code-block:: python

            import numpy as np
            import pandas as pd
            from balance.stats_and_plots import weighted_comparisons_stats

            a1 = pd.Series((1, 2))
            b1 = pd.Series((-1, 1))
            a2 = pd.Series((3, 4))
            b2 = pd.Series((-2, 2))
            w1 = pd.Series((1, 1))
            w2 = w1

            r = weighted_comparisons_stats.asmd(
                        pd.DataFrame({"a": a1, "b": b1}),
                        pd.DataFrame({"a": a2, "b": b2}),
                        w1,
                        w2,
                    )

            exp_a = np.abs(a1.mean() - a2.mean()) / a2.std()
            exp_b = np.abs(b1.mean() - b2.mean()) / b2.std()
            print(r)
            print(exp_a)
            print(exp_b)

            # output:
            # {'a': 2.82842712474619, 'b': 0.0, 'mean(asmd)': 1.414213562373095}
            # 2.82842712474619
            # 0.0



            a1 = pd.Series((1, 2))
            b1_A = pd.Series((1, 3))
            b1_B = pd.Series((-1, -3))
            a2 = pd.Series((3, 4))
            b2_A = pd.Series((2, 3))
            b2_B = pd.Series((-2, -3))
            w1 = pd.Series((1, 1))
            w2 = w1

            r = weighted_comparisons_stats.asmd(
                pd.DataFrame({"a": a1, "b[A]": b1_A, "b[B]": b1_B}),
                pd.DataFrame({"a": a2, "b[A]": b2_A, "b[B]": b2_B}),
                w1,
                w2,
            ).to_dict()

            print(r)
            # {'a': 2.82842712474619, 'b[A]': 0.7071067811865475, 'b[B]': 0.7071067811865475, 'mean(asmd)': 1.7677669529663689}

            # Check that using aggregate_by_main_covar works
            r = weighted_comparisons_stats.asmd(
                pd.DataFrame({"a": a1, "b[A]": b1_A, "b[B]": b1_B}),
                pd.DataFrame({"a": a2, "b[A]": b2_A, "b[B]": b2_B}),
                w1,
                w2,
                "target",
                True,
            ).to_dict()

            print(r)
            # {'a': 2.82842712474619, 'b': 0.7071067811865475, 'mean(asmd)': 1.7677669529663689}

    """
    if not isinstance(sample_df, pd.DataFrame):
        raise ValueError(f"sample_df must be pd.DataFrame, is {type(sample_df)}")
    if not isinstance(target_df, pd.DataFrame):
        raise ValueError(f"target_df must be pd.DataFrame, is {type(target_df)}")
    if std_type not in ("sample", "target", "pooled"):
        raise ValueError(
            f"Unknown std_type: {std_type!r}. Use 'sample', 'target', or 'pooled'."
        )
    sample_columns = sample_df.columns.values.tolist()
    target_columns = target_df.columns.values.tolist()
    duplicate_sample_columns = _duplicated_labels_once(sample_df.columns)
    duplicate_target_columns = _duplicated_labels_once(target_df.columns)
    if duplicate_sample_columns or duplicate_target_columns:
        raise ValueError(
            _duplicate_column_names_error_message(
                duplicate_sample_columns, duplicate_target_columns
            )
        )
    if sample_columns != target_columns:
        logger.warning(
            "sample_df and target_df must have the same column names.\n"
            f"sample_df column names: {sample_columns}\n"
            f"target_df column names: {target_columns}"
        )
    if not sample_columns and not target_columns:
        return pd.Series({"mean(asmd)": np.nan})

    sample_mean = descriptive_stats(sample_df, sample_weights, "mean")
    target_mean = descriptive_stats(target_df, target_weights, "mean")

    if std_type == "sample":
        std = descriptive_stats(sample_df, sample_weights, "std")
    elif std_type == "target":
        std = descriptive_stats(target_df, target_weights, "std")
    elif std_type == "pooled":
        target_std = descriptive_stats(target_df, target_weights, "std")
        sample_std = descriptive_stats(sample_df, sample_weights, "std")
        sample_std, target_std = sample_std.align(target_std)
        root_two = np.sqrt(2)
        std = np.hypot(sample_std / root_two, target_std / root_two).where(
            sample_std.notna() & target_std.notna()
        )

    with np.errstate(over="ignore"):
        difference = abs(sample_mean - target_mean)
    std = std.reindex(columns=difference.columns)
    overflow = np.isinf(difference)
    if overflow.to_numpy().any():
        # The standardized difference can be finite even if subtracting two
        # means with opposite signs overflows. Scale both terms by two.
        half_difference = abs(sample_mean / 2 - target_mean / 2)
        rescale = overflow & np.isfinite(half_difference) & np.isfinite(std)
        difference = difference.mask(rescale, half_difference)
        std = std.mask(rescale, std / 2)
    out = (difference / std).mask((difference == 0) & (std == 0), 0.0)

    #  Remove na indicator columns; it's OK to assume that these columns are
    #  indicators because add_na_indicator enforces it
    out = out.loc[:, (c for c in out.columns.values if not c.startswith("_is_na_"))]
    if out.shape[1] == 0:
        return pd.Series({"mean(asmd)": np.nan})

    weights = _weights_per_covars_names(out.columns.values.tolist())[
        ["weight"]
    ].transpose()
    out = pd.concat((out, weights))
    mean = weighted_mean(out.iloc[0], out.loc["weight"])
    out["mean(asmd)"] = mean

    out = out.iloc[0]
    out.name = None

    if aggregate_by_main_covar:
        out = _aggregate_statistic_by_main_covar(out)

    return out


def kld(
    sample_df: pd.DataFrame,
    target_df: pd.DataFrame,
    sample_weights: list[float] | pd.Series | npt.NDArray | None = None,
    target_weights: list[float] | pd.Series | npt.NDArray | None = None,
    aggregate_by_main_covar: bool = False,
) -> pd.Series:
    """
    Calculate the Kullback-Leibler divergence (KLD) between the columns of two DataFrames.

    This function supports both discrete (categorical, binary, boolean) and continuous (numeric) data.

    Numeric columns are compared using weighted kernel density estimates integrated
    via adaptive quadrature. Categorical (including binary/one-hot encoded)
    columns are treated as general discrete distributions based on their weighted
    empirical probability mass functions. Zero-weight observations are omitted
    before determining whether a column is binary. A category with positive sample mass
    and zero target mass is assigned target mass of ``1e-12`` before renormalizing
    the target distribution. Each column's contribution is aggregated
    into ``mean(kld)`` using the same weighting scheme as ASMD.

    The function omits columns that start with the name "_is_na_".

    If column names of sample_df and target_df are different, it will only calculate KLD for
    the overlapping columns (using outer join with 0 fill for missing columns).
    The mean(kld) will be calculated using weighted averaging based on covariate structure.

    Args:
        sample_df (pd.DataFrame): source group of the KLD comparison.
        target_df (pd.DataFrame): target group of the KLD comparison.
            The column names should be the same as the ones from sample_df.
        sample_weights (Union[List, pd.Series, np.ndarray], optional): weights to use.
            The default is None. If no weights are passed (None), it will use an array
            of 1s.
        target_weights (Union[List, pd.Series, np.ndarray], optional): weights to use.
            The default is None. If no weights are passed (None), it will use an array
            of 1s.
        aggregate_by_main_covar (bool):
            If to use :func:`_aggregate_statistic_by_main_covar` to aggregate (average) the KLD based on variable name.
            Default is False.

    Returns:
        pd.Series: a Series indexed on the names of the columns in the input DataFrames.
            The values (of type np.float64) are of the KLD calculation.
            The last element is 'mean(kld)', which is the weighted average of the calculated KLD values.

    Examples:
        .. code-block:: python

            import pandas as pd
            from balance.stats_and_plots import weighted_comparisons_stats

            # Example with categorical data showing clear distributional differences
            sample_df = pd.DataFrame({
                'category': ['A', 'A', 'B', 'C'],
            })
            target_df = pd.DataFrame({
                'category': ['A', 'B', 'B', 'C'],
            })

            # Calculate KLD between the two categorical distributions
            # Sample has: 50% A, 25% B, 25% C
            # Target has: 25% A, 50% B, 25% C
            # KLD = 0.5 * log(2) + 0.25 * log(0.5)
            kld_result = weighted_comparisons_stats.kld(sample_df, target_df)
            print(kld_result.round(6))
            # category     0.173287
            # mean(kld)    0.173287
            # dtype: float64
    """

    if not isinstance(sample_df, pd.DataFrame):
        raise ValueError(f"sample_df must be pd.DataFrame, is {type(sample_df)}")
    if not isinstance(target_df, pd.DataFrame):
        raise ValueError(f"target_df must be pd.DataFrame, is {type(target_df)}")

    if sample_df.columns.values.tolist() != target_df.columns.values.tolist():
        logger.warning(
            "sample_df and target_df must have the same column names.\n"
            f"sample_df column names: {sample_df.columns.values.tolist()}\n"
            f"target_df column names: {target_df.columns.values.tolist()}"
        )

    sample_df, target_df = sample_df.align(
        target_df, join="outer", axis=1, fill_value=0
    )

    sample_weights_arr = (
        np.asarray(sample_weights, dtype=float)
        if sample_weights is not None
        else np.ones(sample_df.shape[0], dtype=float)
    )
    target_weights_arr = (
        np.asarray(target_weights, dtype=float)
        if target_weights is not None
        else np.ones(target_df.shape[0], dtype=float)
    )

    out: dict[str, float] | pd.DataFrame | pd.Series = {}

    for col in sample_df.columns:
        if col.startswith("_is_na_"):
            continue

        sample_series, sample_w = _kld_observed_support(
            sample_df[col], sample_weights_arr, "sample_df column"
        )
        target_series, target_w = _kld_observed_support(
            target_df[col], target_weights_arr, "target_df column"
        )

        is_discrete = _is_discrete_series(sample_series) or _is_discrete_series(
            target_series
        )

        if is_discrete:
            sample_pmf = _weighted_pmf(sample_series, sample_w)
            target_pmf = _weighted_pmf(target_series, target_w)
            pmfs = pd.concat(
                [sample_pmf.rename("sample"), target_pmf.rename("target")], axis=1
            ).fillna(0.0)
            out[col] = _kl_divergence_discrete(
                pmfs["sample"].to_numpy(), pmfs["target"].to_numpy()
            )
        else:
            sample_vals, sample_w = _coerce_to_numeric_and_validate(
                sample_series, sample_w, "Sample numeric column"
            )
            target_vals, target_w = _coerce_to_numeric_and_validate(
                target_series, target_w, "Target numeric column"
            )
            out[col] = _kl_divergence_continuous_quad(
                sample_vals, target_vals, sample_w, target_w
            )

    # pyrefly: ignore [invalid-argument]
    if not out:
        return pd.Series({"mean(kld)": np.nan})
    out = _safe_replace_and_infer(pd.DataFrame([out]))

    weights = (
        _weights_per_covars_names(out.columns.values.tolist())["weight"]
        .to_frame()
        .transpose()
    )
    out = pd.concat((out, weights))
    mean = weighted_mean(out.iloc[0], out.loc["weight"])
    out["mean(kld)"] = mean

    out = out.iloc[0]
    # pyrefly: ignore [missing-attribute]
    out.name = None

    if aggregate_by_main_covar:
        # pyrefly: ignore [bad-argument-type]
        out = _aggregate_statistic_by_main_covar(out)

    # pyrefly: ignore [bad-return]
    return out


# Exact recomputation costs tens of microseconds per observation, so it is
# limited to inputs where it stays fast.
_EXACT_EMD_MAX_OBSERVATIONS = 1_000


def _wasserstein_distance(
    sample: np.ndarray,
    target: np.ndarray,
    sample_weights: np.ndarray,
    target_weights: np.ndarray,
) -> float:
    """Compute the distance without losing small mass or rounding integral support.

    Large integers are shifted together before conversion to floats, and the
    floating-point distance is rescaled by powers of two so it cannot overflow.
    For inputs with at most ``_EXACT_EMD_MAX_OBSERVATIONS`` observations, a
    distance that rounding could erase is recomputed with exact arithmetic.
    """
    distributions = ((sample, sample_weights, 1), (target, target_weights, -1))
    numeric_weights = (
        sample_weights.astype(float, copy=False),
        target_weights.astype(float, copy=False),
    )
    epsilon = float(np.finfo(float).eps)
    bounds: list[Any] = []
    use_exact = False
    for (values, weights, _), weights_float in zip(distributions, numeric_weights):
        extremes = (values.min(), values.max())
        if np.iscomplexobj(extremes) or not np.isfinite(extremes).all():
            raise ValueError("EMD requires finite real-valued numeric observations.")
        bounds.extend(extremes)
        if any(
            isinstance(value, np.floating) and value.dtype.itemsize > 8
            for value in extremes
        ) or any(
            isinstance(weight, (int, np.integer)) and int(weight) >= 2**53
            for weight in weights[weights_float >= 2.0**53]
        ):
            use_exact = True

    # Distinct integers beyond 2**53 can round to the same float. The distance
    # does not change when both distributions shift by the same amount.
    if any(
        isinstance(value, (int, np.integer)) and abs(int(value)) > 2**53
        for value in bounds
    ):
        # int() of a float is exact, so floats also hold this shift exactly.
        shift = int(float(min(bounds)))
        supports = (_subtract_integer(sample, shift), _subtract_integer(target, shift))
        exact_span = _exact_fraction(max(bounds)) - _exact_fraction(min(bounds))
        use_exact = use_exact or exact_span >= 2**53
    else:
        supports = (sample.astype(float, copy=False), target.astype(float, copy=False))
    lowest = float(min(support.min() for support in supports))
    highest = float(max(support.max() for support in supports))
    # Wider-than-float64 values can differ after rounding to equal floats, so
    # they skip this shortcut and reach the exact computation below.
    if (lowest == highest and not use_exact) or (
        np.array_equal(sample, target)
        and np.array_equal(sample_weights, target_weights)
    ):
        return 0.0

    # Powers of two rescale exactly and keep distances and cumulative weights
    # finite; masses that underflow are negligible.
    _, value_exponent = np.frexp(max(abs(lowest), abs(highest)))
    scaled_supports = [np.ldexp(support, -value_exponent) for support in supports]
    scaled_weights = [
        np.ldexp(positive, -np.frexp(positive.max())[1]) for positive in numeric_weights
    ]
    with np.errstate(under="ignore"):
        scaled_distance = float(wasserstein_distance(*scaled_supports, *scaled_weights))
    scaled_span = float(np.ldexp(highest, -value_exponent)) - float(
        np.ldexp(lowest, -value_exponent)
    )
    try:
        distance = math.ldexp(scaled_distance, int(value_exponent))
    except OverflowError:
        distance = math.inf
    # Normalizing and subtracting nearly identical cumulative masses can erase
    # their difference. Recompute distances within the cumulative rounding scale.
    observations = sample.size + target.size
    if (
        not use_exact and scaled_distance > scaled_span * (4 * epsilon * observations)
    ) or observations > _EXACT_EMD_MAX_OBSERVATIONS:
        return distance

    # Integrate the absolute CDF difference across the intervals between
    # observations, keeping both the coordinates and the jumps exact.
    mass: collections.defaultdict[Fraction, Fraction] = collections.defaultdict(
        Fraction
    )
    for values, weights, sign in distributions:
        exact_weights = [
            _exact_fraction(
                weight if isinstance(weight, (int, np.integer)) else float(weight)
            )
            for weight in weights
        ]
        total = sum(exact_weights)
        for value, weight in zip(values, exact_weights):
            mass[_exact_fraction(value)] += sign * weight / total
    points = sorted(mass)
    difference = exact_distance = Fraction(0)
    for lower, upper in zip(points, points[1:]):
        difference += mass[lower]
        exact_distance += abs(difference) * (upper - lower)
    try:
        return float(exact_distance)
    except OverflowError:
        return float("inf")


def _category_weight_totals(
    codes: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Combine the weights of observations that share a category code."""
    present, positions = np.unique(codes, return_inverse=True)
    if weights.dtype.kind == "f":
        totals = np.bincount(positions, weights=weights, minlength=present.size)
    else:
        # Python integers add exactly at any size.
        totals = np.zeros(present.size, dtype=object)
        np.add.at(totals, positions, weights.astype(object))
    return present, totals


def emd(
    sample_df: pd.DataFrame,
    target_df: pd.DataFrame,
    sample_weights: list[float] | list[int] | pd.Series | npt.NDArray | None = None,
    target_weights: list[float] | list[int] | pd.Series | npt.NDArray | None = None,
    aggregate_by_main_covar: bool = False,
) -> pd.Series:
    """Calculate the Earth Mover's Distance (EMD) between columns of two DataFrames.

    Finite real-valued numeric columns use weighted Wasserstein distance. Discrete
    columns are mapped to an ordered set of categories before computing the
    weighted distance. The category order uses only observations with positive
    weights in either DataFrame.

    See: https://en.wikipedia.org/wiki/Earth_mover%27s_distance

    Args:
        sample_df (pd.DataFrame): source group of the EMD comparison.
        target_df (pd.DataFrame): target group of the EMD comparison.
            The column names should be the same as the ones from sample_df.
        sample_weights (Union[List, pd.Series, np.ndarray], optional): weights to use.
            The default is None. If no weights are passed (None), it will use an array of 1s.
        target_weights (Union[List, pd.Series, np.ndarray], optional): weights to use.
            The default is None. If no weights are passed (None), it will use an array of 1s.
        aggregate_by_main_covar (bool): If to use :func:`_aggregate_statistic_by_main_covar`
            to aggregate (average) the EMD based on variable name. Default is False.

    Returns:
        pd.Series: a Series indexed on the names of the columns in the input DataFrames.
            The values (of type np.float64) are EMD values.
            The last element is 'mean(emd)', which is the weighted average of EMD values.

    Examples:
        .. code-block:: python

            import pandas as pd
            from balance.stats_and_plots import weighted_comparisons_stats

            sample_df = pd.DataFrame({"x": [0, 0, 1, 1]})
            target_df = pd.DataFrame({"x": [0, 1, 1, 1]})

            weighted_comparisons_stats.emd(sample_df, target_df)
            # x            0.25
            # mean(emd)    0.25
            # dtype: float64
    """
    if not isinstance(sample_df, pd.DataFrame):
        raise ValueError(f"sample_df must be pd.DataFrame, is {type(sample_df)}")
    if not isinstance(target_df, pd.DataFrame):
        raise ValueError(f"target_df must be pd.DataFrame, is {type(target_df)}")

    if sample_df.columns.values.tolist() != target_df.columns.values.tolist():
        logger.warning(
            "sample_df and target_df must have the same column names.\n"
            f"sample_df column names: {sample_df.columns.values.tolist()}\n"
            f"target_df column names: {target_df.columns.values.tolist()}"
        )

    sample_df, target_df = sample_df.align(
        target_df, join="outer", axis=1, fill_value=0
    )

    sample_weights_arr = (
        np.asarray(
            sample_weights, dtype=object if isinstance(sample_weights, list) else None
        )
        if sample_weights is not None
        else np.ones(sample_df.shape[0], dtype=float)
    )
    target_weights_arr = (
        np.asarray(
            target_weights, dtype=object if isinstance(target_weights, list) else None
        )
        if target_weights is not None
        else np.ones(target_df.shape[0], dtype=float)
    )

    out_dict: dict[str, float] = {}

    for col in sample_df.columns:
        if col.startswith("_is_na_"):
            continue

        sample_series, sample_w = _extract_series_and_weights(
            sample_df[col], sample_weights_arr, "sample_df column"
        )
        target_series, target_w = _extract_series_and_weights(
            target_df[col], target_weights_arr, "target_df column"
        )

        sample_w_float = sample_w.astype(float, copy=False)
        target_w_float = target_w.astype(float, copy=False)
        _validate_distribution_weights(sample_w_float, metric="EMD", sample="sample")
        _validate_distribution_weights(target_w_float, metric="EMD", sample="target")
        sample_positive = sample_w_float > 0
        target_positive = target_w_float > 0
        sample_series = sample_series.iloc[sample_positive]
        target_series = target_series.iloc[target_positive]
        sample_w = sample_w[sample_positive]
        target_w = target_w[target_positive]

        both_numeric = pd.api.types.is_numeric_dtype(
            sample_series
        ) and pd.api.types.is_numeric_dtype(target_series)
        if not both_numeric and (
            _is_discrete_series(sample_series) or _is_discrete_series(target_series)
        ):
            categories = _sorted_unique_categories(
                pd.concat([sample_series, target_series], axis=0)
            )
            if not categories:
                raise ValueError("Discrete columns must contain at least one category.")
            sample_codes = pd.Categorical(
                sample_series, categories=categories, ordered=True
            ).codes
            target_codes = pd.Categorical(
                target_series, categories=categories, ordered=True
            ).codes
            # Each category is one point, so combine its weights first.
            sample_points, sample_totals = _category_weight_totals(
                sample_codes, sample_w
            )
            target_points, target_totals = _category_weight_totals(
                target_codes, target_w
            )
            out_dict[col] = _wasserstein_distance(
                sample_points, target_points, sample_totals, target_totals
            )
        else:
            sample_vals, sample_w_numeric = _coerce_to_numeric_and_validate(
                sample_series, sample_w, "Sample numeric column"
            )
            target_vals, target_w_numeric = _coerce_to_numeric_and_validate(
                target_series, target_w, "Target numeric column"
            )
            out_dict[col] = _wasserstein_distance(
                sample_vals, target_vals, sample_w_numeric, target_w_numeric
            )

    if not out_dict:
        return pd.Series({"mean(emd)": np.nan})
    out: pd.DataFrame | pd.Series = _safe_replace_and_infer(pd.DataFrame([out_dict]))
    weights = (
        _weights_per_covars_names(out.columns.values.tolist())["weight"]
        .to_frame()
        .transpose()
    )
    out = pd.concat((out, weights))
    mean = weighted_mean(out.iloc[0], out.loc["weight"])
    out["mean(emd)"] = mean

    out = out.iloc[0]
    out.name = None

    if aggregate_by_main_covar:
        # pyrefly: ignore [bad-argument-type]
        out = _aggregate_statistic_by_main_covar(out)

    # pyrefly: ignore [bad-return]
    return out


def cvmd(
    sample_df: pd.DataFrame,
    target_df: pd.DataFrame,
    sample_weights: list[float] | pd.Series | npt.NDArray | None = None,
    target_weights: list[float] | pd.Series | npt.NDArray | None = None,
    aggregate_by_main_covar: bool = False,
) -> pd.Series:
    """Calculate the Cramér-von Mises distance between columns of two DataFrames.

    See: https://en.wikipedia.org/wiki/Cram%C3%A9r%E2%80%93von_Mises_criterion

    Args:
        sample_df (pd.DataFrame): source group of the CVMD comparison.
        target_df (pd.DataFrame): target group of the CVMD comparison.
            The column names should be the same as the ones from sample_df.
        sample_weights (Union[List, pd.Series, np.ndarray], optional): weights to use.
            The default is None. If no weights are passed (None), it will use an array of 1s.
        target_weights (Union[List, pd.Series, np.ndarray], optional): weights to use.
            The default is None. If no weights are passed (None), it will use an array of 1s.
        aggregate_by_main_covar (bool): If to use :func:`_aggregate_statistic_by_main_covar`
            to aggregate (average) the CVMD based on variable name. Default is False.

    Returns:
        pd.Series: a Series indexed on the names of the columns in the input DataFrames.
            The values (of type np.float64) are CVMD values.
            The last element is 'mean(cvmd)', which is the weighted average of CVMD values.

    Examples:
        .. code-block:: python

            import pandas as pd
            from balance.stats_and_plots import weighted_comparisons_stats

            sample_df = pd.DataFrame({"cat": ["A", "A", "B"]})
            target_df = pd.DataFrame({"cat": ["A", "A", "B"]})

            weighted_comparisons_stats.cvmd(sample_df, target_df)
            # cat          0.0
            # mean(cvmd)   0.0
            # dtype: float64
    """
    if not isinstance(sample_df, pd.DataFrame):
        raise ValueError(f"sample_df must be pd.DataFrame, is {type(sample_df)}")
    if not isinstance(target_df, pd.DataFrame):
        raise ValueError(f"target_df must be pd.DataFrame, is {type(target_df)}")

    if sample_df.columns.values.tolist() != target_df.columns.values.tolist():
        logger.warning(
            "sample_df and target_df must have the same column names.\n"
            f"sample_df column names: {sample_df.columns.values.tolist()}\n"
            f"target_df column names: {target_df.columns.values.tolist()}"
        )

    sample_df, target_df = sample_df.align(
        target_df, join="outer", axis=1, fill_value=0
    )

    sample_weights_arr = (
        np.asarray(sample_weights, dtype=float)
        if sample_weights is not None
        else np.ones(sample_df.shape[0], dtype=float)
    )
    target_weights_arr = (
        np.asarray(target_weights, dtype=float)
        if target_weights is not None
        else np.ones(target_df.shape[0], dtype=float)
    )

    out_dict: dict[str, float] = {}

    for col in sample_df.columns:
        if col.startswith("_is_na_"):
            continue

        sample_series, sample_w = _extract_series_and_weights(
            sample_df[col], sample_weights_arr, "sample_df column"
        )
        target_series, target_w = _extract_series_and_weights(
            target_df[col], target_weights_arr, "target_df column"
        )

        _validate_distribution_weights(sample_w, metric="CVMD", sample="sample")
        _validate_distribution_weights(target_w, metric="CVMD", sample="target")

        if _is_discrete_series(sample_series) or _is_discrete_series(target_series):
            categories = _sorted_unique_categories(
                pd.concat([sample_series, target_series], axis=0)
            )
            if not categories:
                raise ValueError("Discrete columns must contain at least one category.")
            sample_pmf = _weighted_pmf(sample_series, sample_w)
            target_pmf = _weighted_pmf(target_series, target_w)
            sample_cdf = np.cumsum(
                sample_pmf.reindex(categories, fill_value=0.0).to_numpy()
            )
            target_cdf = np.cumsum(
                target_pmf.reindex(categories, fill_value=0.0).to_numpy()
            )
            combined_pmf = (
                sample_pmf.add(target_pmf, fill_value=0.0).reindex(
                    categories, fill_value=0.0
                )
                / 2
            )
            out_dict[col] = float(
                np.sum((sample_cdf - target_cdf) ** 2 * combined_pmf.to_numpy())
            )
        else:
            sample_vals, sample_w_numeric = _coerce_to_numeric_and_validate(
                sample_series, sample_w, "Sample numeric column"
            )
            target_vals, target_w_numeric = _coerce_to_numeric_and_validate(
                target_series, target_w, "Target numeric column"
            )
            with np.errstate(over="ignore"):
                sample_total = float(sample_w_numeric.sum())
                target_total = float(target_w_numeric.sum())
            for total, label in ((sample_total, "sample"), (target_total, "target")):
                if not np.isfinite(total) or total <= 0:
                    raise ValueError(
                        f"CVMD {label} numeric weights must sum to a positive finite value."
                    )

            sample_sorted, sample_cdf = _weighted_ecdf(sample_vals, sample_w_numeric)
            target_sorted, target_cdf = _weighted_ecdf(target_vals, target_w_numeric)
            combined_values, combined_weights = _combined_weights(
                np.concatenate((sample_vals, target_vals)),
                np.concatenate(
                    (
                        sample_w_numeric / sample_total,
                        target_w_numeric / target_total,
                    )
                ),
            )
            sample_eval = _evaluate_ecdf(sample_sorted, sample_cdf, combined_values)
            target_eval = _evaluate_ecdf(target_sorted, target_cdf, combined_values)
            out_dict[col] = float(
                np.sum((sample_eval - target_eval) ** 2 * combined_weights)
            )

    if not out_dict:
        return pd.Series({"mean(cvmd)": np.nan})
    out: pd.DataFrame | pd.Series = _safe_replace_and_infer(pd.DataFrame([out_dict]))
    weights = (
        _weights_per_covars_names(out.columns.values.tolist())["weight"]
        .to_frame()
        .transpose()
    )
    out = pd.concat((out, weights))
    mean = weighted_mean(out.iloc[0], out.loc["weight"])
    out["mean(cvmd)"] = mean

    out = out.iloc[0]
    out.name = None

    if aggregate_by_main_covar:
        # pyrefly: ignore [bad-argument-type]
        out = _aggregate_statistic_by_main_covar(out)

    # pyrefly: ignore [bad-return]
    return out


def ks(
    sample_df: pd.DataFrame,
    target_df: pd.DataFrame,
    sample_weights: list[float] | pd.Series | npt.NDArray | None = None,
    target_weights: list[float] | pd.Series | npt.NDArray | None = None,
    aggregate_by_main_covar: bool = False,
) -> pd.Series:
    """Calculate the Kolmogorov-Smirnov statistic between columns of two DataFrames.

    For each column, weights on observed values must be finite and non-negative
    and sum to a positive finite value in each DataFrame.

    See: https://en.wikipedia.org/wiki/Kolmogorov%E2%80%93Smirnov_test

    Args:
        sample_df (pd.DataFrame): source group of the KS comparison.
        target_df (pd.DataFrame): target group of the KS comparison.
            The column names should be the same as the ones from sample_df.
        sample_weights (Union[List, pd.Series, np.ndarray], optional): weights to use.
            The default is None. If no weights are passed (None), it will use an array of 1s.
        target_weights (Union[List, pd.Series, np.ndarray], optional): weights to use.
            The default is None. If no weights are passed (None), it will use an array of 1s.
        aggregate_by_main_covar (bool): If to use :func:`_aggregate_statistic_by_main_covar`
            to aggregate (average) the KS based on variable name. Default is False.

    Returns:
        pd.Series: a Series indexed on the names of the columns in the input DataFrames.
            The values (of type np.float64) are KS values.
            The last element is 'mean(ks)', which is the weighted average of KS values.

    Examples:
        .. code-block:: python

            import pandas as pd
            from balance.stats_and_plots import weighted_comparisons_stats

            sample_df = pd.DataFrame({"x": [0.0, 0.0, 1.0, 1.0]})
            target_df = pd.DataFrame({"x": [0.0, 1.0, 1.0, 1.0]})

            weighted_comparisons_stats.ks(sample_df, target_df)
            # x          0.25
            # mean(ks)   0.25
            # dtype: float64
    """
    if not isinstance(sample_df, pd.DataFrame):
        raise ValueError(f"sample_df must be pd.DataFrame, is {type(sample_df)}")
    if not isinstance(target_df, pd.DataFrame):
        raise ValueError(f"target_df must be pd.DataFrame, is {type(target_df)}")

    if sample_df.columns.values.tolist() != target_df.columns.values.tolist():
        logger.warning(
            "sample_df and target_df must have the same column names.\n"
            f"sample_df column names: {sample_df.columns.values.tolist()}\n"
            f"target_df column names: {target_df.columns.values.tolist()}"
        )

    sample_df, target_df = sample_df.align(
        target_df, join="outer", axis=1, fill_value=0
    )

    sample_weights_arr = (
        np.asarray(sample_weights, dtype=float)
        if sample_weights is not None
        else np.ones(sample_df.shape[0], dtype=float)
    )
    target_weights_arr = (
        np.asarray(target_weights, dtype=float)
        if target_weights is not None
        else np.ones(target_df.shape[0], dtype=float)
    )

    out_dict: dict[str, float] = {}

    for col in sample_df.columns:
        if col.startswith("_is_na_"):
            continue

        sample_series, sample_w = _extract_series_and_weights(
            sample_df[col], sample_weights_arr, "sample_df column"
        )
        target_series, target_w = _extract_series_and_weights(
            target_df[col], target_weights_arr, "target_df column"
        )

        _validate_distribution_weights(sample_w, metric="KS", sample="sample")
        _validate_distribution_weights(target_w, metric="KS", sample="target")

        if _is_discrete_series(sample_series) or _is_discrete_series(target_series):
            categories = _sorted_unique_categories(
                pd.concat([sample_series, target_series], axis=0)
            )
            if not categories:
                raise ValueError("Discrete columns must contain at least one category.")
            sample_pmf = _weighted_pmf(sample_series, sample_w)
            target_pmf = _weighted_pmf(target_series, target_w)
            sample_cdf = np.cumsum(
                sample_pmf.reindex(categories, fill_value=0.0).to_numpy()
            )
            target_cdf = np.cumsum(
                target_pmf.reindex(categories, fill_value=0.0).to_numpy()
            )
            out_dict[col] = float(np.max(np.abs(sample_cdf - target_cdf)))
        else:
            sample_vals, sample_w_numeric = _coerce_to_numeric_and_validate(
                sample_series, sample_w, "Sample numeric column"
            )
            target_vals, target_w_numeric = _coerce_to_numeric_and_validate(
                target_series, target_w, "Target numeric column"
            )

            sample_sorted, sample_cdf = _weighted_ecdf(sample_vals, sample_w_numeric)
            target_sorted, target_cdf = _weighted_ecdf(target_vals, target_w_numeric)
            combined_values = np.unique(np.concatenate((sample_vals, target_vals)))
            sample_eval = _evaluate_ecdf(sample_sorted, sample_cdf, combined_values)
            target_eval = _evaluate_ecdf(target_sorted, target_cdf, combined_values)
            out_dict[col] = float(np.max(np.abs(sample_eval - target_eval)))

    if not out_dict:
        return pd.Series({"mean(ks)": np.nan})
    out: pd.DataFrame | pd.Series = _safe_replace_and_infer(pd.DataFrame([out_dict]))
    weights = (
        _weights_per_covars_names(out.columns.values.tolist())["weight"]
        .to_frame()
        .transpose()
    )
    out = pd.concat((out, weights))
    mean = weighted_mean(out.iloc[0], out.loc["weight"])
    out["mean(ks)"] = mean

    out = out.iloc[0]
    out.name = None

    if aggregate_by_main_covar:
        # pyrefly: ignore [bad-argument-type]
        out = _aggregate_statistic_by_main_covar(out)

    # pyrefly: ignore [bad-return]
    return out


def _aggregate_statistic_by_main_covar(statistic_series: pd.Series) -> pd.Series:
    """
    This function helps to aggregate statistics (e.g., ASMD, KLD), which are broken down per level for a category variable,
    into one value per covariate.
    This is useful since it allows us to get high level view of features such as country, locale, etc.
    It also allows us to filter out variables (such as is_today) before the overall averaging of the ASMD.

    Args:
        statistic_series (pd.Series): a value for each covariate. Covariate name are in the index, the values are the asmd values.

    Returns:
        pd.Series: If statistic_series had several items broken by one-hot encoding,
            then they would be averaged (with equal weight to each).

    Examples:
        .. code-block:: python

            from balance.stats_and_plots.weighted_comparisons_stats import _aggregate_statistic_by_main_covar

            statistic_series = pd.Series(
            {
                'age': 0.5,
                'education[T.high_school]': 1,
                'education[T.bachelor]': 2,
                'education[T.masters]': 3,
                'education[T.phd]': 4,
            })

            _aggregate_statistic_by_main_covar(statistic_series).to_dict()

            # output:
            # {'age': 0.5, 'education': 2.5}
    """
    weights = _weights_per_covars_names(statistic_series.index.values.tolist())

    # turn things into DataFrame to make it easy to aggregate.
    out = pd.concat((statistic_series, weights), axis=1)

    # Define the apply function for calculating weighted means
    def calculate_weighted_mean(group_data: pd.DataFrame) -> float:
        values = group_data.iloc[:, 0]  # First column contains the ASMD values
        weights = group_data["weight"]
        return ((values * weights) / weights.sum()).sum()

    # Use _safe_groupby_apply to handle pandas compatibility
    out = _safe_groupby_apply(out, "main_covar_names", calculate_weighted_mean)
    out.name = None
    out.index.name = None

    return out


# TODO: (p2) sample_before and sample_after are redundant, the moment weights of
#           before and after are supplied directly.
#           In the future, we can either omit sample_after, or change the names to
#           reflect a support a comparison of two panels to some target populations.
def asmd_improvement(
    sample_before: pd.DataFrame,
    sample_after: pd.DataFrame,
    target: pd.DataFrame,
    sample_before_weights: list[float] | pd.Series | npt.NDArray | None = None,
    sample_after_weights: list[float] | pd.Series | npt.NDArray | None = None,
    target_weights: list[float] | pd.Series | npt.NDArray | None = None,
) -> np.float64:
    """Calculates the improvement in mean(asmd) from before to after applying some weight adjustment.

    Args:
        sample_before (pd.DataFrame): DataFrame of the sample before adjustments.
        sample_after (pd.DataFrame): DataFrame of the sample after adjustments
            (should be identical to sample_before. But could be used to compare two populations).
        target (pd.DataFrame): DataFrame of the target population.
        sample_before_weights (Union[ List, pd.Series, np.ndarray, ], optional): Weights before adjustments (i.e.: design weights). Defaults to None.
        sample_after_weights (Union[ List, pd.Series, np.ndarray, ], optional): Weights after some adjustment. Defaults to None.
        target_weights (Union[ List, pd.Series, np.ndarray, ], optional): Design weights of the target population. Defaults to None.

    Returns:
        np.float64: The improvement is taking the (before_mean_asmd-after_mean_asmd)/before_mean_asmd.
        The asmd is calculated using :func:`asmd`.
        Returns 0.0 when asmd_mean_before is zero or very close to zero (< 1e-10).
        Returns NaN when asmd_mean_before is infinite, because relative
        improvement is undefined.

    Examples:
        .. code-block:: python

            import pandas as pd
            from balance.stats_and_plots.weighted_comparisons_stats import asmd_improvement
            sample = pd.DataFrame({"x": [0, 1]})
            target = pd.DataFrame({"x": [0, 1]})
            float(asmd_improvement(sample, sample, target))
            # 0.0
    """
    asmd_mean_before = asmd(
        sample_before, target, sample_before_weights, target_weights
    ).loc["mean(asmd)"]
    asmd_mean_after = asmd(
        sample_after, target, sample_after_weights, target_weights
    ).loc["mean(asmd)"]

    # Avoid division by zero when asmd_mean_before is zero or very close to zero
    if np.abs(asmd_mean_before) < 1e-10:
        return np.float64(0.0)
    if np.isinf(asmd_mean_before):
        return np.float64(np.nan)

    return (asmd_mean_before - asmd_mean_after) / asmd_mean_before


def outcome_variance_ratio(
    df_numerator: pd.DataFrame,
    df_denominator: pd.DataFrame,
    w_numerator: list[float] | pd.Series | npt.NDArray | None = None,
    w_denominator: list[float] | pd.Series | npt.NDArray | None = None,
) -> pd.Series:
    """Calculate ratio of weighted variances of two DataFrames

    Directly calculating the empirical ratio of variance of the outcomes before and after weighting.
    Notice that this is different than design effect.
    The Deff estimates the ratio of variances of the weighted means, while this function calculates the ratio
    of empirical weighted variance of the data.

    Args:
        df_numerator (pd.DataFrame): df_numerator
        df_denominator (pd.DataFrame): df_denominator
        w_numerator (Union[ List, pd.Series, np.ndarray, None, ], optional): w_numerator. Defaults to None.
        w_denominator (Union[ List, pd.Series, np.ndarray, None, ], optional): w_denominator. Defaults to None.

    Returns:
        pd.Series: (np.float64) A series of calculated ratio of variances for each outcome.

    Examples:
        .. code-block:: python

            import pandas as pd
            from balance.stats_and_plots.weighted_comparisons_stats import outcome_variance_ratio
            df = pd.DataFrame({"y": [1.0, 2.0, 3.0]})
            outcome_variance_ratio(df, df).iloc[0]
            # 1.0
    """
    numerator_w_var = weighted_var(df_numerator, w_numerator)
    denominator_w_var = weighted_var(df_denominator, w_denominator)
    return numerator_w_var / denominator_w_var
