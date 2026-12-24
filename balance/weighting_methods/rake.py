# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.


from __future__ import annotations

import collections.abc
import logging
import math
import numbers
import pickle
from fractions import Fraction
from functools import reduce
from typing import (
    Any,
    Callable,
    cast,
    Dict,
    Hashable,
    List,
    Mapping,
    NamedTuple,
    Tuple,
    Union,
)

import numpy as np
import pandas as pd
from balance import adjustment as balance_adjustment, util as balance_util
from balance.util import _safe_fillna_and_infer
from balance.utils.data_transformation import _restore_weights_at_retained_rows

logger: logging.Logger = logging.getLogger(__package__)


def _run_ipf_numpy(
    original: np.ndarray,
    target_margins: List[np.ndarray],
    convergence_rate: float,
    max_iteration: int,
    rate_tolerance: float,
) -> Tuple[np.ndarray, int, pd.DataFrame]:
    """Run iterative proportional fitting on a NumPy array.

    This reimplements the minimal subset of the :mod:`ipfn` package that is
    required for balance's usage.  The original implementation spends most of
    its time looping in pure Python over every slice of the contingency table,
    which is prohibitively slow for the high-cardinality problems we test
    against.  The logic here mirrors the algorithm used by ``ipfn.ipfn`` but
    applies the adjustments in a vectorised manner, yielding identical
    numerical results with a fraction of the runtime.

    The caller is expected to pass ``target_margins`` that correspond to
    single-axis marginals (which is how :func:`rake` constructs the inputs).
    """

    if original.ndim == 0:
        raise ValueError("`original` must have at least one dimension")

    table = np.asarray(original, dtype=np.float64)
    margins = [np.asarray(margin, dtype=np.float64) for margin in target_margins]

    # Pre-compute shapes and axes that are repeatedly required during the
    # iterative updates.  Each entry in ``axis_shapes`` represents how a
    # one-dimensional scaling factor should be reshaped in order to broadcast
    # along the appropriate axis of ``table``.
    axis_shapes: List[Tuple[int, ...]] = []
    sum_axes: List[Tuple[int, ...]] = []
    for axis in range(table.ndim):
        shape = [1] * table.ndim
        shape[axis] = table.shape[axis]
        axis_shapes.append(tuple(shape))
        sum_axes.append(tuple(i for i in range(table.ndim) if i != axis))

    conv = np.inf
    old_conv = -np.inf
    conv_history: List[float] = []
    iteration = 0
    smallest_normal = np.finfo(np.float64).tiny

    while (
        iteration <= max_iteration
        and conv > convergence_rate
        and abs(conv - old_conv) > rate_tolerance
    ):
        old_conv = conv

        # Sequentially update the table for each marginal.  Because the
        # marginals correspond to single axes we can compute all scaling
        # factors at once, avoiding the expensive Python loops present in the
        # reference implementation.
        for axis, margin in enumerate(margins):
            current = table.sum(axis=sum_axes[axis])
            factors = np.ones_like(margin, dtype=np.float64)
            with np.errstate(over="ignore", under="ignore"):
                np.divide(margin, current, out=factors, where=current != 0)
            unstable = (margin != 0) & (
                (np.abs(factors) < smallest_normal) | np.isinf(factors)
            )
            if unstable.any():
                # The factor can be out of range even when each new cell is
                # representable. Combine exponents only for affected levels.
                levels = np.moveaxis(table, axis, 0)
                cells = levels[unstable]
                shape = (-1,) + (1,) * (table.ndim - 1)
                levels[unstable] = balance_adjustment._apply_weight_ratios(
                    cells,
                    np.broadcast_to(margin[unstable].reshape(shape), cells.shape),
                    np.broadcast_to(current[unstable].reshape(shape), cells.shape),
                )
                factors[unstable] = 1.0
            table *= factors.reshape(axis_shapes[axis])

        # Measure convergence using the same criterion as ``ipfn.ipfn``.  The
        # implementation there keeps the maximum absolute proportional
        # difference while naturally ignoring NaNs (which arise for 0/0).  We
        # match that behaviour by treating NaNs as zero deviation.
        conv = 0.0
        for axis, margin in enumerate(margins):
            current = table.sum(axis=sum_axes[axis])
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                diff = np.abs(np.divide(current, margin) - 1.0)
            current_conv = float(np.max(diff[~np.isnan(diff)], initial=0.0))
            if current_conv > conv:
                conv = current_conv

        conv_history.append(conv)
        iteration += 1

    converged = int(conv <= convergence_rate)
    iterations_df = pd.DataFrame(
        {"iteration": range(len(conv_history)), "conv": conv_history}
    ).set_index("iteration")

    return table, converged, iterations_df


def _rake_level_label(value: Any) -> str:
    """Return the string label rake uses for one covariate level."""
    if pd.api.types.is_scalar(value) and pd.isna(value):
        return "__NaN__"
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value)


def _rake_level_labels(series: pd.Series) -> pd.Series:
    """Stringify rake covariate levels so equal numbers share one label.

    Integral floats are written without a trailing ``.0`` so that, for
    example, an integer sample column and a target column that became float
    because it holds missing values both label the level ``1`` as ``"1"``.
    Missing scalars (``NaN``, ``None``, ``pd.NA``) all get the ``"__NaN__"``
    label used by ``na_action="add_indicator"``, and pandas extension dtypes
    (nullable integers/floats/booleans, categoricals, strings) are labelled
    value by value like their NumPy counterparts.

    Examples:
        >>> _rake_level_labels(pd.Series([1.0, 2.5, "__NaN__"])).tolist()
        ['1', '2.5', '__NaN__']
        >>> _rake_level_labels(pd.Series([1, pd.NA], dtype="Int64")).tolist()
        ['1', '__NaN__']
    """
    if (
        pd.api.types.is_float_dtype(series.dtype)
        or series.dtype == object
        or isinstance(series.dtype, pd.api.extensions.ExtensionDtype)
    ):
        return series.astype(object).map(_rake_level_label).astype(str)
    return series.astype(str)


def _rake_escaped_level_labels(series: pd.Series) -> pd.Series:
    """Label rake levels, keeping literal and imputed missing levels distinct.

    Examples:
        >>> _rake_escaped_level_labels(pd.Series(["__NaN__", None, "a"])).tolist()
        ['__balance_cell_literal____NaN__', '__NaN__', 'a']
    """
    labels = _rake_level_labels(series)
    observed = series.notna().to_numpy(dtype=bool)
    # Only the few distinct labels that collide with the reserved label need
    # escaping, so check unique labels instead of calling Python per row.
    reserved = [
        label
        for label in labels[observed].unique()
        if balance_adjustment._escape_cell_literal(label) != label
    ]
    if reserved:
        literal = observed & labels.isin(reserved).to_numpy(dtype=bool)
        labels = labels.mask(literal, balance_adjustment._CELL_LITERAL_PREFIX + labels)
    return labels.where(observed, balance_adjustment._CELL_MISSING_LABEL)


# Inner category-label keys below are typed ``Any`` rather than ``Hashable``:
# ``Mapping``'s key type is invariant, so ``Mapping[Hashable, float]`` rejects the
# ordinary ``dict[str, float]`` / ``dict[int, float]`` arguments callers pass.
def _validate_dicts_of_proportions(
    dict_of_dicts: Mapping[str, Mapping[Any, float]],
    value_label: str = "proportion",
) -> Dict[str, float]:
    """Validate nested marginal distributions and return per-variable totals.

    Args:
        dict_of_dicts: Nested mapping whose outer keys are variable names and
            whose inner dictionaries map category labels to non-negative, finite
            real-valued amounts. Values may be proportions or totals depending
            on the caller.
        value_label: Human-readable name for values in error messages. Use this
            to distinguish generic proportions from target marginal totals.

    Returns:
        A dictionary mapping each variable name to the sum of its inner values,
        coerced to ``float``.

    Raises:
        ValueError: If the input is not a non-empty mapping of non-empty
            mappings, if variable names are not strings, or if any value is
            boolean, non-real, NaN, infinite, or negative.

    Examples:
        >>> _validate_dicts_of_proportions({"gender": {"F": 60, "M": 40}})
        {'gender': 100.0}
    """
    if not isinstance(dict_of_dicts, collections.abc.Mapping):
        raise ValueError(
            "dict_of_dicts must be a dictionary of dictionaries; "
            f"got {type(dict_of_dicts).__name__}."
        )
    if not dict_of_dicts:
        raise ValueError("dict_of_dicts must be non-empty; got an empty dictionary.")

    totals: Dict[str, float] = {}
    for var_name, inner_dict in dict_of_dicts.items():
        if not isinstance(var_name, str):
            raise ValueError(
                "Marginal distribution variable names must be strings; "
                f"got {type(var_name).__name__}."
            )
        if not isinstance(inner_dict, collections.abc.Mapping) or not inner_dict:
            raise ValueError(
                f"Variable '{var_name}' must map to a non-empty dictionary of "
                f"category {value_label}s."
            )

        total = 0.0
        for cat_name, v in inner_dict.items():
            if isinstance(v, bool) or not isinstance(v, numbers.Real):
                raise ValueError(
                    f"Variable '{var_name}', category '{cat_name}': {value_label} must be "
                    f"a real number (not bool), got {type(v).__name__}."
                )
            try:
                fv = float(v)
            except (TypeError, OverflowError) as exc:
                raise ValueError(
                    f"Variable '{var_name}', category '{cat_name}': {value_label} must be "
                    f"convertible to float, got {v!r}."
                ) from exc
            if math.isnan(fv) or math.isinf(fv):
                raise ValueError(
                    f"Variable '{var_name}', category '{cat_name}': {value_label} must be "
                    f"finite, got {v}."
                )
            if fv < 0:
                raise ValueError(
                    f"Variable '{var_name}', category '{cat_name}': {value_label} must be "
                    f"non-negative, got {v}."
                )
            total += fv
        totals[var_name] = total

    return totals


def _stable_value_key(value: Any) -> str:
    """Return a stable, comparable string key for a value.

    Missing values (``NaN``/``None``/``NaT``) map to the ``"__NaN__"`` sentinel;
    every other value maps to its ``repr``. This yields keys that compare
    reliably across containers even when the raw values do not (for example,
    ``NaN`` never equals itself).
    """
    if pd.isna(value):
        return "__NaN__"
    return repr(value)


def _target_frame_and_weights_from_margins(
    target_margins: Mapping[str, Mapping[Any, float]],
    max_length: int,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Convert known target marginal totals into rake's row-level target inputs.

    Args:
        target_margins: Nested mapping of target marginal totals. Outer keys
            are variable names, inner keys are category labels, and inner values
            are non-negative target weights. All variables must sum to the same
            positive total.
        max_length: Maximum number of synthetic target rows, including
            zero-weight rows representing explicit zero-total categories.
            Larger values preserve small positive categories more faithfully.

    Returns:
        A tuple ``(target_df, target_weights)`` suitable for passing through the
        existing row-level rake implementation. The returned weights sum to the
        common target-marginal total supplied in ``target_margins``.

    Raises:
        ValueError: If validation fails, marginal totals are not positive and
            equal, ``max_length`` is invalid, or realization would drop a
            positive target category.

    Examples:
        >>> target_df, target_weights = _target_frame_and_weights_from_margins(
        ...     {"gender": {"F": 60, "M": 40}, "region": {"N": 50, "S": 50}},
        ...     max_length=100,
        ... )
        >>> float(target_weights.sum())
        100.0
    """
    margin_totals = _validate_dicts_of_proportions(
        target_margins, value_label="marginal total"
    )
    totals = list(margin_totals.values())
    if any(not math.isfinite(total) or total <= 0 for total in totals):
        raise ValueError(
            "target_margins must contain positive marginal totals that are finite."
        )
    if not np.allclose(totals, totals[0], atol=0.0):
        raise ValueError(
            "All target_margins variables must have the same total weight."
        )

    zero_categories = {
        variable: [category for category, total in categories.items() if total == 0]
        for variable, categories in target_margins.items()
    }
    zero_rows = max(map(len, zero_categories.values()))
    max_positive_rows = max_length - zero_rows
    if max_positive_rows < 1:
        raise ValueError(
            "target_margins_max_length must leave at least one row for positive "
            "target weight after retaining explicit zero-total categories."
        )

    positive_categories_by_row = _realize_dicts_of_proportions(
        target_margins, max_length=max_positive_rows, _skip_validation=True
    )
    target_categories = {}
    for variable, categories in target_margins.items():
        positive = positive_categories_by_row[variable]
        positive_categories = {
            _stable_value_key(category)
            for category, total in categories.items()
            if float(total) > 0
        }
        realized_categories = {_stable_value_key(category) for category in positive}
        missing_categories = positive_categories - realized_categories
        if missing_categories:
            raise ValueError(
                "target_margins realization dropped positive categories for "
                f"variable '{variable}': {missing_categories}. Increase "
                "target_margins_max_length to preserve small positive categories."
            )
        # Zero-weight rows retain explicit levels without changing marginal mass.
        zero = zero_categories[variable]
        target_categories[variable] = (
            positive + zero + [positive[0]] * (zero_rows - len(zero))
        )

    positive_rows = len(next(iter(positive_categories_by_row.values())))
    target_df = pd.DataFrame(target_categories)
    target_weights = pd.Series(
        [totals[0] / positive_rows] * positive_rows + [0.0] * zero_rows,
        index=target_df.index,
    )
    return target_df, target_weights


def _resolve_target_inputs(
    target_df: pd.DataFrame | None,
    target_weights: pd.Series | None,
    target_margins: Mapping[str, Mapping[Any, float]] | None,
    target_margins_max_length: int,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Resolve and validate target inputs for rake.

    Handles the mutual exclusivity of target_df/target_weights vs
    target_margins, validates target_margins_max_length, and realizes
    margins into a synthetic target frame when needed.

    Returns:
        A validated ``(target_df, target_weights)`` pair ready for use.

    Raises:
        ValueError: If inputs are inconsistent or invalid.
    """
    if target_margins is not None:
        if target_df is not None or target_weights is not None:
            raise ValueError(
                "Pass either target_margins or target_df/target_weights, not both."
            )
        if (
            isinstance(target_margins_max_length, bool)
            or not isinstance(target_margins_max_length, int)
            or target_margins_max_length < 1
        ):
            raise ValueError(
                "target_margins_max_length must be a positive integer, "
                f"got {target_margins_max_length!r}."
            )
        target_df, target_weights = _target_frame_and_weights_from_margins(
            target_margins, target_margins_max_length
        )
    if target_df is None and target_weights is None:
        raise ValueError(
            "Either target_df and target_weights, or target_margins, must be provided."
        )
    if target_df is None or target_weights is None:
        raise ValueError("target_df and target_weights must be provided together.")
    return target_df, target_weights


def rake(
    sample_df: pd.DataFrame,
    sample_weights: pd.Series,
    target_df: pd.DataFrame | None,
    target_weights: pd.Series | None,
    variables: Union[List[str], None] = None,
    transformations: Union[Dict[str, Callable[..., Any]], str, None] = "default",
    na_action: str = "add_indicator",
    max_iteration: int = 1000,
    convergence_rate: float = 0.0005,
    rate_tolerance: float = 1e-8,
    weight_trimming_mean_ratio: Union[float, int, None] = None,
    weight_trimming_percentile: float | tuple[float, float] | None = None,
    keep_sum_of_weights: bool = True,
    *args: Any,
    store_fit_metadata: bool = False,
    target_margins: Mapping[str, Mapping[Any, float]] | None = None,
    target_margins_max_length: int = 10000,
    **kwargs: Any,
) -> Dict[str, Any]:
    """
    Perform raking (using the iterative proportional fitting algorithm).
    See: https://en.wikipedia.org/wiki/Iterative_proportional_fitting

    Returns weights normalised to sum of target weights

    Args:
        sample_df (pd.DataFrame): DataFrame representing the sample.
        sample_weights (pd.Series): Design weights for the sample.
        target_df (pd.DataFrame or None): DataFrame representing the target.
            Required with ``target_weights`` unless ``target_margins`` is provided.
        target_weights (pd.Series or None): Design weights for the target.
            Required with ``target_df`` unless ``target_margins`` is provided.
        target_margins (mapping, optional): Known target marginal totals by variable
            and category. Each inner mapping assigns non-negative weights to
            categories, and each variable must sum to the same positive total.
            Pass ``target_df=None`` and ``target_weights=None`` to realize these
            margins into a synthetic target frame. Keyword-only.
        target_margins_max_length (int, optional): Maximum number of synthetic
            target rows, including zero-weight rows for explicit zero-total
            categories. Keyword-only.
        variables (list of str or None): Model variables. The default uses all
            variables common to the sample and target.
        transformations (dict, str, or None): Transformations applied before
            fitting. Defaults to ``"default"``. See
            :func:`balance.adjustment.apply_transformations`.
        na_action (str): Missing-value handling after transformation.
            The default ``"add_indicator"`` groups missing values using the
            ``"__NaN__"`` label. Use ``"drop"`` to omit rows with any missing
            weighting variable from the sample and target.
        max_iteration (int): Maximum number of iterative proportional fitting steps.
        convergence_rate (float): Maximum proportional marginal deviation
            that qualifies as convergence.
        rate_tolerance (float): Stop when the change in convergence rate falls
            within this tolerance. If the final rate exceeds
            ``convergence_rate``, ``converged`` is 0 and a warning is logged.
        weight_trimming_mean_ratio (float or int, optional): Upper bound as a
            multiple of the mean weight. See :func:`balance.adjustment.trim_weights`.
        weight_trimming_percentile (float or tuple, optional): Percentile
            limits for winsorization. See :func:`balance.adjustment.trim_weights`.
        keep_sum_of_weights (bool, optional): Preserve total weight during
            trimming before rescaling to the target total. Defaults to True.
        store_fit_metadata (bool, optional): Persist fit-time artifacts for
            :meth:`balance.balance_frame.BalanceFrame.predict_weights`.
            Keyword-only. Defaults to False.

    Returns:
        dict: The ``weight`` entry contains the sample weights. The ``model``
            entry contains an ``iterations`` DataFrame with iteration numbers
            and convergence rates, plus a ``converged`` flag of 0 for failure
            or 1 for success. With ``store_fit_metadata=True``, ``model`` also
            contains the artifacts needed to reconstruct the weights.

    Notes:
        When exactly one adjustment variable is selected (either explicitly via
        ``variables=[...]`` or implicitly because only one common variable exists),
        this function delegates to :func:`balance.weighting_methods.poststratify.poststratify`.
        In that fallback path, the returned model metadata records
        ``method='poststratify'`` and the returned weight series is renamed to
        ``rake_weight`` for API consistency. Because
        ``BalanceFrame.predict_weights(data=...)`` dispatches by
        ``model['method']``, delegated fits follow poststratify's transfer-scoring
        capabilities/limitations rather than rake's.

        ``BalanceFrame.predict_weights()`` for rake reuses the fitted cell-ratio
        surface from this function (effectively ``m_fit / m_sample`` per joint
        cell) and applies it to design weights in the scoring sample. This is
        exact in-place replay (same sample rows as fit), but for ``data=...`` it is
        a transfer operation whose validity depends on the new sample having a
        similar joint distribution over rake variables as the training sample.
        If the joint distribution diverges, transferred rake weights can fail to
        recover target marginals even though the same fitted model artifacts are
        used. In that case, re-fit rake on the new sample against the same target.
        For this reason, balance emits an unconditional warning on transferred
        scoring (``predict_weights(data=...)``) when the fit is otherwise
        replayable, and raises for known unreplayable cases — currently
        ``transformations='default'`` and explicit dicts containing the known
        data-dependent helpers (``quantize``, ``fct_lump``).

    Examples:
        .. code-block:: python

            import pandas as pd
            from balance.weighting_methods.rake import rake
            sample_df = pd.DataFrame({"x": ["a", "b"]})
            target_df = pd.DataFrame({"x": ["a", "b"]})
            sample_weights = pd.Series([1.0, 1.0])
            target_weights = pd.Series([1.0, 1.0])
            result = rake(sample_df, sample_weights, target_df, target_weights, variables=["x"])
            result["weight"].tolist()
            # [1.0, 1.0]

            # The same API can fit from known marginal target totals without a
            # row-level target frame. All variables in target_margins must sum to
            # the same total target weight.
            sample_df = pd.DataFrame(
                {
                    "gender": ["Female", "Male", "Male", "Female"],
                    "age_group": ["18-24", "18-24", "25-34", "45+"],
                }
            )
            sample_weights = pd.Series([1.0, 1.0, 1.0, 1.0])
            result = rake(
                sample_df,
                sample_weights,
                target_df=None,
                target_weights=None,
                target_margins={
                    "gender": {"Female": 60.0, "Male": 40.0},
                    "age_group": {"18-24": 50.0, "25-34": 25.0, "45+": 25.0},
                },
            )
            round(float(result["weight"].sum()), 6)
            # 100.0
    """
    balance_util._check_weighting_methods_input(sample_df, sample_weights, "sample")
    target_df, target_weights = _resolve_target_inputs(
        target_df, target_weights, target_margins, target_margins_max_length
    )
    balance_util._check_weighting_methods_input(target_df, target_weights, "target")
    target_df = balance_util._assert_type(target_df, pd.DataFrame)
    target_weights = balance_util._assert_type(target_weights, pd.Series)
    if "weight" in sample_df.columns.values:
        raise ValueError("weight shouldn't be a name for covariate in the sample data")
    if "weight" in target_df.columns.values:
        raise ValueError("weight shouldn't be a name for covariate in the target data")
    if not isinstance(store_fit_metadata, bool):
        raise TypeError("`store_fit_metadata` must be a bool.")
    variables = balance_util.choose_variables(sample_df, target_df, variables=variables)

    logger.debug(f"Join variables for sample and target: {variables}")

    sample_df = sample_df.loc[:, variables]
    target_df = target_df.loc[:, variables]

    if len(variables) == 0:
        raise ValueError(
            "No shared weighting variables were found between sample and target. "
            "Pass `variables=[...]` with at least one common column present in both."
        )

    # Keep single-variable fallback behavior aligned with poststratify:
    # when variables are explicitly provided, out-of-scope transformation
    # entries are ignored.
    single_variable_transformations = transformations
    if len(variables) == 1 and isinstance(transformations, dict):
        single_variable_transformations = {
            key: value for key, value in transformations.items() if key in variables
        }
        if len(single_variable_transformations) == 0:
            single_variable_transformations = None

    transformations_for_pickle = single_variable_transformations
    if len(variables) > 1:
        if transformations == "default":
            transformations_for_pickle = balance_adjustment.default_transformations(
                # pyrefly: ignore [bad-argument-type]
                (sample_df, target_df)
            )
        else:
            transformations_for_pickle = transformations

    if store_fit_metadata:
        # Fail fast: persisting non-pickleable callables (e.g. lambdas,
        # closures) would break `pickle.dumps(adjusted_bf)` workflows
        # downstream. Check here, before long-running fit work. Matches the
        # poststratify pattern.
        try:
            # @lint-ignore PYTHONPICKLEISBAD - serializability check only; no untrusted deserialization
            pickle.dumps(transformations_for_pickle)
        except Exception as exc:
            raise ValueError(
                "`transformations` must be pickleable when "
                "store_fit_metadata=True. Pass store_fit_metadata=False to "
                "disable fit-artifact persistence for this run."
            ) from exc

    if len(variables) == 1:
        logger.warning(
            "rake() received a single adjustment variable (%s); "
            "delegating to poststratify(). Returned model metadata will "
            "record method='poststratify'.",
            variables[0],
        )
        from balance.weighting_methods.poststratify import poststratify

        poststratified = poststratify(
            sample_df=sample_df,
            sample_weights=sample_weights,
            # pyrefly: ignore [bad-argument-type]
            target_df=target_df,
            target_weights=target_weights,
            variables=variables,
            transformations=single_variable_transformations,
            na_action=na_action,
            weight_trimming_mean_ratio=weight_trimming_mean_ratio,
            weight_trimming_percentile=weight_trimming_percentile,
            keep_sum_of_weights=keep_sum_of_weights,
            store_fit_metadata=store_fit_metadata,
        )
        poststratified["weight"] = poststratified["weight"].rename("rake_weight")
        return poststratified

    if store_fit_metadata and transformations == "default":
        balance_adjustment._warn_default_transformations_not_transferable("rake")

    transformations_to_apply = transformations
    if transformations == "default":
        if store_fit_metadata:
            transformations_to_apply = transformations_for_pickle
        else:
            transformations_to_apply = balance_adjustment.default_transformations(
                # pyrefly: ignore [bad-argument-type]
                (sample_df, target_df)
            )

    sample_df, target_df = balance_adjustment.apply_transformations(
        # pyrefly: ignore [bad-argument-type]
        (sample_df, target_df),
        transformations_to_apply,
    )

    sample_rows_kept = (
        np.asarray(sample_df.notna().all(axis=1), dtype=bool)
        if na_action == "drop"
        else None
    )
    if na_action != "add_indicator":
        sample_df, sample_weights, target_df, target_weights = (
            balance_util._apply_na_action_to_frame_pair(
                sample_df,
                sample_weights,
                target_df,
                target_weights,
                na_action,
            )
        )

    # Transformations can drop or add variables. Keep IPF's margin order stable.
    alphabetized_variables = sorted(sample_df.columns)

    logger.debug(
        f"Alphabetized variable order is as follows: {alphabetized_variables}."
    )

    # IPF uses string labels. Encode literal and imputed missing levels separately.
    categories = []
    for variable in alphabetized_variables:
        target_df[variable] = _rake_escaped_level_labels(target_df[variable])
        sample_df[variable] = _rake_escaped_level_labels(sample_df[variable])

        sample_var_set = set(sample_df[variable].unique())
        target_var_set = set(target_df[variable].unique())
        sample_over_set = sample_var_set - target_var_set
        target_over_set = target_var_set - sample_var_set
        if len(sample_over_set):
            raise ValueError(
                "All variable levels in sample must be present in target. "
                f"'{variable}' in target is missing these levels: {sample_over_set}."
            )
        if len(target_over_set):
            logger.warning(
                f"'{variable}' has more levels in target than in sample. "
                f"'{variable}' in sample is missing these levels: {target_over_set}. "
                "These levels are treated as if they do not exist for that variable."
            )
        categories.append(sorted(sample_var_set.intersection(target_var_set)))

    logger.info(
        f"Final covariates and levels that will be used in raking: {dict(zip(alphabetized_variables, categories))}."
    )

    sample_sum_weights = sample_weights.sum()
    target_sum_weights = target_weights.sum()
    if not all(
        np.isfinite(total) and total > 0
        for total in (sample_sum_weights, target_sum_weights)
    ):
        raise ValueError(
            "Rake requires finite, positive sample and target weight totals."
        )

    # Calculate {# covariates}-dimensional array representation of the sample
    # for the ipfn algorithm

    # The sample weights and covariates share row order, including duplicate
    # labels. Index groupers match by position without reserving a column name.
    groupers = [pd.Index(sample_df[col]) for col in alphabetized_variables]
    grouped_sample_series = sample_weights.groupby(groupers).sum()
    if not isinstance(grouped_sample_series.index, pd.MultiIndex):
        # A single transformed covariate gives groupby a plain Index. Match
        # the joint index used for lookup even when only one level remains.
        grouped_sample_series.index = pd.MultiIndex.from_arrays(
            [grouped_sample_series.index], names=alphabetized_variables
        )
    index = pd.MultiIndex.from_product(categories, names=alphabetized_variables)
    grouped_sample_full = grouped_sample_series.reindex(index, fill_value=0)
    m_sample = grouped_sample_full.to_numpy().reshape([len(c) for c in categories])
    m_fit_input = m_sample.copy()

    # Calculate target margins for IPF.
    supported_margins: list[tuple[pd.Series, float]] = []
    for col, cats in zip(alphabetized_variables, categories):
        sums = (
            target_weights.groupby(pd.Index(target_df[col]))
            .sum()
            .reindex(cats, fill_value=0)
        )
        # Each margin must have the same total after excluding target-only levels.
        supported_total = sums.sum()
        if not np.isfinite(supported_total) or supported_total <= 0:
            raise ValueError(
                f"Rake requires positive target weight on levels of '{col}' "
                "present in the sample."
            )
        supported_margins.append((sums, float(supported_total)))

    def project_margins(weight_total: float) -> list[np.ndarray]:
        return [
            balance_adjustment._rescale_weights(
                sums, supported_total, weight_total
            ).to_numpy(dtype=float)
            for sums, supported_total in supported_margins
        ]

    ipf_target_margins = project_margins(float(sample_sum_weights))
    if sample_sum_weights < target_sum_weights and any(
        np.any((sums.to_numpy() > 0) & (projected < np.finfo(np.float64).tiny))
        for (sums, _), projected in zip(supported_margins, ipf_target_margins)
    ):
        # Keep small positive margins representable on the final weight scale.
        ipf_target_margins = project_margins(float(target_sum_weights))

    logger.debug(
        "Raking algorithm running following settings: "
        f" convergence_rate: {convergence_rate}; max_iteration: {max_iteration}; rate_tolerance: {rate_tolerance}"
    )

    # returns array with joint distribution of covariates and total weight
    # for that specific set of covariates
    # no longer uses the dataframe version of the ipfn algorithm
    # due to incompatability with latest Python versions
    m_fit, converged, iterations = _run_ipf_numpy(
        m_fit_input,
        ipf_target_margins,
        convergence_rate,
        max_iteration,
        rate_tolerance,
    )

    logger.debug(
        f"Raking algorithm terminated with following convergence: {converged}; "
        f"and iteration meta data: {iterations}."
    )

    if not converged and len(iterations) > max_iteration:
        logger.warning("Maximum iterations reached, convergence was not achieved")
    elif not converged:
        logger.warning(
            "Raking stopped because the convergence rate stopped changing "
            f"(rate_tolerance={rate_tolerance}), but the largest relative "
            f"marginal deviation is still {iterations['conv'].iloc[-1]:.4g} > "
            f"convergence_rate={convergence_rate}; convergence was not "
            "achieved. The weighted sample may not match the target margins "
            "(e.g. the margins are not attainable given the sample's joint cells)."
        )

    # Look up each sample row's cell without merging, so the sample index is kept.
    sample_cells = pd.MultiIndex.from_frame(sample_df[alphabetized_variables])
    cell_fit = pd.Series(m_fit.flatten(), index=index).reindex(sample_cells).to_numpy()
    cell_sample_total = grouped_sample_full.reindex(sample_cells).to_numpy(dtype=float)
    design_weights = sample_weights.to_numpy(dtype=float)
    if np.any((cell_sample_total == 0) & (design_weights != 0)):
        raise ValueError(
            "Rake encountered nonzero weights in a cell with zero sample mass."
        )
    weight_values = _apply_rake_cell_ratios(
        cell_fit, design_weights, cell_sample_total, float(target_sum_weights)
    )
    raked_weight = pd.Series(
        weight_values,
        index=sample_df.index,
        name="rake_weight",
    )

    w = balance_adjustment._trim_weights_on_support(
        raked_weight,
        weight_values != 0,
        target_sum_weights=target_sum_weights,
        weight_trimming_mean_ratio=weight_trimming_mean_ratio,
        weight_trimming_percentile=weight_trimming_percentile,
        keep_sum_of_weights=keep_sum_of_weights,
    ).rename("rake_weight")
    model: Dict[str, Any] = {
        "method": "rake",
        "iterations": iterations,
        "converged": converged,
    }
    if sample_rows_kept is not None:
        model["sample_rows_kept"] = sample_rows_kept
    if store_fit_metadata:
        # Pickleability of `transformations_to_apply` was already validated
        # earlier (before the IPF compute), so persistence here is safe.
        model.update(
            {
                "store_fit_metadata": True,
                "variables": alphabetized_variables,
                "variables_before_transformations": list(variables),
                "categories": categories,
                "escaped_cell_labels": True,
                "m_fit": m_fit,
                "m_sample": m_sample,
                "na_action": na_action,
                "transformations": transformations_to_apply,
                "transformations_origin": transformations,
                "training_sample_weights": sample_weights.copy(),
                "training_target_weights": target_weights.copy(),
                "weight_trimming_mean_ratio": weight_trimming_mean_ratio,
                "weight_trimming_percentile": weight_trimming_percentile,
                "keep_sum_of_weights": keep_sum_of_weights,
            }
        )
    return {"weight": w, "model": model}


# Private to ``balance``: callers should reach this through
# ``BalanceFrame.predict_weights()`` rather than importing it directly.
#
# The shared transfer-rejection guard lives alongside
# ``apply_transformations`` as ``adjustment._reject_data_dependent_transfer``.
# It is invoked during transfer scoring because rake currently persists the
# effective transformation functions, not frozen fit-time parameters for
# data-dependent helpers such as ``quantize`` and ``fct_lump``.


class _RakePredictMetadata(NamedTuple):
    variables: list[str]
    input_variables: list[str]
    categories: list[Any]
    m_fit: np.ndarray
    m_sample: np.ndarray
    na_action: str


def _validate_rake_predict_metadata(
    model: dict[str, Any], is_transfer: bool
) -> _RakePredictMetadata:
    """Validate and return the model artifacts needed for rake replay."""
    required = (
        "variables",
        "variables_before_transformations",
        "categories",
        "m_fit",
        "m_sample",
        "na_action",
        "transformations",
    )
    if not is_transfer:
        required = required + ("training_sample_weights", "training_target_weights")
    missing = [key for key in required if key not in model]
    if missing:
        raise ValueError(
            "Rake model is missing fit-time metadata "
            f"({missing}) for predict_weights(). "
            "Call BalanceFrame.fit(method='rake') or run rake(..., "
            "store_fit_metadata=True)."
        )

    variables = model.get("variables")
    input_variables = model.get("variables_before_transformations")
    categories = model.get("categories")
    m_fit = model.get("m_fit")
    m_sample = model.get("m_sample")
    if (
        not isinstance(variables, list)
        or not isinstance(input_variables, list)
        or not isinstance(categories, list)
    ):
        raise ValueError("Rake model metadata is malformed for predict_weights().")
    if len(variables) == 0:
        raise ValueError(
            "Rake predict_weights() model metadata is missing stored weighting "
            "variables. Re-fit the model (with store_fit_metadata=True) before "
            "calling predict_weights()."
        )
    if len(categories) < len(variables):
        raise ValueError(
            "Rake model metadata has fewer categories than variables for "
            "predict_weights()."
        )
    if not isinstance(m_fit, np.ndarray) or not isinstance(m_sample, np.ndarray):
        raise ValueError("Rake model is missing stored contingency tables.")
    if m_fit.shape != m_sample.shape:
        raise ValueError(
            "Rake model metadata has incompatible fitted and sample table shapes."
        )
    return _RakePredictMetadata(
        variables=cast(list[str], variables),
        input_variables=cast(list[str], input_variables),
        categories=categories,
        m_fit=m_fit,
        m_sample=m_sample,
        na_action=cast(str, model.get("na_action", "add_indicator")),
    )


def _prepare_rake_predict_frames(
    model: dict[str, Any],
    metadata: _RakePredictMetadata,
    sample_df: pd.DataFrame,
    target_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select input variables and replay stored transformations."""
    for column in metadata.input_variables:
        if column not in sample_df.columns or column not in target_df.columns:
            raise ValueError(
                "Rake predict_weights() cannot find required covariate "
                f"'{column}' in both sample and target."
            )
    sample_selected = sample_df.loc[:, metadata.input_variables]
    target_selected = target_df.loc[:, metadata.input_variables]
    sample_transformed, target_transformed = balance_adjustment.apply_transformations(
        (sample_selected, target_selected), transformations=model.get("transformations")
    )
    for column in metadata.variables:
        if (
            column not in sample_transformed.columns
            or column not in target_transformed.columns
        ):
            raise ValueError(
                "Rake transform output is missing stored variable "
                f"'{column}' required for predict_weights()."
            )
    return (
        sample_transformed.loc[:, metadata.variables],
        target_transformed.loc[:, metadata.variables],
    )


def _validate_rake_table_shape(metadata: _RakePredictMetadata) -> None:
    """Validate contingency-table dimensions after variables are replayable."""
    if len(metadata.categories) != len(metadata.variables):
        raise ValueError(
            "Rake model metadata has mismatched variables and categories for "
            "predict_weights()."
        )
    if metadata.m_fit.ndim != len(metadata.variables):
        raise ValueError(
            "Rake model metadata has incompatible table dimensions for "
            "predict_weights()."
        )
    expected_shape = tuple(len(cats) for cats in metadata.categories)
    if metadata.m_fit.shape != expected_shape:
        raise ValueError(
            "Rake model metadata has incompatible category counts and table shape "
            "for predict_weights()."
        )


def _resolve_rake_sample_weights(
    model: dict[str, Any],
    sample_weights_full: pd.Series,
    na_action: str,
    is_transfer: bool,
) -> pd.Series:
    """Use fit-time design weights for in-place replay, scoring weights for transfer."""
    if is_transfer:
        return sample_weights_full
    training_sample_weights = model.get("training_sample_weights")
    if isinstance(training_sample_weights, pd.Series):
        if na_action == "drop" or training_sample_weights.index.equals(
            sample_weights_full.index
        ):
            return training_sample_weights
    raise ValueError(
        "Rake predict_weights() requires compatible fit-time sample design "
        "weights for in-place replay. This can happen because "
        "store_fit_metadata is missing/incompatible, or because you're "
        "scoring a different sample; use predict_weights(data=...) "
        "for different samples."
    )


def _apply_rake_predict_na_action(
    sample_df: pd.DataFrame,
    sample_weights: pd.Series,
    target_df: pd.DataFrame,
    target_weights: pd.Series,
    na_action: str,
    escaped_cell_labels: bool,
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series | None]:
    """Apply rake's stored NA policy to scoring frames."""
    label = _rake_escaped_level_labels if escaped_cell_labels else _rake_level_labels
    if na_action == "drop":
        if len(sample_weights) != len(sample_df):
            keep = np.asarray(sample_df.notna().all(axis=1), dtype=bool)
            if not sample_weights.index.equals(sample_df.index[keep]):
                raise ValueError(
                    "Rake fit-time design weights do not match the non-missing "
                    "scoring rows. Refit or pass aligned scoring weights."
                )
            if not np.isfinite(sample_weights.to_numpy(dtype=float)).all():
                raise ValueError(
                    "Rake filtered fit-time design weights must be finite. "
                    "Refit or pass valid aligned scoring weights."
                )
            expanded_weights = pd.Series(np.nan, index=sample_df.index, dtype=float)
            expanded_weights.iloc[keep] = sample_weights.to_numpy()
            sample_weights = expanded_weights
        sample_clean, sample_weights_clean = balance_util.drop_na_rows(
            sample_df, sample_weights, "sample"
        )
        target_clean, dropped_target_weights = balance_util.drop_na_rows(
            target_df, target_weights, "target"
        )
        return (
            balance_util._assert_type(sample_clean.apply(label), pd.DataFrame),
            sample_weights_clean,
            target_clean,
            dropped_target_weights,
        )
    if na_action == "add_indicator":
        if escaped_cell_labels:
            return (
                balance_util._assert_type(sample_df.apply(label), pd.DataFrame),
                sample_weights,
                target_df,
                None,
            )
        sample_clean = pd.DataFrame(_safe_fillna_and_infer(sample_df, "__NaN__"))
        target_clean = pd.DataFrame(_safe_fillna_and_infer(target_df, "__NaN__"))
        return (
            balance_util._assert_type(
                sample_clean.apply(_rake_level_labels), pd.DataFrame
            ),
            sample_weights,
            target_clean,
            None,
        )
    raise ValueError(
        f"Rake model has invalid na_action metadata '{na_action}' for predict_weights()."
    )


def _rake_predict_code_index(
    sample_df: pd.DataFrame,
    variables: list[str],
    categories: list[Any],
) -> tuple[np.ndarray, ...]:
    """Map scoring rows to stored fit-time contingency-table cells."""
    code_columns: list[np.ndarray] = []
    for column, cats in zip(variables, categories):
        cat_map = {cat: i for i, cat in enumerate(cats)}
        codes = sample_df[column].map(cat_map)
        if bool(codes.isna().any()):
            raise ValueError(
                "Rake predict_weights() found rows that do not map to stored fit-time "
                "categories. Re-fit with compatible covariates."
            )
        code_columns.append(codes.astype(int).to_numpy())
    return tuple(code_columns)


def _rake_target_sum(
    model: dict[str, Any],
    target_weights: pd.Series,
    dropped_target_weights: pd.Series | None,
    na_action: str,
    is_transfer: bool,
) -> float:
    """Determine the target total used when normalizing predicted weights."""
    if is_transfer:
        if na_action == "drop" and isinstance(dropped_target_weights, pd.Series):
            return float(dropped_target_weights.sum())
        return float(target_weights.sum())
    training_target_weights = model.get("training_target_weights")
    if not isinstance(training_target_weights, pd.Series):
        raise ValueError(
            "Rake predict_weights() requires compatible fit-time target design "
            "weights for in-place replay. This can happen because "
            "store_fit_metadata is missing/incompatible, or because you're "
            "scoring a different sample; use predict_weights(data=...) "
            "for different samples."
        )
    return float(training_target_weights.sum())


def _apply_rake_cell_ratios(
    cell_fit: np.ndarray,
    design_weights: np.ndarray,
    cell_sample: np.ndarray,
    target_total: float,
) -> np.ndarray:
    """Apply cell ratios and normalize when the raw scale is unsafe."""
    weights = balance_adjustment._apply_weight_ratios(
        cell_fit, design_weights, cell_sample
    )
    supported = (cell_fit > 0) & (design_weights > 0) & (cell_sample > 0)
    limits = np.finfo(np.float64)
    if not (
        0 < target_total < np.inf
        and supported.any()
        and (
            weights.max(initial=0.0) > limits.max / weights.size
            or np.any(supported & (weights < limits.tiny))
        )
    ):
        return weights

    # Compute each product's exponent before rounding, then cancel the
    # shared power of two in the total. This also retains small weights
    # whose shares only become representable on the target scale.
    fit_mantissa, fit_exponent = np.frexp(cell_fit[supported])
    design_mantissa, design_exponent = np.frexp(design_weights[supported])
    sample_mantissa, sample_exponent = np.frexp(cell_sample[supported])
    mantissas = fit_mantissa * design_mantissa / sample_mantissa
    exponents = fit_exponent + design_exponent - sample_exponent
    relative_exponents = exponents - exponents.max()
    target_mantissa, target_exponent = math.frexp(target_total)
    with np.errstate(under="ignore"):
        relative_total = np.ldexp(mantissas, relative_exponents).sum()
        weights[supported] = np.ldexp(
            mantissas * (target_mantissa / relative_total),
            relative_exponents + target_exponent,
        )
    return weights


def _predict_weights_from_model(
    model: dict[str, Any],
    sample_df: pd.DataFrame,
    sample_weights_full: pd.Series,
    target_df: pd.DataFrame,
    target_weights: pd.Series,
    is_transfer: bool,
) -> pd.Series:
    """Reconstruct rake weights from a stored fit-time model dict.

    Internal helper. The pure-math/model-driven core of
    ``BalanceFrame.predict_weights()`` for rake — callers should reach
    this through that public API rather than importing the helper directly.
    """
    metadata = _validate_rake_predict_metadata(model, is_transfer=is_transfer)
    if is_transfer:
        balance_adjustment._reject_data_dependent_transfer(
            model.get("transformations_origin"),
            method_name="rake",
            transformations_effective=model.get("transformations"),
        )

    sample_df, target_df = _prepare_rake_predict_frames(
        model, metadata, sample_df, target_df
    )
    _validate_rake_table_shape(metadata)
    kept_rows = (
        np.asarray(sample_df.notna().all(axis=1), dtype=bool)
        if metadata.na_action == "drop"
        else None
    )
    sample_weights = _resolve_rake_sample_weights(
        model, sample_weights_full, metadata.na_action, is_transfer
    )
    escaped_cell_labels = bool(model.get("escaped_cell_labels", False))
    if metadata.na_action == "add_indicator" and not escaped_cell_labels:
        balance_adjustment._reject_ambiguous_legacy_cells(
            sample_df,
            target_df,
            [
                variable
                for variable, categories in zip(metadata.variables, metadata.categories)
                if balance_adjustment._CELL_MISSING_LABEL in categories
            ],
            is_transfer,
        )
    sample_df, sample_weights, target_df, dropped_target_weights = (
        _apply_rake_predict_na_action(
            sample_df,
            sample_weights,
            target_df,
            target_weights,
            metadata.na_action,
            escaped_cell_labels,
        )
    )
    code_index = _rake_predict_code_index(
        sample_df, metadata.variables, metadata.categories
    )

    if is_transfer:
        logger.warning(
            "Rake predict_weights(data=...): replaying fitted rake "
            "artifacts on a different sample is a transfer operation, "
            "not an exact fit. The stored cell-ratio surface "
            "(m_fit / m_sample) encodes the *training* target's "
            "marginal distribution; applying it to a new sample only "
            "produces weights calibrated to that *training* target, "
            "rescaled to the new target's total weight. The new "
            "target's marginals are NOT re-balanced. Predictions are "
            "therefore only valid when (a) the scoring sample's joint "
            "distribution over the rake variables is similar to the "
            "training sample's, AND (b) the scoring target's marginal "
            "distribution is similar to the training target's. "
            "Re-fit rake on the scoring sample/target for exact "
            "marginal matching."
        )

    m_sample_at_cells = metadata.m_sample[code_index]
    m_fit_at_cells = metadata.m_fit[code_index]
    design_weights = sample_weights.to_numpy(dtype=float)
    if np.any(
        (m_sample_at_cells < 0)
        | ((m_sample_at_cells == 0) & ((design_weights != 0) | (m_fit_at_cells != 0)))
    ):
        raise ValueError(
            "Rake predict_weights() encountered sample rows in joint cells with "
            "zero fit-time sample mass (m_sample==0). Re-fit rake on data with "
            "compatible joint support."
        )
    target_total = _rake_target_sum(
        model, target_weights, dropped_target_weights, metadata.na_action, is_transfer
    )
    weight_values = _apply_rake_cell_ratios(
        m_fit_at_cells, design_weights, m_sample_at_cells, target_total
    )
    raw = pd.Series(weight_values, index=sample_weights.index, dtype=float)
    predicted = balance_adjustment._trim_weights_on_support(
        raw,
        weight_values != 0,
        target_sum_weights=target_total,
        weight_trimming_mean_ratio=model.get("weight_trimming_mean_ratio"),
        weight_trimming_percentile=model.get("weight_trimming_percentile"),
        keep_sum_of_weights=bool(model.get("keep_sum_of_weights", True)),
    )
    if kept_rows is not None:
        return _restore_weights_at_retained_rows(
            predicted, sample_weights_full.index, kept_rows
        )
    return predicted


def _lcm(a: int, b: int) -> int:
    """
    Calculates the least common multiple (LCM) of two integers.

    The least common multiple (LCM) of two or more numbers is the smallest positive integer that is divisible by each of the given numbers.
    In other words, it is the smallest multiple that the numbers have in common.
    The LCM is useful when you need to find a common denominator for fractions or synchronize repeating events with different intervals.

    For example, let's find the LCM of 4 and 6:

    The multiples of 4 are: 4, 8, 12, 16, 20, ...
    The multiples of 6 are: 6, 12, 18, 24, 30, ...
    The smallest multiple that both numbers have in common is 12, so the LCM of 4 and 6 is 12.

    The calculation is based on the property that the product of two numbers is equal to the product of their LCM and GCD: a * b = LCM(a, b) * GCD(a, b).
    (proof: https://math.stackexchange.com/a/589299/1406)

    Args:
        a: The first integer.
        b: The second integer.

    Returns:
        The least common multiple of the two integers.

    Implementation note:
        Uses the mathematical relationship between LCM and GCD to efficiently compute the result.
        The absolute value ensures the LCM is always positive, even for negative inputs.
    """
    # NOTE: this function uses math.gcd which calculates the greatest common divisor (GCD) of two integers.
    # The greatest common divisor (GCD) of two or more integers is the largest positive integer that divides each of the given integers without leaving a remainder.
    # In other words, it is the largest common factor of the given integers.
    # For example, the GCD of 12 and 18 is 6, since 6 is the largest integer that divides both 12 and 18 without leaving a remainder.
    # Similarly, the GCD of 24, 36, and 48 is 12, since 12 is the largest integer that divides all three of these numbers without leaving a remainder.
    return abs(a * b) // math.gcd(a, b)


def _proportional_array_from_dict(
    input_dict: Mapping[Any, float], max_length: int = 10000
) -> List[Hashable]:
    """
    Generates a proportional array based on the input dictionary.

    Args:
        input_dict: A mapping where keys are hashable category labels and values are their proportions (float).
        max_length (int): check if the length of the output exceeds the max_length. If it does, it will be scaled down to that length. Default is 10k.

    Returns:
        A list where each category label is repeated according to its proportion.

    Examples:
    .. code-block:: python

            _proportional_array_from_dict({"a":0.2, "b":0.8})
                # ['a', 'b', 'b', 'b', 'b']
            _proportional_array_from_dict({"a":0.5, "b":0.5})
                # ['a', 'b']
            _proportional_array_from_dict({"a":1/3, "b":1/3, "c": 1/3})
                # ['a', 'b', 'c']
            _proportional_array_from_dict({"a": 3/8, "b": 5/8})
                # ['a', 'a', 'a', 'b', 'b', 'b', 'b', 'b']
            _proportional_array_from_dict({"a":3/5, "b":1/5, "c": 2/10})
                # ['a', 'a', 'a', 'b', 'c']
    """
    # Filter out items with zero value
    filtered_dict = {k: v for k, v in input_dict.items() if v > 0}

    # Normalize the values if they don't sum to 1
    sum_values = sum(filtered_dict.values())
    if sum_values != 1:
        filtered_dict = {k: v / sum_values for k, v in filtered_dict.items()}

    # Convert the proportions to fractions
    fraction_dict = {
        k: Fraction(v).limit_denominator() for k, v in filtered_dict.items()
    }

    # Use the exact common denominator when it fits within the row cap.
    lcd = 1
    for fraction in fraction_dict.values():
        lcd *= fraction.denominator // math.gcd(lcd, fraction.denominator)
        if lcd >= max_length:
            lcd = max_length
            break

    result = []
    for key, fraction in fraction_dict.items():
        k_count = round(fraction * lcd)
        # Extend the result array with the key repeated according to its count
        result.extend([key] * k_count)

    return result


def _hare_niemeyer_allocation(
    proportions: Mapping[Any, float],
    n: int,
) -> List[Hashable]:
    """Allocate *n* slots to categories using the Hare-Niemeyer (largest-remainder) method.

    This avoids rounding bias by first assigning floor counts then distributing
    the remaining slots to the categories with the largest fractional remainders.

    See https://en.wikipedia.org/wiki/Hare_quota for background on the method.

    .. note::
       This is an internal helper.  Input validation (type checks on
       proportions, NaN / inf / negative guards) is performed by the caller
       :func:`_realize_dicts_of_proportions`; this function assumes its inputs
       are already validated.

    Args:
        proportions: Mapping of category labels to their (non-negative, finite)
            proportions.  Zero-valued categories are skipped.  Values need not
            sum to 1; they are normalised internally.
        n: Total number of slots to allocate (positive ``int``).

    Returns:
        A list of length *n* with each label repeated according to its allocated
        count.  Ties in fractional remainders are broken deterministically by
        category label representation.

    Examples:
        >>> _hare_niemeyer_allocation({"a": 0.2, "b": 0.8}, 5)
        ['a', 'b', 'b', 'b', 'b']
        >>> _hare_niemeyer_allocation({"a": 0.5, "b": 0.5}, 3)
        ['a', 'a', 'b']
    """
    # Filter zeros and normalise
    filtered = {k: float(v) for k, v in proportions.items() if float(v) > 0}
    if not filtered:
        raise ValueError("All proportions are zero or empty; cannot allocate slots.")
    total = sum(filtered.values())
    normalised = {k: v / total for k, v in filtered.items()}

    # Ideal (real-valued) counts and floor counts
    ideals = {k: p * n for k, p in normalised.items()}
    floors = {k: int(v) for k, v in ideals.items()}

    # Distribute remaining slots to largest fractional remainders;
    # secondary sort on label for deterministic tie-breaking.
    remaining = n - sum(floors.values())
    sorted_keys = sorted(
        ideals.keys(),
        key=lambda k: (-(ideals[k] - floors[k]), repr(k)),
    )
    counts = dict(floors)
    for i in range(int(remaining)):
        counts[sorted_keys[i]] += 1

    # Build result preserving original dict insertion order
    result: List[Hashable] = []
    for k in proportions:
        if k in counts:
            result.extend([k] * counts[k])
    return result


def _find_lcm_of_array_lengths(arrays: Dict[str, List[Any]]) -> int:
    """
    Finds the least common multiple (LCM) of the lengths of arrays in the input dictionary.

    Args:
        arrays: A dictionary where keys are strings and values are lists of category labels.

    Returns:
        The LCM of the lengths of the arrays in the input dictionary.

    Example:
    .. code-block:: python

            arrays = {
                        "v1": ["a", "b", "b", "c"],
                        "v2": ["aa", "bb"]
                    }
            _find_lcm_of_array_lengths(arrays)
                # 4

            arrays = {
                        "v1": ["a", "b", "b", "c"],
                        "v2": ["aa", "bb"],
                        "v3": ["a1", "a2", "a3"]
                    }
            _find_lcm_of_array_lengths(arrays)
                # 12
    """
    array_lengths = [len(arr) for arr in arrays.values()]
    if 0 in array_lengths:
        return 0
    lcm_length = reduce(lambda x, y: _lcm(x, y), array_lengths)
    return lcm_length


def _realize_dicts_of_proportions(
    dict_of_dicts: Mapping[str, Mapping[Any, float]],
    max_length: int = 10000,
    _skip_validation: bool = False,
) -> Dict[str, List[Hashable]]:
    """
    Generates proportional arrays of equal length for each input dictionary.

    This can be used to get an input dict of proportions of values, and produce a dict with arrays that realizes these proportions.
    It can be used as input to the Sample object so it could be used for running raking.

    Args:
        dict_of_dicts: A mapping of dictionaries, where each key is a string and
                   each value is a dictionary with hashable category labels as keys and values as their
                   proportions as real-valued numeric types implementing ``numbers.Real``
                   (e.g., Python floats, NumPy or pandas scalar types).
        max_length: Maximum number of rows in the output arrays. When the least
                   common multiple (LCM) of the
                   individual array lengths exceeds this value the output is capped at
                   ``max_length`` rows and each variable is re-allocated using the
                   Hare-Niemeyer (largest remainder) method. Default is 10000.

    Returns:
        A dictionary with the same keys as the input and equal length arrays as values.

    Examples:
    .. code-block:: python

            dict_of_dicts = {
                "v1": {"a": 0.2, "b": 0.6, "c": 0.2},
                "v2": {"aa": 0.5, "bb": 0.5}
            }

            realize_dicts_of_proportions(dict_of_dicts)
            # {'v1': ['a', 'b', 'b', 'b', 'c', 'a', 'b', 'b', 'b', 'c'], 'v2': ['aa', 'bb', 'aa', 'bb', 'aa', 'bb', 'aa', 'bb', 'aa', 'bb']}


            dict_of_dicts = {
                "v1": {"a": 0.2, "b": 0.6, "c": 0.2},
                "v2": {"aa": 0.5, "bb": 0.5},
                "v3": {"A": 0.2, "B": 0.8},
            }
            realize_dicts_of_proportions(dict_of_dicts)
                # {'v1': ['a', 'b', 'b', 'b', 'c', 'a', 'b', 'b', 'b', 'c'],
                #  'v2': ['aa', 'bb', 'aa', 'bb', 'aa', 'bb', 'aa', 'bb', 'aa', 'bb'],
                #  'v3': ['A', 'B', 'B', 'B', 'B', 'A', 'B', 'B', 'B', 'B']}
            # The above example could have been made shorter. But that's a limitation of the function.

            dict_of_dicts = {
                "v1": {"a": 0.2, "b": 0.6, "c": 0.2},
                "v2": {"aa": 0.5, "bb": 0.5},
                "v3": {"A": 0.2, "B": 0.8},
                "v4": {"A": 0.1, "B": 0.9},
            }
            realize_dicts_of_proportions(dict_of_dicts)
                # {'v1': ['a', 'b', 'b', 'b', 'c', 'a', 'b', 'b', 'b', 'c'],
                #  'v2': ['aa', 'bb', 'aa', 'bb', 'aa', 'bb', 'aa', 'bb', 'aa', 'bb'],
                #  'v3': ['A', 'B', 'B', 'B', 'B', 'A', 'B', 'B', 'B', 'B'],
                #  'v4': ['A', 'B', 'B', 'B', 'B', 'B', 'B', 'B', 'B', 'B']}
    """
    if (
        isinstance(max_length, bool)
        or not isinstance(max_length, int)
        or max_length < 1
    ):
        raise ValueError(f"max_length must be a positive integer, got {max_length!r}.")
    # Validate all inner proportion values before any float coercion so that
    # invalid inputs (bool, NaN, inf, negative) are always caught and reported
    # with the variable name, regardless of whether the LCM-capping path is taken.
    if not _skip_validation:
        _validate_dicts_of_proportions(dict_of_dicts)
    # Generate proportional arrays for each dictionary.  We pass max_length so
    # that the per-variable array length is roughly bounded, but individual arrays
    # can still exceed max_length when there are many small-weight categories that
    # each round up to 1.  The LCM check below catches the common case; the
    # additional lcm_length == 0 guard handles the edge case where one array is
    # empty (all counts round to zero).  When either condition holds, we discard
    # these arrays and switch to Hare-Niemeyer.
    arrays = {
        k: _proportional_array_from_dict(
            {category: float(weight) for category, weight in v.items()},
            max_length=max_length,
        )
        for k, v in dict_of_dicts.items()
    }

    # Find the LCM over the lengths of all the arrays
    lcm_length = _find_lcm_of_array_lengths(arrays)

    if lcm_length > max_length or lcm_length == 0:
        # The LCM of the individual array lengths exceeds the cap, or one or more
        # arrays are empty (lcm_length == 0 when any length is 0).  Rather than
        # producing a DataFrame with tens-of-millions of rows or crashing with a
        # ZeroDivisionError, reallocate every variable independently with
        # Hare-Niemeyer (largest remainder) rounding against the fixed target of
        # max_length rows.
        logger.warning(
            f"The LCM of array lengths ({lcm_length:,}) exceeds max_length "
            f"({max_length:,}) or an array is empty. Capping output at "
            f"{max_length:,} rows and reallocating counts using the "
            f"Hare-Niemeyer (largest remainder) method."
        )
        return {
            k: _hare_niemeyer_allocation(d, max_length)
            for k, d in dict_of_dicts.items()
        }

    # Extend each array to have the same LCM length while maintaining proportions
    result = {}
    for k, arr in arrays.items():
        factor = lcm_length // len(arr)
        extended_arr = arr * factor
        result[k] = extended_arr

    return result


def prepare_marginal_dist_for_raking(
    dict_of_dicts: Mapping[str, Mapping[Any, float]],
    max_length: int = 10000,
) -> pd.DataFrame:
    """
    Realizes a nested dictionary of proportions into a DataFrame.

    Args:
        dict_of_dicts: A nested dictionary where the outer keys are column names
                   and the inner dictionaries have keys as category labels
                   and values as their proportions (real numbers).
        max_length: Maximum number of rows in the resulting DataFrame. Must be
                   an integer. When the natural least common multiple (LCM) based
                   row count would exceed
                   this value the output is capped using Hare-Niemeyer (largest
                   remainder) allocation. Default is 10000.

    Returns:
        A DataFrame with columns specified by the outer keys of the input dictionary
        and rows containing the category labels according to their proportions.
        An additional "id" column is added with integer values as row identifiers.

    Examples:
        .. code-block:: python

            from balance.weighting_methods.rake import prepare_marginal_dist_for_raking
            df = prepare_marginal_dist_for_raking(
                {"A": {"a": 0.5, "b": 0.5}, "B": {"x": 0.2, "y": 0.8}}
            )
            df.columns.tolist()
            # ['A', 'B', 'id']
    """
    target_dict_from_marginals = _realize_dicts_of_proportions(
        dict_of_dicts, max_length=max_length
    )
    target_df_from_marginals = pd.DataFrame.from_dict(target_dict_from_marginals)
    # Add an id column:
    target_df_from_marginals["id"] = range(target_df_from_marginals.shape[0])

    return target_df_from_marginals
