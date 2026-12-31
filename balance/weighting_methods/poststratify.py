# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.


from __future__ import annotations

import logging
import pickle
import re
from itertools import chain
from typing import Any, Callable, cast, Dict, List, Optional, Union

import numpy as np
import pandas as pd
from balance import adjustment as balance_adjustment, util as balance_util
from balance.util import _safe_fillna_and_infer
from balance.utils.data_transformation import _restore_weights_at_retained_rows
from patsy.highlevel import ModelDesc

logger: logging.Logger = logging.getLogger(__package__)


def _exact_cell_index(index: pd.Index) -> pd.Index:
    """Prevent pandas from promoting mixed numeric keys to a lossy common dtype."""
    if isinstance(index, pd.MultiIndex):
        return index.set_levels([_exact_cell_index(level) for level in index.levels])
    if isinstance(index, pd.CategoricalIndex):
        index = index.astype(object)
    if index.dtype != object:
        return index.astype(object)
    if pd.api.types.infer_dtype(index, skipna=False) in ("string", "empty"):
        return index
    return pd.Index(
        [
            (
                value.item()
                if isinstance(value, np.number)
                and not isinstance(value, np.timedelta64)
                else value
            )
            for value in index
        ],
        dtype=object,
        name=index.name,
        tupleize_cols=False,
    )


def _cell_weight_totals(
    frame: pd.DataFrame, variables: list[str], weight_column: str
) -> pd.Series:
    """Sum weights without inferring floating-point labels for object groups."""
    groupers = []
    for variable in variables:
        values = frame[variable]
        if values.dtype == object:
            keys = _exact_cell_index(pd.Index(values, dtype=object))
            values = pd.Series(pd.Categorical(keys), index=frame.index, name=variable)
        groupers.append(values)
    totals = frame[weight_column].groupby(groupers, observed=True).sum()
    totals.index = _exact_cell_index(totals.index)
    return totals


def _lookup_cell_ratios(
    ratios: pd.Series, sample: pd.DataFrame, variables: list[str]
) -> pd.Series:
    """Match row keys while preserving the original row positions and scalar types."""
    # pandas 2.x warns when it infers an index type (such as intervals) from
    # object keys.
    levels = [
        _exact_cell_index(
            pd.Index(
                sample[variable],
                dtype=object if sample[variable].dtype == object else None,
                tupleize_cols=False,
            )
        )
        for variable in variables
    ]
    if len(variables) == 1:
        keys = levels[0]
    else:
        keys = pd.MultiIndex.from_arrays(levels, names=variables)
    ratios = ratios.set_axis(_exact_cell_index(ratios.index))
    return pd.Series(
        ratios.reindex(keys).to_numpy(dtype=float, na_value=np.nan),
        index=sample.index,
        name=ratios.name,
    )


def _apply_cell_ratios(
    ratios: pd.Series,
    sample: pd.DataFrame,
    variables: list[str],
    design_weights: pd.Series,
    *,
    sample_cell_mass: pd.Series | None,
    target_cell_mass: pd.Series | None,
) -> tuple[pd.Series, pd.Series]:
    """Apply stored ratios, recovering representable row weights from cell masses."""
    cell_ratios = _lookup_cell_ratios(ratios, sample, variables)
    # A ratio-only artifact can have infinity for an unsupported cell.
    finite_ratios = cell_ratios.where(np.isfinite(cell_ratios))
    missing_ratio = finite_ratios.isna() & design_weights.ne(0)
    raw_weights = finite_ratios.fillna(0) * design_weights

    if sample_cell_mass is not None and target_cell_mass is not None:
        fallback = design_weights.ne(0).to_numpy(dtype=bool) & (
            np.isinf(cell_ratios.to_numpy())
            | (cell_ratios.abs().to_numpy() < np.finfo(float).tiny)
        )
        if fallback.any():
            sample_mass = _lookup_cell_ratios(
                sample_cell_mass, sample, variables
            ).to_numpy()
            target_mass = _lookup_cell_ratios(
                target_cell_mass, sample, variables
            ).to_numpy()
            fallback &= (
                np.isfinite(sample_mass)
                & (sample_mass != 0)
                & np.isfinite(target_mass)
                & (target_mass != 0)
            )
            raw_weights.iloc[fallback] = balance_adjustment._apply_weight_ratios(
                design_weights.to_numpy(dtype=float)[fallback],
                target_mass[fallback],
                sample_mass[fallback],
            )
            missing_ratio.iloc[fallback] = False
    return raw_weights, missing_ratio


def _union_cell_indexes(target: pd.Index, sample: pd.Index) -> pd.Index:
    """Combine fitted cells without pandas re-inferring joint-key dtypes."""
    if isinstance(target, pd.MultiIndex) and isinstance(sample, pd.MultiIndex):
        keys = list(dict.fromkeys(chain(target, sample)))
        levels = [
            pd.Index([key[i] for key in keys], dtype=object, tupleize_cols=False)
            for i in range(target.nlevels)
        ]
        return pd.MultiIndex.from_arrays(levels, names=target.names)
    return target.union(sample, sort=False)


def _escape_literal_cell_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep observed strings distinct from the missing-cell label."""
    updated: dict[Any, pd.Series] = {}
    for name, column in frame.items():
        if pd.api.types.is_numeric_dtype(column.dtype):
            continue
        categorical = isinstance(column.dtype, pd.CategoricalDtype)
        values = column.cat.categories if categorical else column.unique()
        replacements = {}
        for value in values:
            if isinstance(value, str):
                escaped = balance_adjustment._escape_cell_literal(value)
                if escaped != value:
                    replacements[value] = escaped
        if not replacements:
            continue
        if categorical:
            updated[name] = column.cat.rename_categories(replacements)
        else:
            updated[name] = pd.Series(
                [
                    replacements.get(value, value) if isinstance(value, str) else value
                    for value in column
                ],
                index=column.index,
                dtype=column.dtype,
            )
    return frame.assign(**updated) if updated else frame


def _missing_cell_columns(index: pd.Index, variables: list[str]) -> list[str]:
    labels = index.levels if isinstance(index, pd.MultiIndex) else [index]
    return [
        variable
        for variable, levels in zip(variables, labels)
        if balance_adjustment._CELL_MISSING_LABEL in levels
    ]


def poststratify(
    sample_df: pd.DataFrame,
    sample_weights: pd.Series,
    target_df: pd.DataFrame,
    target_weights: pd.Series,
    variables: Optional[List[str]] = None,
    transformations: Union[Dict[str, Callable[..., Any]], str, None] = "default",
    transformations_drop: bool = True,
    strict_matching: bool = True,
    na_action: str = "add_indicator",
    weight_trimming_mean_ratio: Union[float, int, None] = None,
    weight_trimming_percentile: float | tuple[float, float] | None = None,
    keep_sum_of_weights: bool = True,
    *args: Any,
    formula: Optional[Union[str, List[str]]] = None,
    store_fit_metadata: bool = False,
    **kwargs: Any,
) -> Dict[str, Any]:
    """
    Perform cell-based post-stratification to adjust sample weights so that the sample matches the joint distribution of, one or more, specified variables in the target population.

    This method computes one weight per *cell* - a unique combination of the supplied variables - so that the weighted sample reproduces the cell distribution observed in the target population.
    When more than one variable is supplied, the function operates on cells from the joint distribution (as opposed to raking, which operates on the marginals distribution).

    Reference: https://docs.wfp.org/api/documents/WFP-0000121326/download/

    Args:
        sample_df (pd.DataFrame): DataFrame representing the sample.
        sample_weights (pd.Series): Design weights for the sample.
        target_df (pd.DataFrame): DataFrame representing the target population.
        target_weights (pd.Series): Design weights for the target.
        variables (Optional[List[str]], optional): List of variables to define post-stratification cells. If None, uses the intersection of columns in sample_df and target_df.
        transformations (Dict[str, Callable[..., Any]] | str | None, optional):
            Transformations to apply to data before fitting the model.
            Accepts the same forms as
            :func:`balance.adjustment.apply_transformations`. Defaults to
            ``"default"``.
        transformations_drop (bool, optional): If True, drops variables not affected by transformations. Default is True.
        strict_matching (bool, optional): If True, requires all sample cells to be present in the target. If False, cells missing in the target are assigned weight 0 (and a warning is raised). Default is True.
        na_action (str, optional): How to handle missing values. Use
            ``"add_indicator"`` to treat missing values as their own category, or
            ``"drop"`` to remove rows with missing values from both sample and target.
            Defaults to ``"add_indicator"``.
        weight_trimming_mean_ratio (Union[float, int, None], optional): Forwarded to
            :func:`balance.adjustment.trim_weights` to clip weights at a multiple of the mean.
        weight_trimming_percentile (float | tuple[float, float] | None, optional): Percentile limit(s) for
            winsorisation, passed to :func:`balance.adjustment.trim_weights`.
        keep_sum_of_weights (bool, optional): Preserve the sum of weights during trimming before
            the final normalisation to the target total. Defaults to True.
        formula (Optional[Union[str, List[str]]], optional): Formula-like
            specification to select post-stratification variables, as an
            alternative to ``variables``. Supported operators are ``:``
            (interaction), ``.`` (all common columns of sample and target),
            ``-`` (exclude a variable), and an optional leading ``~``
            (the LHS is ignored). Examples: ``"a:b:c"``, ``"."``,
            ``". - c"``, ``"y ~ a:b"``, ``["a", "b"]`` (list form
            joint-cells all items).

            Additive operators ``+`` and ``*`` are **not** supported and
            will raise ``ValueError``. Post-stratification defines cells
            by the *joint* distribution of the selected variables — every
            variable added only refines the cell grid — so ``a + b``,
            ``a * b`` and ``a:b`` would all produce identical cells.
            Rejecting ``+``/``*`` prevents users from silently writing a
            formula that looks like a main-effects model but is treated
            as a joint interaction. (Note: raking, unlike
            post-stratification, operates on marginals and will support
            additive formulas when it gains a ``formula=`` argument.)

            Parsing uses patsy operators for variable extraction only;
            general patsy transforms/functions (e.g., ``np.log(a)``) are
            not supported. Mutually exclusive with non-empty
            ``variables``.
        *args: Additional positional arguments (currently unused).
        store_fit_metadata (bool, optional): Whether to include fit-time
            artifacts in the returned model dictionary so
            ``BalanceFrame.predict_weights()`` can reconstruct
            poststratification weights. Defaults to ``False``.
        **kwargs: Reserved for backward compatibility. Unknown keys raise
            ``TypeError`` to avoid silently ignoring typos.

    Returns:
        dict:
            weight (pd.Series): Final weights for the sample. With
                ``strict_matching=True`` (the default), every sample cell is
                also present in the target and the weights sum to the target's
                total weight. With ``strict_matching=False``, sample rows
                whose cell is absent from the target are assigned weight 0,
                so the weights sum to the total target weight restricted to
                cells that are present in the sample (i.e. target-only cells
                are effectively excluded).
            model (dict): Description of the adjustment method used, with
                optional fit metadata when ``store_fit_metadata=True``.

    Raises:
        ValueError: If strict_matching is True and some sample cells are missing in the target.

    Notes:
        * The function expects that every combination of ``variables`` present
          in ``sample_df`` is also present in ``target_df``. Set
          ``strict_matching=False`` to keep rows whose cell is missing in the
          target and assign them weight 0.
        * When no ``variables`` are provided, the intersection of columns in
          ``sample_df`` and ``target_df`` is used. In practice you will
          usually provide a small number of categorical variables (often one
          or two) describing the post-stratification cells.

    Examples:
        Post-stratifying on a single categorical variable:

            >>> import pandas as pd
            >>> sample_df = pd.DataFrame({"gender": ["Female", "Male", "Female"]})
            >>> target_df = pd.DataFrame({"gender": ["Female", "Female", "Male", "Male"]})
            >>> design = pd.Series(1, index=sample_df.index)
            >>> target_design = pd.Series(1, index=target_df.index)
            >>> weights = poststratify(
            ...     sample_df=sample_df,
            ...     sample_weights=design,
            ...     target_df=target_df,
            ...     target_weights=target_design,
            ...     variables=["gender"],
            ... )["weight"]
            >>> weights.tolist()
            [1.0, 2.0, 1.0]

        Post-stratifying on the joint distribution of two variables (the
        resulting weights depend on the combination of both columns rather
        than their marginals):

            >>> sample_df = pd.DataFrame(
            ...     {
            ...         "gender": ["Female", "Female", "Male", "Male"],
            ...         "age_group": ["18-34", "35+", "18-34", "35+"],
            ...     }
            ... )
            >>> target_df = pd.DataFrame(
            ...     {
            ...         "gender": ["Female", "Female", "Female", "Male", "Male", "Male"],
            ...         "age_group": ["18-34", "18-34", "35+", "18-34", "35+", "35+"],
            ...     }
            ... )
            >>> design = pd.Series(1, index=sample_df.index)
            >>> target_design = pd.Series(1, index=target_df.index)
            >>> weights = poststratify(
            ...     sample_df=sample_df,
            ...     sample_weights=design,
            ...     target_df=target_df,
            ...     target_weights=target_design,
            ...     variables=["gender", "age_group"],
            ... )["weight"]
            >>> weights.tolist()
            [2.0, 1.0, 1.0, 2.0]
    """
    balance_util._check_weighting_methods_input(sample_df, sample_weights, "sample")
    balance_util._check_weighting_methods_input(target_df, target_weights, "target")

    if ("weight" in sample_df.columns.values) or ("weight" in target_df.columns.values):
        raise ValueError(
            "weight can't be a name of a column in sample or target when applying poststratify"
        )

    if variables is not None and len(variables) == 0:
        variables = None
    explicit_cell_selection = formula is not None or variables is not None

    if formula is not None and variables is not None:
        raise ValueError("Specify only one of `variables` or `formula`.")

    if not isinstance(store_fit_metadata, bool):
        raise TypeError("`store_fit_metadata` must be a bool.")
    if kwargs:
        unknown = ", ".join(sorted(kwargs.keys()))
        raise TypeError(f"Unexpected keyword arguments: {unknown}")

    original_sample_weights: Optional[pd.Series] = (
        sample_weights.copy() if store_fit_metadata else None
    )
    original_target_weights: Optional[pd.Series] = (
        target_weights.copy() if store_fit_metadata else None
    )

    if formula is not None:
        variables = _variables_from_formula(sample_df, target_df, formula)

    variables = balance_util.choose_variables(sample_df, target_df, variables=variables)
    variables_before_transformations = list(variables)
    logger.debug(f"Join variables for sample and target: {variables}")

    transformations_to_apply = transformations
    # When cell-definition variables are explicitly set (via `variables` or
    # `formula`), ensure cell-definition precedence: only transformations on
    # selected variables are applied. Transformations for out-of-scope keys are
    # ignored so they cannot be treated as additions.
    if explicit_cell_selection and isinstance(transformations_to_apply, dict):
        selected = set(variables)
        filtered = {k: v for k, v in transformations_to_apply.items() if k in selected}
        transformations_to_apply = filtered if filtered else None

    sample_df = sample_df.loc[:, variables]
    target_df = target_df.loc[:, variables]
    (
        sample_df,
        sample_weights,
        target_df,
        target_weights,
        transformations_to_apply,
        sample_rows_kept,
    ) = _apply_na_action_and_transformations(
        sample_df,
        sample_weights,
        target_df,
        target_weights,
        na_action=na_action,
        transformations=transformations_to_apply,
        transformations_drop=transformations_drop,
        resolve_default_transformations=store_fit_metadata,
    )
    variables = list(sample_df.columns)
    logger.debug(f"Final variables in the model after transformations: {variables}")

    target_df = target_df.assign(weight=target_weights)
    target_cell_props = _cell_weight_totals(target_df, variables, "weight")

    # Keep the design weights separate from any covariate with the same name.
    design_weight_column = "design_weight"
    while design_weight_column in sample_df.columns:
        design_weight_column = f"_{design_weight_column}"
    sample_df = sample_df.assign(**{design_weight_column: sample_weights})
    sample_cell_props = _cell_weight_totals(
        sample_df, variables, design_weight_column
    ).rename("design_weight")

    cells = _union_cell_indexes(target_cell_props.index, sample_cell_props.index)
    combined = pd.DataFrame(
        {
            "weight": target_cell_props.reindex(cells),
            "design_weight": sample_cell_props.reindex(cells),
        }
    )

    # check that all combinations of cells in sample_df are also in target_df
    if any(combined["weight"].isna()):
        if strict_matching:
            raise ValueError(
                "all combinations of cells in sample_df must be in target_df. Set strict_matching=False to continue."
            )
        else:
            logger.warning(
                "Detected some cells in sample_df that are not in target_df. "
                "Samples in cells not covered by the target are given weight 0."
            )
            combined["weight"] = _safe_fillna_and_infer(combined["weight"], 0)

    cell_design_mass = combined["design_weight"]
    cell_target_mass = combined["weight"]
    cell_ratios = cell_target_mass / cell_design_mass.where(cell_design_mass.ne(0))
    raw_weights, _ = _apply_cell_ratios(
        cell_ratios,
        sample_df,
        variables,
        sample_df[design_weight_column],
        sample_cell_mass=cell_design_mass,
        target_cell_mass=cell_target_mass,
    )
    target_total = raw_weights.sum()
    w = balance_adjustment._trim_weights_on_support(
        raw_weights,
        raw_weights.ne(0).to_numpy(dtype=bool),
        target_sum_weights=target_total,
        weight_trimming_mean_ratio=weight_trimming_mean_ratio,
        weight_trimming_percentile=weight_trimming_percentile,
        keep_sum_of_weights=keep_sum_of_weights,
    ).rename(raw_weights.name)

    model: Dict[str, Any] = {"method": "poststratify"}
    if sample_rows_kept is not None:
        model["sample_rows_kept"] = sample_rows_kept
    if store_fit_metadata:
        # Persisting non-pickleable callables (e.g., lambdas/closures) breaks
        # serialization workflows for fitted objects. Require picklable
        # transformations when fit metadata storage is enabled.
        try:
            # @lint-ignore PYTHONPICKLEISBAD - serializability check only; no untrusted deserialization
            pickle.dumps(transformations_to_apply)
        except Exception as exc:
            raise ValueError(
                "`transformations` must be pickleable when "
                "store_fit_metadata=True. Pass store_fit_metadata=False to "
                "disable fit-artifact persistence for this run."
            ) from exc
        # Ordinary artifacts need only the ratio. Store the two masses where
        # rounding the ratio alone can lose otherwise representable weights.
        ratios_at_limit = cell_target_mass.ne(0) & (
            np.isinf(cell_ratios) | cell_ratios.abs().lt(np.finfo(float).tiny)
        )
        model.update(
            {
                "variables": variables,
                "variables_before_transformations": variables_before_transformations,
                "na_action": na_action,
                "strict_matching": strict_matching,
                "transformations": transformations_to_apply,
                "transformations_origin": transformations,
                "transformations_drop": transformations_drop,
                "weight_trimming_mean_ratio": weight_trimming_mean_ratio,
                "weight_trimming_percentile": weight_trimming_percentile,
                "keep_sum_of_weights": keep_sum_of_weights,
                "cell_weight_ratio": cell_ratios.rename("weight"),
                "escaped_cell_labels": True,
                "sample_cell_mass": cell_design_mass.loc[ratios_at_limit].copy(),
                "target_cell_mass": cell_target_mass.loc[ratios_at_limit].copy(),
                "training_sample_weights": original_sample_weights,
                "training_target_weights": original_target_weights,
                "sample_index": sample_df.index.copy(),
                "target_index": target_df.index.copy(),
                "store_fit_metadata": True,
            }
        )

    return {
        "weight": w,
        "model": model,
    }


# Private to ``balance``: callers should reach this through
# ``BalanceFrame.predict_weights()`` rather than importing it directly.
def _predict_weights_from_model(
    model: Dict[str, Any],
    sample_df: pd.DataFrame,
    sample_weights_full: pd.Series,
    target_df: pd.DataFrame,
    target_weights: pd.Series,
    is_transfer: bool,
) -> pd.Series:
    """Reconstruct poststratification weights from a stored fit-time model dict.

    Internal helper. The pure-math/model-driven core of
    ``BalanceFrame.predict_weights()`` for poststratify — callers should
    reach this through that public API rather than importing the helper
    directly. It takes plain DataFrames and Series for the scoring sample
    and target, plus the ``model`` dict persisted by :func:`poststratify`
    when ``store_fit_metadata=True``, and replays the stored cell-weight
    ratio surface on the scoring sample.

    Two modes:
    - ``is_transfer=False`` (in-place replay): the scoring frames must be
      the same rows that were fit; ``training_sample_weights`` and
      ``training_target_weights`` from ``model`` are used as the canonical
      fit-time weights, and the normalization target is the raw weight
      sum (replay is exact, no rescaling).
    - ``is_transfer=True`` (``data=...`` transfer): the scoring frames are
      a different sample/target. The stored cell ratios are applied to
      the scoring sample's design weights, then rescaled to the scoring
      target's total weight. A warning is emitted unconditionally
      because the stored cell ratios encode the *training* target's
      joint cell distribution; the scoring target's cell distribution
      is NOT re-fit.

    Args:
        model: Fitted poststratify model dict produced with
            ``store_fit_metadata=True``.
        sample_df: Scoring sample's covariate frame (full index,
            pre-transform). Must contain every column listed in
            ``model['variables_before_transformations']``.
        sample_weights_full: Scoring sample's design weights aligned to
            ``sample_df``'s full index.
        target_df: Scoring target's covariate frame (pre-transform).
            Must contain every column listed in
            ``model['variables_before_transformations']``.
        target_weights: Scoring target's design weights aligned to
            ``target_df``'s full index.
        is_transfer: ``True`` when called from
            ``BalanceFrame.predict_weights(data=...)``; ``False`` for
            in-place replay (``data=None``).

    Returns:
        Predicted weights as a ``pd.Series`` with
        ``sample_weights_full``'s index. For ``na_action='drop'``
        poststratify models, rows dropped during scoring are returned as
        ``NaN``.

    Raises:
        ValueError: If model metadata is missing/malformed, if the
            scoring frames are missing required covariates, if scoring
            rows fall in fit-time cells with zero mass (depending on
            ``strict_matching``), if in-place replay is requested
            without compatible fit-time design weights, or if transfer
            is requested with data-dependent fitted transformations.
    """
    required = (
        "variables",
        "variables_before_transformations",
        "na_action",
        "strict_matching",
        "transformations",
        "transformations_drop",
        "weight_trimming_mean_ratio",
        "weight_trimming_percentile",
        "keep_sum_of_weights",
        "cell_weight_ratio",
    )
    missing = [key for key in required if key not in model]
    if missing:
        raise ValueError(
            "Poststratify model is missing fit-time metadata "
            f"({missing}) for predict_weights(). "
            "Call BalanceFrame.fit(method='poststratify') or run "
            "poststratify(..., store_fit_metadata=True)."
        )

    variables = model.get("variables")
    input_variables = model.get("variables_before_transformations")
    if not isinstance(variables, list) or not all(
        isinstance(v, str) for v in variables
    ):
        raise ValueError(
            "Poststratify model has invalid 'variables' metadata for "
            "predict_weights()."
        )
    if not isinstance(input_variables, list) or not all(
        isinstance(v, str) for v in input_variables
    ):
        raise ValueError(
            "Poststratify model has invalid "
            "'variables_before_transformations' metadata for predict_weights()."
        )

    ratio_series = model.get("cell_weight_ratio")
    if not isinstance(ratio_series, pd.Series):
        raise ValueError(
            "Poststratify model is missing cell-weight ratio metadata for "
            "predict_weights()."
        )

    sample_weights = sample_weights_full
    if not is_transfer:
        training_sample_weights = model.get("training_sample_weights")
        if (
            not isinstance(training_sample_weights, pd.Series)
            or len(training_sample_weights) != len(sample_weights_full)
            or not training_sample_weights.index.equals(sample_weights_full.index)
        ):
            raise ValueError(
                "Poststratify predict_weights() requires compatible "
                "fit-time sample design weights in model['training_sample_weights']. "
                "Re-fit with BalanceFrame.fit(method='poststratify') and "
                "store_fit_metadata=True."
            )
        sample_weights = training_sample_weights

        training_target_weights = model.get("training_target_weights")
        if (
            not isinstance(training_target_weights, pd.Series)
            or len(training_target_weights) != len(target_weights)
            or not training_target_weights.index.equals(target_weights.index)
        ):
            raise ValueError(
                "Poststratify predict_weights() requires compatible "
                "fit-time target design weights in model['training_target_weights']. "
                "Re-fit with BalanceFrame.fit(method='poststratify') and "
                "store_fit_metadata=True."
            )
        target_weights = training_target_weights
    else:
        if "transformations_origin" not in model:
            raise ValueError(
                "Poststratify predict_weights(data=...) requires "
                "transformations_origin metadata to determine whether fitted "
                "transformations are safe to replay. Re-fit with "
                "BalanceFrame.fit(method='poststratify')."
            )
        transformations_origin = model.get("transformations_origin")
        balance_adjustment._reject_data_dependent_transfer(
            transformations_origin,
            method_name="poststratify",
            transformations_effective=model.get("transformations"),
        )
        logger.warning(
            "Poststratify predict_weights(data=...): replaying fitted "
            "poststratification cell ratios on a different sample is a "
            "transfer operation, not an exact fit. The stored cell ratios "
            "encode the *training* target's joint cell distribution; "
            "applying them to a new sample only produces weights "
            "calibrated to that *training* target, rescaled to the new "
            "target's total weight. The new target's cell distribution "
            "is NOT re-fit. Predictions are therefore only valid when "
            "(a) the scoring sample's joint distribution over the "
            "poststratification variables is similar to the training "
            "sample's, AND (b) the scoring target's cell distribution is "
            "similar to the training target's. Re-fit poststratify on "
            "the scoring sample/target for exact cell-distribution "
            "matching."
        )

    for column in input_variables:
        if column not in sample_df.columns or column not in target_df.columns:
            raise ValueError(
                "Poststratify predict_weights() cannot find required covariate "
                f"'{column}' in both sample and target."
            )
    sample_df = sample_df.loc[:, input_variables]
    target_df = target_df.loc[:, input_variables]

    na_action = cast(str, model.get("na_action", "add_indicator"))
    if na_action not in ("drop", "add_indicator"):
        raise ValueError(
            "Poststratify model has invalid na_action metadata "
            f"'{na_action}' for predict_weights()."
        )
    sample_df, sample_weights, _, target_weights, _, sample_rows_kept = (
        _apply_na_action_and_transformations(
            sample_df,
            sample_weights,
            target_df,
            target_weights,
            na_action=na_action,
            transformations=model["transformations"],
            transformations_drop=bool(model["transformations_drop"]),
            legacy_cell_columns=(
                None
                if model.get("escaped_cell_labels")
                else _missing_cell_columns(ratio_series.index, variables)
            ),
            is_transfer=is_transfer,
        )
    )
    for column in variables:
        if column not in sample_df.columns:
            raise ValueError(
                "Poststratify transform output is missing stored variable "
                f"'{column}' required for predict_weights()."
            )
    sample_df = sample_df.loc[:, variables]

    sample_cell_mass = model.get("sample_cell_mass")
    target_cell_mass = model.get("target_cell_mass")
    raw_weights, missing_ratio = _apply_cell_ratios(
        ratio_series.rename("_cell_ratio"),
        sample_df,
        variables,
        sample_weights,
        sample_cell_mass=(
            sample_cell_mass if isinstance(sample_cell_mass, pd.Series) else None
        ),
        target_cell_mass=(
            target_cell_mass if isinstance(target_cell_mass, pd.Series) else None
        ),
    )
    if bool(missing_ratio.any()):
        if bool(model.get("strict_matching", True)):
            raise ValueError(
                "Poststratify predict_weights() found sample cells missing from "
                "stored fit-time cell ratios. Re-fit with compatible cells or "
                "fit with strict_matching=False."
            )
        logger.warning(
            "Poststratify predict_weights() encountered sample cells missing from "
            "stored fit-time cell ratios; assigning zero weights to those rows."
        )
    raw_total = float(raw_weights.sum())
    target_total = float(target_weights.sum()) if is_transfer else raw_total
    if not np.isfinite(target_total):
        raise ValueError(
            "Poststratify predict_weights() cannot normalize to a non-finite "
            "target weight total."
        )
    if raw_total == 0.0:
        raise ValueError(
            "Poststratify predict_weights() produced zero total raw weights, "
            "so it cannot normalize to the requested target total. This usually "
            "means every scoring row fell in a missing or zero-mass fit-time cell."
        )

    trimmed = balance_adjustment._trim_weights_on_support(
        raw_weights,
        raw_weights.ne(0).to_numpy(dtype=bool),
        target_sum_weights=target_total,
        weight_trimming_mean_ratio=model["weight_trimming_mean_ratio"],
        weight_trimming_percentile=model["weight_trimming_percentile"],
        keep_sum_of_weights=bool(model["keep_sum_of_weights"]),
    )
    if sample_rows_kept is not None:
        trimmed = _restore_weights_at_retained_rows(
            trimmed, sample_weights_full.index, sample_rows_kept
        )
    return trimmed


def _apply_na_action_and_transformations(
    sample_df: pd.DataFrame,
    sample_weights: pd.Series,
    target_df: pd.DataFrame,
    target_weights: pd.Series,
    *,
    na_action: str,
    transformations: Union[Dict[str, Callable[..., Any]], str, None],
    transformations_drop: bool,
    resolve_default_transformations: bool = False,
    legacy_cell_columns: list[str] | None = None,
    is_transfer: bool = False,
) -> tuple[
    pd.DataFrame,
    pd.Series,
    pd.DataFrame,
    pd.Series,
    Union[Dict[str, Callable[..., Any]], str, None],
    np.ndarray | None,
]:
    """Apply poststratify's NA policy and transformations.

    ``"drop"`` drops incomplete rows before and after transforming; ``"add_indicator"``
    transforms first and fills ``"__NaN__"`` afterwards, because filling first
    turns numeric columns into ``object`` (so ``"default"`` would ``fct_lump``
    instead of ``quantize`` them). With ``resolve_default_transformations``,
    ``"default"`` is resolved to an explicit dict. Returns the processed
    frames and weights, the transformations applied, and the retained sample rows.
    """
    sample_rows_kept = None
    if na_action == "drop":
        sample_rows_kept = np.array(sample_df.notna().all(axis=1), dtype=bool)
        sample_df, sample_weights, target_df, target_weights = (
            balance_util._apply_na_action_to_frame_pair(
                sample_df, sample_weights, target_df, target_weights, na_action
            )
        )
        transformations = balance_adjustment._keep_constant_columns(
            (sample_df, target_df), transformations
        )

    if resolve_default_transformations and transformations == "default":
        transformations = balance_adjustment.default_transformations(
            (sample_df, target_df)
        )
    sample_df, target_df = balance_adjustment.apply_transformations(
        (sample_df, target_df),
        transformations=transformations,
        drop=transformations_drop,
    )

    if sample_rows_kept is not None:
        complete = np.asarray(sample_df.notna().all(axis=1), dtype=bool)
        sample_rows_kept[sample_rows_kept] = complete
        # pyrefly: ignore [invalid-argument]
        if not complete.all() or target_df.isna().any(axis=None):
            sample_df, sample_weights, target_df, target_weights = (
                balance_util._apply_na_action_to_frame_pair(
                    sample_df, sample_weights, target_df, target_weights, na_action
                )
            )
    else:
        if legacy_cell_columns is None:
            sample_df = _escape_literal_cell_columns(sample_df)
            target_df = _escape_literal_cell_columns(target_df)
        else:
            balance_adjustment._reject_ambiguous_legacy_cells(
                sample_df, target_df, legacy_cell_columns, is_transfer
            )
        sample_df, sample_weights, target_df, target_weights = (
            balance_util._apply_na_action_to_frame_pair(
                sample_df, sample_weights, target_df, target_weights, na_action
            )
        )
    return (
        sample_df,
        sample_weights,
        target_df,
        target_weights,
        transformations,
        sample_rows_kept,
    )


def _variables_from_formula(
    sample_df: pd.DataFrame,
    target_df: pd.DataFrame,
    formula: Union[str, List[str]],
) -> List[str]:
    """Resolve a post-stratification variable list from formula snippets."""
    if not isinstance(formula, (str, list)):
        raise ValueError("`formula` must be a string or list of strings.")

    formulas: List[str] = [formula] if isinstance(formula, str) else formula
    if len(formulas) == 0:
        raise ValueError("`formula` must contain at least one formula string.")

    common_columns = set(sample_df.columns).intersection(set(target_df.columns))
    common_columns_ordered = [c for c in sample_df.columns if c in common_columns]
    variables: List[str] = []
    dot_pattern = re.compile(r"(?<![A-Za-z0-9_])\.(?![A-Za-z0-9_])")

    for formula_item in formulas:
        if not isinstance(formula_item, str):
            raise ValueError("Each element of `formula` must be a string.")

        item = formula_item.strip()
        if len(item) == 0:
            raise ValueError("Formula items must be non-empty strings.")

        # Poststratify defines cells by the joint distribution of all selected
        # variables. Additive ('+') and mixed ('*') operators would therefore
        # behave identically to ':' and are rejected to prevent silent
        # semantic confusion. Raking, unlike poststratify, operates on
        # marginals and should accept '+' and '*' when it gains `formula=`.
        # We check the user-provided RHS (post `~`, pre `.` expansion) so that
        # our own '+' injection during dot expansion is not flagged.
        rhs_for_check = item.split("~", 1)[1] if "~" in item else item
        for forbidden_op in ("+", "*"):
            if forbidden_op in rhs_for_check:
                raise ValueError(
                    f"Poststratify formula operator '{forbidden_op}' is not "
                    "supported. Poststratify defines cells by the joint "
                    "distribution of the specified variables, so '+' "
                    "(additive) and '*' (main + interaction) would be "
                    "semantically identical to ':' here. Use ':' (e.g., "
                    "'a:b:c'), '.' (all common columns), '-' (exclude), or "
                    "pass `variables=[...]`. Note: raking, which operates "
                    "on marginals, will support '+' and '*' when it gains "
                    "a `formula=` argument."
                )

        if item == ".":
            for col in common_columns_ordered:
                if col not in variables:
                    variables.append(col)
            continue

        if dot_pattern.search(item):
            if len(common_columns_ordered) == 0:
                raise ValueError(
                    "Cannot expand '.' in `formula` because sample and target share no columns."
                )
            expanded = " + ".join(common_columns_ordered)
            item = dot_pattern.sub(f"({expanded})", item)

        formula_for_parse = item if "~" in item else f"~ {item}"
        model_desc = ModelDesc.from_formula(formula_for_parse)
        for term in model_desc.rhs_termlist:
            for factor in term.factors:
                code = getattr(factor, "code", str(factor)).strip()
                if code in common_columns:
                    if code not in variables:
                        variables.append(code)
                    continue

                if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", code):
                    raise ValueError(
                        f"Variable '{code}' from `formula` is not present in both sample and target."
                    )

                raise ValueError(
                    "Unsupported poststratify formula term "
                    f"'{code}'. Use raw column names joined by ':' "
                    "(e.g., 'a:b') or pass `variables=[...]`."
                )

    if len(variables) == 0:
        raise ValueError(
            "Could not resolve poststratification variables from `formula`."
        )

    return variables
