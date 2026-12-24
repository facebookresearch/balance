# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.


"""BalanceFrame: workflow orchestrator for survey/observational data reweighting.

Pairs a responder SampleFrame with a target SampleFrame and exposes an
immutable adjust() method that returns a new, weight-augmented BalanceFrame.
"""

from __future__ import annotations

import collections
import copy
import logging
import warnings
from copy import deepcopy
from typing import Any, Callable, cast, Literal, overload, TYPE_CHECKING

import numpy as np
import pandas as pd
from balance import adjustment as balance_adjustment, util as balance_util
from balance.adjustment import _find_adjustment_method
from balance.csv_utils import to_csv_with_defaults
from balance.sample_frame import SampleFrame
from balance.stats_and_plots import weights_stats
from balance.summary_utils import _build_diagnostics, _build_summary
from balance.typing import FilePathOrBuffer
from balance.util import (
    _assert_type,
    _detect_high_cardinality_features,
    HighCardinalityFeature,
)
from balance.utils.data_transformation import _restore_weights_at_retained_rows
from balance.utils.file_utils import _to_download
from balance.utils.model_matrix import build_design_matrix
from balance.weighting_methods.ipw import _restore_dropped_rows

if TYPE_CHECKING:
    from typing import Self

    from balance.balancedf_class import BalanceDFSource  # noqa: F401

# The set of string method names accepted by _find_adjustment_method.
_AdjustmentMethodStr = Literal["cbps", "ipw", "null", "poststratify", "rake"]

logger: logging.Logger = logging.getLogger(__package__)


class _CallableBool:
    """A bool-like value that is also callable, for backward-compatible property migration.

    This allows properties like ``has_target`` and ``is_adjusted`` to work
    both as a property and as a method call::

        # Both forms are equivalent:
        if bf.has_target:     # property-style (preferred)
            ...
        if bf.has_target():   # method-call-style (backward compat)
            ...

    This dual-use pattern was introduced so that code written against the
    old ``Sample.has_target()`` method continues to work after the migration
    to a property on ``BalanceFrame``.

    Args:
        value: The boolean value to wrap.

    Examples:
        >>> cb = _CallableBool(True)
        >>> bool(cb)
        True
        >>> cb()
        True
    """

    __slots__ = ("_value",)

    def __init__(self, value: bool) -> None:
        self._value: bool = value

    def __bool__(self) -> bool:
        return self._value

    def __call__(self) -> bool:
        return self._value

    def __repr__(self) -> str:
        return repr(self._value)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, bool):
            return self._value == other
        if isinstance(other, _CallableBool):
            return self._value == other._value
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self._value)

    def __mul__(self, other: object) -> object:
        return self._value * other  # pyre-ignore[58]

    def __rmul__(self, other: object) -> object:
        return other * self._value  # pyre-ignore[58]


class BalanceFrame:
    """A pairing of responder and target SampleFrames for survey weighting.

    BalanceFrame holds two :class:`SampleFrame` instances — *responders*
    (the sample to be reweighted) and *target* (the population benchmark) —
    and provides methods for adjusting responder weights and computing
    diagnostics.

    BalanceFrame is **immutable by convention**: :meth:`adjust` returns a
    *new* BalanceFrame rather than modifying the existing one.  This makes
    it safe to keep a reference to the pre-adjustment state.

    Construct a BalanceFrame with ``BalanceFrame(sample=..., target=...)``.

    - :attr:`~balance.balance_frame.BalanceFrame.responders` gives the responder sample.
    - :attr:`~balance.balance_frame.BalanceFrame.target` gives the target population.
    - :attr:`~balance.balance_frame.BalanceFrame.is_adjusted` reports whether the
      responder weights have been adjusted.

    Examples:
        >>> import pandas as pd
        >>> from balance.sample_frame import SampleFrame
        >>> from balance.balance_frame import BalanceFrame
        >>> resp = SampleFrame.from_frame(
        ...     pd.DataFrame({"id": [1, 2], "x": [10.0, 20.0], "weight": [1.0, 1.0]}))
        >>> tgt = SampleFrame.from_frame(
        ...     pd.DataFrame({"id": [3, 4], "x": [15.0, 25.0], "weight": [1.0, 1.0]}))
        >>> bf = BalanceFrame(sample=resp, target=tgt)
        >>> bf.is_adjusted
        False
        >>> adjusted = bf.adjust(method="ipw")
        >>> adjusted.is_adjusted
        True
        >>> bf.is_adjusted  # original unchanged
        False
    """

    _adjustment_model: dict[str, Any] | None = None

    def _sync_sampleframe_state_from_responder(self, responder: SampleFrame) -> None:
        """Sync inherited SampleFrame fields from a responder SampleFrame.

        This is only needed when ``self`` is also a ``SampleFrame`` (e.g.
        ``Sample`` via multiple inheritance), so inherited SampleFrame
        properties stay consistent with ``_sf_sample``.
        """
        if isinstance(self, SampleFrame):
            self._df = responder._df
            self._id_column_name = responder._id_column_name
            self._column_roles = responder._column_roles
            self._weight_column_name = responder._weight_column_name
            self._weight_metadata = responder._weight_metadata
            self._prediction_metadata = responder._prediction_metadata
            self._outcome_model = responder._outcome_model
            self._df_dtypes = responder._df_dtypes

    def _replace_responder(self, responder: SampleFrame) -> None:
        """Replace the responder while retaining its original adjustment status."""
        if self._sf_sample_pre_adjust is self._sf_sample:
            self._sf_sample_pre_adjust = responder
        self._sf_sample = responder
        self._sync_sampleframe_state_from_responder(responder)

    def _detach_responder_from_target(self) -> None:
        """Copy a responder frame that is also the target before mutating it."""
        if self._sf_sample is self._sf_target:
            self._replace_responder(deepcopy(self._sf_sample))

    @staticmethod
    def _copy_adjustment_history_from(
        source: Any, *, deep: bool = False
    ) -> list[dict[str, Any]]:
        """Return adjustment history copied from *source*.

        Older objects, tests, or deserialized instances may not have the
        private attribute yet; those are treated as having no history.

        ``deep=False`` (default) performs an inexpensive structural copy of the
        history list and per-entry dictionaries while preserving model object
        references. This is suitable for internal object construction paths and
        avoids eagerly duplicating large fitted artifacts.

        ``deep=True`` is intended for public read boundaries. It tries to deep
        copy each entry, but gracefully falls back to a shallow per-entry copy
        when model artifacts are not deepcopy-safe.
        """
        history = getattr(source, "_adjustment_history", [])
        if not isinstance(history, list):
            return []

        copied: list[dict[str, Any]] = []
        for entry in history:
            if not isinstance(entry, dict):
                continue
            if deep:
                try:
                    copied.append(cast(dict[str, Any], copy.deepcopy(entry)))
                    continue
                except (TypeError, RuntimeError, copy.Error):
                    # Best-effort fallback: copy the entry dict and also
                    # copy nested model mappings to keep caller mutations
                    # from leaking back into internal state.
                    fallback = dict(entry)
                    model_obj = fallback.get("model")
                    if isinstance(model_obj, dict):
                        fallback["model"] = dict(model_obj)
                    copied.append(fallback)
                    continue
            copied.append(dict(entry))
        return copied

    def _clear_adjustment_state(self) -> None:
        """Clear fitted adjustment state and its chronological history."""
        self._adjustment_model = None
        self._adjustment_history = []
        self._links.pop("unadjusted", None)

    def _append_adjustment_history_entry(self, method: str, model: Any) -> None:
        """Append one adjustment-history entry.

        The model payload is stored by reference to avoid expensive deep copies
        of large fitted artifacts (estimators/matrices). Public callers should
        use :attr:`adjustment_history`, which returns a copied view.
        """
        if not hasattr(self, "_adjustment_history"):
            self._adjustment_history = []
        self._adjustment_history.append({"method": method, "model": model})

    @property
    def _df_dtypes(self) -> pd.Series | None:
        """Original dtypes, delegated to ``_sf_sample._df_dtypes``."""
        return self._sf_sample._df_dtypes

    @_df_dtypes.setter
    def _df_dtypes(self, value: pd.Series | None) -> None:
        self._sf_sample._df_dtypes = value

    @property
    def id_series(self) -> pd.Series | None:
        """The id column as a Series, delegated to ``_sf_sample``."""
        return self._sf_sample.id_series

    @property
    def id_column(self) -> str | None:
        """The id column name, delegated to ``_sf_sample``.

        Changed in 0.20.0 to return the name (str) instead of data (pd.Series).
        Use :attr:`id_series` for data.
        """
        return self._sf_sample._id_column_name

    @property
    def _weight_column_name(self) -> str | None:
        """Active weight name, delegated to the canonical responder frame."""
        return self._sf_sample._weight_column_name

    @_weight_column_name.setter
    def _weight_column_name(self, value: str | None) -> None:
        self._sf_sample._weight_column_name = value

    @property
    def weight_series(self) -> pd.Series | None:
        """The active weight as a Series, delegated to ``_sf_sample``."""
        try:
            return self._sf_sample.weight_series
        except ValueError:
            return None

    # --- Property descriptors backed by _sf_sample ---

    @property
    def _df(self) -> pd.DataFrame:
        """The internal DataFrame, delegated to ``_sf_sample._df``."""
        return self._sf_sample._df

    @_df.setter
    def _df(self, value: pd.DataFrame | None) -> None:
        if value is None:
            raise ValueError(
                "Cannot set _df to None. A BalanceFrame must always have a "
                "backing DataFrame."
            )
        self._sf_sample._df = value

    @property
    def _outcome_columns(self) -> pd.DataFrame | None:
        """Outcome columns as a DataFrame, delegated to ``_sf_sample``."""
        outcome_cols = self._sf_sample._column_roles.get("outcomes", [])
        if not outcome_cols:
            return None
        return self._sf_sample._df[outcome_cols]

    @_outcome_columns.setter
    def _outcome_columns(self, value: pd.DataFrame | None) -> None:
        if value is None:
            self._sf_sample._column_roles["outcomes"] = []
        else:
            self._sf_sample._column_roles["outcomes"] = value.columns.tolist()

    @property
    def _outcomes_hat_columns(self) -> pd.DataFrame | None:
        """outcomes_hat columns as a DataFrame, delegated to ``_sf_sample``.

        Satisfies the ``BalanceDFSource`` protocol.  Delegates to the wrapped
        responder SampleFrame so there is a single source of truth (mirrors
        how :attr:`_outcome_columns` reads through to ``_sf_sample``).
        """
        return self._sf_sample._outcomes_hat_columns

    @property
    def df_outcomes_hat(self) -> pd.DataFrame | None:
        """Predicted-outcome (Y_hat) columns from the responder, or None."""
        return self._sf_sample.df_outcomes_hat

    @property
    def outcome_model(self) -> dict[str, Any] | None:
        """The fitted outcome-model dict, delegated to ``_sf_sample``.

        Single source of truth: the outcome model lives on the wrapped
        responder SampleFrame (``_sf_sample._outcome_model``), so it rides
        along whenever ``_sf_sample`` is deep-copied (e.g. by :meth:`adjust`)
        and a :class:`~balance.sample_class.Sample` — which is both a
        BalanceFrame and a SampleFrame — never reports a stale inherited copy.
        Mirrors how :attr:`_outcome_columns` / :attr:`df_outcomes_hat` read
        through to ``_sf_sample``, and parallels :attr:`model` (the *weighting*
        model) for the outcome-modelling axis.

        Returns:
            dict[str, Any] | None: The stored ``_outcome_model`` dict from the
            responder, or ``None`` if no outcome model has been fit.

        Examples:
            >>> import pandas as pd
            >>> from balance.sample_frame import SampleFrame
            >>> from balance.balance_frame import BalanceFrame
            >>> resp = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [1, 2], "x": [10.0, 20.0],
            ...                   "y": [1.0, 0.0], "weight": [1.0, 1.0]}),
            ...     outcome_columns=["y"])
            >>> tgt = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [3, 4], "x": [15.0, 25.0], "weight": [1.0, 1.0]}))
            >>> bf = BalanceFrame(sample=resp, target=tgt)
            >>> bf.outcome_model is None
            True
        """
        return self._sf_sample._outcome_model

    @property
    def _ignored_column_names(self) -> list[str]:
        """Ignored column names, delegated to ``_sf_sample.ignored_columns``."""
        return self._sf_sample._column_roles.get("ignored", [])

    @_ignored_column_names.setter
    def _ignored_column_names(self, value: list[str] | None) -> None:
        self._sf_sample._column_roles["ignored"] = list(value) if value else []

    @property
    def df_ignored(self) -> pd.DataFrame | None:
        """Ignored columns from the responder SampleFrame, or None."""
        return self._sf_sample.df_ignored

    def __new__(
        cls,
        sample: SampleFrame | None = None,
        target: SampleFrame | None = None,
    ) -> Self:
        """Build the frame before invoking a subclass initializer."""
        if sample is not None:
            return cls._create(sample=sample, target=target)
        if target is not None:
            raise TypeError(
                "BalanceFrame requires at least a 'sample' argument. "
                "Usage: BalanceFrame(sample=sf1) or "
                "BalanceFrame(sample=sf1, target=sf2)"
            )
        # Copy and pickle can allocate an instance before restoring its fields.
        return object.__new__(cls)

    def __init__(
        self,
        sample: SampleFrame | None = None,
        target: SampleFrame | None = None,
    ) -> None:
        """Create a BalanceFrame from responder and target SampleFrames.

        Args:
            sample: The responder / sample data.
            target: The target / population data.

        Raises:
            TypeError: If *sample* or *target* is not a SampleFrame.
            ValueError: If *sample* and *target* share no covariate
                columns.
        """
        # _create initializes the frame before Python calls __init__ again.
        if sample is None or "_sf_sample" in self.__dict__:
            return
        if not isinstance(sample, SampleFrame):
            raise TypeError(
                f"'sample' must be a SampleFrame, got {type(sample).__name__}"
            )
        if target is not None and not isinstance(target, SampleFrame):
            raise TypeError(
                f"'target' must be a SampleFrame, got {type(target).__name__}"
            )

        self._sf_sample_pre_adjust: SampleFrame = sample
        self._sf_sample: SampleFrame = sample
        self._sf_target: SampleFrame | None = target
        self._adjustment_model = None
        self._adjustment_history: list[dict[str, Any]] = []
        # Target links may retain richer BalanceFrame objects for compatibility.
        self._links: dict[str, Any] = collections.defaultdict(list)
        if target is not None:
            self._links["target"] = target

        # When the instance is also a SampleFrame (e.g., Sample inherits
        # from both BalanceFrame and SampleFrame), copy SampleFrame state
        # so that inherited SampleFrame properties work on the instance.
        self._sync_sampleframe_state_from_responder(sample)

        if target is not None:
            self._validate_covariate_overlap(sample, target)

    @classmethod
    def _create(
        cls,
        sample: SampleFrame,
        target: SampleFrame | None = None,
    ) -> Self:
        """Build a validated frame without calling subclass constructors."""
        if sample is None:
            raise TypeError("'sample' must be a SampleFrame, got NoneType")
        instance = object.__new__(cls)
        BalanceFrame.__init__(instance, sample, target)
        return instance

    @staticmethod
    def _validate_covariate_overlap(
        responders: SampleFrame, target: SampleFrame
    ) -> None:
        """Check that responders and target share at least one covariate.

        When both have no covariates (outcome-only comparison), a warning
        is issued instead of raising.

        Raises:
            ValueError: If both have covariates but share none.
        """
        resp_covars = set(responders.covar_columns)
        target_covars = set(target.covar_columns)
        overlap = resp_covars & target_covars
        if len(overlap) == 0:
            if len(resp_covars) == 0 and len(target_covars) == 0:
                # Both have no covariates — legitimate for outcome-only use.
                logger.warning(
                    "Both responders and target have no covariate columns. "
                    "adjust() will not be available."
                )
                return
            raise ValueError(
                "Responders and target share no covariate columns. "
                f"Responder covariates: {sorted(resp_covars)}, "
                f"target covariates: {sorted(target_covars)}"
            )
        if overlap != resp_covars or overlap != target_covars:
            logger.warning(
                "Responders and target have different covariate columns. "
                f"Using {len(overlap)} common variable(s): {sorted(overlap)}. "
                f"Responder-only: {sorted(resp_covars - overlap)}, "
                f"target-only: {sorted(target_covars - overlap)}."
            )

    # --- Properties ---

    @property
    def df_responders(self) -> pd.DataFrame:
        """The responder data as a DataFrame."""
        return self._sf_sample.df

    @property
    def df_target(self) -> pd.DataFrame | None:
        """The target data as a DataFrame, or None if not yet set."""
        if self._sf_target is None:
            return None
        return self._sf_target.df

    @property
    def df_responders_unadjusted(self) -> pd.DataFrame:
        """The original (pre-adjustment) responder data as a DataFrame."""
        return self._sf_sample_pre_adjust.df

    # --- Backward-compat aliases (to be removed in a future diff) ---

    @property
    def responders(self) -> SampleFrame:
        """Alias for ``_sf_sample`` (backward compat, will be removed)."""
        return self._sf_sample

    @property
    def target(self) -> SampleFrame | None:
        """Alias for ``_sf_target`` (backward compat, will be removed)."""
        return self._sf_target

    @property
    def unadjusted(self) -> SampleFrame | None:
        """Alias for ``_sf_sample_pre_adjust`` if adjusted, else None (backward compat)."""
        if self.is_adjusted:
            return self._sf_sample_pre_adjust
        return None

    @property
    def has_target(self) -> _CallableBool:
        """Whether this BalanceFrame has a target population set.

        Returns a dual-use ``_CallableBool``: both ``bf.has_target`` and
        ``bf.has_target()`` work (the latter for backward compatibility).

        Examples:
            >>> import pandas as pd
            >>> from balance.sample_frame import SampleFrame
            >>> from balance.balance_frame import BalanceFrame
            >>> resp = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [1, 2], "x": [10.0, 20.0], "weight": [1.0, 1.0]}))
            >>> bf = BalanceFrame(sample=resp)
            >>> bf.has_target
            False
            >>> tgt = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [3, 4], "x": [15.0, 25.0], "weight": [1.0, 1.0]}))
            >>> bf.set_target(tgt)
            >>> bf.has_target
            True
        """
        links = getattr(self, "_links", None)
        return _CallableBool(
            self._sf_target is not None or (links is not None and "target" in links)
        )

    def set_target(
        self, target: BalanceFrame | SampleFrame, inplace: bool | None = None
    ) -> Self:
        """Set or replace the target population.

        When *target* is a BalanceFrame (or subclass such as Sample), a deep
        copy of ``self`` is returned with the target set (immutable pattern).
        When *target* is a raw SampleFrame, the behaviour depends on
        *inplace*: True mutates self, False returns a new BalanceFrame.

        Args:
            target: The target population — a BalanceFrame/Sample or a
                SampleFrame.
            inplace: If True, mutates self (only valid for SampleFrame
                targets). If False, returns a new copy. Defaults to None
                which auto-selects: copy for BalanceFrame targets, inplace
                for SampleFrame targets.

        Returns:
            BalanceFrame with the new target set.

        Raises:
            TypeError / ValueError: If *target* is not a BalanceFrame or
                SampleFrame, or if they share no covariate columns.

        Examples:
            >>> import pandas as pd
            >>> from balance.sample_frame import SampleFrame
            >>> from balance.balance_frame import BalanceFrame
            >>> resp = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [1, 2], "x": [10.0, 20.0], "weight": [1.0, 1.0]}))
            >>> tgt = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [3, 4], "x": [15.0, 25.0], "weight": [1.0, 1.0]}))
            >>> bf = BalanceFrame(sample=resp)
            >>> bf.set_target(tgt)
            >>> bf.has_target()
            True
        """
        if isinstance(target, BalanceFrame):
            # BalanceFrame / Sample path: return a deep copy (immutable)
            new_copy = deepcopy(self)
            BalanceFrame._validate_covariate_overlap(
                new_copy._sf_sample_pre_adjust, target._sf_sample
            )
            if new_copy.is_adjusted:
                logger.warning(
                    "Replacing target on an adjusted object resets responder "
                    "weights to pre-adjust values and discards current "
                    "adjustment results on the returned copy."
                )
                # Preserve a fitted outcome model across the responder reset:
                # outcomes_hat = ĝ(X) is weight-invariant, so a model fit before
                # OR after adjust() must survive replacing the target.
                preserved_model = new_copy._sf_sample._outcome_model
                new_copy._sf_sample = new_copy._sf_sample_pre_adjust
                if preserved_model is not None:
                    new_copy._sf_sample._outcome_model = preserved_model
                new_copy._clear_adjustment_state()
            new_copy._links["target"] = target
            new_copy._sf_target = target._sf_sample
            new_copy._sync_sampleframe_state_from_responder(new_copy._sf_sample)
            return new_copy

        if isinstance(target, SampleFrame):
            # SampleFrame path: default inplace=True for backward compat
            if inplace is None:
                inplace = True
            BalanceFrame._validate_covariate_overlap(self._sf_sample, target)

            if inplace:
                if self.is_adjusted:
                    logger.warning(
                        "Replacing target on an adjusted object resets responder "
                        "weights to pre-adjust values and discards current "
                        "adjustment results. Pass inplace=False to return a new "
                        "object and keep the current adjusted state on this "
                        "instance."
                    )
                self._sf_target = target
                self._links["target"] = target
                # Preserve a fitted outcome model across the responder reset:
                # outcomes_hat = ĝ(X) is weight-invariant, so a model fit before
                # OR after adjust() must survive replacing the target.
                preserved_model = self._sf_sample._outcome_model
                # Reset adjustment state — old adjustment is no longer valid.
                self._sf_sample = self._sf_sample_pre_adjust
                if preserved_model is not None:
                    self._sf_sample._outcome_model = preserved_model
                self._clear_adjustment_state()
                self._sync_sampleframe_state_from_responder(self._sf_sample)
                return self
            else:
                # Preserve a fitted outcome model (weight-invariant ĝ(X)) that
                # may live only on the current responder — e.g. one fit AFTER
                # adjust(), which is absent from _sf_sample_pre_adjust.
                preserved_model = self._sf_sample._outcome_model
                new_frame = type(self)._create(
                    sample=copy.deepcopy(self._sf_sample_pre_adjust),
                    target=target,
                )
                if preserved_model is not None:
                    new_frame._sf_sample._outcome_model = preserved_model
                    new_frame._sync_sampleframe_state_from_responder(
                        new_frame._sf_sample
                    )
                return new_frame

        raise TypeError("A target, a Sample object, must be specified")

    def set_as_pre_adjust(self, *, inplace: bool = False) -> Self:
        """Set the current responder state as the new pre-adjust baseline.

        This "locks in" the current responder weights (which may already be
        adjusted and/or trimmed) as the baseline for future diagnostics and
        subsequent adjustments.

        Args:
            inplace: If True, mutate this object and return it. If False
                (default), return a new object with a deep-copied responder
                frame and reset baseline.

        Returns:
            BalanceFrame with ``_sf_sample_pre_adjust`` reset to the current
            responder SampleFrame state. In copy mode (``inplace=False``),
            only the responder frame is deep-copied and used to construct a new
            object (the full ``_links`` graph is not deep-copied). In inplace
            mode, the baseline is set to the existing responder
            frame object so baseline/current share identity, matching
            unadjusted-object semantics elsewhere in the API.
            Any current adjustment model is cleared because the object is no
            longer considered adjusted after this operation.

        Examples:
            >>> import pandas as pd
            >>> from balance.sample_frame import SampleFrame
            >>> from balance.balance_frame import BalanceFrame
            >>> resp = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [1, 2], "x": [10.0, 20.0], "weight": [1.0, 1.0]}))
            >>> tgt = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [3, 4], "x": [15.0, 25.0], "weight": [1.0, 1.0]}))
            >>> adjusted = BalanceFrame(sample=resp, target=tgt).adjust(method="null")
            >>> baseline_locked = adjusted.set_as_pre_adjust()  # copy mode
            >>> baseline_locked.is_adjusted
            False
            >>> _ = adjusted.set_as_pre_adjust(inplace=True)  # inplace mode
        """
        if inplace:
            bf = self
            frozen = bf._sf_sample
        else:
            frozen = copy.deepcopy(self._sf_sample)
            bf = type(self)._create(sample=frozen, target=self._sf_target)
            # Preserve a richer target link (e.g., BalanceFrame/Sample object)
            # when present on the original.
            if "target" in self._links:
                bf._links["target"] = self._links["target"]
        bf._sf_sample_pre_adjust = frozen
        bf._sf_sample = frozen
        bf._clear_adjustment_state()
        bf._sync_sampleframe_state_from_responder(frozen)
        return bf

    @property
    def is_adjusted(self) -> _CallableBool:
        """Whether this BalanceFrame has been adjusted.

        Returns a ``_CallableBool`` so both ``bf.is_adjusted`` (property)
        and ``bf.is_adjusted()`` (legacy call) work.

        For compound adjustments (calling ``adjust()`` multiple times),
        ``is_adjusted`` is True after the first adjustment and remains True
        for all subsequent adjustments.  The original unadjusted baseline is
        always preserved in ``_sf_sample_pre_adjust``.
        """
        return _CallableBool(self._sf_sample is not self._sf_sample_pre_adjust)

    # --- Adjustment ---

    def _resolve_adjustment_function(
        self, method: str | Callable[..., Any]
    ) -> Callable[..., Any]:
        """Resolve a weighting method string or callable to a function.

        Args:
            method: A string naming a built-in method or a callable.

        Returns:
            The resolved adjustment function.

        Raises:
            ValueError: If *method* is not a valid string or callable.
        """
        if isinstance(method, str):
            return _find_adjustment_method(cast(_AdjustmentMethodStr, method))
        if callable(method):
            return method
        raise ValueError(
            "'method' must be a string naming a weighting method or a callable"
        )

    def _get_covars(
        self,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Get covariate DataFrames for responders and target.

        Returns:
            A (responder_covars, target_covars) tuple of DataFrames.

        Raises:
            ValueError: If no target is set.
        """
        if self._sf_target is None:
            raise ValueError("Cannot get covars without a target population.")
        return self._sf_sample.df_covars, self._sf_target.df_covars

    def _build_adjusted_frame(
        self,
        result: dict[str, Any],
        method: str | Callable[..., Any],
    ) -> Self:
        """Construct a new BalanceFrame with adjusted weights.

        Args:
            result: The dict returned by the weighting function, containing
                at least ``"weight"`` and optionally ``"model"``.
            method: The original method argument (string or callable).

        Returns:
            A new, adjusted BalanceFrame (or subclass instance if called on
            a subclass).
        """
        new_responders = copy.deepcopy(self._sf_sample)
        method_name = (
            method
            if isinstance(method, str)
            else getattr(method, "__name__", str(method))
        )

        # --- Unified weight history tracking ---
        #
        # After each adjustment the SampleFrame accumulates weight columns:
        #
        #   | After        | Weight columns                                    | Active   |
        #   |--------------|---------------------------------------------------|----------|
        #   | Before adj.  | weight                                            | weight   |
        #   | 1st adjust   | weight, weight_pre_adjust, weight_adjusted_1      | weight   |
        #   | 2nd adjust   | weight, weight_pre_adjust, weight_adjusted_1, _2  | weight   |
        #   | 3rd adjust   | ... weight_adjusted_1, _2, _3                     | weight   |
        #
        # * weight_pre_adjust — frozen copy of original design weights (first adj only)
        # * weight_adjusted_N — output of the Nth adjustment step
        # * weight — always overwritten with the latest adjusted values
        original_weight_name = str(_assert_type(self.weight_series).name)

        # On first adjustment: freeze the original design weights as
        # "weight_pre_adjust" so the full history is in one SampleFrame.
        if "weight_pre_adjust" not in new_responders._df.columns:
            new_responders.add_weight_column(
                "weight_pre_adjust",
                new_responders._df[original_weight_name].copy(),
            )

        # Find next global action number (shared counter across adjusted/trimmed).
        n = new_responders._next_weight_action_number()
        adj_col_name = f"weight_adjusted_{n}"

        adjusted_weights = result["weight"]
        row_model = result.get("model")
        if (
            isinstance(row_model, dict)
            and row_model.get("method") in ("ipw", "cbps", "rake", "poststratify")
            and row_model.get("sample_rows_kept") is not None
        ):
            adjusted_weights = _restore_weights_at_retained_rows(
                adjusted_weights,
                new_responders._df.index,
                row_model["sample_rows_kept"],
            )

        # Preserve the same label alignment in the history and active columns.
        history_weights = adjusted_weights
        responder_index = new_responders._df.index
        if (
            isinstance(adjusted_weights, pd.Series)
            and len(adjusted_weights) == len(responder_index)
            and not adjusted_weights.index.equals(responder_index)
        ):
            history_weights = adjusted_weights.reindex(responder_index)
        new_responders.add_weight_column(
            adj_col_name,
            history_weights,
            metadata={
                "method": method_name,
                "adjusted": True,
                "model": result.get("model", {}),
            },
        )

        # Overwrite the original weight column with the new adjusted values,
        # so the active weight column always keeps its original name.
        # use_index=True lets na_action="drop" (which returns fewer weights)
        # fill dropped rows with NaN; set_weights warns about missing indices.
        new_responders.set_weights(adjusted_weights, use_index=True)

        # TODO: The weight history columns (weight_pre_adjust, weight_adjusted_1,
        # weight_adjusted_2, ...) make _sf_sample_pre_adjust redundant.  Once all
        # consumers are updated to read weight_pre_adjust instead,
        # _sf_sample_pre_adjust can be removed entirely.

        # Use type(self) so subclasses (e.g. Sample) get their own type back.
        new_bf = type(self)._create(
            sample=new_responders,
            target=self._sf_target,
        )
        # Point _sf_sample_pre_adjust to the original (pre-adjustment) data.
        # For compound adjustments this is always the *very first* baseline,
        # so diagnostics (asmd_improvement, summary) show total improvement.
        new_bf._sf_sample_pre_adjust = self._sf_sample_pre_adjust
        # Always link back to the original unadjusted BalanceFrame so that
        # 3-way comparisons (adjusted vs original vs target) span the full
        # adjustment chain, not just the last step.
        if "unadjusted" in self._links:
            new_bf._links["unadjusted"] = self._links["unadjusted"]
        else:
            new_bf._links["unadjusted"] = self
        if "target" in self._links:
            new_bf._links["target"] = self._links["target"]

        raw_model = result.get("model")
        # Defensive copy: the weighting function may retain a reference to the
        # dict it returned, so mutating it here could cause surprising side effects.
        new_bf._adjustment_model = (
            dict(raw_model) if isinstance(raw_model, dict) else raw_model
        )
        # Preserve the raw model's method name (e.g. "null_adjustment") when
        # present; only set a fallback when the model doesn't include one.
        adj_model = new_bf._adjustment_model
        if isinstance(adj_model, dict):
            adj_model.setdefault("method", method_name)
            if adj_model.get("method") == "ipw":
                # Accept older stored IPW model dicts that used fit_* aliases,
                # while new ipw(...) output only emits the canonical training_*
                # keys documented for 0.22.0 onward.
                fit_sample_weights = adj_model.get("fit_sample_weights")
                if isinstance(fit_sample_weights, pd.Series):
                    adj_model.setdefault("training_sample_weights", fit_sample_weights)
                adj_model.pop("fit_sample_weights", None)
                fit_target_weights = adj_model.get("fit_target_weights")
                if new_bf._sf_target is not None and isinstance(
                    fit_target_weights, pd.Series
                ):
                    adj_model.setdefault("training_target_weights", fit_target_weights)
                adj_model.pop("fit_target_weights", None)
        effective_method_name = (
            str(adj_model.get("method")) if isinstance(adj_model, dict) else method_name
        )
        new_bf._adjustment_history = self._copy_adjustment_history_from(
            self, deep=False
        )
        new_bf._append_adjustment_history_entry(
            effective_method_name, new_bf._adjustment_model
        )
        return new_bf

    def adjust(
        self,
        target: BalanceFrame | None = None,
        method: str | Callable[..., Any] = "ipw",
        *args: Any,
        **kwargs: Any,
    ) -> Self:
        """Adjust responder weights to match the target. Returns a NEW BalanceFrame.

        The original BalanceFrame is not modified (immutable pattern).  The
        returned BalanceFrame has ``is_adjusted == True`` and the pre-adjustment
        responders stored in :attr:`unadjusted`.

        The active weight column always keeps its original name (e.g.,
        ``"weight"``).  Its values are overwritten with the new adjusted
        weights.  The full weight history is tracked via additional columns:

        .. list-table:: Weight columns after each adjustment
           :header-rows: 1

           * - After
             - Weight columns in ``responders``
             - Active (``"weight"``)
           * - Before adjust
             - ``weight``
             - original design weights
           * - 1st adjust
             - ``weight``, ``weight_pre_adjust``, ``weight_adjusted_1``
             - = ``weight_adjusted_1`` values
           * - 2nd adjust
             - + ``weight_adjusted_2``
             - = ``weight_adjusted_2`` values
           * - 3rd adjust
             - + ``weight_adjusted_3``
             - = ``weight_adjusted_3`` values

        **Compound / sequential adjustments:** ``adjust()`` can be called
        multiple times.  Each call uses the *current* (previously adjusted)
        weights as design weights, so adjustments compound.  For example, run
        IPW first to correct broad imbalances, then rake on a specific variable
        for fine-tuning::

            adjusted_ipw = bf.adjust(method="ipw", max_de=2)
            adjusted_final = adjusted_ipw.adjust(method="rake")

        The original unadjusted baseline is always preserved:

        * ``_sf_sample_pre_adjust`` always points to the **original**
          (pre-first-adjustment) SampleFrame.
        * ``_links["unadjusted"]`` always points to the **original**
          unadjusted BalanceFrame, so 3-way comparisons
          (adjusted vs original vs target) and ``asmd_improvement()`` show
          **total** improvement across all adjustment steps.
        * ``model`` stores only the **latest** adjustment's model dict.

        Args:
            target: Optional target BalanceFrame/Sample. If provided, calls
                ``set_target(target)`` first, then adjusts. If None, uses the
                already-set target.
            method: The weighting method to use.  Built-in options:
                ``"ipw"``, ``"cbps"``, ``"rake"``, ``"poststratify"``,
                ``"null"``.  A callable with the same signature as the
                built-in methods is also accepted.
            *args: Positional arguments (forwarded on recursive call only).
            **kwargs: Additional keyword arguments forwarded to the adjustment
                function (e.g. ``max_de``, ``transformations``).

        Returns:
            A new, adjusted BalanceFrame.

        Raises:
            ValueError: If *method* is a string that doesn't match any
                registered adjustment method.

        Examples:
            >>> import pandas as pd
            >>> from balance.sample_frame import SampleFrame
            >>> from balance.balance_frame import BalanceFrame
            >>> resp = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [1, 2, 3], "x": [10.0, 20.0, 30.0],
            ...                   "weight": [1.0, 1.0, 1.0]}))
            >>> tgt = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [4, 5, 6], "x": [15.0, 25.0, 35.0],
            ...                   "weight": [1.0, 1.0, 1.0]}))
            >>> bf = BalanceFrame(sample=resp, target=tgt)
            >>> adjusted = bf.adjust(method="ipw")
            >>> adjusted.is_adjusted
            True
            >>> adjusted2 = adjusted.adjust(method="null")
            >>> adjusted2.is_adjusted
            True
        """
        if target is not None:
            # Inline target: set it first, then recurse
            self_with_target = self.set_target(target)
            return self_with_target.adjust(*args, method=method, **kwargs)

        self._require_target()

        sf_target = self._sf_target
        assert sf_target is not None  # guaranteed by _require_target() above

        adjustment_function = self._resolve_adjustment_function(method)
        resp_covars, target_covars = self._get_covars()

        # Detect high-cardinality features in both responder and target covariates
        num_rows_sample = resp_covars.shape[0]
        num_rows_target = target_covars.shape[0]
        if (
            num_rows_sample > 0
            and num_rows_target > 100_000
            and num_rows_target >= 10 * num_rows_sample
        ):
            logger.warning(
                "Large target detected: %s target rows vs %s sample rows. "
                "When the target is much larger than the sample (here >10x and >100k rows), "
                "the target's contribution to variance becomes negligible. "
                "Standard errors will be driven almost entirely by the sample, "
                "similar to a one-sample inference setting.",
                num_rows_target,
                num_rows_sample,
            )

        sample_high_card = _detect_high_cardinality_features(resp_covars)
        target_high_card = _detect_high_cardinality_features(target_covars)

        # Merge the results, taking the maximum unique_count for each column
        high_cardinality_dict: dict[str, HighCardinalityFeature] = {}
        for feature in sample_high_card + target_high_card:
            if (
                feature.column not in high_cardinality_dict
                or feature.unique_count
                > high_cardinality_dict[feature.column].unique_count
            ):
                high_cardinality_dict[feature.column] = feature

        high_cardinality_features = sorted(
            high_cardinality_dict.values(),
            key=lambda f: f.unique_count,
            reverse=True,
        )

        if high_cardinality_features:
            formatted_details = ", ".join(
                f"{feature.column} (unique={feature.unique_count}; "
                f"unique_ratio={feature.unique_ratio:.2f}"
                f"{'; missing values present' if feature.has_missing else ''}"
                f")"
                for feature in high_cardinality_features
            )
            logger.warning(
                "High-cardinality features detected that may not provide signal: "
                + formatted_details
            )

        result = adjustment_function(
            sample_df=resp_covars,
            sample_weights=self._sf_sample.df_weights.iloc[:, 0],
            target_df=target_covars,
            target_weights=sf_target.df_weights.iloc[:, 0],
            **kwargs,
        )

        return self._build_adjusted_frame(result, method)

    def fit(
        self,
        *,
        target: BalanceFrame | SampleFrame | None = None,
        method: str | Callable[..., Any] = "ipw",
        inplace: bool = True,
        **kwargs: Any,
    ) -> Self:
        """Fit a weighting model and return the fitted BalanceFrame.

        This is the sklearn-style entry point for survey weight adjustment.
        Like sklearn's ``fit()``, it learns model parameters, mutates
        ``self`` (by default), and returns ``self``.  In survey weighting,
        fitting the propensity model inherently produces adjusted weights
        (the two are inseparable), so the returned object contains both the
        fitted model and the adjusted weights — analogous to how
        ``KMeans.fit()`` stores ``labels_`` on the fitted object.

        **Workflow — basic fitting (sklearn-style, inplace=True):**

        .. code-block:: python

            bf = BalanceFrame(sample=respondents, target=population)
            bf.fit(method="ipw")       # mutates bf, returns bf
            bf.weights().df            # the adjusted weights

        **Workflow — functional style (inplace=False):**

        .. code-block:: python

            adjusted = bf.fit(method="ipw", inplace=False)

        **Workflow — fit on subset, apply to holdout:**

        .. code-block:: python

            fitted = train_bf.fit(method="ipw", transformations=None)
            scored = holdout_bf.set_fitted_model(fitted, inplace=False)
            holdout_weights = scored.predict_weights()

        Alternatively, ``design_matrix()``, ``predict_proba()``, and
        ``predict_weights()`` accept a ``data=`` argument so the holdout
        workflow becomes a single line:
        ``fitted.predict_weights(data=holdout_bf)``.

        Args:
            target: Optional target population to set before fitting.  If
                provided, this method calls ``set_target(target, inplace=False)``
                first, preserving immutability.
            method: Adjustment method name (``"ipw"``, ``"cbps"``, ``"rake"``,
                ``"poststratify"``, ``"null"``) or a custom callable with the
                weighting-method signature.
            inplace: If True (default), mutate this object with the fitted
                state and return ``self`` — matching sklearn's ``fit()``
                convention.  If False, return a new adjusted BalanceFrame
                without modifying ``self``.
            **kwargs: Keyword arguments forwarded to :meth:`adjust`.

        Returns:
            The fitted BalanceFrame — ``self`` when ``inplace=True``,
            a new object when ``inplace=False``.

        Raises:
            ValueError: If no target is available and none is provided, if
                ``method`` is invalid, or if ``na_action='drop'`` is combined
                with stored fit artifacts.

        Examples:
            >>> import pandas as pd
            >>> from balance.sample_frame import SampleFrame
            >>> from balance.balance_frame import BalanceFrame
            >>> resp = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [1, 2], "x": [0.0, 1.0], "weight": [1.0, 1.0]}))
            >>> tgt = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [3, 4], "x": [0.2, 0.8], "weight": [1.0, 1.0]}))
            >>> adjusted = BalanceFrame(sample=resp, target=tgt).fit(method="null")
            >>> bool(adjusted.is_adjusted)
            True

        Notes:
            For the built-in IPW method, ``fit()`` enables
            ``store_fit_metadata=True`` and ``store_fit_matrices=True`` by
            default so ``design_matrix()``/``predict_proba()``/``predict_weights()``
            can consume fit-time artifacts.  This may increase memory usage
            for large inputs; pass these kwargs explicitly as ``False`` to
            opt out.
            For the built-in CBPS method, ``fit()`` enables
            ``store_fit_metadata=True`` by default so ``predict_weights()``
            can reconstruct CBPS scoring artifacts.  Pass
            ``store_fit_metadata=False`` to opt out.
            For the built-in poststratify method, ``fit()`` enables
            ``store_fit_metadata=True`` by default so ``predict_weights()``
            can reconstruct poststratification cell-ratio artifacts, while
            direct ``adjust(method='poststratify')`` remains metadata-light
            unless ``store_fit_metadata=True`` is passed explicitly.
            For the built-in rake method, ``fit()`` enables
            ``store_fit_metadata=True`` by default so ``predict_weights()``
            can replay/transfer fitted rake artifacts. This may increase
            memory usage because contingency tables and fit metadata are
            stored; pass ``store_fit_metadata=False`` to opt out. When
            metadata is stored, ``transformations`` must be pickleable
            (lambdas/closures are rejected at fit time so the resulting
            ``BalanceFrame`` remains serializable).
            Note: in-place ``predict_weights()`` works for any rake fit,
            including the default ``transformations='default'``. Transfer
            scoring (``predict_weights(data=...)``), however, rejects
            models fitted with ``transformations='default'`` or with
            explicit dicts containing known data-dependent helpers
            (``quantize``, ``fct_lump``) because those transformations
            recompute bins/levels from each scoring sample, which would
            silently invalidate the stored cell ratios. To use rake's
            ``data=...`` transfer path, pass deterministic transformations
            at fit time or re-fit rake on the scoring data.
        """
        from balance.weighting_methods.cbps import cbps as built_in_cbps
        from balance.weighting_methods.ipw import ipw as built_in_ipw
        from balance.weighting_methods.poststratify import (
            poststratify as built_in_poststratify,
        )
        from balance.weighting_methods.rake import rake as built_in_rake

        resolved_method = self._resolve_adjustment_function(method)
        if resolved_method is built_in_ipw:
            kwargs.setdefault("store_fit_matrices", True)
            kwargs.setdefault("store_fit_metadata", True)
            na_action = kwargs.get("na_action", "add_indicator")
            store_fit_matrices = bool(kwargs.get("store_fit_matrices"))
            store_fit_metadata = bool(kwargs.get("store_fit_metadata"))
            if na_action == "drop" and (store_fit_matrices or store_fit_metadata):
                raise ValueError(
                    "BalanceFrame.fit(method='ipw', na_action='drop') is incompatible "
                    "with stored fit artifacts because dropped rows break index/shape "
                    "alignment for design_matrix/predict_proba. Use na_action='add_indicator', "
                    "or disable store_fit_matrices/store_fit_metadata."
                )
        if resolved_method is built_in_cbps:
            user_set_store_fit_metadata = "store_fit_metadata" in kwargs
            kwargs.setdefault("store_fit_metadata", True)
            na_action = kwargs.get("na_action", "add_indicator")
            store_fit_metadata = bool(kwargs.get("store_fit_metadata"))
            if na_action == "drop" and store_fit_metadata:
                if user_set_store_fit_metadata:
                    raise ValueError(
                        "BalanceFrame.fit(method='cbps', na_action='drop') is incompatible "
                        "with stored fit metadata because dropped rows break index/shape "
                        "alignment for predict_weights(). Use na_action='add_indicator', "
                        "or disable store_fit_metadata."
                    )
                warnings.warn(
                    "BalanceFrame.fit(method='cbps', na_action='drop') disables "
                    "store_fit_metadata by default because dropped rows are incompatible "
                    "with predict_weights() reconstruction. Pass "
                    "store_fit_metadata=True to receive an explicit error.",
                    UserWarning,
                    stacklevel=2,
                )
                kwargs["store_fit_metadata"] = False
        if resolved_method is built_in_poststratify:
            kwargs.setdefault("store_fit_metadata", True)
        if resolved_method is built_in_rake:
            kwargs.setdefault("store_fit_metadata", True)

        if isinstance(target, (SampleFrame, BalanceFrame)):
            result = self.set_target(target, inplace=False).adjust(
                method=method, **kwargs
            )
        else:
            result = self.adjust(target=target, method=method, **kwargs)

        if not inplace:
            return result

        result_links = result._links
        if result_links.get("unadjusted") is self:
            result_links["unadjusted"] = deepcopy(self)

        # Copy fitted state from result into self.
        self._sf_sample = result._sf_sample
        self._sf_sample_pre_adjust = result._sf_sample_pre_adjust
        self._sf_target = result._sf_target
        self._adjustment_model = result._adjustment_model
        self._adjustment_history = self._copy_adjustment_history_from(
            result, deep=False
        )
        self._links = result._links
        self._sync_sampleframe_state_from_responder(self._sf_sample)
        return self

    def set_fitted_model(self, fitted: BalanceFrame, *, inplace: bool = True) -> Self:
        """Apply a fitted model from another BalanceFrame, producing a fully adjusted result.

        This enables fit-then-apply workflows: fit on one BalanceFrame (e.g.,
        a 20k subset) and apply the fitted model to another BalanceFrame
        (e.g., the remaining 980k) with the same covariate schema.  The
        returned object is fully adjusted (``is_adjusted`` is True,
        ``model`` is set, ``summary()`` works with 3-way comparison).

        Fits with data-dependent transformations can be applied to a frame
        whose raw sample and target covariates match the fitted frame.
        For different covariates, fit with deterministic transformations or
        ``transformations=None``.

        **Workflow (inplace=False — returns new adjusted object):**

        .. code-block:: python

            fitted = train_bf.fit(method="ipw", transformations=None)
            scored = holdout_bf.set_fitted_model(fitted, inplace=False)
            scored.summary()  # full diagnostics on holdout

        **Workflow (inplace=True, default — mutates self):**

        .. code-block:: python

            holdout_bf.set_fitted_model(fitted)
            holdout_bf.summary()

        Currently ``set_fitted_model`` applies fitted IPW models directly.
        Other methods may have fit artifacts but are routed through their
        dedicated ``predict_weights(data=...)`` workflows instead of this
        method-specific application path.

        Args:
            fitted: A BalanceFrame already adjusted with a supported method.
                Its fitted model is used to compute holdout weights.
            inplace: If True (default), mutate this object and return ``self``.
                If False, return a new BalanceFrame with computed weights,
                leaving ``self`` unchanged.

        Returns:
            A fully adjusted BalanceFrame with holdout weights applied.
            ``self`` when ``inplace=True``, a new object when ``inplace=False``.

        Raises:
            ValueError: If ``fitted`` has no stored model, if the model method
                is unsupported, if covariate column names differ between
                ``self`` and ``fitted``, or if the fitted transformations
                depend on data and the raw covariates differ.

        Examples:
            >>> import pandas as pd
            >>> from balance.sample_frame import SampleFrame
            >>> train_resp = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [1, 2], "x": [0.0, 1.0], "weight": [1.0, 1.0]}))
            >>> train_tgt = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [3, 4], "x": [0.2, 0.8], "weight": [1.0, 1.0]}))
            >>> holdout_resp = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [5, 6], "x": [0.1, 0.9], "weight": [1.0, 1.0]}))
            >>> holdout_tgt = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [7, 8], "x": [0.3, 0.7], "weight": [1.0, 1.0]}))
            >>> train_bf = BalanceFrame(sample=train_resp, target=train_tgt)
            >>> holdout_bf = BalanceFrame(sample=holdout_resp, target=holdout_tgt)
            >>> fitted = train_bf.fit(method="ipw", transformations=None)
            >>> scored = holdout_bf.set_fitted_model(fitted, inplace=False)
            >>> scored.is_adjusted
            True
            >>> scored.model is not None
            True
        """
        from balance.weighting_methods.ipw import link_transform, weights_from_link

        # --- Validation ---
        if fitted.model is None:
            raise ValueError(
                "fitted must be an adjusted BalanceFrame with a stored model."
            )
        model = fitted.model
        if not isinstance(model, dict):
            raise ValueError("fitted must contain a valid adjustment model dict.")
        method = model.get("method")
        if method != "ipw":
            raise ValueError(
                "set_fitted_model() currently supports only IPW models. "
                f"The fitted model uses method '{method}'. "
                "Other methods (CBPS, rake, poststratify) will be supported "
                "once they store fit-time artifacts."
            )
        if model.get("fit") is None:
            raise ValueError("fitted IPW model is missing estimator information.")
        if set(self._sf_sample.covars().df.columns) != set(
            fitted._sf_sample.covars().df.columns
        ):
            raise ValueError(
                "self and fitted must have matching sample covariate column names."
            )
        if self._sf_target is not None and fitted._sf_target is not None:
            if set(_assert_type(self._sf_target).covars().df.columns) != set(
                _assert_type(fitted._sf_target).covars().df.columns
            ):
                raise ValueError(
                    "self and fitted must have matching target covariate column names."
                )

        # --- Compute holdout weights ---
        sample_matrix, target_matrix, sample_rows, target_rows = (
            fitted._compute_ipw_matrices(model, source=self)
        )
        fit_model = _assert_type(model.get("fit"))
        prob = self._compact_ipw_probabilities(fit_model, sample_matrix)
        link = link_transform(prob)

        # Use holdout's own design weights.
        sample_index = self._sf_sample._df.index
        target = _assert_type(self._sf_target)
        target_index = target._df.index
        sample_weights = self._sf_sample.df_weights.iloc[:, 0].iloc[sample_rows]
        target_weights = target.df_weights.iloc[:, 0].iloc[target_rows]

        # Warn if holdout target weight sum differs >1% from training
        training_target_weights = model.get("training_target_weights")
        if isinstance(training_target_weights, pd.Series):
            train_sum = training_target_weights.sum()
            data_sum = target_weights.sum()
            if train_sum > 0 and abs(train_sum - data_sum) / train_sum > 0.01:
                logger.warning(
                    "set_fitted_model(): holdout target weights sum (%.2f) "
                    "differs from training target weights sum (%.2f). The "
                    "balance_classes correction and weight normalization will "
                    "use holdout's weights, which may produce different results "
                    "than the training fit.",
                    data_sum,
                    train_sum,
                )

        if len(sample_rows) == 0 or len(target_rows) == 0:
            predicted = pd.Series(np.nan, index=sample_index, dtype=float)
        else:
            predicted = _restore_dropped_rows(
                weights_from_link(
                    link=link,
                    balance_classes=bool(model.get("balance_classes", True)),
                    sample_weights=sample_weights,
                    target_weights=target_weights,
                    weight_trimming_mean_ratio=model.get("weight_trimming_mean_ratio"),
                    weight_trimming_percentile=model.get("weight_trimming_percentile"),
                ),
                sample_rows,
                sample_index,
            )

        # Complete scoring before updating the holdout. A fitted estimator may
        # reject the target matrix even though it scored the responders.
        scoring_model = dict(model)
        scoring_model.update(
            {
                "scoring_sample_link": link,
                "scoring_sample_weights": sample_weights.copy(),
                "scoring_target_weights": target_weights.copy(),
                "scoring_sample_rows": sample_rows.copy(),
                "scoring_sample_input_index": sample_index.copy(),
                "scoring_target_input_index": target_index.copy(),
            }
        )
        persist_replay = (
            len(sample_rows) != len(sample_index)
            or len(target_rows) != len(target_index)
            or any(
                isinstance(model.get(f"{side}_rows"), np.ndarray)
                and isinstance(model.get(f"{side}_input_index"), pd.Index)
                and len(model[f"{side}_rows"]) != len(model[f"{side}_input_index"])
                for side in ("sample", "target")
            )
        )
        for side, matrix, rows, input_index in (
            ("sample", sample_matrix, sample_rows, sample_index),
            ("target", target_matrix, target_rows, target_index),
        ):
            matrix_key = f"model_matrix_{side}"
            probability_key = f"{side}_probability"
            link_key = f"{side}_link"
            if not persist_replay:
                # Different holdout rows can reuse the training index labels.
                # Replace any fit-time artifacts that would appear fresh for them.
                stored_index = pd.Index(model.get(f"{side}_index", input_index))
                if all(
                    self._is_artifact_stale(model.get(key), stored_index, input_index)
                    for key in (matrix_key, probability_key, link_key)
                ):
                    continue
            if persist_replay or model.get(matrix_key) is not None:
                scoring_model[matrix_key] = matrix
            keep_probability = persist_replay or model.get(probability_key) is not None
            keep_link = persist_replay or model.get(link_key) is not None
            if keep_probability or keep_link:
                probability = (
                    prob
                    if side == "sample"
                    else self._compact_ipw_probabilities(fit_model, matrix)
                )
                if keep_probability:
                    scoring_model[probability_key] = probability
                if keep_link:
                    scoring_model[link_key] = link_transform(probability)
            scoring_model[f"{side}_rows"] = rows
            scoring_model[f"{side}_input_index"] = input_index.copy()
            scoring_model[f"{side}_index"] = input_index.take(rows)

        if inplace:
            bf = self
            baseline = (
                self._sf_sample_pre_adjust
                if self.is_adjusted
                else deepcopy(self._sf_sample_pre_adjust)
            )
        else:
            memo: dict[int, Any] = {}
            bf = type(self)._create(
                sample=deepcopy(self._sf_sample, memo),
                target=deepcopy(target, memo),
            )
            baseline = (
                deepcopy(self._sf_sample_pre_adjust, memo)
                if self.is_adjusted
                else deepcopy(self._sf_sample_pre_adjust)
            )
            source_links = self._links
            if "target" in source_links:
                bf._links["target"] = deepcopy(source_links["target"], memo)

        unadjusted = type(self)._create(sample=baseline, target=bf._sf_target)
        responder = bf._sf_sample
        if responder is bf._sf_target:
            responder = deepcopy(responder)
        responder.set_weights(predicted, use_index=True)

        bf._sf_sample = responder
        bf._sf_sample_pre_adjust = baseline
        bf._adjustment_model = scoring_model
        bf._adjustment_history = self._copy_adjustment_history_from(self, deep=False)
        bf._append_adjustment_history_entry(str(method), scoring_model)
        bf._links["unadjusted"] = unadjusted

        bf._sync_sampleframe_state_from_responder(bf._sf_sample)
        return bf

    # --- Outcome-model fit / transfer / estimate ---

    def fit_outcome_model(
        self,
        *,
        target: BalanceFrame | SampleFrame | None = None,
        inplace: bool = True,
        **kwargs: Any,
    ) -> Self:
        """Fit an outcome model ``ĝ(X) ≈ E[Y|X]`` on the responders and store it.

        This is the ``BalanceFrame`` entry point to the outcome-modelling axis
        (the counterpart to :meth:`fit` for the *weighting* axis).  It
        **delegates to the responder** (``self._sf_sample``): the fitted model
        is stored on ``_sf_sample._outcome_model`` — the single source of truth
        read back through :attr:`outcome_model`.  Because the model lives on the
        responder SampleFrame, it rides along whenever ``_sf_sample`` is
        deep-copied — in particular it **survives :meth:`adjust`** (which
        deep-copies ``_sf_sample``) and is preserved across :meth:`set_target`.

        On a :class:`~balance.sample_class.Sample`, this ``BalanceFrame`` method
        takes MRO precedence over ``SampleFrame.fit_outcome_model`` (``Sample``
        is both classes), so the model correctly lands on ``_sf_sample`` rather
        than on the Sample's own inherited attribute.

        Like sklearn's ``fit()`` (and :meth:`SampleFrame.fit_outcome_model`), it
        does **not** produce predictions — call :meth:`predict_outcomes` (or
        :meth:`fit_predict_outcomes`) to write the ``<outcome>_hat`` columns.
        A successful fit preserves attached predicted-outcome columns on both
        responder and target, including manually attached predictions. A warning
        names existing predictions and their refresh call. Rerun
        ``frame.predict_outcomes(on='target')`` to update target predictions;
        use ``on='sample'`` for responder predictions. Shared targets are unchanged.

        Supplying a different ``target`` changes the population used by later
        outcome predictions, but preserves the current sample weights, weighting
        model, adjustment history, and unadjusted baseline. Those weights may
        still describe the previous target; this method does not refit or
        reconcile the weighting model. Unlike :meth:`set_target`, it does not
        reset adjusted weights. A warning is logged when an existing target's
        data differ from the supplied target, including for ``inplace=False``.
        Omitted targets and targets with equal data do not trigger this warning.
        With ``weighted=True``, the outcome fit uses the preserved active weights.

        Args:
            target: Optional population for subsequent outcome predictions.
                Defaults to the current target. When supplied, the target is
                replaced on a copy before fitting, without changing the existing
                weighting fit or weights. ``inplace`` controls whether the fitted
                copy is committed back to this object.
            inplace: If ``True`` (default), mutate this object (store the model
                on the responder) and return ``self``; if ``False``, return a
                new copy with the model stored and leave ``self`` untouched —
                matching :meth:`fit` / :meth:`SampleFrame.fit_outcome_model`.
            **kwargs: Forwarded to :meth:`SampleFrame.fit_outcome_model`
                (e.g. ``model``, ``outcome_columns``, ``variables``,
                ``weighted``, ``formula``, ``na_action``, ``use_model_matrix``,
                ``calibrate``).

        Returns:
            The BalanceFrame with the fitted outcome model stored on its
            responder (``self`` when ``inplace``, else a new copy).

        Raises:
            ValueError: If there are no outcome columns to fit (and none are
                passed), or for any underlying ``fit_outcome_model`` error.

        Examples:
            >>> import pandas as pd
            >>> from balance.sample_frame import SampleFrame
            >>> from balance.balance_frame import BalanceFrame
            >>> resp = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": ["1", "2", "3", "4"],
            ...                   "age": [25.0, 30.0, 35.0, 40.0],
            ...                   "happiness": [50.0, 55.0, 65.0, 80.0],
            ...                   "weight": [1.0, 1.0, 1.0, 1.0]}),
            ...     outcome_columns=["happiness"])
            >>> tgt = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": ["5", "6"], "age": [28.0, 38.0],
            ...                   "weight": [1.0, 1.0]}))
            >>> bf = BalanceFrame(sample=resp, target=tgt)
            >>> _ = bf.fit_outcome_model()
            >>> bf.outcome_model["method"]
            'outcome_model'

        End-to-end on the bundled ``load_data()`` dataset — the g-computation
        estimate ``μ̂_OM`` (the weighted mean of the predicted outcome on the
        target).  No ``adjust()`` is required: the outcome model is fit on the
        responders independently of the weights.

        .. code-block:: python

            from balance import load_data, Sample

            target_df, sample_df = load_data()
            bf = Sample.from_frame(
                sample_df, outcome_columns=["happiness"]
            ).set_target(Sample.from_frame(target_df))
            bf.fit_outcome_model(model="auto")   # fit ĝ(X) ≈ E[Y|X] on the responders
            bf.predict_outcomes(on="target")     # score the target with the fitted model
            bf.outcomes_hat().mean()             # target row = μ̂_OM (g-computation estimate)
        """
        if isinstance(target, (SampleFrame, BalanceFrame)):
            target_frame = (
                target._sf_sample if isinstance(target, BalanceFrame) else target
            )
            self._validate_covariate_overlap(self._sf_sample, target_frame)
            based = deepcopy(self)
            based._sf_target = target_frame
            based._links["target"] = target
            based.fit_outcome_model(inplace=True, **kwargs)
            if self._sf_target is not None and not self._sf_target.df.equals(
                target_frame.df
            ):
                logger.warning(
                    "fit_outcome_model() replaced the target. Existing sample weights, "
                    "weighting model, and adjustment history are preserved and may "
                    "refer to the previous target. Outcome predictions use the new target."
                )
            if inplace:
                self._sf_sample = based._sf_sample
                self._sf_sample_pre_adjust = based._sf_sample_pre_adjust
                self._sf_target = based._sf_target
                self._links = based._links
                self._sync_sampleframe_state_from_responder(self._sf_sample)
                return self
            return based

        bf = self if inplace else deepcopy(self)
        # Delegate to the responder so the model lands on _sf_sample (single
        # source of truth) and rides adjust()/set_target().
        responder = bf._sf_sample
        if responder is bf._sf_target:
            responder = deepcopy(responder)
        responder.fit_outcome_model(inplace=True, **kwargs)
        bf._replace_responder(responder)
        bf._warn_target_outcome_predictions()
        return bf

    def _warn_target_outcome_predictions(self) -> None:
        """Preserve target predictions and explain how to refresh them."""
        target = self._sf_target
        if target is None or not target.outcomes_hat_columns:
            return
        logger.warning(
            "Existing target predictions in columns %s were preserved and may be "
            "stale after replacing the outcome model. "
            "Rerun frame.predict_outcomes(on='target') to update them.",
            target.outcomes_hat_columns,
        )

    @overload
    def predict_outcomes(  # noqa: E704
        self,
        *,
        on: Literal["sample", "target"] | None = ...,
        data: BalanceFrame | None = ...,
        populate: bool = ...,
    ) -> pd.DataFrame: ...

    @overload
    def predict_outcomes(  # noqa: E704
        self,
        *,
        on: Literal["both"],
        data: BalanceFrame | None = ...,
        populate: bool = ...,
    ) -> tuple[pd.DataFrame, pd.DataFrame]: ...

    @overload
    def predict_outcomes(  # noqa: E704
        self,
        *,
        on: Literal["sample", "target", "both"] | None,
        data: BalanceFrame | None = ...,
        populate: bool = ...,
    ) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]: ...

    def predict_outcomes(
        self,
        *,
        on: Literal["sample", "target", "both"] | None = None,
        data: BalanceFrame | None = None,
        populate: bool = True,
    ) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
        """Replay the fitted outcome model onto the sample and/or the target.

        Requires a model fit on the responder (via :meth:`fit_outcome_model`).
        The responder's stored preprocessing is replayed on the requested
        population's covariates and the ``<outcome>_hat`` columns are populated.

        - ``on="target"`` (the default when a target is set): replay on the
            **target** covariates and populate the target's ``outcomes_hat``
            columns.  The target frame is
            **deep-copied before it is written** (and the populated copy is
            stored back on ``self._sf_target``), so a caller's target object is
            never mutated in place.  The weighted mean of the target's
            ``outcomes_hat`` is the g-computation estimate ``μ̂_OM``, read via
            ``outcomes_hat().mean()``.
        - ``on="sample"``: populate the responder (``_sf_sample``) in place —
            equivalent to ``_sf_sample.predict_outcomes()``. When the responder
            is also the target, the predictions are written to a separate
            responder frame.
        - ``on="both"`` scores both and returns
          ``(sample_predictions, target_predictions)``, following the ``on=``
          return convention of :meth:`predict_weights` and :meth:`design_matrix`.

        Args:
            on: Which population(s) to score/populate.  ``None`` (the default)
                resolves to ``"target"`` when a target is set (the estimate
                workflow) and to ``"sample"`` otherwise (so a target-less frame
                behaves like ``SampleFrame.predict_outcomes``).
            data: Reserved for parity with :meth:`predict_weights`; not yet
                supported here — pass ``None`` (foreign-frame transfer is
                :meth:`set_fitted_outcome_model`, a later change).
            populate: When ``True`` (default), persist the predictions as
                ``<outcome>_hat`` columns on the scored population.

        Returns:
            The predictions DataFrame (one ``<outcome>_hat`` column per fitted
            outcome), or a ``(sample, target)`` tuple when ``on="both"``.

        Raises:
            ValueError: If no outcome model has been fit, if ``on="target"`` /
                ``"both"`` but no target is set, or if ``data`` is passed.

        Examples:
            >>> import pandas as pd
            >>> from balance.sample_frame import SampleFrame
            >>> from balance.balance_frame import BalanceFrame
            >>> resp = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": ["1", "2", "3", "4"],
            ...                   "age": [25.0, 30.0, 35.0, 40.0],
            ...                   "happiness": [50.0, 55.0, 65.0, 80.0],
            ...                   "weight": [1.0, 1.0, 1.0, 1.0]}),
            ...     outcome_columns=["happiness"])
            >>> tgt = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": ["5", "6"], "age": [28.0, 38.0],
            ...                   "weight": [1.0, 1.0]}))
            >>> bf = BalanceFrame(sample=resp, target=tgt)
            >>> _ = bf.fit_outcome_model()
            >>> preds = bf.predict_outcomes(on="target")
            >>> list(preds.columns)
            ['happiness_hat']
            >>> bf.outcomes_hat().df.columns.tolist()   # target now populated
            ['happiness_hat']
        """
        if data is not None:
            raise ValueError(
                "BalanceFrame.predict_outcomes(data=...) is not supported; use "
                "set_fitted_outcome_model(...) to transfer a fitted model from "
                "another BalanceFrame, then predict_outcomes(on=...)."
            )
        if self._sf_sample._outcome_model is None:
            raise ValueError(
                "no outcome model has been fit; call fit_outcome_model(...) "
                "(or fit_predict_outcomes(...)) before predict_outcomes()."
            )

        # Resolve the default: prefer the target (the estimate workflow) when
        # one is set, otherwise fall back to the responder so a target-less
        # frame/Sample behaves like SampleFrame.predict_outcomes().
        if on is None:
            on = "target" if self._sf_target is not None else "sample"

        if on == "sample":
            if populate and self._sf_sample is self._sf_target:
                # Write to a separate responder so the shared target is unchanged.
                predictions = self._sf_sample.predict_outcomes(populate=False)
                responder = deepcopy(self._sf_sample)
                responder._populate_outcome_predictions(predictions)
                self._replace_responder(responder)
                return predictions
            return self._sf_sample.predict_outcomes(populate=populate)
        if on not in ("target", "both"):
            raise ValueError("on must be 'sample', 'target', or 'both'.")
        target = self._sf_target
        if target is None:
            raise ValueError(
                f"predict_outcomes(on={on!r}) requires a target population; "
                "call set_target(...) first."
            )

        sample_predictions = (
            self._sf_sample.predict_outcomes(populate=False) if on == "both" else None
        )
        target_predictions = self._sf_sample.predict_outcomes(
            data=target, populate=False
        )

        if populate:
            # Finish preparing the target before writing either set of predictions.
            target_copy = deepcopy(target)
            target_copy._populate_outcome_predictions(target_predictions)
            if sample_predictions is not None:
                self._detach_responder_from_target()
                self._sf_sample._populate_outcome_predictions(sample_predictions)
            self._sf_target = target_copy
            # A richer BalanceFrame/Sample link remains as supplied by the caller.
            links = getattr(self, "_links", None)
            target_link = links.get("target") if links else None
            if target_link is not None and not isinstance(target_link, BalanceFrame):
                self._links["target"] = target_copy

        if sample_predictions is not None:
            return sample_predictions, target_predictions
        return target_predictions

    def fit_predict_outcomes(
        self,
        *,
        target: BalanceFrame | SampleFrame | None = None,
        on: Literal["sample", "target", "both"] | None = None,
        populate: bool = True,
        **fit_kwargs: Any,
    ) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
        """Fit an outcome model then replay it (on the target by default).

        Convenience wrapper: calls :meth:`fit_outcome_model` (in place, on the
        responder) with ``**fit_kwargs`` and then :meth:`predict_outcomes` with
        the given ``on`` / ``populate``.

        Args:
            target: Optional target to set before fitting (see
                :meth:`fit_outcome_model`).
            on: Which population(s) to predict on afterwards.  ``None`` (the
                default) resolves to ``"target"`` when a target is set, else
                ``"sample"`` (see :meth:`predict_outcomes`).
            populate: Whether to persist the ``<outcome>_hat`` columns.
            **fit_kwargs: Forwarded to :meth:`fit_outcome_model`.

        Returns:
            The predictions DataFrame (or a ``(sample, target)`` tuple when
            ``on="both"``), from :meth:`predict_outcomes`.

        Examples:
            >>> import pandas as pd
            >>> from balance.sample_frame import SampleFrame
            >>> from balance.balance_frame import BalanceFrame
            >>> resp = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": ["1", "2", "3", "4"],
            ...                   "age": [25.0, 30.0, 35.0, 40.0],
            ...                   "happiness": [50.0, 55.0, 65.0, 80.0],
            ...                   "weight": [1.0, 1.0, 1.0, 1.0]}),
            ...     outcome_columns=["happiness"])
            >>> tgt = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": ["5", "6"], "age": [28.0, 38.0],
            ...                   "weight": [1.0, 1.0]}))
            >>> bf = BalanceFrame(sample=resp, target=tgt)
            >>> preds = bf.fit_predict_outcomes(on="target")
            >>> list(preds.columns)
            ['happiness_hat']
        """
        fit_kwargs.pop("inplace", None)
        self.fit_outcome_model(target=target, inplace=True, **fit_kwargs)
        return self.predict_outcomes(on=on, populate=populate)

    def set_fitted_outcome_model(
        self, fitted: BalanceFrame | SampleFrame, *, inplace: bool = True
    ) -> Self:
        """Apply a fitted outcome model from another frame (train/holdout transfer).

        This is the outcome-modelling counterpart to :meth:`set_fitted_model`
        (the IPW weighting-axis train/holdout transfer): fit an outcome model
        ``ĝ(X) ≈ E[Y|X]`` on one frame (the *train* frame) and apply the fitted
        model to a *different* frame (the *holdout* / scoring frame) that shares
        the same covariate schema.  Nothing is re-fit — the already-fitted model
        (including its stored preprocessing) is copied onto ``self`` **sharing
        the fitted estimator objects by identity** (exactly like
        :meth:`set_fitted_model`), so ``self.predict_outcomes(on="target")`` then
        replays the transferred model on ``self``'s own target and
        ``self.outcomes_hat().mean()`` is the g-computation estimate ``μ̂_OM`` on
        the holdout target. Transferring a model preserves attached predicted
        outcomes on both responder and target, including manual predictions.
        Warnings name the existing columns and the explicit refresh calls:
        ``frame.predict_outcomes(on='target')`` for the target, or ``on='sample'``
        for the responder. Shared targets remain unchanged until an explicit
        prediction call writes to a copy.

        On a :class:`~balance.sample_class.Sample`, this ``BalanceFrame`` method
        is reached via the MRO; the model lands on ``self._sf_sample`` (the single
        source of truth read back through :attr:`outcome_model`), so it rides
        along :meth:`adjust` and is preserved across :meth:`set_target`.

        Args:
            fitted: Another ``BalanceFrame`` (or ``SampleFrame`` / ``Sample``)
                that already carries a fitted outcome model (via
                :meth:`fit_outcome_model`).  Its covariate columns must match
                ``self``'s.
            inplace: If ``True`` (default), mutate this object (store the model on
                the responder) and return ``self``; if ``False``, return a new
                copy with the model stored and leave ``self`` unchanged — matching
                :meth:`set_fitted_model` / :meth:`fit_outcome_model`.

        Returns:
            The BalanceFrame with the transferred outcome model stored on its
            responder (``self`` when ``inplace``, else a new copy).

        Raises:
            ValueError: If ``fitted`` has no stored outcome model; if the
                covariate column names differ between ``self`` and ``fitted``; or
                if the fitted model used a non-deterministic ``transformations``
                (e.g. ``quantize`` / ``fct_lump``) or ``na_action="drop"`` that
                cannot be replayed deterministically on ``self``.

        Examples:
            >>> import pandas as pd
            >>> from balance.sample_frame import SampleFrame
            >>> from balance.balance_frame import BalanceFrame
            >>> train_resp = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": ["1", "2", "3", "4"],
            ...                   "age": [25.0, 30.0, 35.0, 40.0],
            ...                   "happiness": [50.0, 55.0, 65.0, 80.0],
            ...                   "weight": [1.0, 1.0, 1.0, 1.0]}),
            ...     outcome_columns=["happiness"])
            >>> holdout_resp = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": ["5", "6", "7", "8"],
            ...                   "age": [26.0, 31.0, 36.0, 41.0],
            ...                   "happiness": [51.0, 56.0, 66.0, 81.0],
            ...                   "weight": [1.0, 1.0, 1.0, 1.0]}),
            ...     outcome_columns=["happiness"])
            >>> holdout_tgt = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": ["9", "10"], "age": [28.0, 38.0],
            ...                   "weight": [1.0, 1.0]}))
            >>> train_bf = BalanceFrame(sample=train_resp)
            >>> _ = train_bf.fit_outcome_model()
            >>> holdout_bf = BalanceFrame(sample=holdout_resp, target=holdout_tgt)
            >>> scored = holdout_bf.set_fitted_outcome_model(train_bf, inplace=False)
            >>> _ = scored.predict_outcomes(on="target")
            >>> scored.outcome_model["fit"]["happiness"] is train_bf.outcome_model["fit"]["happiness"]
            True
        """
        # --- Validation ---
        fitted_model = fitted.outcome_model
        if fitted_model is None:
            raise ValueError(
                "fitted must carry a fitted outcome model; call "
                "fit_outcome_model(...) on it before set_fitted_outcome_model()."
            )
        if set(self._sf_sample.covars().df.columns) != set(
            fitted._sf_sample.covars().df.columns
            if isinstance(fitted, BalanceFrame)
            else fitted.covars().df.columns
        ):
            raise ValueError(
                "self and fitted must have matching sample covariate column names."
            )
        # The transferred model is replayed on self's own target, so its
        # covariates must line up too (mirrors set_fitted_model).
        if self._sf_target is not None and isinstance(fitted, BalanceFrame):
            fitted_target = fitted._sf_target
            if fitted_target is not None and set(
                _assert_type(self._sf_target).covars().df.columns
            ) != set(fitted_target.covars().df.columns):
                raise ValueError(
                    "self and fitted must have matching target covariate column names."
                )
        # Reject a non-deterministic transfer: data-dependent transformations
        # (quantize/fct_lump) and na_action="drop" cannot be replayed
        # deterministically on a foreign frame (this mirrors fit_outcome_model's
        # own fit-time guards, which reject the same configurations).
        if fitted_model.get("transformations") is not None:
            raise ValueError(
                "cannot transfer an outcome model fit with non-deterministic "
                "transformations (e.g. quantize/fct_lump): they are not freezable "
                "for deterministic replay on a foreign frame. Refit with "
                "transformations=None to enable set_fitted_outcome_model()."
            )
        if str(fitted_model.get("na_action")) == "drop":
            raise ValueError(
                "na_action='drop' is incompatible with outcome-model transfer: "
                "replay of the stored preprocessing needs NA-indicator columns to "
                "stay aligned across fit and score data. Refit with "
                "na_action='add_indicator' (the default)."
            )

        # --- Build the result & store the transferred model ---
        bf = self if inplace else deepcopy(self)
        # Share the fitted estimators by identity (like set_fitted_model): a
        # shallow copy of the model dict keeps the "fit" estimators as the same
        # objects, so scored.outcome_model["fit"][c] is train.outcome_model["fit"][c].
        transferred_model = dict(fitted_model)
        for key in ("training_inputs", "preprocessing_state"):
            if key in fitted_model:
                transferred_model[key] = deepcopy(fitted_model[key])
        responder = bf._sf_sample
        if responder is bf._sf_target:
            responder = deepcopy(responder)
        responder._outcome_model = transferred_model
        bf._replace_responder(responder)
        if bf._sf_sample.outcomes_hat_columns:
            logger.warning(
                "set_fitted_outcome_model() preserved existing sample predictions "
                "in columns %s. They may be stale after replacing the outcome model. "
                "Rerun frame.predict_outcomes(on='sample') to update them.",
                bf._sf_sample.outcomes_hat_columns,
            )
        bf._warn_target_outcome_predictions()
        return bf

    def _require_fitted_model(self) -> dict[str, Any]:
        """Return the adjustment model dict, or raise.

        The model dict serves triple duty: configuration (formula, na_action,
        one_hot_encoding), fitted artifacts (fit estimator, scaler, column
        names), and cache (model_matrix_sample, sample_probability, etc.).
        Treat nested values as read-only; cache updates must replace dict
        keys, not mutate shared objects.
        """
        model = self._adjustment_model
        if model is None or not isinstance(model, dict):
            raise ValueError(
                "This operation requires an adjusted model. "
                "Call fit()/adjust() first, or apply a model via "
                "set_fitted_model()."
            )
        return model

    def _require_ipw_model(self) -> dict[str, Any]:
        """Return the model dict, raising if it is not an IPW model with fit info."""
        model = self._require_fitted_model()
        if model.get("method") != "ipw":
            raise ValueError(
                "design_matrix() and predict_proba() currently support only IPW models. "
                f"The current model uses method '{model.get('method')}'."
            )
        fit = model.get("fit")
        columns = model.get("X_matrix_columns")
        if fit is None or not isinstance(columns, list):
            raise ValueError("IPW model metadata is missing fitted model information.")
        return model

    def _matrix_to_dataframe(
        self,
        matrix: Any,
        index: pd.Index,
        columns: list[str],
    ) -> pd.DataFrame:
        if isinstance(matrix, pd.DataFrame):
            return matrix.reindex(columns=columns).set_axis(index, axis=0)
        if isinstance(matrix, np.ndarray):
            return pd.DataFrame(matrix, index=index, columns=columns)
        from scipy.sparse import spmatrix

        if isinstance(matrix, spmatrix):
            return pd.DataFrame.sparse.from_spmatrix(
                matrix,
                index=index,
                columns=columns,
            )
        raise ValueError(
            "Stored IPW fit-time model matrix is unavailable for this configuration."
        )

    def _align_to_index(
        self,
        data: pd.DataFrame | pd.Series,
        index: pd.Index,
        caller: str,
        method_name: str = "ipw",
    ) -> pd.DataFrame | pd.Series:
        """Align a DataFrame or Series to the given index.

        Handles unique indices (via reindex), reordered indices (via reindex),
        and non-unique indices of equal length (via set_axis).  Raises if
        indices are incompatible.
        """
        if data.index.is_unique and index.is_unique:
            if len(data.index) == len(index) and not data.index.equals(index):
                if not (data.index.isin(index).all() and index.isin(data.index).all()):
                    raise ValueError(
                        f"Stored {method_name.upper()} {caller} output index does not "
                        "match the current data index. Re-fit with "
                        f"BalanceFrame.fit(method='{method_name}') or "
                        "attach a model trained on matching rows."
                    )
            return data.reindex(index)
        if len(data.index) != len(index):
            raise ValueError(
                f"Stored {method_name.upper()} {caller} output cannot be aligned to "
                "the current index because lengths differ. Re-fit with "
                f"BalanceFrame.fit(method='{method_name}') to refresh stored artifacts."
            )
        return data.set_axis(index, axis=0)

    @staticmethod
    def _ipw_class_index(fit_model: Any) -> int:
        classes_attr = getattr(fit_model, "classes_", None)
        if classes_attr is None:
            raise ValueError(
                "Stored IPW estimator is missing classes_ needed for predict_proba()."
            )
        classes = list(classes_attr)
        if 1 not in classes:
            raise ValueError("Stored IPW estimator is missing class label 1.")
        return classes.index(1)

    def _validate_transfer_transformations(
        self, model: dict[str, Any], data: BalanceFrame, method_name: str
    ) -> None:
        """Allow matching raw covariates, not dtype/index-normalized transfer.

        The same-data exemption uses ``DataFrame.equals`` on both current raw
        responder and target covariate frames before applying transformations.
        Covariate values, dtypes, labels, ordering and missingness must match.
        Ordinary copies and pickle round trips are supported; dtype casts or new
        row labels count as transfer even when numeric values look equivalent.
        """
        same_data = (
            model is self._adjustment_model
            and self._sf_target is not None
            and data._sf_target is not None
            and data._sf_sample.df_covars.equals(self._sf_sample.df_covars)
            and _assert_type(data._sf_target).df_covars.equals(
                _assert_type(self._sf_target).df_covars
            )
        )
        if not same_data:
            balance_adjustment._reject_data_dependent_transfer(
                model.get("transformations"), method_name=method_name
            )

    @staticmethod
    def _select_fitted_input_covariates(
        sample_covars: pd.DataFrame,
        target_covars: pd.DataFrame,
        input_variables: list[str] | None,
        operation: str,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Project raw covariates to the fit-time schema when it was recorded."""
        if input_variables is None:
            return sample_covars, target_covars

        missing = [
            column
            for column in input_variables
            if column not in sample_covars.columns
            or column not in target_covars.columns
        ]
        if missing:
            raise ValueError(f"{operation} is missing fitted covariates: {missing}.")
        return (
            sample_covars.loc[:, input_variables],
            target_covars.loc[:, input_variables],
        )

    def _compute_ipw_matrices(
        self,
        model: dict[str, Any],
        source: BalanceFrame | None = None,
    ) -> tuple[Any, Any, np.ndarray, np.ndarray]:
        """Compute IPW design matrices using stored model config.

        Args:
            model: The fitted model dict containing preprocessing config.
            source: BalanceFrame to extract covariates from.  When ``None``
                (default), uses ``self``.  When provided, uses ``source``'s
                covariates — for the ``data=`` holdout path.  Results are
                only cached when ``source is None`` (via the caller).
        """
        bf = source if source is not None else self
        if source is None:
            self._require_target()
        elif bf._sf_target is None:
            raise ValueError(
                "data must have a target set when computing design matrices."
            )

        if source is not None:
            self._validate_transfer_transformations(model, bf, "ipw")

        sample_covars, target_covars = self._select_fitted_input_covariates(
            bf._sf_sample.covars().df,
            _assert_type(bf._sf_target).covars().df,
            model.get("variables_before_transformations"),
            "IPW design matrix",
        )

        transformations = model.get("transformations", "default")
        sample_covars, target_covars = balance_adjustment.apply_transformations(
            (sample_covars.copy(), target_covars.copy()),
            transformations=transformations,
        )
        columns: list[str] = _assert_type(model.get("X_matrix_columns"), list)

        na_action = cast(str, model.get("na_action", "add_indicator"))

        # Infer matrix_type from stored artifacts when not explicitly stored.
        from scipy.sparse import spmatrix

        matrix_type = model.get("fit_matrix_type")
        if matrix_type is None:
            fit_sample_matrix = model.get("model_matrix_sample")
            if isinstance(fit_sample_matrix, spmatrix):
                matrix_type = "sparse"
            elif isinstance(fit_sample_matrix, np.ndarray):
                matrix_type = "dense"
            elif isinstance(fit_sample_matrix, pd.DataFrame):
                matrix_type = "dataframe"

        result = build_design_matrix(
            sample_covars,
            target_covars,
            use_model_matrix=bool(model.get("use_model_matrix", True)),
            formula=model.get("formula"),
            one_hot_encoding=bool(model.get("one_hot_encoding", False)),
            na_action=na_action,
            project_to_columns=columns,
            fit_scaler=model.get("fit_scaler"),
            fit_penalties_skl=model.get("fit_penalties_skl"),
            matrix_type=matrix_type,
            preprocessing_state=model.get("preprocessing_state"),
        )
        combined_matrix = result["combined_matrix"]
        sample_n = result["sample_n"]
        sample_rows = np.asarray(
            result.get("sample_rows", np.arange(len(sample_covars))), dtype=int
        )
        target_rows = np.asarray(
            result.get("target_rows", np.arange(len(target_covars))), dtype=int
        )
        return (
            combined_matrix[:sample_n],
            combined_matrix[sample_n:],
            sample_rows,
            target_rows,
        )

    @staticmethod
    def _compact_ipw_probabilities(fit_model: Any, matrix: Any) -> np.ndarray:
        """Predict only retained rows, including an empty scoring population."""
        if matrix.shape[0] == 0:
            return np.array([], dtype=float)
        class_index = BalanceFrame._ipw_class_index(fit_model)
        return np.asarray(fit_model.predict_proba(matrix)[:, class_index])

    @staticmethod
    def _is_artifact_stale(
        artifact: Any,
        stored_idx: pd.Index,
        current_idx: pd.Index,
    ) -> bool:
        """Check whether a stored artifact's index is stale vs current data."""
        if artifact is None:
            return True
        artifact_len = getattr(artifact, "shape", [0])[0]
        if artifact_len != len(current_idx):
            return True
        if len(stored_idx) == len(current_idx):
            same_set = (
                stored_idx.isin(current_idx).all()
                and current_idx.isin(stored_idx).all()
            )
            if not same_set:
                return True
        return False

    def _ensure_fresh_ipw_artifacts(
        self,
        model: dict[str, Any],
        side: Literal["sample", "target"],
        artifact_key: str,
    ) -> None:
        """Ensure the requested IPW matrix, probability, or link is current.

        If stale, recompute and cache both matrices and their predictions.
        A fresh artifact can be used even if an optional companion was omitted.
        """
        if side == "sample":
            current_idx = self._sf_sample.df.index
        else:
            self._require_target()
            current_idx = _assert_type(self._sf_target).df.index

        stored_idx = pd.Index(model.get(f"{side}_index", current_idx))
        input_idx = pd.Index(model.get(f"{side}_input_index", current_idx))
        rows = np.asarray(model.get(f"{side}_rows", np.arange(len(current_idx))))
        dropped_rows = len(rows) != len(input_idx)
        matching_input = not dropped_rows or input_idx.equals(current_idx)
        expected_idx = (
            current_idx.take(rows) if dropped_rows and matching_input else current_idx
        )
        if matching_input and not self._is_artifact_stale(
            model.get(artifact_key), stored_idx, expected_idx
        ):
            return

        sample_matrix, target_matrix, sample_rows, target_rows = (
            self._compute_ipw_matrices(model)
        )
        from balance.weighting_methods.ipw import link_transform

        fit_model = _assert_type(model.get("fit"))
        for refreshed_side, refreshed_matrix, refreshed_rows, refreshed_index in (
            ("sample", sample_matrix, sample_rows, self._sf_sample.df.index),
            (
                "target",
                target_matrix,
                target_rows,
                _assert_type(self._sf_target).df.index,
            ),
        ):
            prob = self._compact_ipw_probabilities(fit_model, refreshed_matrix)
            model[f"model_matrix_{refreshed_side}"] = refreshed_matrix
            model[f"{refreshed_side}_rows"] = refreshed_rows
            model[f"{refreshed_side}_input_index"] = refreshed_index.copy()
            model[f"{refreshed_side}_index"] = refreshed_index.take(refreshed_rows)
            model[f"{refreshed_side}_probability"] = prob
            model[f"{refreshed_side}_link"] = link_transform(prob)

    def _validate_data_covariates(self, data: BalanceFrame) -> None:
        """Validate that ``data`` has matching covariate columns to self."""
        if set(data._sf_sample.covars().df.columns) != set(
            self._sf_sample.covars().df.columns
        ):
            raise ValueError(
                "data and self must have matching sample covariate column names."
            )
        if data._sf_target is not None and self._sf_target is not None:
            if set(_assert_type(data._sf_target).covars().df.columns) != set(
                _assert_type(self._sf_target).covars().df.columns
            ):
                raise ValueError(
                    "data and self must have matching target covariate column names."
                )

    @overload
    def design_matrix(  # noqa: E704
        self,
        on: Literal["sample"],
        *,
        data: BalanceFrame | None = ...,
    ) -> pd.DataFrame: ...

    @overload
    def design_matrix(  # noqa: E704
        self,
        on: Literal["target"],
        *,
        data: BalanceFrame | None = ...,
    ) -> pd.DataFrame: ...

    @overload
    def design_matrix(  # noqa: E704
        self,
        on: Literal["both"] = ...,
        *,
        data: BalanceFrame | None = ...,
    ) -> tuple[pd.DataFrame, pd.DataFrame]: ...

    def design_matrix(
        self,
        on: Literal["sample", "target", "both"] = "both",
        *,
        data: BalanceFrame | None = None,
    ) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
        """Return the IPW model's design matrices.

        Returns the model matrices (feature matrices) built by the stored
        preprocessing pipeline — after formula expansion, one-hot encoding,
        NA indicator addition, scaling, and penalty weighting.

        When ``data`` is provided, the stored preprocessing is applied to
        ``data``'s covariates and the result is returned without caching.
        When ``data`` is None (default), stored/cached matrices for this
        object's own data are returned (original behavior).

        Args:
            on: Which population's matrix to return.  ``"sample"`` returns the
                respondent matrix, ``"target"`` returns the target matrix, and
                ``"both"`` returns ``(sample_matrix, target_matrix)``.
            data: An optional BalanceFrame whose covariates are transformed
                using this object's stored preprocessing pipeline.  The
                ``data`` BalanceFrame does not need to be adjusted — it just
                provides covariates.  Must have matching covariate column names.

        Returns:
            A model-matrix DataFrame, or a tuple of two DataFrames when
            ``on="both"``. Matrices contain only rows retained by formula
            evaluation, indexed by the corresponding caller labels; omitted
            rows are not restored as NaN feature rows.

        Raises:
            ValueError: If the object is not IPW-adjusted, if target is missing
                for ``on in {"target", "both"}``, if recomputation of sample-side
                artifacts is required but no target is available, if ``on`` is
                invalid, or if ``data`` has mismatched covariate columns.

        Notes:
            When ``data`` is None and stored fit artifacts are stale for the
            current rows (e.g., after ``set_fitted_model()``), this method
            recomputes and caches refreshed matrices.  That cache update is an
            intentional in-memory mutation.  When ``data`` is provided, no
            caching occurs.

        Examples:
            >>> import pandas as pd
            >>> from balance.sample_frame import SampleFrame
            >>> from balance.balance_frame import BalanceFrame
            >>> resp = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [1, 2], "x": [0.0, 1.0], "weight": [1.0, 1.0]}))
            >>> tgt = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [3, 4], "x": [0.2, 0.8], "weight": [1.0, 1.0]}))
            >>> adjusted = BalanceFrame(sample=resp, target=tgt).fit(method="ipw")
            >>> x_s, x_t = adjusted.design_matrix(on="both")
            >>> x_s.shape[0], x_t.shape[0]
            (2, 2)
        """
        if on not in ("sample", "target", "both"):
            raise ValueError("on must be one of: 'sample', 'target', 'both'")
        model = self._require_ipw_model()
        columns: list[str] = _assert_type(model.get("X_matrix_columns"), list)

        # --- data= path: compute from external data, no caching ---
        if data is not None:
            self._validate_data_covariates(data)
            if on in ("target", "both") and data._sf_target is None:
                raise ValueError(
                    "data must have a target set for on='target' or on='both'."
                )
            sample_matrix, target_matrix, sample_rows, target_rows = (
                self._compute_ipw_matrices(model, source=data)
            )
            sample_df_result = self._matrix_to_dataframe(
                sample_matrix, data._sf_sample.df.index.take(sample_rows), columns
            )
            target_df_result = (
                self._matrix_to_dataframe(
                    target_matrix,
                    _assert_type(data._sf_target).df.index.take(target_rows),
                    columns,
                )
                if data._sf_target is not None
                else None
            )
            if on == "sample":
                return sample_df_result
            if on == "target":
                return _assert_type(target_df_result)
            return (sample_df_result, _assert_type(target_df_result))

        # --- default path: use stored/cached artifacts ---
        sample_df: pd.DataFrame | None = None
        target_df: pd.DataFrame | None = None

        if on in ("sample", "both"):
            if model.get("model_matrix_sample") is None:
                raise ValueError(
                    "IPW model is missing fit-time sample matrix. Call "
                    "BalanceFrame.fit(method='ipw') or run ipw(..., "
                    "store_fit_matrices=True) before using design_matrix(on='sample'/'both')."
                )
            self._ensure_fresh_ipw_artifacts(model, "sample", "model_matrix_sample")
            sample_idx = pd.Index(model.get("sample_index", self._sf_sample.df.index))
            sample_df = self._matrix_to_dataframe(
                model["model_matrix_sample"], sample_idx, columns
            )
            if len(sample_df) == len(self._sf_sample.df):
                sample_df = cast(
                    pd.DataFrame,
                    self._align_to_index(
                        sample_df, self._sf_sample.df.index, "design_matrix()"
                    ),
                )

        if on in ("target", "both"):
            self._require_target()
            if model.get("model_matrix_target") is None:
                raise ValueError(
                    "IPW model is missing fit-time target matrix. Call "
                    "BalanceFrame.fit(method='ipw') or run ipw(..., "
                    "store_fit_matrices=True) before using design_matrix(on='target'/'both')."
                )
            self._ensure_fresh_ipw_artifacts(model, "target", "model_matrix_target")
            current_target_idx = _assert_type(self._sf_target).df.index
            target_idx = pd.Index(model.get("target_index", current_target_idx))
            target_df = self._matrix_to_dataframe(
                model["model_matrix_target"], target_idx, columns
            )
            if len(target_df) == len(current_target_idx):
                target_df = cast(
                    pd.DataFrame,
                    self._align_to_index(
                        target_df, current_target_idx, "design_matrix()"
                    ),
                )

        if on == "sample":
            return _assert_type(sample_df)
        if on == "target":
            return _assert_type(target_df)
        return (_assert_type(sample_df), _assert_type(target_df))

    @overload
    def predict_proba(  # noqa: E704
        self,
        on: Literal["sample"],
        output: Literal["probability", "link"] = ...,
        *,
        data: BalanceFrame | None = ...,
    ) -> pd.Series: ...

    @overload
    def predict_proba(  # noqa: E704
        self,
        on: Literal["target"],
        output: Literal["probability", "link"] = ...,
        *,
        data: BalanceFrame | None = ...,
    ) -> pd.Series: ...

    @overload
    def predict_proba(  # noqa: E704
        self,
        on: Literal["both"] = ...,
        output: Literal["probability", "link"] = ...,
        *,
        data: BalanceFrame | None = ...,
    ) -> tuple[pd.Series, pd.Series]: ...

    def predict_proba(
        self,
        on: Literal["sample", "target", "both"] = "both",
        output: Literal["probability", "link"] = "probability",
        *,
        data: BalanceFrame | None = None,
    ) -> pd.Series | tuple[pd.Series, pd.Series]:
        """Return IPW propensity scores.

        Returns the propensity scores (predicted probabilities of being in
        the sample vs target) from the fitted IPW model.  A target row with
        high propensity is well-represented in the sample; a low score
        indicates underrepresentation.

        When ``data`` is provided, the stored model is applied to ``data``'s
        covariates and fresh predictions are returned without caching.  When
        ``data`` is None (default), stored/cached predictions for this
        object's own data are returned (original behavior).

        Args:
            on: Which population to predict on (``"sample"``, ``"target"``,
                or ``"both"``).
            output: Output scale. ``"probability"`` returns class-1 propensity
                probabilities. ``"link"`` returns logit-transformed values.
            data: An optional BalanceFrame whose covariates are scored using
                this object's stored model.  Must have matching covariate
                column names.  The ``data`` BalanceFrame needs a target for
                ``on="target"`` or ``on="both"``.

        Returns:
            A prediction Series, or a tuple of two Series when ``on="both"``.

        Raises:
            ValueError: If the object is not IPW-adjusted, if target is missing
                for ``on in {"target", "both"}``, if recomputation of sample-side
                predictions is required but no target is available, if ``on`` is
                invalid, or if ``data`` has mismatched covariate columns.

        Notes:
            When ``data`` is None and stored fit-time predictions are stale
            for the current rows, this method may recompute and cache refreshed
            probabilities/links.  When ``data`` is provided, no caching occurs.

        Examples:
            >>> import pandas as pd
            >>> from balance.sample_frame import SampleFrame
            >>> from balance.balance_frame import BalanceFrame
            >>> resp = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [1, 2], "x": [0.0, 1.0], "weight": [1.0, 1.0]}))
            >>> tgt = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [3, 4], "x": [0.2, 0.8], "weight": [1.0, 1.0]}))
            >>> adjusted = BalanceFrame(sample=resp, target=tgt).fit(method="ipw")
            >>> p = adjusted.predict_proba(on="target", output="probability")
            >>> int(p.shape[0])
            2
        """
        if output not in ("probability", "link"):
            raise ValueError("output must be one of: 'probability', 'link'")
        if on not in ("sample", "target", "both"):
            raise ValueError("on must be one of: 'sample', 'target', 'both'")
        model = self._require_ipw_model()

        # --- data= path: compute from external data, no caching ---
        if data is not None:
            from balance.weighting_methods.ipw import link_transform

            self._validate_data_covariates(data)
            if on in ("target", "both") and data._sf_target is None:
                raise ValueError(
                    "data must have a target set for on='target' or on='both'."
                )
            sample_matrix, target_matrix, sample_rows, target_rows = (
                self._compute_ipw_matrices(model, source=data)
            )
            fit_model = _assert_type(model.get("fit"))

            sample_series_result: pd.Series | None = None
            target_series_result: pd.Series | None = None

            if on in ("sample", "both"):
                prob = self._compact_ipw_probabilities(fit_model, sample_matrix)
                if output == "link":
                    values_arr = link_transform(prob)
                else:
                    values_arr = prob
                sample_series_result = _restore_dropped_rows(
                    values_arr, sample_rows, data._sf_sample.df.index
                )

            if on in ("target", "both"):
                prob = self._compact_ipw_probabilities(fit_model, target_matrix)
                if output == "link":
                    values_arr = link_transform(prob)
                else:
                    values_arr = prob
                target_series_result = _restore_dropped_rows(
                    values_arr, target_rows, _assert_type(data._sf_target).df.index
                )

            if on == "sample":
                return _assert_type(sample_series_result)
            if on == "target":
                return _assert_type(target_series_result)
            return (
                _assert_type(sample_series_result),
                _assert_type(target_series_result),
            )

        # --- default path: use stored/cached artifacts ---
        sample_series: pd.Series | None = None
        target_series: pd.Series | None = None

        for side in ("sample", "target"):
            if side == "sample" and on not in ("sample", "both"):
                continue
            if side == "target" and on not in ("target", "both"):
                continue
            if side == "target":
                self._require_target()

            stored_key = (
                f"{side}_probability" if output == "probability" else f"{side}_link"
            )
            values = model.get(stored_key)
            if not isinstance(values, np.ndarray):
                raise ValueError(
                    f"IPW model is missing fit-time {side} predictions for predict_proba(). "
                    "Call BalanceFrame.fit(method='ipw') or run ipw(..., "
                    f"store_fit_metadata=True) before using predict_proba(on='{side}'/'both')."
                )

            self._ensure_fresh_ipw_artifacts(model, side, stored_key)  # type: ignore[arg-type]
            # Re-read after potential refresh.
            values = model.get(stored_key)

            if side == "sample":
                current_idx = self._sf_sample.df.index
            else:
                current_idx = _assert_type(self._sf_target).df.index
            rows = np.asarray(model.get(f"{side}_rows", np.arange(len(current_idx))))
            if len(rows) == len(current_idx):
                stored_idx = pd.Index(model.get(f"{side}_index", current_idx))
                series = cast(
                    pd.Series,
                    self._align_to_index(
                        pd.Series(_assert_type(values), index=stored_idx),
                        current_idx,
                        "predict_proba()",
                    ),
                )
            else:
                series = _restore_dropped_rows(_assert_type(values), rows, current_idx)
            if side == "sample":
                sample_series = series
            else:
                target_series = series

        if on == "sample":
            return _assert_type(sample_series)
        if on == "target":
            return _assert_type(target_series)
        return (_assert_type(sample_series), _assert_type(target_series))

    def predict_weights(
        self,
        *,
        data: BalanceFrame | None = None,
    ) -> pd.Series:
        """Predict responder weights from the fitted model's artifacts.

        Reconstructs adjusted survey weights from stored fit-time artifacts
        (propensity links, design weights, class balancing, trimming
        parameters).  On the fitted object itself, the result is numerically
        equivalent to ``self.weights().df`` (within floating-point tolerance)
        and serves as a validation that the stored artifacts are sufficient
        to reproduce the adjustment.

        When ``data`` is provided, computes weights for ``data``'s sample
        using the stored model, without caching.  This is the one-liner
        alternative to the ``set_fitted_model`` workflow::

            fitted.predict_weights(data=holdout_bf)

        When ``data`` is None (default), uses this object's own data
        (original behavior).

        For IPW/CBPS fits with data-dependent transformations, ``data=`` replay
        is supported only when both raw covariate frames match this fitted
        object's frames under ``DataFrame.equals`` (including covariate dtypes,
        labels, ordering and missingness). Unchanged copies and pickle round
        trips qualify; dtype casts or changed row labels do not. For different
        data, fit deterministic transformations or refit on the scoring frames.

        Dispatches by the adjustment method stored in the model dict:

        - **IPW**: uses stored fit-time metadata (links, class balancing,
          trimming, and design weights) to reproduce fitted responder weights.
        - **CBPS**: rebuilds the CBPS scoring artifacts from stored metadata
          and supports both in-place and ``data=...`` holdout scoring.
        - **Poststratify**: replays fitted cell-ratio metadata in-place and
          supports ``data=...`` transfer scoring. Models fitted with
          ``transformations='default'`` or direct data-dependent helpers
          such as :func:`balance.utils.data_transformation.quantize` /
          :func:`balance.utils.data_transformation.fct_lump` are rejected
          for transfer; pass deterministic transformations explicitly or
          re-fit poststratify on the scoring data.
        - **Rake**: replays fitted cell-ratio artifacts in-place and supports
          ``data=...`` transfer scoring. See :func:`balance.weighting_methods.rake.rake`
          Notes for validity constraints and interpretation.
        - **Other methods**: not yet supported — will raise with guidance.

        Args:
            data: An optional BalanceFrame whose sample covariates are scored
                using this object's stored model.  Must have matching covariate
                column names and a target set. Supported for IPW, CBPS, rake,
                and poststratify.

        Returns:
            A Series of predicted responder weights.

        Raises:
            ValueError: If no fitted model is available, if the method is
                unsupported, if required target data is missing, or if
                ``data`` has mismatched covariate columns.

        Examples:
            >>> import pandas as pd
            >>> from balance.sample_frame import SampleFrame
            >>> from balance.balance_frame import BalanceFrame
            >>> resp = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [1, 2], "x": [0.0, 1.0], "weight": [1.0, 1.0]}))
            >>> tgt = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [3, 4], "x": [0.2, 0.8], "weight": [1.0, 1.0]}))
            >>> adjusted = BalanceFrame(sample=resp, target=tgt).fit(method="ipw")
            >>> w = adjusted.predict_weights()
            >>> int(w.shape[0])
            2
        """
        # NOTE: The data= path intentionally duplicates the weight computation
        # from set_fitted_model() rather than calling it. set_fitted_model()
        # could be reused (scored = data.set_fitted_model(self, inplace=False);
        # return scored.weight_series), but:
        # 1. It does unnecessary work (deepcopy, _links, _adjustment_model)
        #    that would be immediately discarded.
        # 2. design_matrix(data=...) and predict_proba(data=...) cannot use
        #    the same pattern — they need intermediate results (matrices,
        #    probabilities), not final weights. Keeping all three data= paths
        #    parallel is clearer.
        if data is not None:
            self._validate_data_covariates(data)
            model = self._require_fitted_model()
            method = model.get("method")
            if method == "cbps":
                return self._predict_weights_cbps(model, source=data)
            if method == "rake":
                return self._predict_weights_rake(model, source=data)
            if method == "poststratify":
                return self._predict_weights_poststratify(model, source=data)
            if method != "ipw":
                raise ValueError(
                    f"predict_weights(data=...) is not yet supported for method '{method}'. "
                    "Currently only 'ipw', 'cbps', 'poststratify', and 'rake' are supported. "
                    "Use adjust() to obtain weights directly for other methods."
                )
            from balance.weighting_methods.ipw import link_transform, weights_from_link

            fit_obj = model.get("fit")
            columns = model.get("X_matrix_columns")
            if fit_obj is None or not isinstance(columns, list):
                raise ValueError(
                    "IPW model metadata is missing fitted model information."
                )

            sample_matrix, _target_matrix, sample_rows, target_rows = (
                self._compute_ipw_matrices(model, source=data)
            )
            prob = self._compact_ipw_probabilities(fit_obj, sample_matrix)
            link = link_transform(prob)

            if data._sf_target is None:
                raise ValueError("data must have a target set for predict_weights().")
            sample_weights = data._sf_sample.df_weights.iloc[:, 0].iloc[sample_rows]
            target_weights = (
                _assert_type(data._sf_target).df_weights.iloc[:, 0].iloc[target_rows]
            )
            if len(sample_rows) == 0 or len(target_rows) == 0:
                return pd.Series(
                    np.nan,
                    index=data._sf_sample.df.index,
                    name=getattr(data._sf_sample.weight_series, "name", None),
                    dtype=float,
                )

            training_target_weights = model.get("training_target_weights")
            if isinstance(training_target_weights, pd.Series):
                train_sum = training_target_weights.sum()
                data_sum = target_weights.sum()
                if train_sum > 0 and abs(train_sum - data_sum) / train_sum > 0.01:
                    logger.warning(
                        "predict_weights(data=...): data's target weights sum (%.2f) "
                        "differs from training target weights sum (%.2f). The "
                        "balance_classes correction and weight normalization will "
                        "use data's weights, which may produce different results "
                        "than the training fit.",
                        target_weights.sum(),
                        training_target_weights.sum(),
                    )

            predicted = weights_from_link(
                link=link,
                balance_classes=bool(model.get("balance_classes", True)),
                sample_weights=sample_weights,
                target_weights=target_weights,
                weight_trimming_mean_ratio=model.get("weight_trimming_mean_ratio"),
                weight_trimming_percentile=model.get("weight_trimming_percentile"),
            )
            weight_name = getattr(data._sf_sample.weight_series, "name", None)
            return _restore_dropped_rows(
                predicted, sample_rows, data._sf_sample.df.index
            ).rename(weight_name)

        self._require_target()
        model = self._require_fitted_model()
        method = model.get("method")

        if method == "ipw":
            return self._predict_weights_ipw(model)
        if method == "cbps":
            return self._predict_weights_cbps(model)
        if method == "poststratify":
            return self._predict_weights_poststratify(model)
        if method == "rake":
            return self._predict_weights_rake(model)

        raise ValueError(
            f"predict_weights() is not yet supported for method '{method}'. "
            "Currently only 'ipw', 'cbps', 'poststratify', and 'rake' are supported. "
            "Use adjust() to obtain weights directly for other methods."
        )

    def _predict_weights_rake(
        self,
        model: dict[str, Any],
        source: BalanceFrame | None = None,
    ) -> pd.Series:
        """Thin wrapper around :func:`weighting_methods.rake._predict_weights_from_model`.

        Resolves ``self`` vs ``source`` (the BalanceFrame whose covariates
        are scored), validates that the resolved frame has a target set,
        extracts plain DataFrames/Series from it, delegates the actual
        cell-ratio replay to ``_predict_weights_from_model``, then renames
        the result to the active weight column and aligns it to the
        scoring sample's full index.

        Validation order: the target-not-set check runs *before*
        ``_predict_weights_from_model`` checks for missing model metadata.
        Both errors are caller-fixable; we raise the target one first
        because a missing target is more typical when callers compose
        ``predict_weights(data=new_bf)`` against a freshly built
        ``new_bf`` and forget to ``set_target``.
        """
        from balance.weighting_methods.rake import _predict_weights_from_model

        bf = source if source is not None else self
        if source is not None and bf._sf_target is None:
            raise ValueError(
                "data must have a target set for rake predict_weights(data=...)."
            )

        target_frame = _assert_type(bf._sf_target)
        predicted = _predict_weights_from_model(
            model=model,
            sample_df=bf._sf_sample.df_covars,
            sample_weights_full=bf._sf_sample.df_weights.iloc[:, 0],
            target_df=target_frame.df_covars,
            target_weights=target_frame.df_weights.iloc[:, 0],
            is_transfer=source is not None,
        )

        weight_name = getattr(_assert_type(bf.weight_series), "name", None)
        return cast(
            pd.Series,
            self._align_to_index(
                predicted.rename(weight_name),
                bf._sf_sample.df.index,
                caller="predict_weights()",
                method_name="rake",
            ),
        )

    def _resolve_ipw_link(self, model: dict[str, Any]) -> np.ndarray:
        """Resolve sample link values from stored artifacts or recomputation."""
        model_link = model.get("sample_link")
        current_sample_idx = self._sf_sample.df.index
        model_sample_idx = pd.Index(model.get("sample_index", current_sample_idx))
        if (
            isinstance(model_link, np.ndarray)
            and model_link.shape[0] == len(current_sample_idx)
            and model_sample_idx.equals(current_sample_idx)
        ):
            return model_link
        return self.predict_proba(on="sample", output="link").to_numpy()

    def _resolve_design_weights(
        self,
        model: dict[str, Any],
        link: np.ndarray,
    ) -> tuple[pd.Series, pd.Series]:
        """Resolve sample and target design weights for predict_weights().

        Uses stored training weights when available and compatible; falls
        back to current design weights with a warning otherwise.
        """
        current_sample_weights = self._sf_sample.df_weights.iloc[:, 0]
        current_target_weights = _assert_type(self._sf_target).df_weights.iloc[:, 0]

        sample_weights = model.get("training_sample_weights")
        if (
            not isinstance(sample_weights, pd.Series)
            or len(sample_weights) != len(link)
            or not sample_weights.index.equals(current_sample_weights.index)
        ):
            logger.warning(
                "Falling back to current sample design weights in predict_weights(); "
                "stored training_sample_weights are unavailable or incompatible."
            )
            sample_weights = current_sample_weights

        target_weights = model.get("training_target_weights")
        if (
            not isinstance(target_weights, pd.Series)
            or len(target_weights) != len(current_target_weights)
            or not target_weights.index.equals(current_target_weights.index)
        ):
            logger.warning(
                "Falling back to current target design weights in predict_weights(); "
                "stored training_target_weights are unavailable or incompatible."
            )
            target_weights = current_target_weights

        return sample_weights, target_weights

    def _predict_weights_ipw(self, model: dict[str, Any]) -> pd.Series:
        """IPW-specific weight prediction from stored fit artifacts."""
        from balance.weighting_methods.ipw import weights_from_link

        fit = model.get("fit")
        columns = model.get("X_matrix_columns")
        if fit is None or not isinstance(columns, list):
            raise ValueError("IPW model metadata is missing fitted model information.")

        current_sample_idx = self._sf_sample.df.index
        current_target_idx = _assert_type(self._sf_target).df.index
        for prefix in ("scoring", "training"):
            input_sample_idx = model.get(f"{prefix}_sample_input_index")
            input_target_idx = model.get(f"{prefix}_target_input_index")
            stored_link = model.get(f"{prefix}_sample_link")
            stored_sample_weights = model.get(f"{prefix}_sample_weights")
            stored_target_weights = model.get(f"{prefix}_target_weights")
            rows = model.get(f"{prefix}_sample_rows")
            if not (
                isinstance(input_sample_idx, pd.Index)
                and input_sample_idx.equals(current_sample_idx)
                and isinstance(input_target_idx, pd.Index)
                and input_target_idx.equals(current_target_idx)
                and isinstance(stored_link, np.ndarray)
                and isinstance(stored_sample_weights, pd.Series)
                and isinstance(stored_target_weights, pd.Series)
                and isinstance(rows, np.ndarray)
            ):
                continue
            if (
                prefix == "training"
                and len(rows) == len(current_sample_idx)
                and len(stored_target_weights) == len(current_target_idx)
            ):
                continue
            if len(rows) == 0 or len(stored_target_weights) == 0:
                return pd.Series(
                    np.nan,
                    index=current_sample_idx,
                    name=getattr(self.weight_series, "name", None),
                    dtype=float,
                )
            predicted = weights_from_link(
                stored_link,
                bool(model.get("balance_classes", True)),
                stored_sample_weights,
                stored_target_weights,
                model.get("weight_trimming_mean_ratio"),
                model.get("weight_trimming_percentile"),
            )
            return _restore_dropped_rows(predicted, rows, current_sample_idx).rename(
                getattr(self.weight_series, "name", None)
            )

        link = self._resolve_ipw_link(model)
        sample_weights, target_weights = self._resolve_design_weights(model, link)

        predicted = weights_from_link(
            link=link,
            balance_classes=bool(model.get("balance_classes", True)),
            sample_weights=sample_weights,
            target_weights=target_weights,
            weight_trimming_mean_ratio=model.get("weight_trimming_mean_ratio"),
            weight_trimming_percentile=model.get("weight_trimming_percentile"),
        )
        current_sample_idx = self._sf_sample.df.index
        model_sample_idx = pd.Index(model.get("sample_index", current_sample_idx))
        sample_idx = model_sample_idx
        if len(sample_idx) != len(predicted) or not sample_idx.equals(
            current_sample_idx
        ):
            sample_idx = current_sample_idx
        weight_name = getattr(_assert_type(self.weight_series), "name", None)
        return cast(
            pd.Series,
            self._align_to_index(
                pd.Series(predicted.values, index=sample_idx),
                self._sf_sample.df.index,
                caller="predict_weights()",
            ),
        ).rename(weight_name)

    @staticmethod
    def _validate_cbps_metadata(
        model: dict[str, Any],
    ) -> tuple[np.ndarray, list[str], np.ndarray, np.ndarray, list[str], str]:
        """Validate CBPS fit metadata and return the artifacts needed for scoring."""
        required_metadata = (
            "variables",
            "na_action",
            "model_matrix_mean",
            "model_matrix_std",
            "formula",
            "transformations",
            "beta_optimal_model_space",
            "svd_s",
            "svd_Vh",
            "X_matrix_columns",
        )
        missing = [key for key in required_metadata if key not in model]
        if missing:
            raise ValueError(
                "CBPS model is missing fit-time metadata "
                f"({missing}) for predict_weights(). "
                "Call BalanceFrame.fit(method='cbps') or run cbps(..., "
                "store_fit_metadata=True)."
            )
        beta_opt_model_space = model.get("beta_optimal_model_space")
        fit_columns = model.get("X_matrix_columns")
        svd_s = model.get("svd_s")
        svd_Vh = model.get("svd_Vh")
        variables = model.get("variables")
        if (
            not isinstance(beta_opt_model_space, np.ndarray)
            or not isinstance(fit_columns, list)
            or not isinstance(svd_s, np.ndarray)
            or not isinstance(svd_Vh, np.ndarray)
        ):
            raise ValueError(
                "CBPS model metadata is malformed for predict_weights() scoring."
            )
        if not isinstance(variables, list):
            raise ValueError(
                "CBPS model is missing fit-time variables for predict_weights(). "
                "Call BalanceFrame.fit(method='cbps') or run cbps(..., "
                "store_fit_metadata=True)."
            )
        na_action = cast(str, model.get("na_action", "add_indicator"))
        if na_action == "drop":
            raise ValueError(
                "predict_weights() is unsupported for CBPS models fitted with "
                "na_action='drop' because dropped rows cannot be reconstructed "
                "reliably. Re-fit with na_action='add_indicator'."
            )
        return (
            beta_opt_model_space,
            fit_columns,
            svd_s,
            svd_Vh,
            cast(list[str], variables),
            na_action,
        )

    def _build_cbps_scoring_matrix(
        self,
        bf: BalanceFrame,
        model: dict[str, Any],
        fit_columns: list[str],
        variables: list[str],
        na_action: str,
        svd_s: np.ndarray,
        svd_Vh: np.ndarray,
        beta_opt_model_space: np.ndarray,
    ) -> tuple[np.ndarray, int, int, np.ndarray, np.ndarray]:
        """Rebuild the CBPS scoring matrix ``U`` from stored fit artifacts."""
        self._validate_transfer_transformations(model, bf, "cbps")
        sample_covars, target_covars = self._select_fitted_input_covariates(
            bf._sf_sample.covars().df,
            _assert_type(bf._sf_target).covars().df,
            model.get("variables_before_transformations"),
            "CBPS design matrix",
        )
        sample_covars, target_covars = balance_adjustment.apply_transformations(
            (sample_covars.copy(), target_covars.copy()),
            transformations=model.get("transformations", "default"),
        )
        sample_covars = sample_covars.loc[:, variables]
        target_covars = target_covars.loc[:, variables]

        projected_columns = [c for c in fit_columns if c != "Intercept"]
        matrix_out = build_design_matrix(
            sample_covars,
            target_covars,
            use_model_matrix=True,
            formula=model.get("formula"),
            one_hot_encoding=False,
            na_action=na_action,
            project_to_columns=projected_columns,
            matrix_type="dense",
            preprocessing_state=model.get("preprocessing_state"),
        )
        combined_matrix = np.asarray(matrix_out["combined_matrix"])
        sample_n = cast(int, matrix_out["sample_n"])
        target_n = combined_matrix.shape[0] - sample_n
        sample_rows = np.asarray(
            matrix_out.get("sample_rows", np.arange(len(sample_covars))), dtype=int
        )
        target_rows = np.asarray(
            matrix_out.get("target_rows", np.arange(len(target_covars))), dtype=int
        )

        model_matrix_mean = np.asarray(model.get("model_matrix_mean"), dtype=float)
        model_matrix_std = np.asarray(model.get("model_matrix_std"), dtype=float)
        if (
            model_matrix_mean.shape[0] != combined_matrix.shape[1]
            or model_matrix_std.shape[0] != combined_matrix.shape[1]
        ):
            raise ValueError(
                "CBPS model metadata has incompatible standardization vectors for "
                "predict_weights()."
            )
        with np.errstate(divide="ignore", invalid="ignore"):
            combined_matrix = (combined_matrix - model_matrix_mean) / model_matrix_std
        X_matrix = np.c_[np.ones(combined_matrix.shape[0]), combined_matrix]
        if np.any(~np.isfinite(X_matrix)):
            raise ValueError(
                "CBPS predict_weights() produced non-finite standardized design "
                "matrix values."
            )
        if svd_Vh.shape[1] != X_matrix.shape[1]:
            raise ValueError(
                "CBPS model metadata has incompatible SVD components for "
                "predict_weights()."
            )
        if svd_s.shape[0] != svd_Vh.shape[0]:
            raise ValueError(
                "CBPS model metadata has inconsistent SVD dimensions for "
                "predict_weights()."
            )
        with np.errstate(divide="ignore", invalid="ignore"):
            s_inv = np.where(svd_s > 1e-10, 1.0 / svd_s, 0.0)
        U_matrix = np.matmul(X_matrix, svd_Vh.T * s_inv)
        if U_matrix.shape[1] != beta_opt_model_space.shape[0]:
            raise ValueError(
                "CBPS model metadata has incompatible coefficient dimensions for "
                "predict_weights()."
            )
        return U_matrix, sample_n, target_n, sample_rows, target_rows

    @staticmethod
    def _resolve_cbps_training_weights(
        bf: BalanceFrame,
        model: dict[str, Any],
        use_training_weights: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (sample_weights, target_weights) for CBPS scoring.

        For in-place scoring (``use_training_weights=True``) the stored
        training weights are required: falling back to the active
        ``df_weights`` would silently use the *adjusted* weights after
        ``fit()`` and produce incorrect predictions.
        """
        if use_training_weights:
            training_sample_weights = model.get("training_sample_weights")
            training_target_weights = model.get("training_target_weights")
            if not (
                isinstance(training_sample_weights, pd.Series)
                and isinstance(training_target_weights, pd.Series)
                and training_sample_weights.index.equals(
                    bf._sf_sample.df.index.take(
                        np.asarray(
                            model.get("sample_rows", np.arange(len(bf._sf_sample.df)))
                        )
                    )
                )
                and training_target_weights.index.equals(
                    _assert_type(bf._sf_target).df.index.take(
                        np.asarray(
                            model.get(
                                "target_rows",
                                np.arange(len(_assert_type(bf._sf_target).df)),
                            )
                        )
                    )
                )
            ):
                raise ValueError(
                    "CBPS predict_weights() requires stored training weights that "
                    "align with the current sample/target indices. Re-fit with "
                    "BalanceFrame.fit(method='cbps') so the training weights are "
                    "persisted, or pass data=... to score a holdout frame."
                )
            return (
                training_sample_weights.to_numpy(),
                training_target_weights.to_numpy(),
            )
        sample_weights = bf._sf_sample.df_weights.iloc[:, 0].to_numpy()
        target_weights = _assert_type(bf._sf_target).df_weights.iloc[:, 0].to_numpy()
        return sample_weights, target_weights

    @staticmethod
    def _compute_cbps_design_weights(
        sample_weights: np.ndarray,
        target_weights: np.ndarray,
        balance_classes: bool,
    ) -> np.ndarray:
        """Compute CBPS design weights with explicit zero-sum guards."""
        sample_sum = float(np.sum(sample_weights))
        target_sum = float(np.sum(target_weights))
        if sample_sum <= 0 or target_sum <= 0:
            raise ValueError(
                "CBPS predict_weights() requires positive sample and target weight "
                "sums; got sample_sum={sample_sum}, target_sum={target_sum}.".format(
                    sample_sum=sample_sum, target_sum=target_sum
                )
            )
        sample_n = sample_weights.shape[0]
        target_n = target_weights.shape[0]
        if balance_classes:
            total_n = sample_n + target_n
            return np.asarray(
                total_n
                / 2
                * np.concatenate(
                    (sample_weights / sample_sum, target_weights / target_sum)
                )
            )
        design_weights = np.concatenate((sample_weights, target_weights))
        design_mean = float(np.mean(design_weights))
        if design_mean <= 0:
            raise ValueError(
                "CBPS predict_weights() requires a positive mean of combined "
                "sample+target weights when balance_classes=False."
            )
        return design_weights / design_mean

    def _predict_weights_cbps(
        self,
        model: dict[str, Any],
        source: BalanceFrame | None = None,
    ) -> pd.Series:
        """CBPS-specific weight prediction from stored fit artifacts."""
        from balance.weighting_methods.cbps import (
            compute_pseudo_weights_from_logit_probs,
            logit_truncated,
        )

        bf = source if source is not None else self
        if bf._sf_target is None:
            raise ValueError("data must have a target set for predict_weights().")

        (
            beta_opt_model_space,
            fit_columns,
            svd_s,
            svd_Vh,
            variables,
            na_action,
        ) = self._validate_cbps_metadata(model)

        U_matrix, sample_n, target_n, sample_rows, target_rows = (
            self._build_cbps_scoring_matrix(
                bf,
                model,
                fit_columns,
                variables,
                na_action,
                svd_s,
                svd_Vh,
                beta_opt_model_space,
            )
        )
        if sample_n == 0 or target_n == 0:
            return pd.Series(
                np.nan,
                index=bf._sf_sample.df.index,
                name=getattr(bf._sf_sample.weight_series, "name", None),
                dtype=float,
            )

        sample_weights, target_weights = self._resolve_cbps_training_weights(
            bf, model, use_training_weights=source is None
        )
        if source is not None:
            sample_weights = sample_weights[sample_rows]
            target_weights = target_weights[target_rows]
        sample_n_actual = sample_weights.shape[0]
        target_n_actual = target_weights.shape[0]
        if sample_n != sample_n_actual:
            raise ValueError(
                "CBPS predict_weights() failed due to sample row misalignment while "
                "rebuilding the model matrix."
            )
        if (sample_n_actual + target_n_actual) != U_matrix.shape[0]:
            raise ValueError(
                "CBPS predict_weights() failed because rebuilt CBPS matrix rows do "
                "not match sample+target weights."
            )

        design_weights = self._compute_cbps_design_weights(
            sample_weights,
            target_weights,
            balance_classes=bool(model.get("balance_classes", True)),
        )
        in_pop = np.concatenate(
            (np.zeros(sample_n_actual), np.ones(target_n_actual))
        ).astype(float)

        probs = logit_truncated(U_matrix, beta_opt_model_space)
        pseudo = np.abs(
            compute_pseudo_weights_from_logit_probs(probs, design_weights, in_pop)
        )
        weights = design_weights[:sample_n_actual] * pseudo[:sample_n_actual]
        if np.any(~np.isfinite(weights)):
            raise ValueError(
                "CBPS predict_weights() produced non-finite intermediate weights."
            )
        weights = balance_adjustment._trim_propensity_weights(
            pd.Series(weights),
            sample_weights != 0,
            weight_trimming_mean_ratio=model.get("weight_trimming_mean_ratio"),
            weight_trimming_percentile=model.get("weight_trimming_percentile"),
        )
        weights = np.asarray(weights, dtype=float)
        if np.any(~np.isfinite(weights)):
            raise ValueError(
                "CBPS predict_weights() produced non-finite trimmed weights."
            )
        original_sum = float(np.sum(weights))
        if original_sum <= 0:
            raise ValueError("CBPS predict_weights() produced non-positive weight sum.")
        weights = weights / original_sum * float(np.sum(target_weights))
        return _restore_dropped_rows(
            weights, sample_rows, bf._sf_sample.df.index
        ).rename(getattr(bf._sf_sample.weight_series, "name", None))

    def _predict_weights_poststratify(
        self,
        model: dict[str, Any],
        source: BalanceFrame | None = None,
    ) -> pd.Series:
        """Thin wrapper around :func:`weighting_methods.poststratify._predict_weights_from_model`.

        Resolves ``self`` vs ``source`` (the BalanceFrame whose covariates
        are scored), validates that the resolved frame has a target set,
        extracts plain DataFrames/Series from it, delegates the actual
        cell-ratio replay to ``_predict_weights_from_model``, then renames
        the result to the active weight column and aligns it to the
        scoring sample's full index.

        Validation order: the target-not-set check runs *before*
        ``_predict_weights_from_model`` checks for missing model metadata.
        Both errors are caller-fixable; we raise the target one first
        because a missing target is more typical when callers compose
        ``predict_weights(data=new_bf)`` against a freshly built
        ``new_bf`` and forget to ``set_target``.
        """
        from balance.weighting_methods.poststratify import _predict_weights_from_model

        bf = source if source is not None else self
        if source is not None and bf._sf_target is None:
            raise ValueError(
                "data must have a target set for poststratify "
                "predict_weights(data=...)."
            )

        target_frame = _assert_type(bf._sf_target)
        predicted = _predict_weights_from_model(
            model=model,
            sample_df=bf._sf_sample.df_covars,
            sample_weights_full=bf._sf_sample.df_weights.iloc[:, 0],
            target_df=target_frame.df_covars,
            target_weights=target_frame.df_weights.iloc[:, 0],
            is_transfer=source is not None,
        )

        weight_name = getattr(_assert_type(bf.weight_series), "name", None)
        return cast(
            pd.Series,
            self._align_to_index(
                predicted.rename(weight_name),
                bf._sf_sample.df.index,
                caller="predict_weights()",
                method_name="poststratify",
            ),
        )

    @property
    def model(self) -> dict[str, Any] | None:
        """The adjustment model dictionary, or None if not adjusted.

        Examples:
            >>> import pandas as pd
            >>> from balance.sample_frame import SampleFrame
            >>> from balance.balance_frame import BalanceFrame
            >>> resp = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [1, 2], "x": [10.0, 20.0], "weight": [1.0, 1.0]}))
            >>> tgt = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [3, 4], "x": [15.0, 25.0], "weight": [1.0, 1.0]}))
            >>> bf = BalanceFrame(sample=resp, target=tgt)
            >>> bf.model is None
            True
        """
        return self._adjustment_model

    @property
    def adjustment_history(self) -> list[dict[str, Any]]:
        """Chronological adjustment model history.

        Returns a best-effort read-only copy of each recorded adjustment step
        so callers can inspect compound reweighting workflows without mutating
        internal state. The :attr:`model` property remains the latest
        adjustment model for backward compatibility.

        Deep-copy is attempted per entry; when a payload is not deepcopy-safe,
        the method falls back to copying the step dictionary and nested model
        mapping (when present).

        Examples:
            >>> import pandas as pd
            >>> from balance.sample_frame import SampleFrame
            >>> from balance.balance_frame import BalanceFrame
            >>> resp = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [1, 2], "x": [1.0, 2.0], "weight": [1.0, 1.0]}))
            >>> tgt = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [3, 4], "x": [1.5, 2.5], "weight": [1.0, 1.0]}))
            >>> bf = BalanceFrame(sample=resp, target=tgt).adjust(method="null")
            >>> len(bf.adjustment_history)
            1
        """
        return self._copy_adjustment_history_from(self, deep=True)

    # --- Conversion ---

    @classmethod
    def from_sample(cls, sample: Any) -> BalanceFrame:
        """Convert a :class:`~balance.sample_class.Sample` to a BalanceFrame.

        The Sample must have a target set (via ``Sample.set_target``).  If
        the Sample is adjusted, the adjustment state (unadjusted responders,
        model) is preserved.

        Args:
            sample: A :class:`~balance.sample_class.Sample` instance with
                a target.

        Returns:
            BalanceFrame: A new BalanceFrame mirroring the Sample's data,
                target, and adjustment state.

        Raises:
            TypeError: If *sample* is not a Sample instance.
            ValueError: If *sample* does not have a target set.

        Examples:
            >>> import pandas as pd
            >>> from balance.sample_class import Sample
            >>> from balance.balance_frame import BalanceFrame
            >>> s = Sample.from_frame(
            ...     pd.DataFrame({"id": [1, 2], "x": [10.0, 20.0], "weight": [1.0, 1.0]}))
            >>> t = Sample.from_frame(
            ...     pd.DataFrame({"id": [3, 4], "x": [15.0, 25.0], "weight": [1.0, 1.0]}))
            >>> bf = BalanceFrame.from_sample(s.set_target(t))
            >>> bf.is_adjusted
            False
        """
        # Lazy import: sample_class ↔ balance_frame have a circular dependency.
        from balance.sample_class import Sample

        if not isinstance(sample, Sample):
            raise TypeError(
                f"'sample' must be a Sample instance, got {type(sample).__name__}"
            )
        if not sample.has_target():
            raise ValueError(
                "Sample must have a target set. "
                "Use sample.set_target(target) before calling BalanceFrame.from_sample()."
            )

        responders_sf = SampleFrame.from_sample(sample)
        target_sf = deepcopy(_assert_type(sample._sf_target))

        bf = cls._create(sample=responders_sf, target=target_sf)

        if sample.is_adjusted():
            # Set unadjusted to a DIFFERENT SampleFrame so is_adjusted returns True
            bf._sf_sample_pre_adjust = deepcopy(sample._sf_sample_pre_adjust)
            bf._adjustment_model = sample.model
            bf._adjustment_history = cls._copy_adjustment_history_from(
                sample, deep=False
            )

        return bf

    def to_sample(self) -> Any:
        """Convert this BalanceFrame back to a :class:`~balance.sample_class.Sample`.

        Reconstructs a Sample with the responder data and target set.  If
        this BalanceFrame is adjusted, the returned Sample will also be
        adjusted — ``is_adjusted()`` returns True, ``has_target()`` returns
        True, and the original (unadjusted) weights are preserved via the
        ``"unadjusted"`` link.

        Returns:
            Sample: A Sample mirroring this BalanceFrame's data, target,
                and adjustment state.

        Examples:
            >>> import pandas as pd
            >>> from balance.sample_frame import SampleFrame
            >>> from balance.balance_frame import BalanceFrame
            >>> resp = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [1, 2, 3], "x": [10.0, 20.0, 30.0],
            ...                   "weight": [1.0, 1.0, 1.0]}))
            >>> tgt = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [4, 5, 6], "x": [15.0, 25.0, 35.0],
            ...                   "weight": [1.0, 1.0, 1.0]}))
            >>> bf = BalanceFrame(sample=resp, target=tgt)
            >>> s = bf.to_sample()
            >>> s.has_target()
            True
        """
        # Lazy import: sample_class ↔ balance_frame have a circular dependency.
        from balance.sample_class import Sample

        target = self._sf_target
        if target is None:
            raise ValueError(
                "Cannot convert to Sample: BalanceFrame has no target set."
            )

        target_sample = Sample._create(sample=deepcopy(target))
        result = Sample._create(
            sample=deepcopy(self._sf_sample), target=target_sample._sf_sample
        )
        links = result._links
        links["target"] = target_sample

        if self.is_adjusted:
            unadjusted = deepcopy(self._sf_sample_pre_adjust)
            result._sf_sample_pre_adjust = unadjusted
            links["unadjusted"] = Sample._create(
                sample=unadjusted, target=target_sample._sf_sample
            )
            result._adjustment_model = self._adjustment_model
            result._adjustment_history = self._copy_adjustment_history_from(
                self, deep=False
            )

        return result

    # --- BalanceDF integration ---

    def _build_links_dict(self) -> dict[str, BalanceDFSource]:
        """Build a ``_links`` dict matching Sample._links structure.

        Creates a dict mapping link names to SampleFrame instances for the
        target and (if adjusted) the unadjusted responders so that
        ``BalanceDF._balancedf_child_from_linked_samples`` can walk the
        links just as it does for the old ``Sample`` class.

        Returns:
            dict: Mapping of link names to BalanceDFSource instances.
        """
        links: dict[str, BalanceDFSource] = {}
        if self._sf_target is not None:
            links["target"] = self._sf_target
        if self.is_adjusted:
            links["unadjusted"] = self._sf_sample_pre_adjust
        return links

    def covars(self, formula: str | list[str] | None = None) -> Any:
        """Return a :class:`~balance.balancedf_class.BalanceDFCovars` for the responders.

        The returned object carries linked target (and unadjusted, if
        adjusted) views so that methods like ``.mean()`` and ``.asmd()``
        automatically include comparisons across sources.

        Args:
            formula: Optional formula string (or list) for model matrix
                construction. Passed through to BalanceDFCovars.

        Returns:
            BalanceDFCovars: Covariate view with linked sources.

        Examples:
            >>> import pandas as pd
            >>> from balance.sample_frame import SampleFrame
            >>> from balance.balance_frame import BalanceFrame
            >>> resp = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [1, 2], "x": [10.0, 20.0], "weight": [1.0, 1.0]}))
            >>> tgt = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [3, 4], "x": [15.0, 25.0], "weight": [1.0, 1.0]}))
            >>> bf = BalanceFrame(sample=resp, target=tgt)
            >>> bf.covars().df.columns.tolist()
            ['x']
        """
        from balance.balancedf_class import BalanceDFCovars, BalanceDFSource

        return BalanceDFCovars(
            cast(BalanceDFSource, self),
            links=self._build_links_dict(),
            formula=formula,
        )

    def weights(self) -> Any:
        """Return a :class:`~balance.balancedf_class.BalanceDFWeights` for the responders.

        The returned object carries linked target (and unadjusted, if
        adjusted) views for comparative weight analysis.

        Returns:
            BalanceDFWeights: Weight view with linked sources.

        Examples:
            >>> import pandas as pd
            >>> from balance.sample_frame import SampleFrame
            >>> from balance.balance_frame import BalanceFrame
            >>> resp = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [1, 2], "x": [10.0, 20.0], "weight": [1.0, 2.0]}))
            >>> tgt = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [3, 4], "x": [15.0, 25.0], "weight": [1.0, 1.0]}))
            >>> bf = BalanceFrame(sample=resp, target=tgt)
            >>> bf.weights().df.columns.tolist()
            ['weight']
        """
        from balance.balancedf_class import BalanceDFSource, BalanceDFWeights

        # Pass self (not _sf_sample) so that r_indicator and other methods
        # that access self._sample._links find the BalanceFrame's _links.
        return BalanceDFWeights(
            cast(BalanceDFSource, self), links=self._build_links_dict()
        )

    def outcomes(self) -> Any | None:
        """Return a :class:`~balance.balancedf_class.BalanceDFOutcomes`, or None.

        Returns ``None`` if the responder SampleFrame has no outcome columns.

        Returns:
            BalanceDFOutcomes or None: Outcome view with linked sources,
                or ``None`` if no outcomes are defined.

        Examples:
            >>> import pandas as pd
            >>> from balance.sample_frame import SampleFrame
            >>> from balance.balance_frame import BalanceFrame
            >>> resp = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [1, 2], "x": [10.0, 20.0],
            ...                   "y": [1.0, 0.0], "weight": [1.0, 1.0]}),
            ...     outcome_columns=["y"])
            >>> tgt = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [3, 4], "x": [15.0, 25.0], "weight": [1.0, 1.0]}))
            >>> bf = BalanceFrame(sample=resp, target=tgt)
            >>> bf.outcomes().df.columns.tolist()
            ['y']
        """
        if not self._sf_sample.outcome_columns:
            return None
        from balance.balancedf_class import BalanceDFOutcomes, BalanceDFSource

        return BalanceDFOutcomes(
            cast(BalanceDFSource, self), links=self._build_links_dict()
        )

    def outcomes_hat(self) -> Any | None:
        """Return a :class:`~balance.balancedf_class.BalanceDFOutcomesHat`, or None.

        Returns ``None`` if the responder SampleFrame has no predicted-outcome
        (``outcomes_hat`` / Y_hat) columns.  The returned view carries linked
        target (and unadjusted, if adjusted) sources so that ``.mean()`` and
        ``.mean_with_ci()`` automatically expand across the sources that
        actually carry predicted outcomes -- mirroring :meth:`outcomes`.  In
        particular, the weighted mean of the target's Y_hat is the
        g-computation / outcome-model estimate ``μ̂_OM``.

        Returns:
            BalanceDFOutcomesHat or None: Predicted-outcome view with linked
                sources, or ``None`` if no outcomes_hat columns are defined.

        Examples:
            >>> import pandas as pd
            >>> from balance.sample_frame import SampleFrame
            >>> from balance.balance_frame import BalanceFrame
            >>> resp = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [1, 2], "x": [10.0, 20.0], "weight": [1.0, 1.0]}))
            >>> tgt = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [3, 4], "x": [15.0, 25.0], "weight": [1.0, 1.0]}))
            >>> bf = BalanceFrame(sample=resp, target=tgt)
            >>> bf.outcomes_hat() is None
            True
            >>> resp.add_outcomes_hat_column("y_hat", pd.Series([0.3, 0.7]))
            >>> bf2 = BalanceFrame(sample=resp, target=tgt)
            >>> bf2.outcomes_hat().df.columns.tolist()
            ['y_hat']
        """
        # The view is available when EITHER the responder or a linked source
        # (target / unadjusted) carries outcomes_hat columns: the pure
        # outcome-model workflow populates only the TARGET (via
        # predict_outcomes(on="target")), and μ̂_OM is read from the target row.
        links = self._build_links_dict()
        has_any_hat = bool(self._sf_sample.outcomes_hat_columns) or any(
            bool(getattr(src, "outcomes_hat_columns", [])) for src in links.values()
        )
        if not has_any_hat:
            # Estimate guard: when an outcome model is fit and a target is set
            # but the target's outcomes_hat is unpopulated, returning None here
            # would surface as an unhelpful AttributeError on .mean(). Raise an
            # actionable error pointing at predict_outcomes(on="target").
            if (
                self._sf_sample._outcome_model is not None
                and self._sf_target is not None
            ):
                raise ValueError(
                    "outcomes_hat() cannot produce the outcome-model estimate "
                    "(μ̂_OM): an outcome model is fit but the target's "
                    "outcomes_hat columns are not populated. Call "
                    "predict_outcomes(on='target') first, then read "
                    "outcomes_hat().mean()."
                )
            return None
        from balance.balancedf_class import BalanceDFOutcomesHat, BalanceDFSource

        return BalanceDFOutcomesHat(cast(BalanceDFSource, self), links=links)

    def aipw(self, *, n_folds: int | None = None, random_seed: int = 2020) -> pd.Series:
        """Doubly-robust (AIPW) estimate ``μ̂_DR`` of the target-population mean.

        Combines the fitted outcome model ``ĝ`` (from :meth:`fit_outcome_model`)
        with the responder weights ``w`` to form the augmented / one-sample AIPW
        (doubly-robust) estimate of the target mean, per outcome column:

            μ̂_DR = wmean(ĝ(X_T), w_T) + wmean(Y − ĝ(X_S), w)

        (the augmentation runs over responders with an observed ``Y``). It is
        consistent if *either* the outcome model *or* the weighting model is
        correct. Companion to the other estimate accessors:
        ``outcomes().mean()`` gives ``μ̂_IPW`` and ``outcomes_hat().mean()`` gives
        ``μ̂_OM``; this gives ``μ̂_DR``.

        Requires a fitted outcome model, a target (:meth:`set_target`), and
        responder weights produced by :meth:`adjust`. The adjusted responder
        weights and target weights must have matching totals (within a relative
        tolerance of ``1e-6``), ensuring that both terms use weights on the
        same target-population scale. The default warns when the responder
        weights are constant, giving an unweighted residual correction.

        Pass ``n_folds=5`` to refit outcome learners on training folds and use
        held-out responder errors plus fold-averaged target predictions. The
        original variable selection, outcome-fit weighting and shared feature
        schema are preserved; any fold scalers and the learners are newly fitted.
        Stored models, predictions, weights and targets are not changed. The
        stored fit must describe the current responders; legacy or transferred
        fits with unverifiable provenance require refitting. Incomplete outcomes
        are supported per column for unweighted fits; weighted incomplete fits
        need explicit original weights via the pure cross-fitting engine.

        This cross-fits only the outcome model, not the weighting model. A
        constant-weight residual correction need not vanish after cross-fitting.
        Point estimate only -- no confidence interval (an honest AIPW interval
        must jointly capture the weighting- and outcome-model uncertainty; see
        the TODOs in :mod:`balance.outcome_models.aipw`).

        Args:
            n_folds: ``None`` (default) replays the stored full-sample model;
                an integer of at least two enables cross-fitting, limited by
                observed outcomes and learner-specific training requirements.
            random_seed: uint32 fold-assignment seed, default 2020. Ignored
                when ``n_folds`` is ``None``; learner seeds remain separate.

        Returns:
            pd.Series: ``μ̂_DR`` indexed by outcome column.

        Raises:
            ValueError: If no outcome model has been fit, if no target is set,
                if the responders have not been adjusted, if the responder and
                target weight totals are not on the same scale, or if the
                responders carry no observed outcomes.

        Examples:
            >>> import pandas as pd
            >>> from sklearn.linear_model import LinearRegression
            >>> from balance.sample_frame import SampleFrame
            >>> from balance.balance_frame import BalanceFrame
            >>> resp = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [1, 2, 3, 4],
            ...                   "x": [10.0, 20.0, 30.0, 40.0],
            ...                   "y": [1.0, 2.0, 3.0, 4.0],
            ...                   "weight": [1.0, 2.0, 1.0, 2.0]}),
            ...     outcome_columns=["y"])
            >>> tgt = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [5, 6], "x": [15.0, 35.0],
            ...                   "weight": [1.0, 1.0]}))
            >>> bf = BalanceFrame(sample=resp, target=tgt).adjust(method="ipw")
            >>> _ = bf.fit_outcome_model(model=LinearRegression())
            >>> bf.aipw().index.tolist()
            ['y']
        """
        from balance.outcome_models.aipw import (
            _cross_fit_model_inputs,
            _validate_aipw_weight_scale,
            aipw_point_estimate,
            cross_fitted_aipw_point_estimate,
        )

        model = self.outcome_model
        if model is None:
            raise ValueError(
                "aipw() requires a fitted outcome model; call "
                "fit_outcome_model(...) first."
            )
        if self._sf_target is None:
            raise ValueError(
                "aipw() requires a target population; call set_target(...) first."
            )
        if not self.is_adjusted:
            raise ValueError(
                "aipw() requires adjust()-calibrated responder weights; call "
                "adjust(...) before aipw() so responder and target weights are "
                "on the same population scale."
            )
        observed_outcomes = self._outcome_columns
        if observed_outcomes is None:
            raise ValueError(
                "aipw() requires observed outcomes on the responders, but none "
                "are defined."
            )

        target = _assert_type(self._sf_target)
        sample_weight = self.weight_series
        target_weight = target.weight_series
        if sample_weight is None or target_weight is None:
            raise ValueError(
                "aipw() requires responder and target weight columns on the same "
                "population scale."
            )
        _validate_aipw_weight_scale(sample_weight, target_weight)
        if n_folds is None:
            if len(sample_weight) > 1 and sample_weight.nunique() == 1:
                logger.warning(
                    "aipw(): adjusted responder weights are constant. "
                    "The residual correction is an unweighted mean."
                )
            estimates = aipw_point_estimate(
                self._sf_sample.df_covars,
                observed_outcomes,
                sample_weight,
                target.df_covars,
                target_weight,
                model,
            )
        else:
            covars, outcomes, fit_weight, settings = _cross_fit_model_inputs(
                model, self._sf_sample.df_covars, observed_outcomes
            )
            estimates = cross_fitted_aipw_point_estimate(
                covars,
                outcomes,
                sample_weight,
                target.df_covars.loc[:, covars.columns],
                target_weight,
                fit_kwargs=settings,
                fit_sample_weight=fit_weight,
                n_folds=n_folds,
                random_seed=random_seed,
            )
        return pd.Series(estimates, dtype=float)

    # --- Summary & diagnostics ---

    def _design_effect_diagnostics(
        self,
        n_rows: int | None = None,
    ) -> tuple[float | None, float | None, float | None]:
        """Compute design effect, ESS, and ESSP from the responder weights.

        Args:
            n_rows: Optional row count for proportional scaling of the valid-weight
                ESS. Defaults to the sample size; missing-weight rows never add
                information to the underlying Kish estimate.

        Returns:
            tuple: ``(design_effect, effective_sample_size,
                effective_sample_proportion)``.  All ``None`` if the design
                effect cannot be computed.

        Examples:
            >>> import pandas as pd
            >>> from balance.sample_frame import SampleFrame
            >>> from balance.balance_frame import BalanceFrame
            >>> resp = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [1, 2], "x": [0, 1], "weight": [1.0, 1.0]}))
            >>> tgt = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [3, 4], "x": [0, 1], "weight": [1.0, 1.0]}))
            >>> bf = BalanceFrame(sample=resp, target=tgt)
            >>> bf._design_effect_diagnostics()
            (1.0, 2.0, 1.0)
        """
        if n_rows is None:
            n_rows = len(self._sf_sample)
        try:
            stats = weights_stats.kish_deff_stats(self._sf_sample.df_weights.iloc[:, 0])
        except (TypeError, ValueError, ZeroDivisionError) as exc:
            logger.debug("Unable to compute design effect: %s", exc)
            return None, None, None

        if not np.isfinite(stats.deff):
            return None, None, None

        if not n_rows or stats.deff == 0:
            return stats.deff, None, None

        # Preserve proportional scaling for caller-supplied subset sizes without
        # adding missing-weight rows to the underlying effective sample size.
        scale = n_rows / len(self._sf_sample)
        return stats.deff, float(stats.ess * scale), stats.essp

    def _quick_adjustment_details(
        self,
        n_rows: int | None = None,
        de: float | None = None,
        ess: float | None = None,
        essp: float | None = None,
    ) -> list[str]:
        """Collect quick-to-compute adjustment diagnostics for display.

        Args:
            de: Pre-computed design effect, or ``None`` to compute lazily.
            ess: Pre-computed effective sample size, or ``None`` to compute
                lazily.
            essp: Pre-computed effective sample proportion, or ``None`` to
                compute lazily.

        Returns:
            list[str]: Human-readable lines describing adjustment method,
                trimming configuration, and weight diagnostics.

        Examples:
            >>> import pandas as pd
            >>> from balance.sample_frame import SampleFrame
            >>> from balance.balance_frame import BalanceFrame
            >>> resp = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [1, 2], "x": [0, 1], "weight": [1.0, 1.0]}))
            >>> tgt = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [3, 4], "x": [0, 1], "weight": [1.0, 1.0]}))
            >>> bf = BalanceFrame(sample=resp, target=tgt)
            >>> adjusted = bf.adjust(method="null")
            >>> "method: null" in adjusted._quick_adjustment_details()
            True
        """
        details: list[str] = []
        model = self.model
        if isinstance(model, dict):
            method = model.get("method")
            if isinstance(method, str):
                details.append(f"method: {method}")
            trimming_mean_ratio = model.get("weight_trimming_mean_ratio")
            if trimming_mean_ratio is not None:
                details.append(f"weight trimming mean ratio: {trimming_mean_ratio}")
            trimming_percentile = model.get("weight_trimming_percentile")
            if trimming_percentile is not None:
                details.append(f"weight trimming percentile: {trimming_percentile}")

        if de is None:
            de, ess, essp = self._design_effect_diagnostics(n_rows)
        if de is not None:
            details.append(f"design effect (Deff): {de:.3f}")
            if essp is not None:
                details.append(f"effective sample size proportion (ESSP): {essp:.3f}")
            if ess is not None:
                details.append(f"effective sample size (ESS): {ess:.1f}")

        return details

    def _outcome_estimates_summary(self) -> str | None:
        """ "Outcome estimates" block for :meth:`summary`: μ̂_IPW (+CI), μ̂_OM, μ̂_DR.

        Returns ``None`` unless an outcome model is fit **and** a target is set
        (the outcome-estimation workflow) -- so when no outcome model is used
        ``summary()`` is unchanged and falls back to the plain "Outcome weighted
        means" section. When present it shows the IPW/Hájek weighted mean with
        its analytic CI (``outcomes().mean_with_ci()``), plus the outcome-model /
        g-computation ``μ̂_OM`` and the doubly-robust ``μ̂_DR`` as **point
        estimates**. Their intervals are omitted: the ``μ̂_OM`` bootstrap CI is
        expensive and not cached, and ``μ̂_DR`` has no CI yet (see the TODOs in
        :mod:`balance.outcome_models.aipw`).
        """
        outcomes = self.outcomes()
        if outcomes is None or self.outcome_model is None or self._sf_target is None:
            return None
        from balance.stats_and_plots.weighted_stats import weighted_mean

        model = _assert_type(self.outcome_model)
        target = _assert_type(self._sf_target)
        target_predictions = self.predict_outcomes(on="target", populate=False)
        target_weight = target.weight_series

        om_estimates = {
            str(col): float(
                weighted_mean(target_predictions[f"{col}_hat"], target_weight).iloc[0]
            )
            for col in model["outcome_columns"]
            if f"{col}_hat" in target_predictions.columns
        }
        dr_estimates: dict[str, float] = {}
        dr_error: str | None = None
        try:
            dr_estimates = {str(col): float(v) for col, v in self.aipw().items()}
        except ValueError as exc:
            dr_error = str(exc)

        def _fmt_points(estimates: dict[str, float]) -> str:
            return "\n".join(
                f"    {col}    {val:.3f}" for col, val in estimates.items()
            )

        # TODO (OM CI cache): μ̂_OM's honest interval is the bootstrap CI from
        # outcomes_hat().mean_with_ci(ci_method="bootstrap") -- expensive and
        # currently recomputed on demand (never cached on the frame). Caching it
        # (keyed by the fit config + n_bootstrap/seed) would let this summary
        # show the μ̂_OM interval without a costly refit.
        blocks = [
            "IPW / Hajek weighted mean (mu_IPW), with CI:",
            outcomes.mean_with_ci().to_string(float_format="{:.3f}".format),
            "Outcome model / g-computation (mu_OM), point estimate "
            "(CI not shown; not cached):",
            _fmt_points(om_estimates),
            (
                "Doubly robust / AIPW (mu_DR), point estimate:"
                if dr_error is None
                else "Doubly robust / AIPW (mu_DR), unavailable:"
            ),
            _fmt_points(dr_estimates) if dr_error is None else dr_error,
        ]
        return "Outcome estimates:\n" + "\n".join(blocks)

    def summary(self) -> str:
        """Consolidated summary of covariate balance, weight health, and outcomes.

        Produces a multi-line summary combining covariate ASMD / KLD
        diagnostics, weight design effect, and outcome means.  Delegates to
        :func:`~balance.summary_utils._build_summary` after computing the
        necessary intermediate values.

        When no target is set, returns a minimal summary with weight
        diagnostics and outcome means only.

        Returns:
            str: A human-readable multi-line summary string.

        Examples:
            >>> import pandas as pd
            >>> from balance.sample_frame import SampleFrame
            >>> from balance.balance_frame import BalanceFrame
            >>> resp = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [1, 2, 3, 4], "x": [0, 1, 1, 0],
            ...                   "weight": [1.0, 2.0, 1.0, 1.0]}))
            >>> tgt = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [5, 6, 7, 8], "x": [0, 0, 1, 1],
            ...                   "weight": [1.0, 1.0, 1.0, 1.0]}))
            >>> bf = BalanceFrame(sample=resp, target=tgt)
            >>> adjusted = bf.adjust(method="null")
            >>> "Covariate diagnostics:" in adjusted.summary()
            True
        """
        if not self.has_target() and not self.is_adjusted:
            # No target: minimal summary (weight diagnostics + outcomes only)
            de, ess, essp = self._design_effect_diagnostics(self._df.shape[0])
            outcome_means = None
            if self._outcome_columns is not None:
                # pyrefly: ignore [missing-attribute]
                outcome_means = self.outcomes().mean()
            return _build_summary(
                is_adjusted=False,
                has_target=False,
                covars_asmd=None,
                covars_kld=None,
                asmd_improvement_pct=None,
                quick_adjustment_details=[],
                design_effect=de,
                effective_sample_size=ess,
                effective_sample_proportion=essp,
                model_dict=self.model,
                outcome_means=outcome_means,
            )

        covars_asmd = self.covars().asmd()
        covars_kld = self.covars().kld(aggregate_by_main_covar=True)

        asmd_improvement_pct = None
        if self.is_adjusted:
            asmd_improvement_pct = 100 * self.covars().asmd_improvement()

        de, ess, essp = self._design_effect_diagnostics()

        quick_adjustment_details: list[str] = []
        if self.is_adjusted:
            quick_adjustment_details = self._quick_adjustment_details(
                de=de, ess=ess, essp=essp
            )

        outcome_means = None
        outcomes = self.outcomes()
        if outcomes is not None:
            outcome_means = outcomes.mean()

        return _build_summary(
            is_adjusted=bool(self.is_adjusted),
            has_target=True,
            covars_asmd=covars_asmd,
            covars_kld=covars_kld,
            asmd_improvement_pct=asmd_improvement_pct,
            quick_adjustment_details=quick_adjustment_details,
            design_effect=de,
            effective_sample_size=ess,
            effective_sample_proportion=essp,
            model_dict=self.model,
            outcome_means=outcome_means,
            outcome_estimates=self._outcome_estimates_summary(),
        )

    def diagnostics(
        self,
        weights_impact_on_outcome_method: str | None = "t_test",
        weights_impact_on_outcome_conf_level: float = 0.95,
    ) -> pd.DataFrame:
        """Table of diagnostics about the adjusted BalanceFrame.

        Produces a DataFrame with columns ``["metric", "val", "var"]``
        containing size information, weight diagnostics, model details,
        covariate ASMD, and optionally outcome-weight impact statistics.
        Delegates to :func:`~balance.summary_utils._build_diagnostics`.

        Args:
            weights_impact_on_outcome_method: Method for
                computing outcome-weight impact.  Pass ``None`` to skip.
                Defaults to ``"t_test"``.
            weights_impact_on_outcome_conf_level: Confidence level
                for outcome impact intervals.  Defaults to ``0.95``.

        Returns:
            pd.DataFrame: Diagnostics table with columns
                ``["metric", "val", "var"]``.

        Raises:
            ValueError: If this BalanceFrame has not been adjusted.

        Examples:
            >>> import pandas as pd
            >>> from balance.sample_frame import SampleFrame
            >>> from balance.balance_frame import BalanceFrame
            >>> resp = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": ["1", "2"], "x": [0, 1],
            ...                   "weight": [1.0, 2.0]}))
            >>> tgt = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": ["3", "4"], "x": [0, 1],
            ...                   "weight": [1.0, 1.0]}))
            >>> bf = BalanceFrame(sample=resp, target=tgt)
            >>> adjusted = bf.adjust(method="null")
            >>> adjusted.diagnostics().columns.tolist()
            ['metric', 'val', 'var']
        """
        logger.info("Starting computation of diagnostics of the fitting")
        self._require_adjusted()

        outcome_columns = self._sf_sample.df_outcomes
        outcome_impact = None
        if weights_impact_on_outcome_method is not None and outcome_columns is not None:
            # pyrefly: ignore [missing-attribute]
            outcome_impact = self.outcomes().weights_impact_on_outcome_ss(
                method=weights_impact_on_outcome_method,
                conf_level=weights_impact_on_outcome_conf_level,
                round_ndigits=None,
            )

        target = self._sf_target
        assert target is not None, "diagnostics() requires a target"
        result = _build_diagnostics(
            covars_df=self.covars().df,
            target_covars_df=target.df_covars,
            weights_summary=self.weights().summary(),
            model_dict=self.model,
            covars_asmd=self.covars().asmd(),
            covars_asmd_main=self.covars().asmd(aggregate_by_main_covar=True),
            outcome_columns=outcome_columns,
            weights_impact_on_outcome_method=weights_impact_on_outcome_method,
            weights_impact_on_outcome_conf_level=weights_impact_on_outcome_conf_level,
            outcome_impact=outcome_impact,
        )
        logger.info("Done computing diagnostics")
        return result

    # --- Parity helpers ---

    # --- DataFrame / export ---

    @property
    def df_all(self) -> pd.DataFrame:
        """Combined DataFrame with all samples, distinguished by a ``"source"`` column.

        Concatenates the responder, target, and (if adjusted) unadjusted
        DataFrames vertically, adding a ``"source"`` column with values
        ``"self"``, ``"target"``, and ``"unadjusted"`` respectively.

        Returns:
            pd.DataFrame: A DataFrame with all rows from responder, target,
                and optionally unadjusted SampleFrames, plus a ``"source"``
                column.

        Examples:
            >>> import pandas as pd
            >>> from balance.sample_frame import SampleFrame
            >>> from balance.balance_frame import BalanceFrame
            >>> resp = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [1, 2], "x": [10.0, 20.0], "weight": [1.0, 1.0]}))
            >>> tgt = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [3, 4], "x": [15.0, 25.0], "weight": [1.0, 1.0]}))
            >>> bf = BalanceFrame(sample=resp, target=tgt)
            >>> bf.df_all["source"].unique().tolist()
            ['self', 'target']
        """
        parts: list[pd.DataFrame] = []

        resp_df = self._sf_sample._df.copy()
        resp_df["source"] = "self"
        parts.append(resp_df)

        if self._sf_target is not None:
            tgt_df = self._sf_target._df.copy()
            tgt_df["source"] = "target"
            parts.append(tgt_df)

        if self.is_adjusted:
            unadj_df = self._sf_sample_pre_adjust._df.copy()
            unadj_df["source"] = "unadjusted"
            parts.append(unadj_df)

        return pd.concat(parts, ignore_index=True)

    @property
    def df(self) -> pd.DataFrame:
        """Flat user-facing DataFrame from the responders.

        Returns the responder data with columns ordered as:
        id → covariates → outcomes → weight → ignored.

        Returns:
            pd.DataFrame: Ordered copy of the responder's data.
        """
        covars = self.covars()
        outcomes = self.outcomes()
        ignored = self._sf_sample.df_ignored
        # pyrefly: ignore [no-matching-overload]
        return pd.concat(
            (
                self.id_series,
                covars.df if covars is not None else None,
                outcomes.df if outcomes is not None else None,
                (
                    pd.DataFrame(self.weight_series)
                    if self.weight_series is not None
                    else None
                ),
                ignored if ignored is not None else None,
            ),
            axis=1,
        )

    def keep_only_some_rows_columns(
        self,
        rows_to_keep: str | None = None,
        columns_to_keep: list[str] | None = None,
    ) -> Self:
        """Return a new BalanceFrame with filtered rows and/or columns.

        Returns a deep copy with the requested subset applied to the
        responder, target, and (if adjusted) unadjusted SampleFrames.
        The original BalanceFrame is unchanged (immutable pattern).
        Stored IPW design matrices and propensity scores retain the fit-time
        values for the selected rows. With stored design weights,
        ``predict_weights()`` reconstructs weights for the filtered populations
        and normalizes them to the retained target weight total.

        Args:
            rows_to_keep: A boolean expression string evaluated via
                ``pd.DataFrame.eval`` to select rows. Applied to each
                SampleFrame's underlying DataFrame, preserving its index
                labels. For example:
                ``'x > 10'`` or ``'gender == "Female"'``.
                Defaults to None (all rows kept).
            columns_to_keep: Covariate column names to retain. Special
                columns (id, weight) are always kept. Defaults to None
                (all columns kept).

        Returns:
            BalanceFrame: A new BalanceFrame with the filters applied.

        Examples:
            >>> import pandas as pd
            >>> from balance.sample_frame import SampleFrame
            >>> from balance.balance_frame import BalanceFrame
            >>> resp = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [1, 2, 3], "x": [10.0, 20.0, 30.0],
            ...                   "weight": [1.0, 1.0, 1.0]}))
            >>> tgt = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [4, 5, 6], "x": [15.0, 25.0, 35.0],
            ...                   "weight": [1.0, 1.0, 1.0]}))
            >>> bf = BalanceFrame(sample=resp, target=tgt)
            >>> filtered = bf.keep_only_some_rows_columns(rows_to_keep="x > 15")
            >>> len(filtered._sf_sample._df)
            2
        """
        if rows_to_keep is None and columns_to_keep is None:
            return self

        new_bf = copy.deepcopy(self)

        if (
            not new_bf.has_target()
            and columns_to_keep is not None
            and not set(columns_to_keep) <= set(new_bf.df.columns)
        ):
            logger.warning(
                "Note that not all columns_to_keep are in Sample. "
                "Only those that exist are removed"
            )

        # Links can share a SampleFrame with this frame. Filter the linked copies
        # before changing the shared frames so they see the original data.
        links = getattr(new_bf, "_links", None)
        if links:
            for k, v in list(links.items()):
                if isinstance(v, BalanceFrame):
                    try:
                        links[k] = v.keep_only_some_rows_columns(
                            rows_to_keep=rows_to_keep,
                            columns_to_keep=columns_to_keep,
                        )
                    except (TypeError, ValueError, AttributeError, KeyError) as exc:
                        logger.warning(
                            "couldn't filter _links['%s'] using provided filters: %s",
                            k,
                            exc,
                        )

        model = new_bf._adjustment_model
        masks: dict[int, np.ndarray] = {}
        track_ipw_rows = isinstance(model, dict) and model.get("method") == "ipw"
        filtered_frames: set[int] = set()
        target_link = links.get("target") if links else None
        for frame in (
            new_bf._sf_sample,
            new_bf._sf_target,
            new_bf._sf_sample_pre_adjust,
            None if isinstance(target_link, BalanceFrame) else target_link,
        ):
            if frame is not None and id(frame) not in filtered_frames:
                is_scoring_frame = (
                    frame is new_bf._sf_sample or frame is new_bf._sf_target
                )
                BalanceFrame._filter_sf(
                    frame,
                    rows_to_keep,
                    columns_to_keep,
                    retained_masks=(
                        masks if track_ipw_rows and is_scoring_frame else None
                    ),
                )
                filtered_frames.add(id(frame))

        if masks and isinstance(model, dict) and self._sf_target is not None:
            sample_index = self._sf_sample._df.index
            target_index = self._sf_target._df.index
            new_bf._subset_ipw_artifacts(
                model,
                sample_index,
                target_index,
                masks.get(
                    id(new_bf._sf_sample), np.ones(len(sample_index), dtype=bool)
                ),
                masks.get(
                    id(new_bf._sf_target), np.ones(len(target_index), dtype=bool)
                ),
            )

        # The stored model's training rows no longer match if responders were removed.
        if (
            len(new_bf._sf_sample) < len(self._sf_sample)
            and new_bf._sf_sample._outcome_model is not None
        ):
            logger.warning(
                "keep_only_some_rows_columns() dropped responder rows, so the "
                "stored outcome model no longer matches the training rows and "
                "has been discarded. Re-fit with fit_outcome_model() if needed."
            )
            new_bf._sf_sample._outcome_model = None
            if (
                new_bf._sf_sample_pre_adjust is not None
                and new_bf._sf_sample_pre_adjust is not new_bf._sf_sample
            ):
                new_bf._sf_sample_pre_adjust._outcome_model = None

        new_bf._sync_sampleframe_state_from_responder(new_bf._sf_sample)
        return new_bf

    @staticmethod
    def _subset_ipw_artifacts(
        model: dict[str, Any],
        sample_index: pd.Index,
        target_index: pd.Index,
        sample_keep: np.ndarray,
        target_keep: np.ndarray,
    ) -> None:
        """Keep cached IPW outputs for the retained rows without refitting bins."""
        updates: dict[str, Any] = {}
        artifact_rows: dict[str, np.ndarray] = {}
        for side, index, keep in (
            ("sample", sample_index, sample_keep),
            ("target", target_index, target_keep),
        ):
            input_index = pd.Index(model.get(f"{side}_input_index", index))
            if not input_index.equals(index):
                continue
            rows = np.asarray(model.get(f"{side}_rows", np.arange(len(index))))
            stored_index = pd.Index(model.get(f"{side}_index", index))
            if (
                rows.ndim != 1
                or rows.dtype.kind not in "iu"
                or np.any((rows < 0) | (rows >= len(index)))
                or not stored_index.equals(index.take(rows))
            ):
                continue
            artifact_rows[side] = rows
            if keep.all():
                continue
            retained = keep[rows]
            new_index = index[keep]
            new_rows = keep.cumsum()[rows[retained]] - 1
            for key in (f"model_matrix_{side}", f"{side}_probability", f"{side}_link"):
                artifact = model.get(key)
                if getattr(artifact, "shape", (0,))[0] != len(rows) or artifact is None:
                    continue
                updates[key] = (
                    artifact.iloc[retained]
                    if isinstance(artifact, pd.DataFrame)
                    else artifact[retained]
                )
            updates[f"{side}_input_index"] = new_index
            updates[f"{side}_rows"] = new_rows
            updates[f"{side}_index"] = new_index.take(new_rows)

        # Weight replay needs the design weights of the retained rows. Preserve
        # the original training artifacts and record this subset as scoring data.
        for prefix in ("scoring", "training"):
            sample_input_index = model.get(f"{prefix}_sample_input_index")
            target_input_index = model.get(f"{prefix}_target_input_index")
            sample_rows = model.get(f"{prefix}_sample_rows")
            sample_weights = model.get(f"{prefix}_sample_weights")
            target_weights = model.get(f"{prefix}_target_weights")
            link = model.get(f"{prefix}_sample_link")
            if not (
                isinstance(sample_input_index, pd.Index)
                and sample_input_index.equals(sample_index)
                and isinstance(target_input_index, pd.Index)
                and target_input_index.equals(target_index)
                and isinstance(sample_rows, np.ndarray)
                and isinstance(sample_weights, pd.Series)
                and sample_weights.index.equals(sample_index.take(sample_rows))
                and isinstance(target_weights, pd.Series)
                and isinstance(link, np.ndarray)
                and len(link) == len(sample_rows)
            ):
                continue
            target_rows = (
                np.arange(len(target_index))
                if target_weights.index.equals(target_index)
                else artifact_rows.get("target")
            )
            if target_rows is None or not target_weights.index.equals(
                target_index.take(target_rows)
            ):
                continue
            retained_sample = sample_keep[sample_rows]
            updates.update(
                scoring_sample_input_index=sample_index[sample_keep],
                scoring_target_input_index=target_index[target_keep],
                scoring_sample_rows=sample_keep.cumsum()[sample_rows[retained_sample]]
                - 1,
                scoring_sample_weights=sample_weights.iloc[retained_sample],
                scoring_target_weights=target_weights.iloc[target_keep[target_rows]],
                scoring_sample_link=link[retained_sample],
            )
            break
        model.update(updates)

    @staticmethod
    def _filter_sf(
        sf: SampleFrame,
        rows_to_keep: str | None,
        columns_to_keep: list[str] | None,
        *,
        retained_masks: dict[int, np.ndarray] | None = None,
    ) -> SampleFrame:
        """Apply row and column filtering to a SampleFrame in place.

        Used internally by :meth:`keep_only_some_rows_columns` to filter
        each SampleFrame (responders, target, unadjusted) consistently.

        Args:
            sf: The SampleFrame to filter (mutated in place).
            rows_to_keep: A pandas ``eval()`` expression for row filtering,
                or ``None`` to skip row filtering.
            columns_to_keep: Column names to retain, or ``None`` to skip
                column filtering. ID and weight columns are always retained.
            retained_masks: Optional map to record row masks by frame identity.

        Returns:
            SampleFrame: The same *sf* instance, mutated.

        Note:
            If ``rows_to_keep`` references a column that does not exist in
            *sf*, the ``UndefinedVariableError`` is caught, a warning is
            logged, and row filtering is skipped for that SampleFrame.  This
            is intentional: linked frames (target, unadjusted) may not have
            the same columns as the responder, so a filter expression valid
            for the responder may fail on linked frames.  This matches the
            ``Sample.keep_only_some_rows_columns`` behaviour.
        """
        df = sf._df

        if rows_to_keep is not None:
            try:
                mask = df.eval(rows_to_keep)
                logger.info(f"(rows_filtered/total_rows) = ({mask.sum()}/{len(mask)})")
                df = df[mask]
                if retained_masks is not None and len(df) != len(mask):
                    retained_masks[id(sf)] = mask.to_numpy(dtype=bool, na_value=False)
            except pd.errors.UndefinedVariableError:
                logger.warning(f"couldn't filter SampleFrame using {rows_to_keep}")

        if columns_to_keep is not None:
            keep_set = set(columns_to_keep)
            keep_set.add(sf._id_column_name)
            if sf._weight_column_name is not None:
                keep_set.add(sf._weight_column_name)
            for wc in sf.weight_columns_all:
                keep_set.add(wc)
            # Always preserve outcome columns (matching Sample behavior)
            for oc in sf._column_roles.get("outcomes", []):
                keep_set.add(oc)
            df = df.loc[:, df.columns.isin(keep_set)]

            new_covars = [c for c in sf._column_roles["covars"] if c in keep_set]
            sf._column_roles = dict(sf._column_roles)
            sf._column_roles["covars"] = new_covars
            if sf._column_roles["outcomes"]:
                sf._column_roles["outcomes"] = [
                    c for c in sf._column_roles["outcomes"] if c in keep_set
                ]
            if sf._column_roles.get("outcomes_hat", []):
                sf._column_roles["outcomes_hat"] = [
                    c for c in sf._column_roles.get("outcomes_hat", []) if c in keep_set
                ]
            if sf._column_roles["ignored"]:
                sf._column_roles["ignored"] = [
                    c for c in sf._column_roles["ignored"] if c in keep_set
                ]

        sf._df = df
        return sf

    def to_csv(
        self, path_or_buf: FilePathOrBuffer | None = None, **kwargs: Any
    ) -> str | None:
        """Write the combined DataFrame to CSV.

        Writes the output of :attr:`df` (responder + target + unadjusted
        rows with a ``"source"`` column) to a CSV file or string.
        Delegates to :func:`~balance.csv_utils.to_csv_with_defaults`.

        Args:
            path_or_buf: Destination. If ``None``, returns the CSV as a string.
            **kwargs: Additional keyword arguments passed to
                :func:`pd.DataFrame.to_csv`.

        Returns:
            str or None: CSV string if ``path_or_buf`` is None, else None.

        Examples:
            >>> import pandas as pd
            >>> from balance.sample_frame import SampleFrame
            >>> from balance.balance_frame import BalanceFrame
            >>> resp = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [1, 2], "x": [10.0, 20.0], "weight": [1.0, 1.0]}))
            >>> tgt = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [3, 4], "x": [15.0, 25.0], "weight": [1.0, 1.0]}))
            >>> bf = BalanceFrame(sample=resp, target=tgt)
            >>> "id" in bf.to_csv()
            True
        """
        return to_csv_with_defaults(self.df, path_or_buf, **kwargs)

    def to_download(self, tempdir: str | None = None) -> Any:
        """Create a downloadable file link of the combined DataFrame.

        Writes :attr:`df` to a temporary CSV file and returns an IPython
        :class:`~IPython.lib.display.FileLink` for interactive download.

        Args:
            tempdir: Directory for the temp file. If None, uses
                :func:`tempfile.gettempdir`.

        Returns:
            FileLink: An IPython file link for downloading the CSV.

        Examples:
            >>> import tempfile
            >>> import pandas as pd
            >>> from balance.sample_frame import SampleFrame
            >>> from balance.balance_frame import BalanceFrame
            >>> resp = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [1, 2], "x": [10.0, 20.0], "weight": [1.0, 1.0]}))
            >>> tgt = SampleFrame.from_frame(
            ...     pd.DataFrame({"id": [3, 4], "x": [15.0, 25.0], "weight": [1.0, 1.0]}))
            >>> bf = BalanceFrame(sample=resp, target=tgt)
            >>> link = bf.to_download(tempdir=tempfile.gettempdir())
        """
        return _to_download(self.df, tempdir)

    # --- Methods moved from Sample ---

    def model_matrix(self) -> pd.DataFrame:
        """Return the model matrix of the responder covariates.

        Constructs a model matrix using :func:`balance.util.model_matrix`,
        adding NA indicators for null values.

        Returns:
            pd.DataFrame: The model matrix.
        """
        res = _assert_type(
            balance_util.model_matrix(self, add_na=True)["sample"], pd.DataFrame
        )
        return res

    def set_weights(
        self,
        weights: pd.Series | float | None,
        *,
        use_index: bool = False,
    ) -> None:
        """Set or replace the responder weights.

        Delegates to the underlying SampleFrame's ``set_weights``.

        When called on an unadjusted BalanceFrame (``is_adjusted`` is False),
        ``_sf_sample`` and ``_sf_sample_pre_adjust`` share the same DataFrame,
        so the change is visible to both automatically — changing base weights
        is not an adjustment. When the responder is also the target, the new
        weights are applied to a separate responder frame.

        .. warning::

            If this BalanceFrame has already been fitted (i.e., ``adjust()``
            has been called), calling ``set_weights()`` changes the design
            weights but does **not** invalidate the stored fit artifacts
            (``_adjustment_model``).  The link values
            in those artifacts were computed using the old weights, so
            ``predict_weights()`` will use new ``current_sample_weights``
            with stale links, producing a mathematical inconsistency.
            Users should re-fit (call ``adjust()`` again) after changing
            weights on an already-fitted BalanceFrame.

        Args:
            weights: New weights. A Series, a scalar (broadcast to all rows),
                or ``None`` (sets all to 1.0).
            use_index: If True, align *weights* by index instead of requiring
                matching length.  See :meth:`SampleFrame.set_weights`.
        """
        if self._sf_sample is self._sf_target:
            responder = deepcopy(self._sf_sample)
            responder.set_weights(weights, use_index=use_index)
            self._replace_responder(responder)
        else:
            self._sf_sample.set_weights(weights, use_index=use_index)

    def trim(
        self,
        ratio: float | int | None = None,
        percentile: float | tuple[float, float] | None = None,
        keep_sum_of_weights: bool = True,
        target_sum_weights: float | int | np.floating | None = None,
        *,
        inplace: bool = False,
    ) -> Self:
        """Trim extreme weights using mean-ratio clipping or percentile winsorization.

        Delegates to :meth:`SampleFrame.trim` for computation and weight
        history tracking, then wraps the result in a new BalanceFrame
        (preserving target, pre-adjust baseline, and links).

        Args:
            ratio: Mean-ratio upper bound.  Mutually exclusive with
                *percentile*.
            percentile: Percentile(s) for winsorization.  Mutually exclusive
                with *ratio*.
            keep_sum_of_weights: Whether to rescale after trimming to
                preserve the original sum of weights.
            target_sum_weights: If provided, rescale trimmed weights so
                their sum equals this target.
            inplace: If True, mutate this BalanceFrame's weights and
                return it.  If False (default), return a new BalanceFrame.

        Returns:
            The BalanceFrame with trimmed weights (self if *inplace*,
            else a new instance). Standalone unadjusted frames retain that
            status, and their weight history records the original weights.
        """
        if inplace:
            self._detach_responder_from_target()
            self._sf_sample.trim(
                ratio=ratio,
                percentile=percentile,
                keep_sum_of_weights=keep_sum_of_weights,
                target_sum_weights=target_sum_weights,
                inplace=True,
            )
            return self

        new_sf = self._sf_sample.trim(
            ratio=ratio,
            percentile=percentile,
            keep_sum_of_weights=keep_sum_of_weights,
            target_sum_weights=target_sum_weights,
            inplace=False,
        )
        new_bf = type(self)._create(
            sample=new_sf,
            target=self._sf_target,
        )
        if self.has_target() or self.is_adjusted:
            new_bf._sf_sample_pre_adjust = self._sf_sample_pre_adjust
        new_bf._adjustment_model = self._adjustment_model
        new_bf._adjustment_history = self._copy_adjustment_history_from(
            self, deep=False
        )
        new_bf._links.update(self._links)
        return new_bf

    def set_unadjusted(self, second: BalanceFrame) -> Self:
        """Set the unadjusted link for comparative analysis.

        Returns a deep copy with ``_sf_sample_pre_adjust`` pointing at
        *second*'s responder SampleFrame, and ``_links["unadjusted"]``
        pointing at *second*.

        Args:
            second: A BalanceFrame (or subclass) whose responder data
                becomes the unadjusted baseline.

        Returns:
            A new BalanceFrame with the unadjusted link set.

        Raises:
            TypeError: If *second* is not a BalanceFrame.
        """
        if not isinstance(second, BalanceFrame):
            raise TypeError(
                f"set_unadjusted must be called with a BalanceFrame argument, got {type(second).__name__}"
            )
        new_bf = deepcopy(self)
        new_bf._links["unadjusted"] = second
        new_bf._sf_sample_pre_adjust = second._sf_sample
        return new_bf

    # --- Column accessors (moved from Sample) ---

    def _special_columns_names(self) -> list[str]:
        """Return names of all special columns (id, weight, outcome, outcomes_hat, ignored)."""
        return (
            (
                [str(_assert_type(self.id_series).name)]
                if self.id_series is not None
                else []
            )
            + self._sf_sample.weight_columns_all
            + (
                self._outcome_columns.columns.tolist()
                if self._outcome_columns is not None
                else []
            )
            + (
                self._outcomes_hat_columns.columns.tolist()
                if self._outcomes_hat_columns is not None
                else []
            )
            + getattr(self, "_ignored_column_names", [])
        )

    def _special_columns(self) -> pd.DataFrame:
        """Return a DataFrame of all special columns."""
        return self._df[self._special_columns_names()]

    def _covar_columns_names(self) -> list[str]:
        """Return names of all covariate columns."""
        return [
            c for c in self._df.columns.values if c not in self._special_columns_names()
        ]

    def _covar_columns(self) -> pd.DataFrame:
        """Return a DataFrame of all covariate columns."""
        return self._sf_sample._covar_columns()

    # --- Error checks (moved from Sample) ---

    def _require_adjusted(self) -> None:
        """Raise ValueError if not adjusted."""
        if not self.is_adjusted:
            raise ValueError(
                f"This {type(self).__name__} is not adjusted. "
                "Use .adjust() to adjust to target."
            )

    def _require_target(self) -> None:
        """Raise ValueError if no target is set."""
        if not self.has_target():
            raise ValueError(
                f"This {type(self).__name__} does not have a target set. "
                "Use .set_target() to add a target."
            )

    def _require_outcomes(self) -> None:
        """Raise ValueError if no outcome columns are specified."""
        if self.outcomes() is None:
            raise ValueError(
                f"This {type(self).__name__} does not have outcome columns specified."
            )

    def __repr__(self) -> str:
        return (
            f"({self.__class__.__module__}.{self.__class__.__qualname__})\n"
            f"{self.__str__()}"
        )

    def __str__(self, pkg_source: str | None = None) -> str:
        """Return a readable summary of the sample and any applied adjustment.

        Args:
            pkg_source: Package namespace used in the header. Defaults to
                the module's ``__package__``.

        Returns:
            str: Multi-line description highlighting key structure and
                adjustment details.
        """
        if pkg_source is None:
            pkg_source = __package__

        is_adjusted = self.is_adjusted() * "Adjusted "
        n_rows = self._df.shape[0]
        n_variables = self._covar_columns().shape[1]
        has_target = self.has_target() * " with target set"
        adjustment_method = (
            " using " + _assert_type(self.model)["method"]
            if self.model is not None
            else ""
        )
        variables = ",".join(self._covar_columns_names())
        id_column_name = self.id_series.name if self.id_series is not None else "None"
        weight_column_name = (
            self.weight_series.name if self.weight_series is not None else "None"
        )
        outcome_column_names = (
            ",".join(self._outcome_columns.columns.tolist())
            if self._outcome_columns is not None
            else "None"
        )

        desc = f"""
        {is_adjusted}{pkg_source} Sample object{has_target}{adjustment_method}
        {n_rows} observations x {n_variables} variables: {variables}
        id_column: {id_column_name}, weight_column: {weight_column_name},
        outcome_columns: {outcome_column_names}
        """

        if self.is_adjusted():
            adjustment_details = self._quick_adjustment_details(n_rows)
            if len(adjustment_details) > 0:
                desc += """
        adjustment details:
            {details}
                """.format(
                    details="\n            ".join(adjustment_details),
                )

        if self.has_target():
            common_variables = balance_util.choose_variables(
                self,
                self._links["target"],
                variables=None,
            )
            target_str = self._links["target"].__str__().replace("\n", "\n\t")
            n_common = len(common_variables)
            common_variables = ",".join(common_variables)
            desc += f"""
            target:
                 {target_str}
            {n_common} common variables: {common_variables}
            """
        return desc
