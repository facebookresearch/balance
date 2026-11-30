# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.


from __future__ import annotations

from typing import Any

import pandas as pd
from balance.typing import FilePathOrBuffer

_POSITIONAL_CSV_OPTIONS = (
    "sep",
    "na_rep",
    "float_format",
    "columns",
    "header",
    "index",
    "index_label",
    "mode",
    "encoding",
    "compression",
    "quoting",
    "quotechar",
    "lineterminator",
    "chunksize",
    "date_format",
    "doublequote",
    "escapechar",
    "decimal",
    "errors",
    "storage_options",
)


def _apply_csv_defaults(kwargs: dict[str, Any]) -> None:
    """Set default CSV arguments shared across BalanceDF and Sample.

    The defaults keep CSV output consistent across platforms by:
    - Disabling index writing when the caller did not request it.
    - Normalizing line endings to ``"\n"`` to avoid platform-dependent newlines.
    """

    if "index" not in kwargs:
        kwargs["index"] = False
    if "line_terminator" in kwargs:
        if "lineterminator" in kwargs:
            raise TypeError("to_csv got multiple values for 'lineterminator'")
        kwargs["lineterminator"] = kwargs.pop("line_terminator")
    kwargs.setdefault("lineterminator", "\n")


def to_csv_with_defaults(
    df: pd.DataFrame, path_or_buf: FilePathOrBuffer | None, *args: Any, **kwargs: Any
) -> str | None:
    """Write a DataFrame to CSV with consistent defaults and newline handling.

    Destination opening is delegated to pandas so append/exclusive modes,
    encoding, filename-based compression and newline handling retain their
    normal CSV semantics.

    Examples:
    .. code-block:: python

        import pandas as pd
        from balance.csv_utils import to_csv_with_defaults
        df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        csv_text = to_csv_with_defaults(df, None)
        "a,b" in csv_text
        # True
    """

    # Older pandas accepted these options positionally. Modern pandas requires keywords.
    if len(args) > len(_POSITIONAL_CSV_OPTIONS):
        raise TypeError(
            f"to_csv accepts at most {len(_POSITIONAL_CSV_OPTIONS)} options after the destination"
        )
    for option, value in zip(_POSITIONAL_CSV_OPTIONS, args):
        if option in kwargs:
            raise TypeError(f"to_csv got multiple values for {option!r}")
        kwargs[option] = value
    _apply_csv_defaults(kwargs)

    return df.to_csv(path_or_buf=path_or_buf, **kwargs)
