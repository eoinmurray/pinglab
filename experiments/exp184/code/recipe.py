"""Manuscript figures from explicit parent analyses; no simulation."""

import re
from copy import deepcopy

SLUG = "exp184"
SOURCES = {
    "exp023": "exp023-r024-analyse",
    "exp025": "exp025-r20261214174120563963934068-analyse",
    "exp037": "exp037-r022-analyse",
    "exp038": "exp038-r20261215080239691089521379-analyse",
    "exp041": "exp041-r002-analyse",
    "exp042": "exp042-r008-analyse",
    "exp044": "exp044-r011-analyse",
    "exp046": "exp046-r007-analyse",
    "exp049": "exp049-r023-analyse",
    "exp054": "exp054-r016-analyse",
    "exp082": "exp082-r032-analyse",
    "exp117": "exp117-r024-analyse",
    "exp171": "exp171-r20261215154654562326508287-analyse",
}


def configuration(*, sources=None):
    resolved = deepcopy(SOURCES if sources is None else sources)
    if set(resolved) != set(SOURCES) or any(
        not isinstance(identity, str)
        or not re.fullmatch(
            rf"{experiment}(?:-r(?:un)?[0-9]{{3,}}-analyse|/run[0-9]{{3,}}/analyse)",
            identity,
        )
        for experiment, identity in resolved.items()
    ):
        raise ValueError("Name exactly one analysis run for every article source")
    return dict(
        schema="exp184.recipe/v1",
        sources=resolved,
        tau_grid_ms=[4.5, 6.0, 9.0, 12.0, 18.0, 27.0],
        operation="import saved measurements and recordings; no simulation",
    )
