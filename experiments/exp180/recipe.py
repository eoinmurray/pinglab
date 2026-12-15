"""Unified manuscript plots from explicit parent analyses; no simulation."""

from copy import deepcopy

SLUG = "exp180"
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
    "exp123": "exp123-r078-analyse",
    "exp171": "exp171-r20261214174119546009403653-analyse",
    "exp173": "exp173-r026-analyse",
    "exp174": "exp174-r015-analyse",
}
FIGURES = (
    "overview_compound",
    "onset_super_compound",
    "results_compound",
    "unified_opening",
    "timescale_participation_cost",
    "decision_pool_compound",
    "loop_transfer_compound",
    "training_summary",
    "loop_training_compound",
    "cycle_participation_compound",
    "perturbation_curves",
    "rhythm_compound",
    "perturbation_compound",
    "dt_sweep",
    "continuous_stream_compound",
    "timescale_decision_grid",
    "training_perturbation_grid",
    "stream_grid",
    "figure_grid_1",
    "figure_grid_2",
    "figure_grid_3",
    "figure_grid_4",
    "figure_grid_5",
)
FORMATS = ("svg", "pdf", "png")
TAU_GRID_MS = (4.5, 6.0, 9.0, 12.0, 18.0, 27.0)


def configuration(*, sources=None):
    resolved = deepcopy(SOURCES if sources is None else sources)
    if set(resolved) != set(SOURCES) or any(
        not isinstance(identity, str) or not identity.startswith(experiment + "-")
        for experiment, identity in resolved.items()
    ):
        raise ValueError("Name exactly one analysis run for every manuscript source")
    return dict(
        schema="exp180.recipe/v17",
        sources=resolved,
        figures=list(FIGURES),
        formats=list(FORMATS),
        paper_mode=True,
        raster_marker="dot",
        operation="redraw saved measurements and recordings; no simulation",
    )
