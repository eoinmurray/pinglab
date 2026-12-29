"""Small, read-only exp022 reductions over SNNLab's native evaluation draws."""

import math
from collections import defaultdict

from snnlab import sim

from experiments.exp022.code import recipe

OBJECTIVE = "objective[0]"


def epoch_observations():
    return sim.EpochObservations(
        population_rates=("E", "I"),
        global_gradient_norm=True,
        per_draw_validation=True,
    )


def history(result, cfg):
    """Check SNNLab's update and draw counts and extract the validation curve."""
    metrics = result.metrics
    for key, root, draws in (
        ("execution_protocol", cfg["seed"], [cfg["seed"]]),
        ("validation_protocol", 0, list(recipe.VALIDATION_DRAW_SEEDS)),
    ):
        protocol = metrics[key]["batch_encoding"]
        if (
            protocol["schema"] != "snnlab.batch-encoding/v1"
            or protocol["streams"]["spike_encoding"] != root
            or protocol["streams"]["rate_selection"] != root
            or protocol["streams"]["epoch_order"] != cfg["seed"]
            or protocol["draw_seeds"] != draws
        ):
            raise ValueError(f"Different native random streams in {key}")
    initial, *epochs = metrics["epochs"]
    if (
        initial["epoch"] != 0
        or not metrics["history_coverage"]["complete"]
        or [e["epoch"] for e in epochs] != list(range(1, cfg["epochs"] + 1))
    ):
        raise ValueError("Incomplete native epoch history")
    losses = defaultdict(list)
    for update in metrics["updates"]:
        losses[update["epoch"]].append(update["loss"])
    samples = cfg["dataset_split"]["validation_samples"]
    seeds = recipe.VALIDATION_DRAW_SEEDS
    records = []
    for row in epochs:
        epoch = row["epoch"]
        obs = row["observations"]
        gradient = obs["gradients"]["global_pre_clip_l2_norm"]
        if (
            row["train_examples"] != cfg["dataset_split"]["optimizer_train_samples"]
            or row["dropped_examples"]
            or gradient["status"] != "ok"
            or not losses[epoch]
            or gradient["updates"] != len(losses[epoch])
            or not all(map(math.isfinite, losses[epoch]))
        ):
            raise ValueError("Incomplete or nonfinite training updates")
        validation = obs["validation"]
        draws = row["validation_draws"]
        if (
            validation["sample_count"] != samples * len(seeds)
            or len(draws) != len(seeds)
            or any(
                draw["sample_count"] != samples
                or draw["draw_index"] != index
                or draw["seed"] != seeds[index]
                for index, draw in enumerate(draws)
            )
        ):
            raise ValueError("Incomplete native validation draw set")
        records.append(
            {
                "epoch": epoch,
                "samples": row["train_examples"],
                "train_loss": sum(losses[epoch]) / len(losses[epoch]),
                "val_loss": row["validation_cross_entropies"][OBJECTIVE],
                "val_accuracy_pct": 100 * row["validation_accuracy"],
                "val_e_hz": validation["population_rates_hz"]["E"],
                "val_i_hz": validation["population_rates_hz"]["I"],
                "grad_norm": gradient["mean"],
            }
        )
    best = min(
        records, key=lambda r: (r["val_loss"], -r["val_accuracy_pct"], r["epoch"])
    )
    if result.selected_checkpoint.data_state["epoch"] != best["epoch"]:
        raise ValueError(
            "Native selection disagrees with unpenalised validation ranking"
        )
    return records
