"""Small, read-only exp022 reductions over SNNLab's native evaluation draws."""

import math
from collections import defaultdict

import torch
from snnlab import analysis, sim

from experiments.exp022.code import recipe

OBJECTIVE = "objective[0]"


class Reference:
    """One fixed image. Keep the timing scalars without persisting the raster."""

    def __init__(self, config):
        self.values = None

    def add(self, batch):
        if self.values is not None or batch.sample_count != 1:
            raise ValueError("Expected one fixed reference image")
        # SNNLab keeps observer snapshots on the execution device.
        e, i = (
            batch.signals[name][:, 0].detach().cpu().numpy()
            for name in ("E.spikes", "I.spikes")
        )
        dt = batch.dt_ms
        rhythm = analysis.rhythmicity_metrics(e, dt)
        values = dict(
            rate_e=analysis.firing_rate(e, dt),
            rate_i=analysis.firing_rate(i, dt),
            cv=analysis.population_spike_count_cv(e, dt),
            act=analysis.active_fraction(e),
            contrast=rhythm["contrast"],
            f0_hz=None,
            lobe_lag_ms=rhythm["lobe_lag"],
            trough_lag_ms=rhythm["trough_lag"],
            iei_mode_lag_ms=rhythm["iei_mode_lag"],
            lobe_to_trough=rhythm["lobe_to_trough"],
        )
        self.values = {k: None if v is None else float(v) for k, v in values.items()}
        if rhythm["contrast"] is None:
            self.values["contrast_reason"] = (
                "no_excitatory_spikes"
                if not e.any()
                else "no_measurable_trough"
                if rhythm["trough_lag"] is None
                else "nonpositive_denominator"
            )

    def finish(self):
        return self.values


class Validation:
    """Accumulate sums so the short last batch has the correct weight."""

    def __init__(self, config):
        self.variable = config["variable_rate"]
        self.margin = self.confidence = self.scale = 0.0
        self.bins = {}

    def add(self, batch):
        scores = batch.predictions["class_scores"]
        labels = batch.targets["digit"].long()
        true = scores.gather(1, labels[:, None])
        others = scores.scatter(1, labels[:, None], -torch.inf)
        self.margin += float((true[:, 0] - others.max(1).values).sum())
        self.confidence += float(scores.softmax(1).gather(1, labels[:, None]).sum())
        self.scale += float(scores.abs().mean(1).sum())
        if self.variable:
            rates = batch.metadata.encoder.selected_rates_hz
            correct = (scores.argmax(1) == labels).tolist()
            for rate, hit, count in zip(
                rates, correct, scores.sum(1).tolist(), strict=True
            ):
                if rate not in recipe.VARIABLE_RATE_TRAINING_RATES_HZ:
                    raise ValueError("Unexpected TR-06 input rate")
                row = self.bins.setdefault(
                    str(rate), dict(n=0, hits=0, silent=0, spikes=0)
                )
                row["n"] += 1
                row["hits"] += int(hit)
                row["silent"] += int(count == 0)
                row["spikes"] += int(count)

    def finish(self):
        return dict(
            margin=self.margin,
            confidence=self.confidence,
            scale=self.scale,
            by_rate=self.bins,
        )


def epoch_observations(bundle, reference, cfg):
    variable = cfg["readout_mode"] == "spike-count"
    return sim.EpochObservations(
        population_rates=("E", "I"),
        parameter_norms=tuple(bundle.training["resolved_parameters"]["trainable"]),
        output_activity=("readout",) if variable else (),
        global_gradient_norm=True,
        per_draw_validation=True,
        validation_observers={
            "detail": sim.ObservationReducer(
                Validation,
                "pinglab.exp022.validation",
                version="1",
                predictions=("class_scores",),
                targets=("digit",),
                config=dict(variable_rate=variable),
            )
        },
        probes={
            "reference": sim.ObservationProbe(
                input_bindings=(sim.DenseArrayBinding("drive", reference),),
                observers={
                    "timing": sim.ObservationReducer(
                        Reference,
                        "pinglab.exp022.reference",
                        version="1",
                        signals=("E.spikes", "I.spikes"),
                    )
                },
            )
        },
    )


def reference_metrics(row):
    probe = row["observations"]["probes"]["reference"]
    return probe["observer_draws"][0]["observers"]["timing"]["values"]


def validation_metrics(row, cfg):
    validation = row["observations"]["validation"]
    total = validation["sample_count"]
    if total != cfg["dataset_split"]["validation_samples"] * len(
        recipe.VALIDATION_DRAW_SEEDS
    ):
        raise ValueError("Incomplete native validation draw set")
    draws, bins = [], {}
    margin = confidence = scale = 0.0
    for index, (draw, observation, seed) in enumerate(
        zip(
            row["validation_draws"],
            validation["observer_draws"],
            recipe.VALIDATION_DRAW_SEEDS,
            strict=True,
        )
    ):
        n = draw["sample_count"]
        if (
            n != cfg["dataset_split"]["validation_samples"]
            or observation["sample_count"] != n
            or draw["draw_index"] != index
            or draw["seed"] != seed
            or observation["draw_index"] != index
            or observation["seed"] != seed
        ):
            raise ValueError("Validation observations do not match the fixed draws")
        draws.append(
            dict(
                draw=index,
                draw_seed=seed,
                n_total=n,
                n_correct=draw["correct"][OBJECTIVE],
                acc=100 * draw["accuracies"][OBJECTIVE],
                test_loss=draw["cross_entropies"][OBJECTIVE],
            )
        )
        detail = observation["observers"]["detail"]["values"]
        margin += detail["margin"]
        confidence += detail["confidence"]
        scale += detail["scale"]
        for rate, items in detail["by_rate"].items():
            counts = bins.setdefault(float(rate), dict.fromkeys(items, 0))
            for key, value in items.items():
                counts[key] += value

    activity = validation["output_activity"].get("readout")
    if (activity is not None) != (cfg["readout_mode"] == "spike-count"):
        raise ValueError("Unexpected validation readout activity")
    if activity:
        if (
            sum(b["n"] for b in bins.values()) != total
            or sum(b["hits"] for b in bins.values())
            != sum(d["n_correct"] for d in draws)
            or sum(b["spikes"] for b in bins.values()) != sum(activity["spike_totals"])
            or sum(b["silent"] for b in bins.values()) / total
            != activity["silent_sample_fraction"]
        ):
            raise ValueError("TR-06 rate bins do not reconcile with native totals")
    return dict(
        acc=100 * row["validation_accuracy"],
        test_loss=row["validation_cross_entropies"][OBJECTIVE],
        test_rate_e=validation["population_rates_hz"]["E"],
        test_rate_i=validation["population_rates_hz"]["I"],
        test_margin=margin / total,
        test_confidence=confidence / total,
        test_logit_scale=scale / total,
        validation_draws=draws,
        test_output_spikes_per_sample=sum(activity["spike_totals"]) / total
        if activity
        else None,
        test_output_silent_fraction=activity["silent_sample_fraction"]
        if activity
        else None,
        test_output_class_spike_fraction=(
            activity["class_spike_shares"] or [0.0] * cfg["n_out"]
        )
        if activity
        else None,
        test_output_by_input_rate=[
            dict(
                rate_hz=rate,
                n_samples=b["n"],
                accuracy_pct=100 * b["hits"] / b["n"],
                spikes_per_sample=b["spikes"] / b["n"],
                silent_fraction=b["silent"] / b["n"],
            )
            for rate, b in sorted(bins.items())
        ],
    )


def history(result, cfg, parameters):
    """Export the original units. SNNLab owns selection and the actual weights."""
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
    best = None
    records = []
    for row in epochs:
        epoch = row["epoch"]
        obs = row["observations"]
        gradient = obs["gradients"]["global_pre_clip_l2_norm"]
        if (
            row["train_examples"] != cfg["dataset_split"]["optimizer_train_samples"]
            or row["dropped_examples"]
            or gradient["status"] != "ok"
            or gradient["updates"] != len(losses[epoch])
            or not all(map(math.isfinite, losses[epoch]))
        ):
            raise ValueError("Incomplete or nonfinite training updates")
        validation = validation_metrics(row, cfg)
        score = (validation["test_loss"], -row["validation_accuracy"], epoch)
        new_best = best is None or score < best
        if new_best:
            best = score
        records.append(
            dict(
                ep=epoch,
                lr=cfg["lr"],
                new_best=new_best,
                samples=row["train_examples"],
                loss=sum(losses[epoch]) / len(losses[epoch]),
                grad_norm=gradient["mean"],
                grad_norm_max=gradient["max"],
                grad_norm_updates=gradient["updates"],
                skipped_steps=0,
                nan_forward_batches=0,
                weight_norms={
                    parameters[k]: v for k, v in obs["parameters"]["l2_norm"].items()
                },
                **validation,
                **reference_metrics(row),
            )
        )
    if result.selected_checkpoint.data_state["epoch"] != best[2]:
        raise ValueError(
            "Native selection disagrees with unpenalised validation ranking"
        )
    return reference_metrics(initial), records, reference_metrics(epochs[-1])
