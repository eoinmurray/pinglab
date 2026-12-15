"""Present equal-contrast delay sweeps with intact and scrambled C inhibition."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "libraries")]


import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from experiments import theme
from experiments.exp179 import recipe
from pingstore.library import source_run, stage_run
from scipy.ndimage import gaussian_filter1d


def apply_report_style():
    """Use house typography at sizes readable in the report’s figure column."""
    theme.set_paper_mode(False)
    theme.apply()
    plt.rcParams.update(
        {
            "font.size": theme.SIZE_PANEL,
            "axes.titlesize": theme.SIZE_PANEL,
            "axes.labelsize": theme.SIZE_PANEL,
            "xtick.labelsize": theme.SIZE_TITLE,
            "ytick.labelsize": theme.SIZE_TITLE,
            "legend.fontsize": theme.SIZE_TITLE,
        }
    )


def raster_panel(raster, spikes, c, cfg, window_ms):
    """Draw one population raster with the shared E/I layout and measurement markers."""
    ne = spikes[c + "_E"].shape[1]
    ni = spikes[c + "_I"].shape[1]
    lo, hi = window_ms
    start, stop = round(lo / cfg["dt_ms"]), round(hi / cfg["dt_ms"])
    for p, offset, color in [("E", 0, theme.INK_BLACK), ("I", ne, theme.DEEP_RED)]:
        t, n = np.nonzero(spikes[c + "_" + p][start:stop])
        raster.scatter(
            (t + start) * cfg["dt_ms"],
            n + offset + 1,
            marker=".",
            s=2.5,
            linewidths=0,
            color=color,
            rasterized=True,
        )
    raster.axhline(ne + 0.5, color=theme.GREY_LIGHT, lw=0.5)
    for start, end in cfg["windows_ms"]:
        raster.axvline(start, color=theme.GREY_MID, ls=":", lw=0.65)
        raster.axvline(end, color=theme.GREY_MID, ls=":", lw=0.65)
    raster.set(
        title=f"{c} · E/I raster",
        xlim=(lo, hi),
        ylim=(0.5, ne + ni + 0.5),
        yticks=[1, ne, ne + ni],
        ylabel="Neuron index",
        xlabel="Time (ms)",
    )
    raster.text(
        0.98,
        0.96,
        "I*"
        if c == "C" and cfg.get("replayed_C_raster")
        else "J"
        if c == "C" and cfg.get("artificial_C_raster")
        else "I",
        color=theme.DEEP_RED,
        ha="right",
        va="top",
        transform=raster.transAxes,
        fontweight="bold",
        bbox=dict(facecolor=theme.PAPER, edgecolor="none", alpha=0.9, pad=1),
    )
    raster.text(
        0.98,
        0.9 * ne / (ne + ni),
        "E",
        color=theme.INK_BLACK,
        ha="right",
        va="top",
        transform=raster.transAxes,
        fontweight="bold",
    )


def raster_figure(spikes, cfg, window_ms):
    """Three population rasters, one panel per population."""
    apply_report_style()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
    for ax, population in zip(axes[:3], "ABC", strict=True):
        raster_panel(ax, spikes, population, cfg, window_ms)
    return fig, list(axes)


def count_profile_panel(ax, epoch, ymax, display):
    """Fourth panel: the same spatially smoothed counts on a common scale."""
    styles = (
        ("C", "C", theme.INK_BLACK, "-", 1.5),
        ("A", "A", theme.DEEP_RED, "-", 0.9),
        ("B", "B", theme.ELECTRIC_CYAN, "-", 0.9),
        ("sum", "A + B", theme.GREY_MID, "--", 1.1),
    )
    x = np.arange(len(epoch["counts"]["C"])) / len(epoch["counts"]["C"])
    for key, label, color, ls, lw in styles:
        ax.plot(
            x,
            gaussian_filter1d(
                np.asarray(epoch["counts"][key], dtype=float),
                display["sigma_neurons"],
                mode=display["mode"],
            ),
            label=label,
            color=color,
            ls=ls,
            lw=lw,
            zorder=4 if key == "C" else 2,
        )
    ax.set(
        title="E spike counts",
        xlabel="Spatial position",
        ylabel="Spikes per neuron",
        xlim=(0, 1),
        ylim=(0, ymax),
    )
    before = epoch["period"] == "before"
    high_background = min(epoch["counts"]["C"]) > 0.3 * ymax
    ax.legend(
        loc="lower left"
        if high_background
        else "upper right"
        if before
        else "upper left",
        frameon=False,
        fontsize=theme.SIZE_LEGEND,
    )
    ax.text(
        0.98 if high_background or before else 0.02,
        0.25 if high_background else 0.68,
        f"Raw RMSE vs sum\n{epoch['comparisons']['sum']['rmse_counts']:.1f} spikes/neuron",
        transform=ax.transAxes,
        ha="right" if high_background or before else "left",
        va="top",
        fontsize=theme.SIZE_ANNOTATION,
    )


def present(identity):
    started = perf_counter()
    analysis = source_run(
        REPO / ".pingstore", identity, experiment=recipe.SLUG, stage="analyse"
    )
    saved = json.loads(analysis.file("results.json").read_text())
    data = {key: saved[key] for key in ("delays", "scrambled_delays", "sender_delays")}
    if "causal" in saved:
        data["causal"] = saved["causal"]
    if "inhibition_phase" in saved:
        data["inhibition_phase"] = saved["inhibition_phase"]
    with stage_run(REPO, recipe.SLUG, "present", inputs={"analyse": analysis}) as run:
        render_delays(data["delays"], run.export, label="PING ABC")
        render_delays(
            data["scrambled_delays"],
            run.export,
            prefix="scrambled-",
            artificial=True,
            label="PING AB · Artificial I C",
        )
        render_delays(
            data["sender_delays"],
            run.export,
            prefix="sender-",
            label="Scrambled AB · PING C",
        )
        for key, prefix, label in (
            ("delays", "", "PING ABC"),
            ("scrambled_delays", "scrambled-", "Artificial inhibition in C"),
            ("sender_delays", "sender-", "Scrambled A/B senders"),
        ):
            render_case_metrics(data[key], run.export, prefix, label)
        if "causal" in data:
            render_causal(data, run.export, analysis)
        if "inhibition_phase" in data:
            render_inhibition_phase(data["inhibition_phase"], run.export)
        (run.export / "numbers.json").write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n"
        )
        (run.export / "timing.json").write_text(
            json.dumps(dict(total_seconds=perf_counter() - started)) + "\n"
        )
    print(run.run_id)
    return run.run_id


def render_delays(data, output, prefix="", artificial=False, label=""):
    from experiments.exp179.analyse import arrival_spikes

    source = source_run(
        REPO / ".pingstore", data["source_run"], experiment=recipe.SLUG, stage="compute"
    )
    if artificial:
        private = source_run(
            REPO / ".pingstore", data.get("private_input_run", source.run_id)
        )
        with np.load(private.file("private-events.npz")) as saved:
            artificial_events = saved["events"]
    for case in data["cases"][:1]:
        cfg = dict(case["configuration"])
        cfg["windows_ms"] = [data["settings"]["window_ms"]]
        with np.load(source.file(case["name"], "spikes.npz")) as saved:
            raw = dict(saved)
            for c in "AB":
                raw[c + "_E"] = raw.get("effective_" + c, raw[c + "_E"])
            spikes = arrival_spikes(raw, cfg)
        if artificial:
            spikes["C_I"] = artificial_events
            cfg["artificial_C_raster"] = True
        for c in "AB":
            spikes[c + "_E"] = spikes["effective_" + c]
        for epoch in case["count_profiles"]["epochs"][:1]:
            fig, axes = raster_figure(spikes, cfg, epoch["window_ms"])
            fig.suptitle(
                f"{label} · B extra delay {case['extra_delay_ms']:g} ms · {epoch['window_ms'][0]:g}–{epoch['window_ms'][1]:g} ms"
            )
            for c, ax in zip("AB", axes[:2], strict=True):
                ax.set_title(f"{c} · arriving E / native I")
            if artificial:
                axes[2].set_title("C · E / artificial input")
            theme.label_panels(axes)
            for ext in ("svg", "png"):
                fig.savefig(
                    output
                    / f"{prefix}{case['name'].split('/')[-1]}-{epoch['period']}.{ext}",
                    dpi=240,
                )
            plt.close(fig)
    (output / f"{prefix}delays.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )


def render_case_metrics(data, output, prefix, label):
    """Rate and cycle dominance as two panels for each displayed condition."""
    cases = data["cases"]
    delays = [case["extra_delay_ms"] for case in cases]
    apply_report_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.7), layout="constrained")
    for ax, metric in zip(axes, ("rate", "dominance"), strict=True):
        if metric == "rate":
            values = [case["rates_hz"]["C"] for case in cases]
            ax.set(ylabel="C E firing rate (Hz/neuron)", title="C E firing rate")
        elif metric == "dominance":
            measurements = [case["binned_dominance"] for case in cases]
            values = [
                m["B_fraction"] if m["B_fraction"] is not None else np.nan
                for m in measurements
            ]
            ax.set(
                ylabel="B-dominant time-bin fraction",
                title="B dominance · 50 ms bins",
                ylim=(-0.04, 1.14),
            )
            for delay, measured in zip(delays, measurements, strict=True):
                ax.text(
                    delay,
                    1.08,
                    f"{measured['bin_count']}/{measured['unresolved_count']}",
                    ha="center",
                    fontsize=theme.SIZE_ANNOTATION,
                )
            ax.text(
                0.01,
                0.02,
                "Top labels: total / unresolved bins",
                transform=ax.transAxes,
                fontsize=theme.SIZE_ANNOTATION,
            )
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.plot(delays, values, "o-", color=theme.INK_BLACK)
        if metric == "rate":
            ax.set_ylim(0, 1.1 * max(values) if max(values) > 0 else 1)
        ax.set(xlabel="Extra B delay (ms)", xticks=delays)
    fig.suptitle(
        f"{label} · equal A/B contrast · 250–2300 ms · seed 188",
        fontsize=theme.SIZE_PANEL,
    )
    theme.label_panels(axes)
    for ext in ("svg", "png"):
        fig.savefig(output / f"{prefix}metrics-vs-delay.{ext}", dpi=240)
    plt.close(fig)


def render_delay_comparison(data, output):
    apply_report_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.7), layout="constrained")
    for key, label, color in (
        ("delays", "PING ABC", theme.INK_BLACK),
        ("scrambled_delays", "PING AB · Artificial I C", theme.DEEP_RED),
        ("sender_delays", "Scrambled AB · PING C", theme.ELECTRIC_CYAN),
    ):
        cases = data[key]["cases"]
        delays = [c["extra_delay_ms"] for c in cases]
        rates = [c["rates_hz"]["C"] for c in cases]
        preference = [
            (c["spatial_fit_hz"]["B"] - c["spatial_fit_hz"]["A"])
            / (c["spatial_fit_hz"]["B"] + c["spatial_fit_hz"]["A"])
            if c["spatial_fit_hz"]["B"] + c["spatial_fit_hz"]["A"]
            else 0
            for c in cases
        ]
        for ax, values in zip(axes, (rates, preference), strict=True):
            ax.plot(delays, values, "o-", color=color, label=label)
            ax.set(xlabel="Extra B delay (ms)", xticks=delays)
    axes[0].set(ylabel="C E firing rate (Hz/neuron)", title="C E firing rate")
    axes[1].set(ylabel="(B − A) / (B + A)", title="C spatial preference", ylim=(-1, 1))
    axes[1].axhline(0, color=theme.GREY_MID, ls=":", lw=0.7)
    axes[0].legend(fontsize=theme.SIZE_LEGEND)
    fig.suptitle("Equal A/B contrast · 250–2300 ms", fontsize=theme.SIZE_PANEL)
    theme.label_panels(axes)
    for ext in ("svg", "png"):
        fig.savefig(output / f"delay-comparison.{ext}", dpi=240)
    plt.close(fig)


def render_inhibition_phase(data, output):
    from experiments.exp179.analyse import arrival_spikes

    source = source_run(REPO / ".pingstore", data["source_run"])
    settings = data["settings"]
    chosen = next(
        c
        for c in data["cases"]
        if c["extra_delay_ms"] == settings["raster_extra_delay_ms"]
        and c["gate_shift_ms"] == settings["raster_gate_shift_ms"]
    )
    cfg = dict(chosen["configuration"])
    cfg.update(windows_ms=[settings["window_ms"]], replayed_C_raster=True)
    with np.load(source.file(chosen["name"], "spikes.npz")) as saved:
        spikes = arrival_spikes(dict(saved), cfg)
    with np.load(source.file("gate-source.npz")) as saved:
        spikes["C_I"] = np.roll(
            saved["C_I"], round(chosen["gate_shift_ms"] / cfg["dt_ms"]), axis=0
        )
    for c in "AB":
        spikes[c + "_E"] = spikes["effective_" + c]
    epoch = chosen["count_profiles"]["epochs"][0]
    fig, axes = raster_figure(spikes, cfg, epoch["window_ms"])
    axes[0].set_title("A · arriving E / native I")
    axes[1].set_title("B · arriving E / native I")
    axes[2].set_title("C · E / replayed I*")
    fig.suptitle(
        f"A delay 0 ms · B delay {2 + chosen['extra_delay_ms']:g} ms · inhibitory shift +{chosen['gate_shift_ms']:g} ms"
    )
    theme.label_panels(axes)
    for ext in ("svg", "png"):
        fig.savefig(output / f"inhibition-phase-raster.{ext}", dpi=240)
    plt.close(fig)

    apply_report_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.7), layout="constrained")
    shifts, delays = settings["gate_shifts_ms"], settings["extra_delays_ms"]
    for shift, color in zip(shifts, theme.CYCLE, strict=False):
        row = sorted(
            [c for c in data["cases"] if c["gate_shift_ms"] == shift],
            key=lambda c: c["extra_delay_ms"],
        )
        axes[0].plot(
            delays,
            [c["rate_hz"] for c in row],
            "o-",
            color=color,
            label=f"+{shift:g} ms",
        )
        axes[1].plot(
            delays,
            [
                (c["spatial_fit_hz"]["B"] - c["spatial_fit_hz"]["A"])
                / (c["spatial_fit_hz"]["B"] + c["spatial_fit_hz"]["A"])
                if c["spatial_fit_hz"]["B"] + c["spatial_fit_hz"]["A"]
                else 0
                for c in row
            ],
            "o-",
            color=color,
        )
    axes[0].set(
        title="C E firing rate",
        xlabel="Extra B delay (ms)",
        ylabel="Rate (Hz/neuron)",
        xticks=delays,
    )
    axes[1].set(
        title="C spatial preference",
        xlabel="Extra B delay (ms)",
        ylabel="(B − A) / (B + A)",
        ylim=(-1, 1),
        xticks=delays,
    )
    axes[1].axhline(0, color=theme.GREY_MID, ls=":", lw=0.7)
    axes[0].legend(title="Inhibitory shift", fontsize=theme.SIZE_LEGEND, ncols=2)
    fig.suptitle(
        "A delay 0 ms · B delay 2 + extra ms · equal A/B contrast\nOne fixed inhibitory recording · exact unshifted replay · measurements 250–2300 ms",
        fontsize=theme.SIZE_PANEL,
    )
    theme.label_panels(axes)
    for ext in ("svg", "png"):
        fig.savefig(output / f"inhibition-phase-summary.{ext}", dpi=240)
    plt.close(fig)


def render_causal_summary(rows, protocol, baseline, save):
    """Condense timing rescue, clock capture and phase intervention."""
    apply_report_style()
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), layout="constrained")
    for group, label, color in [
        ("delays", "C's own inhibition", theme.INK_BLACK),
        ("scrambled_delays", "Artificial inhibition", theme.DEEP_RED),
    ]:
        selected = [
            next(
                r
                for r in rows
                if r["family"] == "coherence"
                and r["group"] == group
                and r["kappa"] == k
                and r["B_lag_ms"] == (0 if k == 0 else 5.5)
            )
            for k in protocol["kappa_values"]
        ]
        axes[0].plot(
            range(4),
            [r["preference"] for r in selected],
            "o-",
            color=color,
            label=label,
        )
    axes[0].set(
        xticks=range(4),
        xticklabels=protocol["kappa_values"],
        xlabel="Spike timing concentration κ\n(loose → tightly grouped)",
        ylabel="Preference: −1 = A, +1 = B",
        ylim=(-1.05, 1.05),
        title="Organised input enables preference",
    )
    axes[0].legend(fontsize=9, loc="upper right")
    for seed, color in zip(
        protocol["input_seeds"],
        [theme.INK_BLACK, theme.DEEP_RED, theme.ELECTRIC_CYAN],
        strict=True,
    ):
        clock = baseline(seed)["inhibitory_clock"]
        axes[1].plot(
            np.array(clock["peak_times_ms"]) / 1000,
            clock["phase_drift_cycles"],
            color=color,
            label=f"Input draw {seed}",
        )
    axes[1].set(
        xlabel="Time (s)",
        ylabel="Clock drift relative to input (cycles)",
        ylim=(-0.08, 0.08),
        title="C keeps time with sharp volleys",
    )
    axes[1].legend(fontsize=9)
    for group, kappa, label, color in [
        ("delays", 64, "Captured C inhibition", theme.INK_BLACK),
        ("scrambled_delays", 64, "Artificial inhibition", theme.DEEP_RED),
        ("delays", 0, "Ungrouped sender spikes", theme.ELECTRIC_CYAN),
    ]:
        selected = sorted(
            [
                r
                for r in rows
                if r["family"] == "phase"
                and r["group"] == group
                and r["kappa"] == kappa
            ],
            key=lambda r: r["inhibitory_shift_ms"],
        )
        axes[2].plot(
            [r["inhibitory_shift_ms"] for r in selected],
            [r["preference"] for r in selected],
            "o-",
            color=color,
            label=label,
        )
    axes[2].set(
        xlabel="Shift of inhibitory spikes (ms)",
        ylabel="Preference: −1 = A, +1 = B",
        ylim=(-1.05, 1.05),
        title="Shifting inhibition switches preference",
    )
    axes[2].legend(fontsize=9, loc="upper left")
    for ax in [axes[0], axes[2]]:
        ax.axhline(0, color=theme.GREY_MID, ls=":", lw=0.8)
    axes[2].axvline(7.5, color=theme.GREY_MID, ls=":", lw=0.8)
    fig.suptitle(
        "Count-matched timing probes · 45-Hz input · one fixed network",
        fontsize=theme.SIZE_PANEL,
    )
    save(fig, "entrainment-summary")


def render_causal(data, output, analysis):
    """Render causal comparisons only from the selected analysis' raw readouts."""
    from snnlab.sim import NetworkSnapshot

    c = data["causal"]
    protocol = c["protocol"]
    rows = c["cases"]

    def baseline(seed):
        return next(
            r
            for r in rows
            if r["group"] == "delays"
            and r["input_seed"] == seed
            and r["kind"] == "free"
            and r["kappa"] == 64
            and r["B_lag_ms"] == 5.5
        )

    def shifted(seed):
        return next(
            r
            for r in rows
            if r["group"] == "delays"
            and r["input_seed"] == seed
            and r["kind"] == "phase"
            and r["family"] != "gain"
            and r["kappa"] == 64
            and r["inhibitory_shift_ms"] == 7.5
        )

    def save(fig, name):
        theme.label_panels(fig.axes)
        for ext in ["svg", "png"]:
            fig.savefig(output / (name + "." + ext), dpi=240)
        plt.close(fig)

    render_causal_summary(rows, protocol, baseline, save)

    apply_report_style()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.7), layout="constrained")
    for seed, color in zip(
        protocol["input_seeds"],
        [theme.INK_BLACK, theme.DEEP_RED, theme.ELECTRIC_CYAN],
        strict=True,
    ):
        original, changed = baseline(seed), shifted(seed)
        clock = original["inhibitory_clock"]
        axes[0].plot(
            np.array(clock["peak_times_ms"]) / 1000,
            clock["phase_drift_cycles"],
            color=color,
            label=f"Input draw {seed}",
        )
        axes[1].plot(
            [0, 1], [original["preference"], changed["preference"]], "o-", color=color
        )
    axes[0].set(
        xlabel="Time (s)",
        ylabel="C I phase drift (cycles)",
        ylim=(-0.08, 0.08),
        title="Clock capture",
    )
    axes[0].legend(fontsize=9)
    axes[1].set(
        xticks=[0, 1],
        xticklabels=["Original I phase", "I delayed 7.5 ms"],
        ylabel="Spatial preference (B − A) / (B + A)",
        ylim=(-1.05, 1.05),
        title="Change inhibition phase only",
    )
    axes[1].axhline(0, color=theme.GREY_MID, ls=":", lw=0.8)
    x = np.arange(2)
    width = 0.32
    for pattern, color, offset in [
        ("A", theme.INK_BLACK, -width / 2),
        ("B", theme.DEEP_RED, width / 2),
    ]:
        axes[2].bar(
            x + offset,
            [
                baseline(188)["spatial_fit_hz"][pattern],
                shifted(188)["spatial_fit_hz"][pattern],
            ],
            width,
            color=color,
            label=pattern,
        )
    axes[2].set(
        xticks=x,
        xticklabels=["Original I phase", "I delayed 7.5 ms"],
        ylabel="Fitted pattern amplitude (Hz)",
        title="Representation reverses",
    )
    axes[2].legend(title="Pattern", fontsize=9)
    fig.suptitle(
        "Count-matched sharp volleys · fixed excitation and inhibitory counts · phase comparison 300–1900 ms",
        fontsize=theme.SIZE_PANEL,
    )
    save(fig, "causal-result")
    apply_report_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), layout="constrained")
    for group, label, color in [
        ("delays", "Endogenous C inhibition", theme.INK_BLACK),
        ("scrambled_delays", "Artificial C inhibition", theme.DEEP_RED),
    ]:
        selected = [
            next(
                r
                for r in rows
                if r["family"] == "coherence"
                and r["group"] == group
                and r["kappa"] == k
                and r["B_lag_ms"] == (0 if k == 0 else 5.5)
            )
            for k in protocol["kappa_values"]
        ]
        axes[0].plot(
            range(4),
            [r["preference"] for r in selected],
            "o-",
            color=color,
            label=label,
        )
        axes[1].plot(range(4), [r["C_rate_hz"] for r in selected], "o-", color=color)
    for ax in axes:
        ax.set(
            xticks=range(4),
            xticklabels=[str(k) for k in protocol["kappa_values"]],
            xlabel="Timing concentration κ",
        )
    axes[0].set(ylabel="Spatial preference (B − A) / (B + A)", ylim=(-1.05, 1.05))
    axes[0].legend(fontsize=9)
    axes[1].set(ylabel="C E firing rate (Hz/neuron)")
    fig.suptitle(
        "Coherence rescue · identical per-neuron block counts · 45 Hz · B lag 5.5 ms · input draw 188",
        fontsize=theme.SIZE_PANEL,
    )
    save(fig, "coherence-rescue")
    apply_report_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), layout="constrained")
    for group, kappa, label, color in [
        ("delays", 64, "Locked PING receiver", theme.INK_BLACK),
        ("scrambled_delays", 64, "Artificial inhibition", theme.DEEP_RED),
        ("delays", 0, "Asynchronous senders", theme.ELECTRIC_CYAN),
    ]:
        selected = sorted(
            [
                r
                for r in rows
                if r["family"] == "phase"
                and r["group"] == group
                and r["kappa"] == kappa
            ],
            key=lambda r: r["inhibitory_shift_ms"],
        )
        for ax, key in zip(axes, ["preference", "C_rate_hz"], strict=True):
            ax.plot(
                [r["inhibitory_shift_ms"] for r in selected],
                [r[key] for r in selected],
                "o-",
                color=color,
                label=label,
            )
    axes[0].set(ylabel="Spatial preference (B − A) / (B + A)", ylim=(-1.05, 1.05))
    axes[0].axhline(0, color=theme.GREY_MID, ls=":", lw=0.8)
    axes[0].legend(fontsize=9)
    axes[1].set(ylabel="C E firing rate (Hz/neuron)")
    for ax in axes:
        ax.set(xlabel="Inhibitory input shift (ms)")
    fig.suptitle(
        "Shift inhibition only · excitation unchanged · counts preserved in 300–1900 ms · input draw 188",
        fontsize=theme.SIZE_PANEL,
    )
    save(fig, "inhibitory-clock-causality")
    # All diagrams label the actual retained matrices, not stale initializers.
    for index, model in enumerate(c["parameter_models"]):
        source = source_run(
            REPO / ".pingstore",
            analysis.details["inputs"][model["compute_input"]]["run_id"],
        )
        snapshot = NetworkSnapshot.read(source.file(model["snapshot"]))
        parameters = snapshot.load_parameters()
        graph = json.loads(source.file(model["snapshot"]).read_text())["network"]
        labels = {}
        for projection in graph["projections"]:
            value = parameters[projection["id"] + ".weight"]
            lo, hi = float(value.min()), float(value.max())
            labels[projection["id"]] = (
                f"w = {lo:.2g} µS" if lo == hi else f"w in [{lo:.2g}, {hi:.2g}] µS"
            )
        recipe.graph_bundle(graph).visualise(
            output / f"circuit-{index + 1}.svg",
            view="circuit",
            connection_labels=labels,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    args = parser.parse_args()
    present(args.source)
