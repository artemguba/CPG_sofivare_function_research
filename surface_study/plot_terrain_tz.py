"""Summarise completed surface-load experiments and render manuscript figures."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from terrain_protocol import CLASS_NAMES, MAP_CONDITIONS, MAP_POINTS


CLASSES = {
    "inactive": ("Inactive", "#9C9C9C"),
    "unilateral": ("Unilateral", "#A57C4A"),
    "irregular": ("Irregular", "#BA4976"),
    "high_overlap": ("High overlap", "#C47725"),
    "antiphase_peaks": ("Near-antiphase", "#2166AC"),
    "shifted_peaks": ("Shifted peaks", "#22796D"),
}
PARAMETERS = ["amplitude_nm", "period_ms", "sigma_nm", "tau_ms", "phase", "damping"]
KEY = ["jf", "je", "condition"]
FIELDS = KEY + ["family", "representatives", "map", *PARAMETERS]
METRICS = {
    "delta_C": "Paired Δ overlap C",
    "delta_T_ms": "Paired Δ period (ms)",
    "delta_phase_error_deg": "Paired Δ peak phase error (°)",
}
AFFERENTS = ("Ia_F", "II_F", "Ib_F", "Ia_E", "II_E", "Ib_E")
TABLE_METRICS = [
    *METRICS, "delta_freq_hz", "delta_C400",
    *(f"early_rms_{channel}" for channel in AFFERENTS),
]
RUN_COLUMNS = set(FIELDS + [
    "seed", "status", "class_off", "class_on", "onset_ms", "offset_ms", *TABLE_METRICS,
])
CYCLE_COLUMNS = {
    *KEY, "seed", "phase", "window", "arm", "cycle_index", "t_from_ref_ms", "C", "T_ms",
}
TRACE_SIGNALS = ("torque", "F_flex", "F_ext", *AFFERENTS)
TRACE_COLUMNS = {
    *KEY, "seed", "t_rel_ms", "offset_rel_ms",
    *(f"{name}_{arm}" for name in TRACE_SIGNALS for arm in ("on", "off")),
}


def load_csv(path, required):
    frame = pd.read_csv(path)
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path.name} lacks columns: {', '.join(sorted(missing))}")
    return frame


def load_results(root):
    # Require a completed run directory with provenance, never infer a design from pilot data.
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("status") != "complete":
        raise ValueError("manifest.json must describe a completed stage")
    runs = load_csv(root / "runs.csv", RUN_COLUMNS)
    cycles = load_csv(root / "cycles.csv", CYCLE_COLUMNS)
    traces = load_csv(root / "traces.csv", TRACE_COLUMNS)
    if runs.empty:
        raise ValueError("runs.csv contains no experiments")
    if runs.duplicated([*KEY, "seed"]).any():
        raise ValueError("runs.csv contains duplicate point/condition/seed rows")
    if cycles.duplicated([*KEY, "seed", "window", "arm", "cycle_index"]).any():
        raise ValueError("cycles.csv contains duplicate cycle records")
    if traces.duplicated([*KEY, "seed", "t_rel_ms"]).any():
        raise ValueError("traces.csv contains duplicate time samples")
    reported_classes = set(runs["class_off"].dropna()) | set(runs["class_on"].dropna())
    if unknown := reported_classes - set(CLASS_NAMES):
        raise ValueError(f"Unknown output classes: {', '.join(sorted(unknown))}")
    return runs, cycles, traces


def metric_stats(values):
    finite = values[np.isfinite(values)]
    if finite.empty:
        return {"n": 0, "median": np.nan, "q25": np.nan, "q75": np.nan}
    return {
        "n": len(finite),
        "median": finite.median(),
        "q25": finite.quantile(0.25),
        "q75": finite.quantile(0.75),
    }


def summarize_pairs(runs):
    proportions, transitions, metrics = [], [], []
    for _, group in runs.groupby(KEY, sort=False):
        descriptors = group.iloc[0][FIELDS].to_dict()
        completed = group.loc[group["status"].eq("ok")]
        paired = completed.dropna(subset=["class_off", "class_on"])
        n_pairs = len(paired)
        descriptors.update(
            n_requested=len(group),
            n_completed=len(completed),
            n_phase_unavailable=group["status"].eq("phase_unavailable").sum(),
            n_pairs=n_pairs,
        )
        for name in CLASS_NAMES:
            off = paired["class_off"].eq(name).sum()
            on = paired["class_on"].eq(name).sum()
            proportions.append({
                **descriptors, "class": name, "count_off": off, "count_on": on,
                "share_off_pct": 100 * off / n_pairs if n_pairs else np.nan,
                "share_on_pct": 100 * on / n_pairs if n_pairs else np.nan,
                "delta_share_pp": 100 * (on - off) / n_pairs if n_pairs else np.nan,
            })
        # Controls have no transitions. Non-observed pairs are implicit zeros
        # with the denominator reported in the proportion table.
        if descriptors["family"] != "control":
            for (before, after), count in paired.groupby(["class_off", "class_on"]).size().items():
                transitions.append({
                    **descriptors, "class_off": before, "class_on": after,
                    "count": count, "share_of_pairs_pct": 100 * count / n_pairs,
                })
        for metric in TABLE_METRICS:
            metrics.append({
                **descriptors, "metric": metric, **metric_stats(completed[metric]),
            })
    transition_columns = FIELDS + [
        "n_requested", "n_completed", "n_phase_unavailable", "n_pairs",
        "class_off", "class_on", "count", "share_of_pairs_pct",
    ]
    return (
        pd.DataFrame(proportions),
        pd.DataFrame(transitions, columns=transition_columns),
        pd.DataFrame(metrics),
    )


def save_figure(fig, destination, name):
    for extension in ("pdf", "png"):
        fig.savefig(destination / f"{name}.{extension}", dpi=170)
    plt.close(fig)


def draw_heatmap(ax, values, ticks_x, ticks_y, title, limit=100):
    cmap = plt.get_cmap("RdBu").with_extremes(bad="#E4E4E4")
    image = ax.imshow(values, origin="lower", aspect="equal", cmap=cmap, vmin=-limit, vmax=limit)
    for (y, x), value in np.ndenumerate(values):
        label = "–" if not np.isfinite(value) else "0" if value == 0 else f"{value:+.0f}"
        color = "white" if np.isfinite(value) and abs(value) >= 0.68 * limit else "black"
        ax.text(x, y, label, ha="center", va="center", fontsize=8, color=color)
    ax.set_xticks(range(len(ticks_x)), [f"{x:g}" for x in ticks_x])
    ax.set_yticks(range(len(ticks_y)), [f"{y:g}" for y in ticks_y])
    ax.set_title(title, fontsize=10)
    ax.tick_params(length=0, pad=3)
    return image


def parameter_figures(proportions, destination):
    stage = proportions.loc[proportions["representatives"].eq(1)]
    panels = (
        ("sine", "period_ms", "amplitude_nm", "Period (ms)", "Amplitude (N·m)", "Sinusoidal torque"),
        ("noise", "tau_ms", "sigma_nm", "Correlation time (ms)", "Torque SD (N·m)", "Correlated torque noise"),
    )
    for family, x, y, xlabel, ylabel, title in panels:
        data = stage.loc[stage["family"].eq(family) & stage["damping"].eq(0)]
        for (jf, je), group in data.groupby(["jf", "je"]):
            xs = sorted(group[x].unique())
            ys = sorted(group[y].unique())
            fig, axes = plt.subplots(2, 3, figsize=(10.0, 6.4), layout="constrained")
            for index, (name, ax) in enumerate(zip(CLASS_NAMES, axes.flat)):
                values = group.loc[group["class"].eq(name)].pivot(index=y, columns=x, values="delta_share_pp")
                values = values.reindex(index=ys, columns=xs).to_numpy()
                image = draw_heatmap(ax, values, xs, ys, CLASSES[name][0])
                if index >= 3:
                    ax.set_xlabel(xlabel)
                if index % 3 == 0:
                    ax.set_ylabel(ylabel)
            fig.colorbar(image, ax=axes, shrink=0.75, label="Change from matched control (percentage points)")
            counts = group["n_pairs"]
            fig.suptitle(f"{title} at ({jf:g}, {je:g}) · {counts.min()}–{counts.max()} paired runs per setting")
            save_figure(fig, destination, f"{family}_parameters_{jf:g}_{je:g}")


def class_legend(fig, *, show_control=False):
    handles = [Patch(color=CLASSES[name][1], label=CLASSES[name][0]) for name in CLASS_NAMES]
    if show_control:
        handles.extend([
            Line2D([], [], color="#444444", label="Loaded", marker="o", linestyle="-"),
            Line2D([], [], color="#777777", label="Control", linestyle="--"),
        ])
    fig.legend(handles=handles, loc="outside lower center", ncols=4 if show_control else 3, frameon=False)


def dose_figures(proportions, metrics, destination):
    doses = proportions.loc[
        proportions["representatives"].eq(1) & proportions["family"].isin(["step", "pulse"])
    ]
    for (jf, je, family), group in doses.groupby(["jf", "je", "family"]):
        phases = sorted(group["phase"].dropna().unique()) if family == "pulse" else [None]
        fig, axes = plt.subplots(
            4, len(phases), figsize=(5.8 * len(phases), 9.1),
            sharex=True, sharey="row", layout="constrained", squeeze=False,
        )
        for col, phase in enumerate(phases):
            arm = group if phase is None else group.loc[group["phase"].eq(phase)]
            share_axis = axes[0, col]
            for name in CLASS_NAMES:
                values = arm.loc[arm["class"].eq(name)].sort_values("amplitude_nm")
                color = CLASSES[name][1]
                share_axis.plot(values["amplitude_nm"], values["share_off_pct"], "--", alpha=0.55, color=color)
                share_axis.plot(values["amplitude_nm"], values["share_on_pct"], "-o", color=color, markersize=3)
            share_axis.set_ylim(-5, 115)
            header = "Class fractions" if phase is None else f"Class fractions · onset phase {phase:g}"
            share_axis.set_title(header)
            current_metrics = metrics.loc[
                metrics["jf"].eq(jf) & metrics["je"].eq(je) & metrics["condition"].isin(arm["condition"])
            ]
            samples = arm.drop_duplicates("amplitude_nm").sort_values("amplitude_nm")
            for x, n in zip(samples["amplitude_nm"], samples["n_pairs"]):
                share_axis.annotate(f"n={n}", (x, 106), ha="center", fontsize=8)
            for index, (key, label) in enumerate(METRICS.items(), 1):
                ax = axes[index, col]
                values = current_metrics.loc[current_metrics["metric"].eq(key)].sort_values("amplitude_nm")
                x = values["amplitude_nm"].to_numpy()
                ax.axhline(0.0, color="#888888", linewidth=0.8)
                ax.fill_between(x, values["q25"].to_numpy(), values["q75"].to_numpy(), color="#2166AC", alpha=0.20)
                ax.plot(x, values["median"], "-o", color="#2166AC", markersize=4)
                for dose, y, count in zip(x, values["median"], values["n"]):
                    if np.isfinite(y):
                        ax.annotate(f"n={count}", (dose, y), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)
                if col == 0:
                    ax.set_ylabel(label)
            if col == 0:
                share_axis.set_ylabel("Share of paired runs (%)")
            axes[-1, col].set_xlabel("Torque step magnitude (N·m)")
            axes[-1, col].set_xticks(samples["amplitude_nm"])
        descriptor = "Sustained step" if family == "step" else "50 ms obstacle pulse"
        fig.suptitle(f"{descriptor} at ({jf:g}, {je:g}) · paired median and interquartile range")
        class_legend(fig, show_control=True)
        save_figure(fig, destination, f"{family}_dose_{jf:g}_{je:g}")


def cycle_summary(cycles, runs):
    metadata = [column for column in FIELDS if column != "phase"]
    joined = cycles.merge(
        runs[metadata].drop_duplicates(KEY), on=KEY, how="left", validate="many_to_one",
    )
    if joined["family"].isna().any():
        raise ValueError("cycles.csv contains unknown point/condition keys")
    columns = [
        *FIELDS, "window", "cycle_index", "metric", "n", "n_edge",
        *(f"{key}_{arm}" for arm in ("off", "on") for key in ("median", "q25", "q75")),
    ]
    records = []
    for _, group in joined.groupby([*KEY, "window", "cycle_index"], sort=False):
        descriptors = group.iloc[0][[*FIELDS, "window", "cycle_index"]].to_dict()
        edge = group.groupby("seed")["edge_cycle"].max() if "edge_cycle" in group else None
        for metric in ("C", "T_ms"):
            pairs = group.pivot(index="seed", columns="arm", values=metric).reindex(columns=["off", "on"])
            pairs = pairs.loc[np.isfinite(pairs).all(axis=1)]
            n_edge = edge.reindex(pairs.index).eq(1).sum() if edge is not None else np.nan
            row = {**descriptors, "metric": metric, "n": len(pairs), "n_edge": n_edge}
            for arm in ("off", "on"):
                row.update({
                    f"{key}_{arm}": value
                    for key, value in metric_stats(pairs[arm]).items() if key != "n"
                })
            records.append(row)
    return pd.DataFrame(records, columns=columns)


def cycle_figures(summary, destination):
    data = summary.loc[summary["representatives"].eq(1)]
    for (jf, je, family, window), group in data.groupby(["jf", "je", "family", "window"]):
        selected = group.loc[group["amplitude_nm"].eq(group["amplitude_nm"].max())]
        conditions = sorted(selected["condition"].unique())
        fig, axes = plt.subplots(
            2, len(conditions), figsize=(5.6 * len(conditions), 5.2),
            sharey="row", layout="constrained", squeeze=False,
        )
        for col, condition in enumerate(conditions):
            arm = selected.loc[selected["condition"].eq(condition)]
            phase = arm["phase"].iloc[0]
            top = "Matched full cycles" if pd.isna(phase) else f"Onset phase {phase:g}"
            axes[0, col].set_title(top)
            for row, (metric, label) in enumerate((("C", "Force overlap C"), ("T_ms", "Period (ms)"))):
                ax = axes[row, col]
                values = arm.loc[arm["metric"].eq(metric)].sort_values("cycle_index")
                x = values["cycle_index"].to_numpy() + 1
                for mode, color, style in (("off", "#666666", "--"), ("on", "#2166AC", "-")):
                    ax.fill_between(
                        x, values[f"q25_{mode}"].to_numpy(), values[f"q75_{mode}"].to_numpy(),
                        color=color, alpha=0.14,
                    )
                    ax.plot(x, values[f"median_{mode}"], style, color=color, marker=".", markersize=3)
                edge = values["n_edge"].gt(0).to_numpy()
                ax.scatter(x[edge], values["median_on"].to_numpy()[edge], marker="x", color="#2166AC", s=22)
                if col == 0:
                    ax.set_ylabel(label)
                if not values["n"].gt(0).any():
                    ax.text(0.5, 0.5, "No valid paired cycles", ha="center", transform=ax.transAxes)
            axes[-1, col].set_xlabel("Complete cycle index")
        reference = "onset" if window == "after_onset" else "offset"
        edge_note = "\n× includes cycles starting less than 400 ms after the reference" if selected["n_edge"].gt(0).any() else ""
        fig.suptitle(
            f"{family.capitalize()} at ({jf:g}, {je:g}) · {selected['amplitude_nm'].iloc[0]:g} N·m · after {reference}{edge_note}",
        )
        fig.legend(
            handles=[
                Line2D([], [], color="#666666", linestyle="--", label="Control"),
                Line2D([], [], color="#2166AC", label="Perturbed"),
            ],
            loc="outside lower center", ncols=2, frameon=False,
        )
        save_figure(fig, destination, f"cycles_{family}_{window}_{jf:g}_{je:g}")


def trace_figures(traces, destination):
    panels = (
        (("torque",), "Torque (N·m)"),
        (("F_flex", "F_ext"), "Force (model units)"),
        (("Ia_F", "Ia_E"), "Ia (model units)"),
        (("II_F", "II_E"), "II (model units)"),
        (("Ib_F", "Ib_E"), "Ib (model units)"),
    )
    for (jf, je, condition, seed), group in traces.groupby([*KEY, "seed"]):
        data = group.sort_values("t_rel_ms")
        x = data["t_rel_ms"]
        offset = data["offset_rel_ms"].iloc[0]
        fig, axes = plt.subplots(len(panels), 1, figsize=(7.0, 8.0), sharex=True, layout="constrained")
        for ax, (signals, label) in zip(axes, panels):
            colors = ("#444444",) if len(signals) == 1 else ("#2166AC", "#B35806")
            for signal, color in zip(signals, colors):
                ax.plot(x, data[f"{signal}_off"], "--", color=color, linewidth=1.0)
                ax.plot(x, data[f"{signal}_on"], color=color, linewidth=1.0)
            ax.axvline(0.0, color="#787878", linewidth=0.8, linestyle=":")
            if pd.notna(offset) and x.min() <= offset <= x.max():
                ax.axvline(offset, color="#787878", linewidth=0.8, linestyle=":")
            ax.set_ylabel(label)
        axes[-1].set_xlabel("Time from torque onset (ms)")
        end = f" · offset {offset:g} ms from onset" if pd.notna(offset) else ""
        fig.suptitle(f"{condition} at ({jf:g}, {je:g}) · seed {seed:g}{end}")
        fig.legend(
            handles=[
                Patch(color="#2166AC", label="Flexor"),
                Patch(color="#B35806", label="Extensor"),
                Line2D([], [], color="#444444", label="Loaded"),
                Line2D([], [], color="#444444", linestyle="--", label="Control"),
            ],
            loc="outside lower center", ncols=4, frameon=False,
        )
        save_figure(fig, destination, f"trace_{condition}_{jf:g}_{je:g}_{seed:g}")


def current_grid(group, value):
    xf = sorted({p[0] for p in MAP_POINTS})
    xe = sorted({p[1] for p in MAP_POINTS})
    grid = group.pivot(index="je", columns="jf", values=value).reindex(index=xe, columns=xf)
    return xf, xe, grid.to_numpy()


def map_figures(proportions, destination):
    data = proportions.loc[proportions["map"].eq(1)]
    if data.empty:
        return
    control = data.loc[data["family"].eq("control")]
    modal_rows = []
    for (jf, je), group in control.groupby(["jf", "je"]):
        share = group["share_off_pct"]
        winners = group.loc[share.eq(share.max()), "class"].tolist()
        if winners:
            modal = CLASS_NAMES.index(winners[0]) if len(winners) == 1 else len(CLASS_NAMES)
            modal_rows.append({"jf": jf, "je": je, "modal": modal, "share": share.max()})
    if modal_rows:
        render_control_map(pd.DataFrame(modal_rows), destination)
    for setting in MAP_CONDITIONS:
        group = data.loc[data["condition"].eq(setting.id)]
        if group.empty:
            continue
        fig, axes = plt.subplots(2, 3, figsize=(10.4, 7.3), layout="constrained")
        for index, (name, ax) in enumerate(zip(CLASS_NAMES, axes.flat)):
            xs, ys, matrix = current_grid(group.loc[group["class"].eq(name)], "delta_share_pp")
            image = draw_heatmap(ax, matrix, xs, ys, CLASSES[name][0])
            if index >= 3:
                ax.set_xlabel("Flexor current (model units)")
            if index % 3 == 0:
                ax.set_ylabel("Extensor current (model units)")
        fig.colorbar(image, ax=axes, shrink=0.75, label="Change from matched control (percentage points)")
        counts = group["n_pairs"]
        fig.suptitle(f"Current map · {setting.id} · {counts.min()}–{counts.max()} paired runs per node")
        save_figure(fig, destination, f"current_map_{setting.id}")


def render_control_map(modal, destination):
    xs, ys, matrix = current_grid(modal, "modal")
    _, _, shares = current_grid(modal, "share")
    palette = [CLASSES[name][1] for name in CLASS_NAMES] + ["#DDE2E7"]
    cmap = ListedColormap(palette).with_extremes(bad="#EEEEEE")
    norm = BoundaryNorm(np.arange(len(palette) + 1) - 0.5, len(palette))
    fig, ax = plt.subplots(figsize=(6.5, 6.5), layout="constrained")
    ax.imshow(matrix, origin="lower", cmap=cmap, norm=norm)
    for (y, x), share in np.ndenumerate(shares):
        if np.isfinite(share):
            color = "black" if matrix[y, x] in [0, len(CLASS_NAMES)] else "white"
            marker = "*" if share < 70 else ""
            ax.text(x, y, f"{share:.0f}%{marker}", ha="center", va="center", color=color)
    ax.set_xticks(range(len(xs)), [f"{x:g}" for x in xs])
    ax.set_yticks(range(len(ys)), [f"{y:g}" for y in ys])
    ax.set_xlabel("Flexor current (model units)")
    ax.set_ylabel("Extensor current (model units)")
    fig.suptitle("Unloaded current map · modal class and its share\n* Mixed composition (modal share below 70%)")
    legend = [Patch(color=CLASSES[name][1], label=CLASSES[name][0]) for name in CLASS_NAMES]
    legend.append(Patch(color=palette[-1], label="Tied modal classes"))
    fig.legend(handles=legend, loc="outside lower center", ncols=3, frameon=False)
    save_figure(fig, destination, "current_map_control")


def damping_figure(proportions, destination):
    stage = proportions.loc[proportions["representatives"].eq(1)]
    labels = ("Control", "Noise", "Damping", "Noise and\ndamping")
    series = []
    active = stage.loc[stage["damping"].gt(0)]
    for (jf, je), group in active.groupby(["jf", "je"]):
        combined = group.loc[group["sigma_nm"].gt(0)]
        if combined.empty:
            continue
        setting = combined.iloc[0]
        for_point = stage.loc[stage["jf"].eq(jf) & stage["je"].eq(je)]
        control = for_point.loc[for_point["family"].eq("control")]
        noise = for_point.loc[
            for_point["family"].eq("noise") & for_point["damping"].eq(0)
            & for_point["sigma_nm"].eq(setting["sigma_nm"]) & for_point["tau_ms"].eq(setting["tau_ms"])
        ]
        damping = group.loc[group["sigma_nm"].eq(0) & group["damping"].eq(setting["damping"])]
        series.append((jf, je, (control, noise, damping, combined)))
    if not series:
        return
    fig, axes = plt.subplots(1, len(series), squeeze=False, figsize=(4.5 * len(series), 4.5), layout="constrained")
    for ax, (jf, je, conditions) in zip(axes.flat, series):
        for index, group in enumerate(conditions):
            if group.empty or not group["n_pairs"].iloc[0]:
                ax.text(index, 50, "No data", ha="center", fontsize=8)
                continue
            bottom = 0.0
            shares = group.set_index("class")["share_on_pct"]
            for name in CLASS_NAMES:
                height = shares[name]
                ax.bar(index, height, bottom=bottom, width=0.7, color=CLASSES[name][1])
                bottom += height
            ax.text(index, 102, f"n={group['n_pairs'].iloc[0]}", ha="center", fontsize=8)
        ax.set_xticks(range(len(labels)), labels)
        ax.set_ylim(0, 111)
        ax.set_title(f"({jf:g}, {je:g})")
        ax.set_ylabel("Share of paired runs (%)")
    fig.suptitle("Stochastic-load controls · separate damping and noise")
    class_legend(fig)
    save_figure(fig, destination, "damping_controls")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path, help="Directory written by run_terrain_tz.py")
    parser.add_argument("--output-dir", type=Path, help="Destination, defaults to INPUT_DIR/figures")
    args = parser.parse_args(argv)
    try:
        runs, cycles, traces = load_results(args.input_dir)
        proportions, transitions, metrics = summarize_pairs(runs)
        cycle_stats = cycle_summary(cycles, runs)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    destination = args.output_dir or args.input_dir / "figures"
    destination.mkdir(parents=True, exist_ok=True)
    for name, table in (
        ("class_proportions", proportions), ("paired_transitions", transitions),
        ("metric_summary", metrics), ("cycle_summary", cycle_stats),
    ):
        table.to_csv(destination / f"{name}.csv", index=False)
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "pdf.fonttype": 42})
    parameter_figures(proportions, destination)
    dose_figures(proportions, metrics, destination)
    damping_figure(proportions, destination)
    cycle_figures(cycle_stats, destination)
    trace_figures(traces, destination)
    map_figures(proportions, destination)
    print(f"Figures and CSV summaries: {destination}")


if __name__ == "__main__":
    main()
