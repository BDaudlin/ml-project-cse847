import csv
import os
from collections import defaultdict
from statistics import median

RESULTS_FILE = os.path.join("results", "results.csv")
FIELDS = ["dataset", "model", "method", "impl", "alpha", "trial", "coverage", "size", "top1", "top5", "param"]

# Fixed series order and styles, so a series looks the same in every figure.
# Both SAPS implementations share a color (same method); TorchCP's is hatched/hollow to tell them apart.
SERIES = ["SAPS (ours)", "SAPS (TorchCP)", "APS", "RAPS", "RankOnly"]
STYLES = {
    "SAPS (ours)": {"color": "#2a78d6", "hatch": False},
    "SAPS (TorchCP)": {"color": "#2a78d6", "hatch": True},
    "APS": {"color": "#eb6834", "hatch": False},
    "RAPS": {"color": "#1baf7a", "hatch": False},
    "RankOnly": {"color": "#eda100", "hatch": False},
}
TEXT, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
VALUE_FONT = 6.5


def series_name(method, impl):
    """SAPS exists in both implementations, so its name says which; the other methods only come from one."""
    if method == "SAPS":
        return "SAPS (ours)" if impl == "ours" else "SAPS (TorchCP)"
    return method


def save_trial(row, path=RESULTS_FILE):
    """Append one trial (a dict with the keys in FIELDS) to the results CSV."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new_file = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in FIELDS})


def load_results(path=RESULTS_FILE):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("alpha", "coverage", "size", "top1", "top5"):
            r[k] = float(r[k]) if r[k] != "" else None
    return rows


def summarize(rows):
    """Median over trials (as the paper reports) for each dataset, model, method, impl and alpha.
    Rerunning appends rows again, so each trial is counted once, using its latest row."""
    latest = {(r["dataset"], r["model"], r["method"], r["impl"], r["alpha"], r["trial"]): r for r in rows}
    groups = defaultdict(list)
    for r in latest.values():
        groups[(r["dataset"], r["model"], r["method"], r["impl"], r["alpha"])].append(r)
    summary = []
    for (dataset, model, method, impl, alpha), trials in sorted(groups.items()):
        summary.append({
            "dataset": dataset, "model": model, "method": method, "impl": impl, "alpha": alpha,
            "series": series_name(method, impl),
            "trials": len(trials),
            "coverage": median(t["coverage"] for t in trials),
            "size": median(t["size"] for t in trials),
            "top1": median(t["top1"] for t in trials if t["top1"] is not None) if trials[0]["top1"] is not None else None,
        })
    return summary


def _models_and_series(summary):
    models = list(dict.fromkeys(s["model"] for s in summary))
    series = [name for name in SERIES if any(s["series"] == name for s in summary)]
    lookup = {(s["model"], s["series"]): s for s in summary}
    return models, series, lookup


def write_table(summary, path):
    """Markdown table: one row per model, coverage and set size for each series."""
    models, series, lookup = _models_and_series(summary)
    header = "| Model | " + " | ".join(f"{name} coverage | {name} size" for name in series) + " |"
    lines = [header, "|---|" + "---|---|" * len(series)]
    for model in models:
        values = []
        for name in series:
            s = lookup.get((model, name))
            values += [f"{s['coverage']:.3f}", f"{s['size']:.2f}"] if s else ["", ""]
        lines.append(f"| {model} | " + " | ".join(values) + " |")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _legend_above(ax, n):
    # Between the title and the plot, so it never covers data
    ax.legend(frameon=False, fontsize=9, ncols=n, loc="lower left", bbox_to_anchor=(0, 1), borderaxespad=0.2)


def plot_set_size(summary, title, path):
    """Grouped bars: median average set size per model, one bar per series."""
    import matplotlib.pyplot as plt
    models, series, lookup = _models_and_series(summary)
    width = 0.8 / len(series)
    fig, ax = plt.subplots(figsize=(max(6, 1.1 * len(models)), 4))
    for i, name in enumerate(series):
        style = STYLES[name]
        xs = [j + (i - (len(series) - 1) / 2) * width for j in range(len(models))]
        ys = [lookup[(model, name)]["size"] if (model, name) in lookup else 0 for model in models]
        if style["hatch"]:
            bars = ax.bar(xs, ys, width * 0.9, color=SURFACE, edgecolor=style["color"], hatch="////", linewidth=1, label=name)
        else:
            bars = ax.bar(xs, ys, width * 0.9, color=style["color"], label=name)
        # Vertical, since a bar is too narrow for the number; missing combinations stay unlabeled
        labels = [f"{y:.2f}" if (model, name) in lookup else "" for model, y in zip(models, ys)]
        ax.bar_label(bars, labels=labels, rotation=90, padding=2, fontsize=VALUE_FONT, color=TEXT)
    ax.margins(y=0.12)  # headroom for the tallest bar's label
    ax.set_xticks(range(len(models)), models, rotation=30, ha="right")
    ax.set_ylabel("Average set size (lower is better)", color=MUTED, fontsize=9)
    ax.set_title(title, color=TEXT, fontsize=11, loc="left", pad=24)
    _style(ax)
    _legend_above(ax, len(series))
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_coverage(summary, alpha, title, path):
    """Dots: median coverage per model and series, against the 1 - alpha target line."""
    import matplotlib.pyplot as plt
    models, series, lookup = _models_and_series(summary)
    offset = 0.6 / len(series)
    fig, ax = plt.subplots(figsize=(max(6, 1.1 * len(models)), 3.5))
    ax.axhline(1 - alpha, color=MUTED, linewidth=1, linestyle="--")
    # Right of the axes, so it stays clear of the value labels
    ax.text(1.005, 1 - alpha, f"target\n{1 - alpha:.2f}", color=MUTED, fontsize=8, va="center", ha="left",
            transform=ax.get_yaxis_transform())
    # Fixed window around the target, so tiny differences aren't stretched to fill the axis;
    # the top only moves when the highest dot would otherwise lose its label
    top = max(1 - alpha + 0.03, max(s["coverage"] for s in summary) + 0.016)
    ax.set_ylim(1 - alpha - 0.03, min(1.0, top))
    ax.set_xlim(-0.5, len(models) - 0.5)
    for i, name in enumerate(series):
        style = STYLES[name]
        xs = [j + (i - (len(series) - 1) / 2) * offset for j in range(len(models)) if (models[j], name) in lookup]
        ys = [lookup[(model, name)]["coverage"] for model in models if (model, name) in lookup]
        if style["hatch"]:  # hollow marker, matching the hatched bar
            ax.scatter(xs, ys, s=36, facecolors=SURFACE, edgecolors=style["color"], linewidths=1.5, label=name, zorder=3)
        else:
            ax.scatter(xs, ys, s=36, color=style["color"], edgecolors="white", linewidths=1, label=name, zorder=3)
        for x, y in zip(xs, ys):  # vertical, so neighboring dots' labels don't overlap
            ax.annotate(f"{y:.3f}", (x, y), xytext=(0, 5), textcoords="offset points", rotation=90, ha="center",
                        va="bottom", fontsize=VALUE_FONT, color=TEXT, zorder=4,
                        bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 0.5})
    ax.set_xticks(range(len(models)), models, rotation=30, ha="right")
    ax.set_ylabel("Coverage", color=MUTED, fontsize=9)
    ax.set_title(title, color=TEXT, fontsize=11, loc="left", pad=24)
    _style(ax)
    _legend_above(ax, len(series))
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
