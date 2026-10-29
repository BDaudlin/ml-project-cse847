import csv
import os
from collections import defaultdict
from statistics import median

RESULTS_FILE = os.path.join("results", "results.csv")
FIELDS = ["dataset", "model", "method", "impl", "alpha", "trial", "coverage", "size", "top1", "top5", "param"]

# Fixed method order and colors, so a method keeps its color in every figure
METHODS = ["SAPS", "APS", "RAPS", "RankOnly"]
COLORS = {"SAPS": "#2a78d6", "APS": "#eb6834", "RAPS": "#1baf7a", "RankOnly": "#eda100"}
TEXT, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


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
    """Median over trials (as the paper reports) for each dataset, model, method, impl and alpha."""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["dataset"], r["model"], r["method"], r["impl"], r["alpha"])].append(r)
    summary = []
    for (dataset, model, method, impl, alpha), trials in sorted(groups.items()):
        summary.append({
            "dataset": dataset, "model": model, "method": method, "impl": impl, "alpha": alpha,
            "trials": len(trials),
            "coverage": median(t["coverage"] for t in trials),
            "size": median(t["size"] for t in trials),
            "top1": median(t["top1"] for t in trials if t["top1"] is not None) if trials[0]["top1"] is not None else None,
        })
    return summary


def write_table(summary, path):
    """Markdown table: one row per model, coverage and set size for each method."""
    methods = [m for m in METHODS if any(s["method"] == m for s in summary)]
    by_model = defaultdict(dict)
    for s in summary:
        by_model[s["model"]][s["method"]] = s
    header = "| Model | " + " | ".join(f"{m} coverage | {m} size" for m in methods) + " |"
    lines = [header, "|---|" + "---|---|" * len(methods)]
    for model, cells in by_model.items():
        values = []
        for m in methods:
            s = cells.get(m)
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


def _models_and_methods(summary):
    models = list(dict.fromkeys(s["model"] for s in summary))
    methods = [m for m in METHODS if any(s["method"] == m for s in summary)]
    lookup = {(s["model"], s["method"]): s for s in summary}
    return models, methods, lookup


def plot_set_size(summary, title, path):
    """Grouped bars: median average set size per model, one bar per method."""
    import matplotlib.pyplot as plt
    models, methods, lookup = _models_and_methods(summary)
    width = 0.8 / len(methods)
    fig, ax = plt.subplots(figsize=(max(6, 1.1 * len(models)), 4))
    for i, m in enumerate(methods):
        xs = [j + (i - (len(methods) - 1) / 2) * width for j in range(len(models))]
        ys = [lookup[(model, m)]["size"] if (model, m) in lookup else 0 for model in models]
        ax.bar(xs, ys, width * 0.9, color=COLORS[m], label=m)
    ax.set_xticks(range(len(models)), models, rotation=30, ha="right")
    ax.set_ylabel("Average set size (lower is better)", color=MUTED, fontsize=9)
    ax.set_title(title, color=TEXT, fontsize=11, loc="left", pad=24)
    _style(ax)
    _legend_above(ax, len(methods))
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _legend_above(ax, n):
    # Between the title and the plot, so it never covers data
    ax.legend(frameon=False, fontsize=9, ncols=n, loc="lower left", bbox_to_anchor=(0, 1), borderaxespad=0.2)


def plot_coverage(summary, alpha, title, path):
    """Dots: median coverage per model and method, against the 1 - alpha target line."""
    import matplotlib.pyplot as plt
    models, methods, lookup = _models_and_methods(summary)
    offset = 0.6 / len(methods)
    fig, ax = plt.subplots(figsize=(max(6, 1.1 * len(models)), 3.5))
    ax.axhline(1 - alpha, color=MUTED, linewidth=1, linestyle="--")
    ax.text(-0.45, 1 - alpha, f"target {1 - alpha:.2f}", color=MUTED, fontsize=8, va="bottom", ha="left")
    # Fixed window around the target, so tiny differences aren't stretched to fill the axis
    ax.set_ylim(1 - alpha - 0.03, min(1.0, 1 - alpha + 0.03))
    ax.set_xlim(-0.5, len(models) - 0.5)
    for i, m in enumerate(methods):
        xs = [j + (i - (len(methods) - 1) / 2) * offset for j in range(len(models)) if (models[j], m) in lookup]
        ys = [lookup[(model, m)]["coverage"] for model in models if (model, m) in lookup]
        ax.scatter(xs, ys, s=36, color=COLORS[m], edgecolors="white", linewidths=1, label=m, zorder=3)
    ax.set_xticks(range(len(models)), models, rotation=30, ha="right")
    ax.set_ylabel("Coverage", color=MUTED, fontsize=9)
    ax.set_title(title, color=TEXT, fontsize=11, loc="left", pad=24)
    _style(ax)
    _legend_above(ax, len(methods))
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
