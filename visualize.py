# Turns results/results.csv into tables (results/<dataset>/) and figures (plots/<dataset>/) for each target coverage:
# one set with every method together (all_methods_*), and one set per implementation (our_code_*, torchcp_*)
import argparse, os
from src.lib.results import RESULTS_FILE, load_results, summarize, write_table, plot_set_size, plot_coverage

DATASET_NAMES = {"imagenet": "ImageNet", "cifar10": "CIFAR-10", "cifar100": "CIFAR-100"}
# File-name part and title part for each implementation
IMPL_NAMES = {"ours": ("our_code", "our code"), "torchcp": ("torchcp", "TorchCP")}


def write_outputs(part, dataset, alpha, file_part, title_part):
    target = round(100 * (1 - alpha))
    name = f"{file_part}_target{target}"  # e.g. all_methods_target90
    title = f"{DATASET_NAMES.get(dataset, dataset)}, {target}% target ({title_part})"
    table_dir, plot_dir = os.path.join("results", dataset), os.path.join("plots", dataset)
    os.makedirs(table_dir, exist_ok=True)
    os.makedirs(plot_dir, exist_ok=True)
    write_table(part, os.path.join(table_dir, f"{name}.md"))
    plot_set_size(part, f"Set size: {title}", os.path.join(plot_dir, f"{name}_set_size.png"))
    plot_coverage(part, alpha, f"Coverage: {title}", os.path.join(plot_dir, f"{name}_coverage.png"))
    print(f"Wrote {table_dir}/{name}.md, {plot_dir}/{name}_set_size.png, {plot_dir}/{name}_coverage.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Tables and plots from saved results',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--results', type=str, default=RESULTS_FILE, help='results CSV written by evaluation.py and main.py')
    args = parser.parse_args()

    summary = summarize(load_results(args.results))
    for dataset, alpha in sorted({(s["dataset"], s["alpha"]) for s in summary}):
        part = [s for s in summary if (s["dataset"], s["alpha"]) == (dataset, alpha)]
        write_outputs(part, dataset, alpha, "all_methods", "all methods")
        for impl in sorted({s["impl"] for s in part}):
            file_part, title_part = IMPL_NAMES.get(impl, (impl, impl))
            write_outputs([s for s in part if s["impl"] == impl], dataset, alpha, file_part, title_part)
