# Turns results/results.csv into tables (results/<dataset>/) and figures (plots/<dataset>/),
# one set per implementation and target coverage
import argparse, os
from src.lib.results import RESULTS_FILE, load_results, summarize, write_table, plot_set_size, plot_coverage

DATASET_NAMES = {"imagenet": "ImageNet", "cifar10": "CIFAR-10", "cifar100": "CIFAR-100"}
# File-name part and title part for each implementation
IMPL_NAMES = {"ours": ("our_code", "our code"), "torchcp": ("torchcp", "TorchCP")}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Tables and plots from saved results',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--results', type=str, default=RESULTS_FILE, help='results CSV written by evaluation.py and main.py')
    args = parser.parse_args()

    summary = summarize(load_results(args.results))
    for dataset, impl, alpha in sorted({(s["dataset"], s["impl"], s["alpha"]) for s in summary}):
        part = [s for s in summary if (s["dataset"], s["impl"], s["alpha"]) == (dataset, impl, alpha)]
        impl_file, impl_title = IMPL_NAMES.get(impl, (impl, impl))
        target = round(100 * (1 - alpha))
        name = f"{impl_file}_target{target}"  # e.g. our_code_target90
        title = f"{DATASET_NAMES.get(dataset, dataset)}, {target}% target coverage ({impl_title})"

        table_dir, plot_dir = os.path.join("results", dataset), os.path.join("plots", dataset)
        os.makedirs(table_dir, exist_ok=True)
        os.makedirs(plot_dir, exist_ok=True)
        write_table(part, os.path.join(table_dir, f"{name}.md"))
        plot_set_size(part, f"Average prediction set size: {title}", os.path.join(plot_dir, f"{name}_set_size.png"))
        plot_coverage(part, alpha, f"Coverage: {title}", os.path.join(plot_dir, f"{name}_coverage.png"))
        print(f"Wrote {table_dir}/{name}.md, {plot_dir}/{name}_set_size.png, {plot_dir}/{name}_coverage.png")
