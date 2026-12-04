# Additional experiments beyond the paper's setup (project plan, item 3):
#   size:      how our SAPS and TorchCP's SAPS, APS and RAPS change as the calibration set gets smaller
#   imbalance: how they behave when some classes are rare in the calibration set, and whether good overall
#              coverage hides low coverage on the rare classes
# Each trial holds out one test set with the same number of images from every class and draws the calibration set
# from the remaining images (the pool). Every setting in a trial uses that same test set, so only the calibration
# set changes between settings. Temperature scaling, the 20:80 tuning split and the hyperparameter grids are the
# same as main.py and evaluation.py.
# Results go to results/nov_experiments_v2.csv, not results/results.csv, so visualize.py's tables and plots are
# unaffected. (results/nov_experiments.csv holds the earlier runs, which had no TorchCP SAPS and more columns.)
import argparse, csv, math, os
from collections import defaultdict
from statistics import median
import numpy as np
import torch
from tqdm import tqdm
from torchcp.classification.predictor import SplitPredictor
from torchcp.classification.score import SAPS, APS, RAPS
from torchcp.classification.utils.metrics import Metrics
from main import fix_randomness, skip_reason
from src.lib.post_process import OptimalTeamperatureScaling, fit_temperature, postHocLogits
from src.lib.utils import get_logits_dataset, accuracy
from src.lib.device import get_device
from src.lib.saps import LAMBDA_GRID, tune_lambda, saps_scores, calibrate, predict
from src.models.utils import MODEL_NAMES
from src.datasets.utils import SPLITS

metrics = Metrics()
# 'Our SAPS' is src/lib/saps.py; 'SAPS' is TorchCP's, which the paper's authors' code uses
METHODS = ['Our SAPS', 'SAPS', 'APS', 'RAPS']
# RAPS penalty grid from evaluation.py: {0.001, 0.01, 0.1, 0.15, ..., 0.5}
RAPS_GRID = [float(p) for p in np.round(np.insert(np.arange(0.1, 0.55, 0.05), 0, [0.001, 0.01]), 3)]
# Default calibration sizes for the size experiment, as fractions of the pool
SIZE_FRACTIONS = [0.02, 0.05, 0.1, 0.25, 0.5, 1.0]
# Share of classes in the "rare" and "common" groups (fewest / most calibration images)
GROUP_FRACTION = 0.1
# --thorough: every experiment, model, method and error rate, with more imbalance ratios than the default
THOROUGH = {
    "experiments": ['size', 'imbalance'],
    "models": MODEL_NAMES,
    "methods": METHODS,
    "alphas": [0.1, 0.05],
    "trials": 10,
    "rhos": [1, 5, 10, 50, 100],
}

# weighted_coverage, rare_coverage and common_coverage are only filled in for the imbalance experiment
FIELDS = ["experiment", "dataset", "model", "method", "alpha", "trial", "n_cal", "rho",
          "coverage", "size", "weighted_coverage", "rare_coverage", "common_coverage", "top1", "param"]
PER_CLASS_FIELDS = ["experiment", "dataset", "model", "method", "alpha", "trial", "n_cal", "rho",
                    "label", "n_cal_class", "n_test_class", "coverage", "size"]


def append_rows(rows, fields, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    new_file = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if new_file:
            writer.writeheader()
        writer.writerows(rows)


def stratified_split(labels, num_classes, n_test):
    """Test set: n_test // num_classes random images from every class. Returns the test indices and, for every
    class, its remaining images (the pool) in random order."""
    per_class = n_test // num_classes
    test_idx, pool_by_class = [], []
    for c in range(num_classes):
        idx = (labels == c).nonzero().view(-1)
        idx = idx[torch.randperm(len(idx))]
        test_idx.append(idx[:per_class])
        pool_by_class.append(idx[per_class:])
    return torch.cat(test_idx), pool_by_class


def longtail_counts(pool_counts, rho, rho_max, ranks):
    """Calibration images per class for imbalance ratio rho (most common class / rarest class).
    Class shares fall off exponentially with rank, as in long-tailed CIFAR: share = rho^(-rank / (K - 1)).
    The total is the same for every rho (the total that rho_max allows), so only the class mix changes, not the
    amount of calibration data. The most common class never needs more than the smallest pool, so every count fits."""
    K = len(ranks)
    m = pool_counts.min().float()

    def shares(r):
        return torch.tensor(float(r)) ** (-ranks.float() / max(K - 1, 1))

    total = int((m * shares(rho_max)).floor().sum())
    target = total * shares(rho) / shares(rho).sum()
    counts = target.floor().long()
    # Hand the images lost to rounding to the classes with the largest remainders
    leftover = total - int(counts.sum())
    counts[(target - counts).argsort(descending=True)[:leftover]] += 1
    return torch.minimum(counts, pool_counts)


def torchcp_sets(make_score, grid, tune, cal, test_logits, alpha):
    """TorchCP prediction sets, choosing the parameter with the smallest set size on the tuning split (as in
    evaluation.py). With no grid, make_score() is used as is."""
    param = None
    if grid:
        best_size = math.inf
        for p in grid:
            predictor = SplitPredictor(make_score(p))
            predictor.calculate_threshold(*tune, alpha)
            size = metrics('average_size')(predictor.predict_with_logits(tune[0]), tune[1])
            if size < best_size:
                param, best_size = p, size
        predictor = SplitPredictor(make_score(param))
    else:
        predictor = SplitPredictor(make_score())
    predictor.calculate_threshold(*cal, alpha)
    return predictor.predict_with_logits(test_logits).cpu().bool(), param


def run_methods(logits, labels, cal_idx, test_idx, alpha, methods, device, pc_parameter=0.2, bsz=128):
    """Prediction sets on the test set for every method, calibrated on cal_idx. Returns {method: (sets, param)}, top-1."""
    num_classes = logits.shape[1]
    pin = device.type == "cuda"
    cal_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(logits[cal_idx], labels[cal_idx]),
                                             batch_size=bsz, shuffle=False, pin_memory=pin)
    test_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(logits[test_idx], labels[test_idx]),
                                              batch_size=bsz, shuffle=False, pin_memory=pin)

    # Same as main.py and evaluation.py: temperature scaling on the whole calibration set, then the 20:80 split
    transformation = fit_temperature(OptimalTeamperatureScaling(1.3), cal_loader, device)
    cal_logits, cal_labels = postHocLogits(transformation, cal_loader, device, num_classes)
    test_logits, test_labels = postHocLogits(transformation, test_loader, device, num_classes)

    n_tune = int(cal_logits.size(0) * pc_parameter)
    indices = torch.randperm(cal_logits.size(0))
    tune = (cal_logits[indices[:n_tune]], cal_labels[indices[:n_tune]])
    rest = (cal_logits[indices[n_tune:]], cal_labels[indices[n_tune:]])

    out = {}
    for method in methods:
        if method == 'Our SAPS':
            # As in main.py's trial
            lam = tune_lambda(tune[0].softmax(dim=1), tune[1], alpha)
            cal_probs, test_probs = rest[0].softmax(dim=1), test_logits.softmax(dim=1)
            cal_scores = saps_scores(cal_probs, torch.rand(cal_probs.shape[0]), lam).gather(1, rest[1].view(-1, 1)).squeeze(1)
            tau = calibrate(cal_scores, alpha)
            out[method] = (predict(saps_scores(test_probs, torch.rand(test_probs.shape[0]), lam), tau), lam)
        elif method == 'SAPS':
            # TorchCP's SAPS, with the ranking weight tuned over the same grid as ours (as in evaluation.py)
            out[method] = torchcp_sets(lambda w: SAPS(weight=w), LAMBDA_GRID, tune, rest, test_logits, alpha)
        elif method == 'APS':
            # evaluation.py gives APS no tuning split, so it calibrates on the whole calibration set
            out[method] = torchcp_sets(APS, None, None, (cal_logits, cal_labels), test_logits, alpha)
        elif method == 'RAPS':
            out[method] = torchcp_sets(lambda p: RAPS(penalty=p), RAPS_GRID, tune, rest, test_logits, alpha)
    top1, = accuracy(test_logits, test_labels, topk=(1,))
    return out, top1.item() / 100


def set_metrics(sets, test_labels, cal_counts, imbalance):
    """Overall and per-class coverage and size. Returns the trial's summary and its per-class tensors.
    The weighted, rare and common coverages are only reported for the imbalance experiment: with a balanced
    calibration set they just repeat the overall coverage."""
    K = sets.shape[1]
    covered = sets[torch.arange(len(test_labels)), test_labels].float()
    sizes = sets.sum(dim=1).float()
    n_test_c = torch.bincount(test_labels, minlength=K)
    present = n_test_c > 0
    cov_c = torch.bincount(test_labels, weights=covered, minlength=K) / n_test_c.clamp(min=1)
    size_c = torch.bincount(test_labels, weights=sizes, minlength=K) / n_test_c.clamp(min=1)

    # Coverage on a test set with the calibration set's class mix: each class weighted by its share of the
    # calibration set. This is the coverage the conformal guarantee is about; the test set itself is balanced.
    w = cal_counts.float() * present
    w = w / w.sum()

    # Rare / common: the classes with the fewest / most calibration images (ties broken at random)
    order = (cal_counts.float() + 0.5 * torch.rand(K)).argsort()
    order = order[present[order]]
    k = max(1, round(GROUP_FRACTION * len(order)))
    rare, common = order[:k], order[-k:]

    summary = {"coverage": covered.mean().item(), "size": sizes.mean().item()}
    if imbalance:
        summary["weighted_coverage"] = (w * cov_c).sum().item()
        summary["rare_coverage"] = cov_c[rare].mean().item()
        summary["common_coverage"] = cov_c[common].mean().item()
    return summary, n_test_c, cov_c, size_c


def settings_for_trial(experiments, pool_by_class, sizes, rhos):
    """Every (experiment, n_cal, rho, calibration indices) to run in this trial."""
    num_classes = len(pool_by_class)
    out = []
    if 'size' in experiments:
        # Smaller calibration sets are subsets of larger ones, from one shuffle of the pool
        pool = torch.cat(pool_by_class)
        pool = pool[torch.randperm(len(pool))]
        for n in sizes:
            out.append(('size', n, '', pool[:n]))
    if 'imbalance' in experiments:
        pool_counts = torch.tensor([len(p) for p in pool_by_class])
        # Which classes become rare is drawn once per trial and kept for every rho
        ranks = torch.randperm(num_classes)
        for rho in rhos:
            counts = longtail_counts(pool_counts, rho, max(rhos), ranks)
            cal_idx = torch.cat([pool_by_class[c][:counts[c]] for c in range(num_classes)])
            out.append(('imbalance', len(cal_idx), rho, cal_idx))
    return out


def print_summary(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["experiment"], r["model"], r["alpha"], r["n_cal"], r["rho"], r["method"])].append(r)
    print(f'\n{"experiment":<10} {"model":<12} {"alpha":>5} {"n_cal":>6} {"rho":>4} {"method":<8} '
          f'{"cov":>6} {"size":>7} {"w_cov":>6} {"rare":>6} {"common":>6}')
    for (exp, model, alpha, n_cal, rho, method), g in groups.items():
        # Blank where a column isn't reported (the size experiment has no w_cov, rare or common)
        med = {k: f'{median(r[k] for r in g):.3f}' if k in g[0] else '' for k in
               ("coverage", "weighted_coverage", "rare_coverage", "common_coverage")}
        size = median(r["size"] for r in g)
        print(f'{exp:<10} {model:<12} {alpha:>5} {n_cal:>6} {str(rho):>4} {method:<8} '
              f'{med["coverage"]:>6} {size:>7.2f} {med["weighted_coverage"]:>6} {med["rare_coverage"]:>6} '
              f'{med["common_coverage"]:>6}')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Calibration-set size and class-imbalance experiments',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--experiments', type=str, nargs='+', default=['size', 'imbalance'], choices=['size', 'imbalance'])
    parser.add_argument('--dataset', type=str, default='imagenet', help='dataset')
    parser.add_argument('--models', type=str, nargs='+', default=MODEL_NAMES, choices=MODEL_NAMES, help='models to run')
    parser.add_argument('--methods', type=str, nargs='+', default=METHODS, choices=METHODS,
                        help="'Our SAPS' is our implementation; SAPS, APS and RAPS come from TorchCP")
    parser.add_argument('--alphas', type=float, nargs='+', default=[0.1, 0.05], help='error rates')
    parser.add_argument('--trials', type=int, default=10, help='number of trials')
    parser.add_argument('--n_test', type=int, default=None,
                        help="test images, split evenly across classes (default: the paper's test size, or half the images)")
    parser.add_argument('--sizes', type=int, nargs='+', default=None,
                        help=f'calibration sizes for the size experiment (default: {SIZE_FRACTIONS} of the pool)')
    parser.add_argument('--rhos', type=float, nargs='+', default=[1, 10, 100],
                        help='imbalance ratios (most common / rarest class) for the imbalance experiment; 1 is balanced')
    parser.add_argument('--per_class', action='store_true', help='also save every class\'s coverage and size (large)')
    parser.add_argument('--out', type=str, default=os.path.join('results', 'nov_experiments_v2.csv'), help='results CSV')
    parser.add_argument('--thorough', action='store_true',
                        help=f'run everything in one go, overriding the options it covers: {THOROUGH}')
    args = parser.parse_args()
    if args.thorough:
        for name, value in THOROUGH.items():
            setattr(args, name, value)
        print(f'Thorough run on {args.dataset}: ' + ', '.join(f'{k}={v}' for k, v in THOROUGH.items()))

    device = get_device()
    per_class_out = os.path.splitext(args.out)[0] + '_per_class.csv'
    all_rows = []
    for model in args.models:
        reason = skip_reason(model, args.dataset)
        if reason:
            print(f'Skipping {model}: {reason}')
            continue
        dataset = get_logits_dataset(model, args.dataset)
        logits, labels = dataset.tensors[0], dataset.tensors[1].long()
        num_classes = logits.shape[1]
        n_test = args.n_test or SPLITS.get(args.dataset, (None, len(dataset) - len(dataset) // 2))[1]

        for alpha in args.alphas:
            for i in tqdm(range(args.trials), desc=f'{model} | alpha {alpha}'):
                # Same seed for a trial at every alpha, so each alpha sees the same test and calibration sets
                fix_randomness(i)
                test_idx, pool_by_class = stratified_split(labels, num_classes, n_test)
                pool_size = sum(len(p) for p in pool_by_class)
                sizes = args.sizes or [max(1, round(f * pool_size)) for f in SIZE_FRACTIONS]
                if max(sizes) > pool_size:
                    parser.error(f'--sizes cannot exceed the {pool_size} images left after the test set')
                test_labels = labels[test_idx]

                rows, per_class_rows = [], []
                for exp, n_cal, rho, cal_idx in settings_for_trial(args.experiments, pool_by_class, sizes, args.rhos):
                    if int(n_cal * 0.2) == 0:
                        # The 20:80 split would leave no images to tune SAPS's lambda and RAPS's penalty on
                        if i == 0:
                            print(f'\nSkipping {exp} with {n_cal} calibration images: too few for a tuning split')
                        continue
                    if i == 0 and n_cal * 0.8 < 1 / alpha:
                        print(f'\nWarning: {n_cal} calibration images is too few for alpha {alpha}; '
                              f'prediction sets will contain every label')
                    cal_counts = torch.bincount(labels[cal_idx], minlength=num_classes)
                    results, top1 = run_methods(logits, labels, cal_idx, test_idx, alpha, args.methods, device)
                    for method, (sets, param) in results.items():
                        summary, n_test_c, cov_c, size_c = set_metrics(sets, test_labels, cal_counts, exp == 'imbalance')
                        base = {"experiment": exp, "dataset": args.dataset, "model": model, "method": method,
                                "alpha": alpha, "trial": i, "n_cal": n_cal, "rho": rho}
                        rows.append({**base, **summary, "top1": top1, "param": param})
                        if args.per_class:
                            per_class_rows += [{**base, "label": c, "n_cal_class": int(cal_counts[c]),
                                                "n_test_class": int(n_test_c[c]), "coverage": cov_c[c].item(),
                                                "size": size_c[c].item()} for c in range(num_classes)]
                # Saved after every trial, so an interrupted run keeps what it finished
                append_rows(rows, FIELDS, args.out)
                if per_class_rows:
                    append_rows(per_class_rows, PER_CLASS_FIELDS, per_class_out)
                all_rows += rows

    if all_rows:
        print_summary(all_rows)
        print(f'\nSaved to {args.out}' + (f' and {per_class_out}' if args.per_class else ''))
