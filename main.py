# Runs our SAPS (src/lib/saps.py) on every model and error rate, saves each trial, then writes tables and plots.
# Data loading, splits and temperature scaling are the same steps evaluation.py uses, so trial i gets the same
# calibration/test split here as there.
import argparse, os, random, subprocess, sys
import numpy as np
import torch
from tqdm import tqdm
from src.lib.post_process import OptimalTeamperatureScaling, fit_temperature, postHocLogits
from src.lib.utils import get_logits_dataset, split2, accuracy
from src.lib.results import save_trial
from src.lib.device import get_device
from src.lib.saps import tune_lambda, run_saps
from src.models.utils import MODEL_NAMES
from src.datasets.utils import SPLITS


def fix_randomness(seed):
    np.random.seed(seed=seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    random.seed(seed)


def trial(dataset, n_conf, n_val, alpha, device, pc_parameter=0.2, bsz=128):
    num_classes = dataset.tensors[0].shape[1]
    cal_dataset, val_dataset = split2(dataset, n_conf, n_val)
    pin = device.type == "cuda"
    cal_loader = torch.utils.data.DataLoader(cal_dataset, batch_size=bsz, shuffle=False, pin_memory=pin)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=bsz, shuffle=False, pin_memory=pin)

    # Temperature scaling on the calibration set (Section 4.1)
    transformation = fit_temperature(OptimalTeamperatureScaling(1.3), cal_loader, device)
    cal_logits, cal_labels = postHocLogits(transformation, cal_loader, device, num_classes)
    test_logits, test_labels = postHocLogits(transformation, val_loader, device, num_classes)

    # Section 4.1, step 1: split the calibration set into validation and calibration sets (20:80)
    n_tune = int(cal_logits.size(0) * pc_parameter)
    indices = torch.randperm(cal_logits.size(0))
    tune_logits, tune_labels = cal_logits[indices[:n_tune]], cal_labels[indices[:n_tune]]
    cal_logits, cal_labels = cal_logits[indices[n_tune:]], cal_labels[indices[n_tune:]]

    # Step 2: tune lambda on the validation set. Step 3: calibrate on the rest, evaluate on the test set
    lam = tune_lambda(tune_logits.softmax(dim=1), tune_labels, alpha)
    cvg, size = run_saps(cal_logits.softmax(dim=1), cal_labels, test_logits.softmax(dim=1), test_labels, alpha, lam)
    top1, top5 = accuracy(test_logits, test_labels, topk=(1, min(5, num_classes)))
    return cvg, size, top1.item() / 100, top5.item() / 100, lam


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Runs our SAPS on every model and error rate',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--dataset', type=str, default='imagenet', help='dataset')
    parser.add_argument('--models', type=str, nargs='+', default=MODEL_NAMES, choices=MODEL_NAMES, help='models to run')
    parser.add_argument('--alphas', type=float, nargs='+', default=[0.1, 0.05], help='error rates (paper uses 0.1 and 0.05)')
    parser.add_argument('--trials', type=int, default=10, help='number of trials (paper uses 10)')
    parser.add_argument('--no_plots', action='store_true', help='skip writing tables and plots at the end')
    args = parser.parse_args()

    device = get_device()
    for model in args.models:
        dataset = get_logits_dataset(model, args.dataset)
        n_conf, n_val = SPLITS.get(args.dataset, (len(dataset) // 2, len(dataset) - len(dataset) // 2))
        for alpha in args.alphas:
            for i in tqdm(range(args.trials), desc=f'{model} | alpha {alpha}'):
                fix_randomness(i)
                cvg, size, top1, top5, lam = trial(dataset, n_conf, n_val, alpha, device)
                save_trial({"dataset": args.dataset, "model": model, "method": "SAPS", "impl": "ours",
                            "alpha": alpha, "trial": i, "coverage": cvg, "size": size,
                            "top1": top1, "top5": top5, "param": lam})

    if not args.no_plots:
        subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "visualize.py")], check=True)
