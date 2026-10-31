# Runs our SAPS (src/lib/saps.py) and evaluation.py's TorchCP predictors (SAPS, APS, RAPS) on every model and
# error rate, saves each trial, then writes tables and plots. Data loading, splits and temperature scaling are the
# same steps evaluation.py uses, so trial i gets the same calibration/test split in both.
# Models whose logits would need fine-tuning first are skipped: fine-tuning is done separately on a GPU.
import argparse, glob, os, random, subprocess, sys
import numpy as np
import torch
from tqdm import tqdm
from evaluation import experiment
from src.lib.post_process import OptimalTeamperatureScaling, fit_temperature, postHocLogits
from src.lib.utils import get_logits_dataset, split2, accuracy
from src.lib.results import save_trial
from src.lib.device import get_device
from src.lib.saps import tune_lambda, run_saps
from src.models.utils import MODEL_NAMES, CIFAR100_MODELS
from src.datasets.utils import SPLITS

TORCHCP_PREDICTORS = ['SAPS', 'APS', 'RAPS']


def skip_reason(model, dataset_name):
    """Why this model can't run without training first, or None if it can (same branches as build_common_model)."""
    folder = os.path.join(os.getcwd(), "models", dataset_name)
    if os.path.exists(os.path.join(folder, f'{model}.pkl')):
        return None  # cached logits are loaded directly
    if dataset_name == 'imagenet' or model == 'CLIP':
        return None  # pretrained or zero-shot
    if dataset_name == 'cifar100' and model in CIFAR100_MODELS:
        net = CIFAR100_MODELS[model][2]
        if glob.glob(os.path.join(folder, f'{net}-*-best.pth')) or glob.glob(os.path.join(folder, f'{net}-*-regular.pth')):
            return None  # loaded from pytorch-cifar100 weights
        return f'no logits or pytorch-cifar100 weights ({net}-<epoch>-<best|regular>.pth) in models/{dataset_name}/'
    if os.path.exists(os.path.join(folder, f'{model}_finetuned.pt')):
        return None
    return f'no logits or fine-tuned weights in models/{dataset_name}/ (needs fine-tuning first)'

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
    parser = argparse.ArgumentParser(description='Runs our SAPS and the TorchCP predictors on every model and error rate',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--dataset', type=str, default='imagenet', help='dataset')
    parser.add_argument('--models', type=str, nargs='+', default=MODEL_NAMES, choices=MODEL_NAMES, help='models to run')
    parser.add_argument('--alphas', type=float, nargs='+', default=[0.1, 0.05], help='error rates (paper uses 0.1 and 0.05)')
    parser.add_argument('--trials', type=int, default=10, help='number of trials (paper uses 10)')
    parser.add_argument('--torchcp', type=str, nargs='*', default=TORCHCP_PREDICTORS, choices=TORCHCP_PREDICTORS,
                        help='TorchCP predictors to run from evaluation.py (pass --torchcp with nothing to skip them)')
    parser.add_argument('--no_ours', action='store_true', help='skip our SAPS')
    parser.add_argument('--no_plots', action='store_true', help='skip writing tables and plots at the end')
    args = parser.parse_args()

    device = get_device()
    for model in args.models:
        reason = skip_reason(model, args.dataset)
        if reason:
            print(f'Skipping {model}: {reason}')
            continue
        dataset = get_logits_dataset(model, args.dataset)
        n_conf, n_val = SPLITS.get(args.dataset, (len(dataset) // 2, len(dataset) - len(dataset) // 2))
        for alpha in args.alphas:
            if not args.no_ours:
                for i in tqdm(range(args.trials), desc=f'{model} | alpha {alpha} | our SAPS'):
                    fix_randomness(i)
                    cvg, size, top1, top5, lam = trial(dataset, n_conf, n_val, alpha, device)
                    save_trial({"dataset": args.dataset, "model": model, "method": "SAPS", "impl": "ours",
                                "alpha": alpha, "trial": i, "coverage": cvg, "size": size,
                                "top1": top1, "top5": top5, "param": lam})
            # evaluation.py's experiment saves its own trials (impl=torchcp)
            for predictor in args.torchcp:
                print(f'{model} | alpha {alpha} | TorchCP {predictor}')
                experiment(model, alpha, predictor, args.dataset, "TS", args.trials).run(n_conf, n_val, 0.2, 128)

    if not args.no_plots:
        subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "visualize.py")], check=True)
