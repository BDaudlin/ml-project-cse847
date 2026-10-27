# Libraries and Modules
import argparse, random, torch
import numpy as np
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.optim as optim
from torchcp.classification.predictor import SplitPredictor
from torchcp.classification.score import SAPS, APS, RAPS
from torchcp.classification.utils.metrics import Metrics
from tqdm import tqdm
from source.lib.post_process import *
from source.lib.utils import *
from source.models.utils import MODEL_NAMES
from source.datasets.utils import SPLITS

# Define metrics function
metrics = Metrics()

# --- Experiment Class ---
class experiment:
    def __init__(self, model_name, alpha, predictor, dataset_name, post_hoc, num_trials, n_images=None, penalty=None) -> None:
        # Assign parameters
        self.model_name = model_name
        self.alpha = alpha
        self.predictor = predictor
        self.penalty = penalty
        self.dataset_name = dataset_name
        self.post_hoc = post_hoc

        ### Data Loading
        self.dataset = get_logits_dataset(self.model_name, self.dataset_name, n_images)
        self.num_classes = self.dataset.tensors[0].shape[1]
        self.num_trials = num_trials
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    def run(self, n_data_conf, n_data_val, pc_parameter, bsz):
        top1s = np.zeros((self.num_trials,))
        top5s = np.zeros((self.num_trials,))
        coverages = np.zeros((self.num_trials,))
        sizes = np.zeros((self.num_trials,))

        for i in tqdm(range(self.num_trials)):
            self.seed = i
            self._fix_randomness(self.seed)
            top1_avg, top5_avg, cvg_avg, sz_avg = self.trial(n_data_conf, n_data_val, pc_parameter, bsz)
            top1s[i] = top1_avg
            top5s[i] = top5_avg
            coverages[i] = cvg_avg
            sizes[i] = sz_avg
            print(
                f'\n\tTop1: {np.median(top1s[0:i + 1]):.3f}, Top5: {np.median(top5s[0:i + 1]):.3f}, '
                f'Coverage: {np.median(coverages[0:i + 1]):.3f}, Size: {np.median(sizes[0:i + 1]):.3f}\033[F',
                end='')
        print('')

    def trial(self, n_data_conf, n_data_val, pc_parameter, bsz):
        alpha = self.alpha
        cal_dataset, val_dataset = split2(self.dataset, n_data_conf, n_data_val)

        if self.post_hoc == "TS":
            transformation = OptimalTeamperatureScaling(1.3)
        else:
            raise NotImplementedError

        pin = self.device.type == "cuda"
        cal_loader = torch.utils.data.DataLoader(cal_dataset, batch_size=bsz, shuffle=False, pin_memory=pin)
        val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=bsz, shuffle=False, pin_memory=pin)

        transformation = self.get_optimal_parameters(transformation, cal_loader)
        cal_logits, cal_labels = postHocLogits(transformation, cal_loader, self.device, self.num_classes)
        val_logits, val_labels = postHocLogits(transformation, val_loader, self.device, self.num_classes)

        if self.predictor == "SAPS" or (self.predictor == "RAPS" and self.penalty is None):
            # Hyperparameters are chosen on a held-out tuning split (paper: 20:80)
            pc_indices = int(cal_logits.size(0) * pc_parameter)
            indices = torch.randperm(cal_logits.size(0))
            tuning_logits = cal_logits[indices[:pc_indices]]
            tuning_labels = cal_labels[indices[:pc_indices]]
            cal_logits = cal_logits[indices[pc_indices:]]
            cal_labels = cal_labels[indices[pc_indices:]]

        if self.predictor == "SAPS":
            # Choose the best ranking weight on a held-out tuning split
            ranking_weight_star = 0
            best_set_size = self.num_classes
            for w in np.insert(np.arange(0.05, 0.65, 0.05), 0, 0.02):
                # keyword arg: in torchcp 1.x the first positional arg is score_type, not weight
                predictor = SplitPredictor(SAPS(weight=float(w)))
                predictor.calculate_threshold(tuning_logits, tuning_labels, alpha)
                prediction_sets = predictor.predict_with_logits(tuning_logits)
                size = metrics('average_size')(prediction_sets, tuning_labels)
                if size < best_set_size:
                    ranking_weight_star = float(w)
                    best_set_size = size
            predictor = SplitPredictor(SAPS(weight=ranking_weight_star))
        elif self.predictor == "APS":
            predictor = SplitPredictor(APS())
        elif self.predictor == "RAPS" and self.penalty is not None:
            predictor = SplitPredictor(RAPS(penalty=self.penalty))
        elif self.predictor == "RAPS":
            # Choose the best penalty on the tuning split, over the paper's grid {0.001, 0.01, 0.1, 0.15, ..., 0.5}
            penalty_star = 0
            best_set_size = self.num_classes
            for p in np.round(np.insert(np.arange(0.1, 0.55, 0.05), 0, [0.001, 0.01]), 3):
                predictor = SplitPredictor(RAPS(penalty=float(p)))
                predictor.calculate_threshold(tuning_logits, tuning_labels, alpha)
                prediction_sets = predictor.predict_with_logits(tuning_logits)
                size = metrics('average_size')(prediction_sets, tuning_labels)
                if size < best_set_size:
                    penalty_star = float(p)
                    best_set_size = size
            predictor = SplitPredictor(RAPS(penalty=penalty_star))
        else:
            raise NotImplementedError

        predictor.calculate_threshold(cal_logits, cal_labels, alpha)
        prediction_sets = predictor.predict_with_logits(val_logits)
        cvg = metrics('coverage_rate')(prediction_sets, val_labels)
        size = metrics('average_size')(prediction_sets, val_labels)
        prec1, prec5 = accuracy(val_logits, val_labels, topk=(1, min(5, self.num_classes)))

        return prec1, prec5, cvg, size

    def get_optimal_parameters(self, transformation, calib_loader):
        """Tune the temperature to minimize NLL on the calibration set."""
        device = self.device
        transformation.to(device)
        max_iters = 10
        lr = 0.01
        epsilon = 0.01
        nll_criterion = nn.CrossEntropyLoss().to(device)

        T = transformation.temperature
        optimizer = optim.SGD([transformation.temperature], lr=lr)
        for _ in range(max_iters):
            T_old = T.item()
            for x, targets in calib_loader:
                optimizer.zero_grad()
                x = x.to(device)
                out = x / transformation.temperature
                loss = nll_criterion(out, targets.long().to(device))
                loss.backward()
                optimizer.step()
            T = transformation.temperature
            if abs(T_old - T.item()) < epsilon:
                break

        return transformation

    def _fix_randomness(self, seed=0):
        np.random.seed(seed=seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        random.seed(seed)





# --- Main Function ---
if __name__ == "__main__":
    # Read in arguments
    parser = argparse.ArgumentParser(description='Evaluates conformal predictors',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--dataset', type=str, default='imagenet', help='dataset')
    parser.add_argument('--model', type=str, default='ResNeXt101', choices=MODEL_NAMES, help='model')
    parser.add_argument('--predictor', type=str, default='SAPS', choices=['SAPS', 'APS', 'RAPS'], help='the predictor of CP.')
    parser.add_argument('--penalty', type=float, default=None, help="RAPS penalty (default: tuned on the tuning split, as in the paper)")
    parser.add_argument('--alpha', type=float, default=0.1, help='the error rate (paper uses 0.1 and 0.05)')
    parser.add_argument('--trials', type=int, default=10, help='number of trials')
    parser.add_argument('--post_hoc', type=str, default="TS", help='the confidence calibration method.')
    parser.add_argument('--n_conf', type=int, default=None, help="size of the calibration set (default: paper's split, or half the images)")
    parser.add_argument('--n_val', type=int, default=None, help="size of the testing set (default: paper's split, or the other half)")
    parser.add_argument('--n_images', type=int, default=None, help='number of images to compute logits for (default: all)')
    args = parser.parse_args()

    # Fixed Settings
    pc_parameter = 0.2
    bsz = 128
    cudnn.benchmark = True

    # Print current settings
    print(f'Model: {args.model} | Desired coverage: {1 - args.alpha} | '
          f'Predictor: {args.predictor} | Calibration: {args.post_hoc}')

    # Run experiment
    this_experiment = experiment(args.model, args.alpha, args.predictor, args.dataset, args.post_hoc, args.trials, args.n_images, args.penalty)

    # Get size of calibration and testing sets
    n_available = len(this_experiment.dataset)
    if args.dataset in SPLITS and args.n_images is None:
        n_data_conf, n_data_val = SPLITS[args.dataset]
    else:
        n_data_conf, n_data_val = n_available // 2, n_available - n_available // 2
    n_data_conf = args.n_conf if args.n_conf is not None else n_data_conf
    n_data_val = args.n_val if args.n_val is not None else n_data_val
    if n_data_conf + n_data_val > n_available:
        parser.error(f'--n_conf + --n_val ({n_data_conf + n_data_val}) cannot exceed the {n_available} available images')
    print(f'Calibration images: {n_data_conf} | Test images: {n_data_val}')

    this_experiment.run(n_data_conf, n_data_val, pc_parameter, bsz)