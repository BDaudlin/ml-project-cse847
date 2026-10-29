import math
import torch

# SAPS as defined in Huang et al. (2024), "Conformal Prediction for Deep Classifier via Label Ranking".
# Equation numbers refer to that paper.

# Grid for the ranking weight lambda (Section 4.1): {0.02, 0.05, 0.1, 0.15, ..., 0.6}
LAMBDA_GRID = [0.02] + [round(0.05 * i, 2) for i in range(1, 13)]


def label_ranks(probs):
    """o(y, pi(x)): position of each label when probabilities are sorted in descending order (1 = largest).
    The paper does not say how to break ties; we keep whatever order torch.sort returns."""
    order = probs.argsort(dim=1, descending=True)
    ranks = torch.empty_like(order)
    positions = torch.arange(1, probs.shape[1] + 1, device=probs.device).expand_as(order)
    ranks.scatter_(1, order, positions)
    return ranks


def saps_scores(probs, u, lam):
    """Equation 9, the SAPS score of every label for every instance.
    probs: (N, K) softmax probabilities pi(x). lam: lambda.
    u: (N,) one U[0, 1] draw per instance, shared by all its labels (Equation 6 and Theorem 2.1 use a single u per instance)."""
    ranks = label_ranks(probs)
    p_max = probs.max(dim=1, keepdim=True).values
    u = u.view(-1, 1)
    return torch.where(ranks == 1, u * p_max, p_max + (ranks - 2 + u) * lam)


def calibrate(cal_scores, alpha):
    """Equation 2: tau = inf{s : |{i : s_i <= s}| / n >= ceil((n + 1)(1 - alpha)) / n},
    i.e. the ceil((n + 1)(1 - alpha))-th smallest calibration score.
    cal_scores: (n,) the score of each calibration instance's true label."""
    n = cal_scores.shape[0]
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        # Equation 2: no score reaches the required fraction, so the set is empty and its infimum is +infinity
        # (every label goes in every prediction set)
        return math.inf
    return cal_scores.sort().values[k - 1].item()


def predict(scores, tau):
    """Equation 6: label y is in the set when S(x, y, u) <= tau. Returns an (N, K) boolean mask."""
    return scores <= tau


def coverage_rate(sets, labels):
    """Section 4.1: fraction of test instances whose true label is in the prediction set."""
    return sets.gather(1, labels.view(-1, 1)).float().mean().item()


def average_size(sets):
    """Section 4.1: average number of labels in the prediction set."""
    return sets.sum(dim=1).float().mean().item()


def run_saps(cal_probs, cal_labels, test_probs, test_labels, alpha, lam):
    """Calibrate on the calibration set with a fixed lambda, then evaluate on the test set."""
    # Independent u for every calibration and test instance (Theorem 2.1: (X_i, Y_i, U_i) and (X_n+1, Y_n+1, U_n+1))
    cal_u = torch.rand(cal_probs.shape[0])
    cal_scores = saps_scores(cal_probs, cal_u, lam).gather(1, cal_labels.view(-1, 1)).squeeze(1)
    tau = calibrate(cal_scores, alpha)

    test_u = torch.rand(test_probs.shape[0])
    sets = predict(saps_scores(test_probs, test_u, lam), tau)
    return coverage_rate(sets, test_labels), average_size(sets)


def tune_lambda(val_probs, val_labels, alpha, grid=LAMBDA_GRID):
    """Section 4.1, step 2: the lambda in the grid with the smallest average set size on the validation set.
    The paper leaves three things out; our decisions (see notes.txt):
    - tau is computed on the validation set and the size is measured on that same set, as in the RAPS paper
      (Angelopoulos et al., 2021, Appendix E) and both authors' code
    - fresh u every time we score (run_saps draws new u for calibrating and for measuring), as in both authors' code
    - ties go to the smallest lambda"""
    best_lam, best_size = None, math.inf
    for lam in grid:
        _, size = run_saps(val_probs, val_labels, val_probs, val_labels, alpha, lam)
        if size < best_size:
            best_lam, best_size = lam, size
    return best_lam
