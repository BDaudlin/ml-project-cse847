import numpy as np
import torch
import torch.nn as nn


def postHocLogits(transforamtion, logits_loader, device, num_classes, mask=None):
    transforamtion.eval()
    transforamtion.to(device)

    if isinstance(mask, np.ndarray):
        num_classes = len(mask)
    elif mask == None:
        mask = np.arange(num_classes)
    else:
        raise NotImplementedError
    logits = torch.zeros((len(logits_loader.dataset), num_classes))  # 1000 classes in Imagenet.
    labels = torch.zeros((len(logits_loader.dataset),))
    i = 0
    with torch.no_grad():
        for batch_logits, targets in logits_loader:
            batch_logits = transforamtion(batch_logits.to(device))
            logits[i:(i + batch_logits.shape[0]), :] = batch_logits
            labels[i:(i + batch_logits.shape[0])] = targets.cpu()
            i = i + batch_logits.shape[0]
    return logits, labels.long()


class PostHoc(nn.Module):
    def forward(self, batch_logits):
        return batch_logits


class OptimalTeamperatureScaling(PostHoc):
    """optimal teamperature"""

    def __init__(self, temperature=1) -> None:
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1) * temperature)

    def forward(self, batch_logits):
        return batch_logits / self.temperature

def fit_temperature(transformation, calib_loader, device):
    """Tune the temperature to minimize NLL on the calibration set."""
    import torch.optim as optim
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
