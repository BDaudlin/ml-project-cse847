import numpy as np
import os
import pickle
import time
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import torchvision.transforms as trn
from tqdm import tqdm


def sort_sum(scores):
    I = scores.argsort(axis=1)[:, ::-1]
    ordered = np.sort(scores, axis=1)[:, ::-1]
    cumsum = np.cumsum(ordered, axis=1)
    return I, ordered, cumsum


class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self, name, fmt=':f'):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)


def validate(val_loader, model, print_bool):
    with torch.no_grad():
        batch_time = AverageMeter('batch_time')
        top1 = AverageMeter('top1')
        top5 = AverageMeter('top5')
        coverage = AverageMeter('RAPS coverage')
        size = AverageMeter('RAPS size')
        # switch to evaluate mode
        model.eval()
        end = time.time()
        N = 0
        for i, (x, target) in enumerate(val_loader):
            target = target.cuda()
            # compute output
            output, S = model(x.cuda())
            if output.shape[1] < 5:
                large_k = 1
            else:
                large_k = 5
            # measure accuracy and record loss
            prec1, prec5 = accuracy(output, target, topk=(1, large_k))
            cvg, sz = coverage_size(S, target)

            # Update meters
            top1.update(prec1.item() / 100.0, n=x.shape[0])
            top5.update(prec5.item() / 100.0, n=x.shape[0])
            coverage.update(cvg, n=x.shape[0])
            size.update(sz, n=x.shape[0])

            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()
            N = N + x.shape[0]
            if print_bool:
                print(
                    f'\rN: {N} | Time: {batch_time.val:.3f} ({batch_time.avg:.3f}) | Cvg@1: {top1.val:.3f} ({top1.avg:.3f}) | Cvg@5: {top5.val:.3f} ({top5.avg:.3f}) | Cvg@RAPS: {coverage.val:.3f} ({coverage.avg:.3f}) | Size@RAPS: {size.val:.3f} ({size.avg:.3f})',
                    end='')
    if print_bool:
        print('')  # Endline

    return top1.avg, top5.avg, coverage.avg, size.avg


def coverage_size(S, targets):
    covered = 0
    size = 0
    for i in range(targets.shape[0]):
        if (targets[i].item() in S[i]):
            covered += 1
        size = size + S[i].shape[0]
    return float(covered) / targets.shape[0], size / targets.shape[0]


def accuracy(output, target, topk=(1,)):
    """Computes the precision@k for the specified values of k"""
    maxk = max(topk)
    batch_size = target.size(0)

    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))

    res = []
    for k in topk:
        correct_k = correct[:k].float().sum()
        res.append(correct_k.mul_(100.0 / batch_size))
    return res


def split2(dataset, n1, n2):
    data1, temp = torch.utils.data.random_split(dataset, [n1, dataset.tensors[0].shape[0] - n1])
    data2, _ = torch.utils.data.random_split(temp, [n2, dataset.tensors[0].shape[0] - n1 - n2])
    return data1, data2


# Computes logits and targets from a model and loader
def get_logits_targets(model, loader):
    print(f'Computing logits for model (only happens once).')

    logits_list = []
    labels_list = []
    device = next(model.parameters()).device
    with torch.no_grad():
        for examples in tqdm(loader):
            tmp_x, tmp_label = examples[0], examples[1]
            tmp_logits = model(tmp_x.to(device)).detach().cpu()
            logits_list.append(tmp_logits)
            labels_list.append(tmp_label)

        logits = torch.cat(logits_list)
        labels = torch.cat(labels_list)
    # Construct the dataset
    dataset_logits = torch.utils.data.TensorDataset(logits, labels.long())

    return dataset_logits


from source.models.utils import build_common_model, get_model_transform
from source.datasets.utils import build_dataset


def get_logits_dataset(modelname, datasetname, n_images=None):
    cache = os.path.join(os.getcwd(), "models", datasetname)
    os.makedirs(cache, exist_ok=True)
    suffix = '' if n_images is None else f'_{n_images}'
    fname = cache + '/' + modelname + suffix + '.pkl'
    # If the file exists, load and return it.
    if os.path.exists(fname):
        with open(fname, 'rb') as handle:
            return pickle.load(handle)
    dataset, num_classes = build_dataset(datasetname, "test", get_model_transform(modelname, datasetname))
    # Use a fixed random subset; images are sorted by class, so taking the first n would skip most classes
    if n_images is not None and n_images < len(dataset):
        indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(0))[:n_images]
        dataset = torch.utils.data.Subset(dataset, indices.tolist())
    model = build_common_model(modelname, datasetname)

    # Get the logits and targets
    # Batch size only affects speed (eval mode, each image independent); 320 hangs DenseNet161 on ROCm/WSL
    loader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=False, pin_memory=torch.cuda.is_available())
    dataset_logits = get_logits_targets(model, loader)

    # Save the dataset 
    os.makedirs(os.path.dirname(fname), exist_ok=True)
    with open(fname, 'wb') as handle:
        pickle.dump(dataset_logits, handle, protocol=pickle.HIGHEST_PROTOCOL)

    return dataset_logits