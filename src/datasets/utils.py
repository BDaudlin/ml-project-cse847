import os
import torch.nn.functional as F
import torchvision.datasets as dset
import torchvision.transforms as trn

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data")

# Paper's calibration/test split of each dataset's evaluation images (Section 5)
SPLITS = {
    'imagenet': (30000, 20000),
    'cifar10': (5000, 5000),
    'cifar100': (5000, 5000),
}


def build_dataset(dataset, mode="train", transform=None):
    """mode is "train" (fine-tuning images) or "test" (images used for conformal prediction)."""
    if transform == None:
        transform = trn.Compose([
            trn.Resize(256),
            trn.CenterCrop(224),
            trn.ToTensor(),
            trn.Normalize(mean=[0.485, 0.456, 0.406],
                          std=[0.229, 0.224, 0.225])
        ])
    if dataset == 'imagenet':
        if mode == "test":
            data = dset.ImageFolder(os.path.join(DATA_DIR, "imagenet", "val"), transform)
        else:
            raise NotImplementedError
    elif dataset == 'cifar10':
        data = dset.CIFAR10(os.path.join(DATA_DIR, "cifar10"), train=(mode == "train"), transform=transform, download=True)
    elif dataset == 'cifar100':
        data = dset.CIFAR100(os.path.join(DATA_DIR, "cifar100"), train=(mode == "train"), transform=transform, download=True)
    else:
        # Any other dataset: class-sorted folders at data/<dataset>/train/<class>/ and data/<dataset>/val/<class>/
        folder = os.path.join(DATA_DIR, dataset, "train" if mode == "train" else "val")
        if not os.path.isdir(folder):
            raise FileNotFoundError(f'Dataset "{dataset}" not found: expected class folders in {os.path.abspath(folder)}')
        data = dset.ImageFolder(folder, transform)
    num_classes = len(data.classes)

    return data, num_classes


def class_names(dataset):
    """Human-readable class names, in label order (used for CLIP's zero-shot prompts)."""
    data, _ = build_dataset(dataset, "test")
    return [name.replace('_', ' ') for name in data.classes]
