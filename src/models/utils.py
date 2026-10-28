import os
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as trn
from tqdm import tqdm

# torchvision ImageNet classifiers used in the SAPS paper (Table 5).
# Weights are chosen to match the top-1 accuracies in the paper's Figure 1;
# e.g. "Inception" there is GoogLeNet (~0.70), not Inception-v3 (~0.77).
TORCHVISION_MODELS = {
    'ResNeXt101': ('resnext101_32x8d', 'ResNeXt101_32X8D_Weights'),
    'ResNet152': ('resnet152', 'ResNet152_Weights'),
    'ResNet101': ('resnet101', 'ResNet101_Weights'),
    'ResNet50': ('resnet50', 'ResNet50_Weights'),
    'ResNet18': ('resnet18', 'ResNet18_Weights'),
    'DenseNet161': ('densenet161', 'DenseNet161_Weights'),
    'VGG16': ('vgg16', 'VGG16_Weights'),
    'Inception': ('googlenet', 'GoogLeNet_Weights'),
    'ShuffleNet': ('shufflenet_v2_x1_0', 'ShuffleNet_V2_X1_0_Weights'),
    'ViT': ('vit_b_16', 'ViT_B_16_Weights'),
}
DEIT_NAME = 'deit_base_patch16_224'
CLIP_NAME = 'openai/clip-vit-base-patch32'
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

MODEL_NAMES = list(TORCHVISION_MODELS) + ['DeiT', 'CLIP']

# Fine-tuning settings for non-ImageNet datasets. The paper fine-tunes the ImageNet
# models on CIFAR but gives no recipe, so these are standard transfer-learning choices.
FINETUNE_EPOCHS = 5
# 64 hangs ResNeXt101's first training step on the RX 9070 XT (ROCm 7.2.1 under WSL); 32 and 48 train normally
FINETUNE_BATCH_SIZE = 32
FINETUNE_LR = 0.01

# CIFAR-100 CNNs trained with weiaicunzai/pytorch-cifar100, the code the SAPS authors say they used
# for CIFAR-100 (github.com/ml-stat-Sustech/conformal_prediction_via_label_ranking/issues/1).
# Maps each model name to (module in src/models/cifar100, constructor, that repo's -net name).
CIFAR100_MODELS = {
    'ResNeXt101': ('resnext', 'resnext101', 'resnext101'),
    'ResNet152': ('resnet', 'resnet152', 'resnet152'),
    'ResNet101': ('resnet', 'resnet101', 'resnet101'),
    'ResNet50': ('resnet', 'resnet50', 'resnet50'),
    'ResNet18': ('resnet', 'resnet18', 'resnet18'),
    'DenseNet161': ('densenet', 'densenet161', 'densenet161'),
    'VGG16': ('vgg', 'vgg16_bn', 'vgg16'),
    'Inception': ('googlenet', 'googlenet', 'googlenet'),
    'ShuffleNet': ('shufflenetv2', 'shufflenetv2', 'shufflenetv2'),
}
# Normalization that repo trains and tests with (conf/global_settings.py)
CIFAR100_MEAN = (0.5070751592371323, 0.48654887331495095, 0.4409178433670343)
CIFAR100_STD = (0.2673342858792401, 0.2564384629170883, 0.27615047132568404)

# Datasets evaluated at their native image size instead of being upscaled to 224x224
NATIVE_RESOLUTION_DATASETS = ('cifar10', 'cifar100')
# Transformers with a fixed 224x224 input size; they cannot take 32x32 images, so they are always resized
FIXED_INPUT_MODELS = ('ViT', 'DeiT', 'CLIP')


class ZeroShotCLIP(nn.Module):
    """CLIP image encoder with a fixed zero-shot head built from class-name prompts."""

    def __init__(self, class_names, template="a photo of a {}."):
        super().__init__()
        from transformers import CLIPModel, CLIPTokenizer
        self.clip = CLIPModel.from_pretrained(CLIP_NAME)
        tokenizer = CLIPTokenizer.from_pretrained(CLIP_NAME)
        prompts = [template.format(name) for name in class_names]
        with torch.no_grad():
            tokens = tokenizer(prompts, padding=True, return_tensors="pt")
            text = self._features(self.clip.get_text_features(**tokens))
        self.register_buffer("text_features", text / text.norm(dim=-1, keepdim=True))

    @staticmethod
    def _features(out):
        # Newer transformers versions return a model output instead of a tensor
        return out if torch.is_tensor(out) else out.pooler_output

    def forward(self, x):
        image = self._features(self.clip.get_image_features(pixel_values=x))
        image = image / image.norm(dim=-1, keepdim=True)
        return self.clip.logit_scale.exp() * image @ self.text_features.t()


def imagenet_class_names():
    # Index order matches the sorted WordNet IDs that ImageFolder uses
    return torchvision.models.ResNet50_Weights.IMAGENET1K_V1.meta["categories"]


def build_common_model_imagnet(modelname, mode="test", pre_trained=True, gpus=[0], dataParallel=False, class_names=None):
    if modelname in TORCHVISION_MODELS:
        builder, weights_enum = TORCHVISION_MODELS[modelname]
        weights = getattr(torchvision.models, weights_enum).IMAGENET1K_V1
        model = getattr(torchvision.models, builder)(weights=weights, progress=pre_trained)
    elif modelname == 'DeiT':
        import timm
        model = timm.create_model(DEIT_NAME, pretrained=True)
    elif modelname == 'CLIP':
        model = ZeroShotCLIP(class_names or imagenet_class_names())
    else:
        raise NotImplementedError

    if mode == "test":
        model.eval()
    else:
        model.train()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if dataParallel:
        model = torch.nn.DataParallel(model).to(device)
    else:
        model.to(device)
    return model


def build_common_model(modelname, dataset_name="imagnet", mode="test", pre_trained=True, gpus=[0], dataParallel=False):
    if "imagenet" == dataset_name:
        return build_common_model_imagnet(modelname, mode, pre_trained, gpus, dataParallel)
    elif modelname == 'CLIP':
        # Zero-shot: CLIP only needs the dataset's class names, no training
        from src.datasets.utils import class_names
        return build_common_model_imagnet(modelname, mode, pre_trained, gpus, dataParallel, class_names(dataset_name))
    elif dataset_name == 'cifar100' and modelname in CIFAR100_MODELS:
        return build_cifar100_model(modelname, mode)
    else:
        return build_finetuned_model(modelname, dataset_name, mode)


def build_cifar100_model(modelname, mode="test"):
    """pytorch-cifar100 model loaded from a .pth file that repo's train.py saved, found in
    models/cifar100 as <net>-<epoch>-<regular|best>.pth. A "best" file is preferred, then the latest epoch."""
    import glob, importlib, re
    module, constructor, net = CIFAR100_MODELS[modelname]
    folder = os.path.join(os.getcwd(), "models", "cifar100")
    candidates = []
    for path in glob.glob(os.path.join(folder, f'{net}-*.pth')):
        match = re.fullmatch(rf'{net}-(\d+)-(regular|best)\.pth', os.path.basename(path))
        if match:
            candidates.append((match.group(2) == 'best', int(match.group(1)), path))
    if not candidates:
        raise FileNotFoundError(f'No weights for {modelname} on cifar100: expected {net}-<epoch>-<regular|best>.pth '
                                f'from pytorch-cifar100 in {folder}')
    weights = max(candidates)[2]
    print(f'Loading {modelname} weights from {os.path.basename(weights)}')

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = getattr(importlib.import_module(f'src.models.cifar100.{module}'), constructor)()
    model.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
    model.to(device)
    if mode == "test":
        model.eval()
    return model


def replace_head(model, num_classes):
    """Swap the final ImageNet classification layer for a new one with num_classes outputs."""
    if hasattr(model, 'reset_classifier'):  # timm (DeiT)
        model.reset_classifier(num_classes)
    elif hasattr(model, 'heads'):  # ViT
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
    elif hasattr(model, 'fc'):  # ResNet, ResNeXt, GoogLeNet, ShuffleNet
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif isinstance(model.classifier, nn.Linear):  # DenseNet
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    else:  # VGG
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    return model


def build_finetuned_model(modelname, dataset_name, mode="test"):
    """ImageNet-pretrained model fine-tuned on dataset_name, as the paper does for CIFAR.
    Fine-tuning runs once; the weights are cached next to the logits cache."""
    from src.datasets.utils import build_dataset
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    checkpoint = os.path.join(os.getcwd(), "models", dataset_name, f'{modelname}_finetuned.pt')

    train_transform = trn.Compose([trn.RandomHorizontalFlip(), get_model_transform(modelname, dataset_name)])
    train_set, num_classes = build_dataset(dataset_name, "train", train_transform)
    model = replace_head(build_common_model_imagnet(modelname, "train"), num_classes).to(device)

    if os.path.exists(checkpoint):
        model.load_state_dict(torch.load(checkpoint, map_location=device))
    else:
        print(f'Fine-tuning {modelname} on {dataset_name} for {FINETUNE_EPOCHS} epochs (only happens once).')
        loader = torch.utils.data.DataLoader(train_set, batch_size=FINETUNE_BATCH_SIZE, shuffle=True,
                                             num_workers=8, pin_memory=device.type == "cuda", drop_last=True)
        optimizer = torch.optim.SGD(model.parameters(), lr=FINETUNE_LR, momentum=0.9, weight_decay=5e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, FINETUNE_EPOCHS * len(loader))
        criterion = nn.CrossEntropyLoss()
        model.train()
        for epoch in range(FINETUNE_EPOCHS):
            correct = total = 0
            for x, y in tqdm(loader, desc=f'Epoch {epoch + 1}/{FINETUNE_EPOCHS}'):
                x, y = x.to(device), y.to(device)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    out = model(x)
                    loss = criterion(out, y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                scheduler.step()
                correct += (out.argmax(1) == y).sum().item()
                total += y.size(0)
            print(f'\tTrain accuracy: {correct / total:.3f}')
        os.makedirs(os.path.dirname(checkpoint), exist_ok=True)
        torch.save(model.state_dict(), checkpoint)

    if mode == "test":
        model.eval()
    return model


def get_model_transform(modelname, dataset_name="imagenet"):
    """Preprocessing each model was trained/evaluated with."""
    if dataset_name == 'cifar100' and modelname in CIFAR100_MODELS:
        # Same as get_test_dataloader in pytorch-cifar100's utils.py
        return trn.Compose([trn.ToTensor(), trn.Normalize(CIFAR100_MEAN, CIFAR100_STD)])
    if dataset_name in NATIVE_RESOLUTION_DATASETS and modelname not in FIXED_INPUT_MODELS:
        # The paper never mentions resizing CIFAR, so CNNs see the native 32x32 images
        return trn.Compose([
            trn.ToTensor(),
            trn.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    if modelname in TORCHVISION_MODELS:
        _, weights_enum = TORCHVISION_MODELS[modelname]
        return getattr(torchvision.models, weights_enum).IMAGENET1K_V1.transforms()
    elif modelname == 'DeiT':
        import timm
        config = timm.data.resolve_data_config(model=timm.create_model(DEIT_NAME, pretrained=False))
        return timm.data.create_transform(**config)
    elif modelname == 'CLIP':
        return trn.Compose([
            trn.Resize(224, interpolation=trn.InterpolationMode.BICUBIC),
            trn.CenterCrop(224),
            trn.ToTensor(),
            trn.Normalize(CLIP_MEAN, CLIP_STD),
        ])
    else:
        raise NotImplementedError
