# ML Project - CSE 847

## Setup

Depending on your build and whether or not you intend to use a GPU, just install what is necessary by evaluation.py. If all else fails, ask the doctor. Regardless, make sure to use a virtual environment

## Data

| Folder | Contents |
|---|---|
| `data/` | Raw datasets. `imagenet/val/<class>/` is added by hand. `cifar10/` and `cifar100/` are downloaded automatically. Any other dataset goes in `<name>/train/<class>/` and `<name>/val/<class>/`. |
| `models/` | Created automatically: cached logits (`<dataset>/<model>.pkl`) and fine-tuned weights (`<dataset>/<model>_finetuned.pt`). Delete a file to recompute it. Models for ImageNet will be added to a private Google Drive at the link https://drive.google.com/drive/folders/1AKtZltxk4poMOZNa_FqSjXOCCEVCy-OK?usp=sharing|

## Running

To use default settings, run evaluation.py on its own without any arguments. If you would like to specify specific parameters, datasets, or models, add it as an argument to evaluation.py