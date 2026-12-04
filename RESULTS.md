# Results

Calibration-set size and class-imbalance experiments on CIFAR-100, from:

```bash
python nov_experiments.py --dataset cifar100 --methods "Our SAPS" SAPS
```

- **Our SAPS** is our implementation (`src/lib/saps.py`); **SAPS** is TorchCP's.
- Every number is the median over 10 trials. Raw trials: `results/nov_experiments_v2.csv`.
- Models: ResNet101, ResNet50, ResNet18, DenseNet161, VGG16, Inception, CLIP. ResNeXt101, ResNet152, ShuffleNet, ViT and DeiT were skipped (no CIFAR-100 weights or logits).
- `cov` = coverage, `size` = average prediction-set size. Target coverage is 1 − alpha.

## Calibration-set size

`n_cal` is the number of calibration images. 5000 is the full calibration set (baseline).

| model | alpha | n_cal | method | cov | size |
|---|---|---|---|---|---|
| ResNet101 | 0.1 | 100 | Our SAPS | 0.899 | 2.28 |
| ResNet101 | 0.1 | 100 | SAPS | 0.896 | 2.25 |
| ResNet101 | 0.1 | 250 | Our SAPS | 0.894 | 2.29 |
| ResNet101 | 0.1 | 250 | SAPS | 0.909 | 2.25 |
| ResNet101 | 0.1 | 500 | Our SAPS | 0.905 | 2.14 |
| ResNet101 | 0.1 | 500 | SAPS | 0.898 | 2.00 |
| ResNet101 | 0.1 | 1250 | Our SAPS | 0.904 | 2.10 |
| ResNet101 | 0.1 | 1250 | SAPS | 0.903 | 2.13 |
| ResNet101 | 0.1 | 2500 | Our SAPS | 0.902 | 2.06 |
| ResNet101 | 0.1 | 2500 | SAPS | 0.900 | 2.00 |
| ResNet101 | 0.1 | 5000 | Our SAPS | 0.902 | 1.95 |
| ResNet101 | 0.1 | 5000 | SAPS | 0.902 | 2.01 |
| ResNet101 | 0.05 | 100 | Our SAPS | 0.949 | 6.30 |
| ResNet101 | 0.05 | 100 | SAPS | 0.955 | 7.03 |
| ResNet101 | 0.05 | 250 | Our SAPS | 0.952 | 4.70 |
| ResNet101 | 0.05 | 250 | SAPS | 0.953 | 4.78 |
| ResNet101 | 0.05 | 500 | Our SAPS | 0.952 | 4.39 |
| ResNet101 | 0.05 | 500 | SAPS | 0.955 | 4.54 |
| ResNet101 | 0.05 | 1250 | Our SAPS | 0.952 | 4.07 |
| ResNet101 | 0.05 | 1250 | SAPS | 0.953 | 4.09 |
| ResNet101 | 0.05 | 2500 | Our SAPS | 0.949 | 3.84 |
| ResNet101 | 0.05 | 2500 | SAPS | 0.949 | 3.67 |
| ResNet101 | 0.05 | 5000 | Our SAPS | 0.949 | 3.66 |
| ResNet101 | 0.05 | 5000 | SAPS | 0.949 | 3.68 |
| ResNet50 | 0.1 | 100 | Our SAPS | 0.912 | 2.64 |
| ResNet50 | 0.1 | 100 | SAPS | 0.906 | 2.23 |
| ResNet50 | 0.1 | 250 | Our SAPS | 0.909 | 2.26 |
| ResNet50 | 0.1 | 250 | SAPS | 0.914 | 2.54 |
| ResNet50 | 0.1 | 500 | Our SAPS | 0.900 | 2.13 |
| ResNet50 | 0.1 | 500 | SAPS | 0.904 | 2.19 |
| ResNet50 | 0.1 | 1250 | Our SAPS | 0.897 | 2.12 |
| ResNet50 | 0.1 | 1250 | SAPS | 0.897 | 2.08 |
| ResNet50 | 0.1 | 2500 | Our SAPS | 0.901 | 2.03 |
| ResNet50 | 0.1 | 2500 | SAPS | 0.901 | 2.08 |
| ResNet50 | 0.1 | 5000 | Our SAPS | 0.901 | 2.10 |
| ResNet50 | 0.1 | 5000 | SAPS | 0.901 | 2.01 |
| ResNet50 | 0.05 | 100 | Our SAPS | 0.960 | 6.53 |
| ResNet50 | 0.05 | 100 | SAPS | 0.964 | 6.93 |
| ResNet50 | 0.05 | 250 | Our SAPS | 0.959 | 5.15 |
| ResNet50 | 0.05 | 250 | SAPS | 0.961 | 5.11 |
| ResNet50 | 0.05 | 500 | Our SAPS | 0.953 | 4.67 |
| ResNet50 | 0.05 | 500 | SAPS | 0.950 | 4.46 |
| ResNet50 | 0.05 | 1250 | Our SAPS | 0.949 | 3.81 |
| ResNet50 | 0.05 | 1250 | SAPS | 0.947 | 3.53 |
| ResNet50 | 0.05 | 2500 | Our SAPS | 0.949 | 3.63 |
| ResNet50 | 0.05 | 2500 | SAPS | 0.951 | 3.69 |
| ResNet50 | 0.05 | 5000 | Our SAPS | 0.950 | 3.72 |
| ResNet50 | 0.05 | 5000 | SAPS | 0.948 | 3.67 |
| ResNet18 | 0.1 | 100 | Our SAPS | 0.899 | 2.67 |
| ResNet18 | 0.1 | 100 | SAPS | 0.890 | 2.75 |
| ResNet18 | 0.1 | 250 | Our SAPS | 0.903 | 2.95 |
| ResNet18 | 0.1 | 250 | SAPS | 0.896 | 2.70 |
| ResNet18 | 0.1 | 500 | Our SAPS | 0.896 | 2.48 |
| ResNet18 | 0.1 | 500 | SAPS | 0.903 | 2.54 |
| ResNet18 | 0.1 | 1250 | Our SAPS | 0.899 | 2.46 |
| ResNet18 | 0.1 | 1250 | SAPS | 0.900 | 2.41 |
| ResNet18 | 0.1 | 2500 | Our SAPS | 0.906 | 2.52 |
| ResNet18 | 0.1 | 2500 | SAPS | 0.901 | 2.48 |
| ResNet18 | 0.1 | 5000 | Our SAPS | 0.905 | 2.48 |
| ResNet18 | 0.1 | 5000 | SAPS | 0.906 | 2.48 |
| ResNet18 | 0.05 | 100 | Our SAPS | 0.952 | 6.25 |
| ResNet18 | 0.05 | 100 | SAPS | 0.955 | 6.28 |
| ResNet18 | 0.05 | 250 | Our SAPS | 0.956 | 6.26 |
| ResNet18 | 0.05 | 250 | SAPS | 0.949 | 6.01 |
| ResNet18 | 0.05 | 500 | Our SAPS | 0.951 | 5.91 |
| ResNet18 | 0.05 | 500 | SAPS | 0.949 | 5.57 |
| ResNet18 | 0.05 | 1250 | Our SAPS | 0.944 | 5.49 |
| ResNet18 | 0.05 | 1250 | SAPS | 0.949 | 5.37 |
| ResNet18 | 0.05 | 2500 | Our SAPS | 0.950 | 4.79 |
| ResNet18 | 0.05 | 2500 | SAPS | 0.950 | 4.59 |
| ResNet18 | 0.05 | 5000 | Our SAPS | 0.951 | 4.67 |
| ResNet18 | 0.05 | 5000 | SAPS | 0.950 | 4.56 |
| DenseNet161 | 0.1 | 100 | Our SAPS | 0.895 | 1.85 |
| DenseNet161 | 0.1 | 100 | SAPS | 0.903 | 2.05 |
| DenseNet161 | 0.1 | 250 | Our SAPS | 0.891 | 1.91 |
| DenseNet161 | 0.1 | 250 | SAPS | 0.888 | 1.86 |
| DenseNet161 | 0.1 | 500 | Our SAPS | 0.900 | 1.99 |
| DenseNet161 | 0.1 | 500 | SAPS | 0.904 | 1.93 |
| DenseNet161 | 0.1 | 1250 | Our SAPS | 0.896 | 1.81 |
| DenseNet161 | 0.1 | 1250 | SAPS | 0.896 | 1.90 |
| DenseNet161 | 0.1 | 2500 | Our SAPS | 0.902 | 1.93 |
| DenseNet161 | 0.1 | 2500 | SAPS | 0.902 | 1.91 |
| DenseNet161 | 0.1 | 5000 | Our SAPS | 0.900 | 1.83 |
| DenseNet161 | 0.1 | 5000 | SAPS | 0.898 | 1.76 |
| DenseNet161 | 0.05 | 100 | Our SAPS | 0.956 | 5.39 |
| DenseNet161 | 0.05 | 100 | SAPS | 0.956 | 5.44 |
| DenseNet161 | 0.05 | 250 | Our SAPS | 0.946 | 4.77 |
| DenseNet161 | 0.05 | 250 | SAPS | 0.946 | 4.89 |
| DenseNet161 | 0.05 | 500 | Our SAPS | 0.954 | 3.59 |
| DenseNet161 | 0.05 | 500 | SAPS | 0.952 | 3.68 |
| DenseNet161 | 0.05 | 1250 | Our SAPS | 0.945 | 3.31 |
| DenseNet161 | 0.05 | 1250 | SAPS | 0.947 | 3.25 |
| DenseNet161 | 0.05 | 2500 | Our SAPS | 0.950 | 3.47 |
| DenseNet161 | 0.05 | 2500 | SAPS | 0.950 | 3.36 |
| DenseNet161 | 0.05 | 5000 | Our SAPS | 0.948 | 3.39 |
| DenseNet161 | 0.05 | 5000 | SAPS | 0.949 | 3.40 |
| VGG16 | 0.1 | 100 | Our SAPS | 0.905 | 4.43 |
| VGG16 | 0.1 | 100 | SAPS | 0.902 | 4.49 |
| VGG16 | 0.1 | 250 | Our SAPS | 0.908 | 4.65 |
| VGG16 | 0.1 | 250 | SAPS | 0.907 | 4.55 |
| VGG16 | 0.1 | 500 | Our SAPS | 0.899 | 4.17 |
| VGG16 | 0.1 | 500 | SAPS | 0.897 | 4.14 |
| VGG16 | 0.1 | 1250 | Our SAPS | 0.905 | 4.45 |
| VGG16 | 0.1 | 1250 | SAPS | 0.899 | 4.33 |
| VGG16 | 0.1 | 2500 | Our SAPS | 0.899 | 4.19 |
| VGG16 | 0.1 | 2500 | SAPS | 0.897 | 4.20 |
| VGG16 | 0.1 | 5000 | Our SAPS | 0.895 | 3.71 |
| VGG16 | 0.1 | 5000 | SAPS | 0.896 | 3.74 |
| VGG16 | 0.05 | 100 | Our SAPS | 0.944 | 10.25 |
| VGG16 | 0.05 | 100 | SAPS | 0.944 | 10.17 |
| VGG16 | 0.05 | 250 | Our SAPS | 0.956 | 12.73 |
| VGG16 | 0.05 | 250 | SAPS | 0.954 | 12.53 |
| VGG16 | 0.05 | 500 | Our SAPS | 0.951 | 11.84 |
| VGG16 | 0.05 | 500 | SAPS | 0.955 | 12.85 |
| VGG16 | 0.05 | 1250 | Our SAPS | 0.950 | 10.83 |
| VGG16 | 0.05 | 1250 | SAPS | 0.951 | 10.69 |
| VGG16 | 0.05 | 2500 | Our SAPS | 0.947 | 9.26 |
| VGG16 | 0.05 | 2500 | SAPS | 0.948 | 9.95 |
| VGG16 | 0.05 | 5000 | Our SAPS | 0.946 | 9.07 |
| VGG16 | 0.05 | 5000 | SAPS | 0.947 | 8.95 |
| Inception | 0.1 | 100 | Our SAPS | 0.898 | 3.29 |
| Inception | 0.1 | 100 | SAPS | 0.890 | 3.18 |
| Inception | 0.1 | 250 | Our SAPS | 0.911 | 3.28 |
| Inception | 0.1 | 250 | SAPS | 0.913 | 3.37 |
| Inception | 0.1 | 500 | Our SAPS | 0.900 | 2.52 |
| Inception | 0.1 | 500 | SAPS | 0.901 | 2.47 |
| Inception | 0.1 | 1250 | Our SAPS | 0.900 | 2.39 |
| Inception | 0.1 | 1250 | SAPS | 0.903 | 2.49 |
| Inception | 0.1 | 2500 | Our SAPS | 0.903 | 2.47 |
| Inception | 0.1 | 2500 | SAPS | 0.902 | 2.48 |
| Inception | 0.1 | 5000 | Our SAPS | 0.901 | 2.39 |
| Inception | 0.1 | 5000 | SAPS | 0.899 | 2.41 |
| Inception | 0.05 | 100 | Our SAPS | 0.950 | 8.20 |
| Inception | 0.05 | 100 | SAPS | 0.952 | 6.83 |
| Inception | 0.05 | 250 | Our SAPS | 0.953 | 6.94 |
| Inception | 0.05 | 250 | SAPS | 0.949 | 6.84 |
| Inception | 0.05 | 500 | Our SAPS | 0.954 | 5.64 |
| Inception | 0.05 | 500 | SAPS | 0.957 | 5.74 |
| Inception | 0.05 | 1250 | Our SAPS | 0.951 | 5.34 |
| Inception | 0.05 | 1250 | SAPS | 0.949 | 5.27 |
| Inception | 0.05 | 2500 | Our SAPS | 0.951 | 5.17 |
| Inception | 0.05 | 2500 | SAPS | 0.951 | 5.27 |
| Inception | 0.05 | 5000 | Our SAPS | 0.951 | 5.19 |
| Inception | 0.05 | 5000 | SAPS | 0.951 | 5.24 |
| CLIP | 0.1 | 100 | Our SAPS | 0.911 | 6.81 |
| CLIP | 0.1 | 100 | SAPS | 0.912 | 5.73 |
| CLIP | 0.1 | 250 | Our SAPS | 0.905 | 5.58 |
| CLIP | 0.1 | 250 | SAPS | 0.903 | 5.53 |
| CLIP | 0.1 | 500 | Our SAPS | 0.903 | 5.35 |
| CLIP | 0.1 | 500 | SAPS | 0.902 | 5.25 |
| CLIP | 0.1 | 1250 | Our SAPS | 0.895 | 4.52 |
| CLIP | 0.1 | 1250 | SAPS | 0.895 | 4.50 |
| CLIP | 0.1 | 2500 | Our SAPS | 0.896 | 4.52 |
| CLIP | 0.1 | 2500 | SAPS | 0.895 | 4.50 |
| CLIP | 0.1 | 5000 | Our SAPS | 0.897 | 4.54 |
| CLIP | 0.1 | 5000 | SAPS | 0.896 | 4.51 |
| CLIP | 0.05 | 100 | Our SAPS | 0.944 | 16.76 |
| CLIP | 0.05 | 100 | SAPS | 0.942 | 15.44 |
| CLIP | 0.05 | 250 | Our SAPS | 0.952 | 11.86 |
| CLIP | 0.05 | 250 | SAPS | 0.947 | 11.96 |
| CLIP | 0.05 | 500 | Our SAPS | 0.949 | 11.62 |
| CLIP | 0.05 | 500 | SAPS | 0.951 | 11.12 |
| CLIP | 0.05 | 1250 | Our SAPS | 0.948 | 9.01 |
| CLIP | 0.05 | 1250 | SAPS | 0.947 | 8.98 |
| CLIP | 0.05 | 2500 | Our SAPS | 0.947 | 9.05 |
| CLIP | 0.05 | 2500 | SAPS | 0.947 | 9.03 |
| CLIP | 0.05 | 5000 | Our SAPS | 0.949 | 9.24 |
| CLIP | 0.05 | 5000 | SAPS | 0.950 | 9.20 |

## Class imbalance

`rho` is the imbalance ratio (most common class / rarest class) in the calibration set; 1 is balanced (baseline). Every setting uses 1,036 calibration images.

- `w_cov`: coverage with each class weighted by its share of the calibration set (what the coverage guarantee applies to).
- `rare` / `common`: coverage on the 10% of classes with the fewest / most calibration images.

| model | alpha | rho | method | cov | size | w_cov | rare | common |
|---|---|---|---|---|---|---|---|---|
| ResNet101 | 0.1 | 1 | Our SAPS | 0.901 | 2.02 | 0.901 | 0.902 | 0.903 |
| ResNet101 | 0.1 | 1 | SAPS | 0.901 | 2.12 | 0.901 | 0.899 | 0.902 |
| ResNet101 | 0.1 | 10 | Our SAPS | 0.899 | 1.99 | 0.899 | 0.897 | 0.903 |
| ResNet101 | 0.1 | 10 | SAPS | 0.897 | 1.96 | 0.899 | 0.898 | 0.906 |
| ResNet101 | 0.1 | 100 | Our SAPS | 0.900 | 1.94 | 0.904 | 0.900 | 0.913 |
| ResNet101 | 0.1 | 100 | SAPS | 0.896 | 2.01 | 0.899 | 0.900 | 0.903 |
| ResNet101 | 0.05 | 1 | Our SAPS | 0.948 | 3.98 | 0.948 | 0.945 | 0.946 |
| ResNet101 | 0.05 | 1 | SAPS | 0.949 | 4.02 | 0.949 | 0.949 | 0.945 |
| ResNet101 | 0.05 | 10 | Our SAPS | 0.949 | 4.10 | 0.951 | 0.952 | 0.953 |
| ResNet101 | 0.05 | 10 | SAPS | 0.951 | 4.03 | 0.951 | 0.949 | 0.955 |
| ResNet101 | 0.05 | 100 | Our SAPS | 0.949 | 4.08 | 0.951 | 0.947 | 0.956 |
| ResNet101 | 0.05 | 100 | SAPS | 0.947 | 3.97 | 0.951 | 0.957 | 0.952 |
| ResNet50 | 0.1 | 1 | Our SAPS | 0.895 | 2.08 | 0.895 | 0.902 | 0.892 |
| ResNet50 | 0.1 | 1 | SAPS | 0.900 | 2.05 | 0.900 | 0.903 | 0.890 |
| ResNet50 | 0.1 | 10 | Our SAPS | 0.901 | 2.20 | 0.904 | 0.901 | 0.899 |
| ResNet50 | 0.1 | 10 | SAPS | 0.904 | 2.28 | 0.904 | 0.908 | 0.898 |
| ResNet50 | 0.1 | 100 | Our SAPS | 0.900 | 2.08 | 0.907 | 0.900 | 0.905 |
| ResNet50 | 0.1 | 100 | SAPS | 0.898 | 2.05 | 0.903 | 0.892 | 0.902 |
| ResNet50 | 0.05 | 1 | Our SAPS | 0.950 | 4.07 | 0.950 | 0.950 | 0.948 |
| ResNet50 | 0.05 | 1 | SAPS | 0.949 | 4.00 | 0.949 | 0.951 | 0.947 |
| ResNet50 | 0.05 | 10 | Our SAPS | 0.955 | 4.01 | 0.954 | 0.955 | 0.958 |
| ResNet50 | 0.05 | 10 | SAPS | 0.956 | 4.17 | 0.956 | 0.960 | 0.951 |
| ResNet50 | 0.05 | 100 | Our SAPS | 0.949 | 4.37 | 0.951 | 0.952 | 0.952 |
| ResNet50 | 0.05 | 100 | SAPS | 0.950 | 4.10 | 0.951 | 0.948 | 0.949 |
| ResNet18 | 0.1 | 1 | Our SAPS | 0.902 | 2.47 | 0.902 | 0.910 | 0.888 |
| ResNet18 | 0.1 | 1 | SAPS | 0.900 | 2.40 | 0.899 | 0.910 | 0.894 |
| ResNet18 | 0.1 | 10 | Our SAPS | 0.900 | 2.41 | 0.902 | 0.906 | 0.908 |
| ResNet18 | 0.1 | 10 | SAPS | 0.903 | 2.53 | 0.904 | 0.900 | 0.905 |
| ResNet18 | 0.1 | 100 | Our SAPS | 0.904 | 2.51 | 0.908 | 0.908 | 0.907 |
| ResNet18 | 0.1 | 100 | SAPS | 0.903 | 2.64 | 0.908 | 0.909 | 0.911 |
| ResNet18 | 0.05 | 1 | Our SAPS | 0.950 | 4.79 | 0.950 | 0.948 | 0.951 |
| ResNet18 | 0.05 | 1 | SAPS | 0.951 | 4.88 | 0.951 | 0.953 | 0.946 |
| ResNet18 | 0.05 | 10 | Our SAPS | 0.948 | 5.11 | 0.949 | 0.945 | 0.947 |
| ResNet18 | 0.05 | 10 | SAPS | 0.951 | 5.14 | 0.951 | 0.948 | 0.948 |
| ResNet18 | 0.05 | 100 | Our SAPS | 0.955 | 5.71 | 0.955 | 0.957 | 0.948 |
| ResNet18 | 0.05 | 100 | SAPS | 0.954 | 5.42 | 0.953 | 0.955 | 0.952 |
| DenseNet161 | 0.1 | 1 | Our SAPS | 0.898 | 1.90 | 0.898 | 0.896 | 0.895 |
| DenseNet161 | 0.1 | 1 | SAPS | 0.896 | 1.86 | 0.896 | 0.895 | 0.890 |
| DenseNet161 | 0.1 | 10 | Our SAPS | 0.896 | 1.88 | 0.898 | 0.898 | 0.896 |
| DenseNet161 | 0.1 | 10 | SAPS | 0.892 | 1.82 | 0.892 | 0.893 | 0.891 |
| DenseNet161 | 0.1 | 100 | Our SAPS | 0.898 | 1.81 | 0.899 | 0.892 | 0.892 |
| DenseNet161 | 0.1 | 100 | SAPS | 0.896 | 1.81 | 0.890 | 0.897 | 0.887 |
| DenseNet161 | 0.05 | 1 | Our SAPS | 0.951 | 3.55 | 0.951 | 0.944 | 0.952 |
| DenseNet161 | 0.05 | 1 | SAPS | 0.955 | 3.75 | 0.955 | 0.946 | 0.955 |
| DenseNet161 | 0.05 | 10 | Our SAPS | 0.946 | 3.31 | 0.946 | 0.947 | 0.946 |
| DenseNet161 | 0.05 | 10 | SAPS | 0.949 | 3.37 | 0.948 | 0.950 | 0.948 |
| DenseNet161 | 0.05 | 100 | Our SAPS | 0.947 | 3.45 | 0.948 | 0.946 | 0.947 |
| DenseNet161 | 0.05 | 100 | SAPS | 0.949 | 3.70 | 0.949 | 0.949 | 0.949 |
| VGG16 | 0.1 | 1 | Our SAPS | 0.900 | 4.02 | 0.901 | 0.897 | 0.904 |
| VGG16 | 0.1 | 1 | SAPS | 0.900 | 3.99 | 0.901 | 0.905 | 0.902 |
| VGG16 | 0.1 | 10 | Our SAPS | 0.892 | 4.10 | 0.894 | 0.889 | 0.890 |
| VGG16 | 0.1 | 10 | SAPS | 0.893 | 4.22 | 0.895 | 0.892 | 0.894 |
| VGG16 | 0.1 | 100 | Our SAPS | 0.890 | 3.96 | 0.894 | 0.892 | 0.902 |
| VGG16 | 0.1 | 100 | SAPS | 0.889 | 4.01 | 0.896 | 0.900 | 0.906 |
| VGG16 | 0.05 | 1 | Our SAPS | 0.951 | 10.65 | 0.951 | 0.949 | 0.960 |
| VGG16 | 0.05 | 1 | SAPS | 0.950 | 10.56 | 0.950 | 0.952 | 0.954 |
| VGG16 | 0.05 | 10 | Our SAPS | 0.951 | 10.76 | 0.951 | 0.948 | 0.949 |
| VGG16 | 0.05 | 10 | SAPS | 0.951 | 10.68 | 0.952 | 0.952 | 0.953 |
| VGG16 | 0.05 | 100 | Our SAPS | 0.945 | 9.38 | 0.943 | 0.946 | 0.944 |
| VGG16 | 0.05 | 100 | SAPS | 0.943 | 9.34 | 0.943 | 0.950 | 0.945 |
| Inception | 0.1 | 1 | Our SAPS | 0.904 | 2.53 | 0.904 | 0.909 | 0.888 |
| Inception | 0.1 | 1 | SAPS | 0.902 | 2.61 | 0.902 | 0.919 | 0.890 |
| Inception | 0.1 | 10 | Our SAPS | 0.898 | 2.52 | 0.900 | 0.900 | 0.911 |
| Inception | 0.1 | 10 | SAPS | 0.898 | 2.41 | 0.899 | 0.903 | 0.901 |
| Inception | 0.1 | 100 | Our SAPS | 0.899 | 2.46 | 0.901 | 0.901 | 0.913 |
| Inception | 0.1 | 100 | SAPS | 0.901 | 2.41 | 0.900 | 0.905 | 0.907 |
| Inception | 0.05 | 1 | Our SAPS | 0.952 | 5.44 | 0.952 | 0.955 | 0.951 |
| Inception | 0.05 | 1 | SAPS | 0.953 | 5.48 | 0.953 | 0.965 | 0.956 |
| Inception | 0.05 | 10 | Our SAPS | 0.949 | 5.22 | 0.949 | 0.952 | 0.955 |
| Inception | 0.05 | 10 | SAPS | 0.950 | 5.29 | 0.950 | 0.950 | 0.952 |
| Inception | 0.05 | 100 | Our SAPS | 0.950 | 5.49 | 0.950 | 0.959 | 0.952 |
| Inception | 0.05 | 100 | SAPS | 0.951 | 5.48 | 0.951 | 0.953 | 0.956 |
| CLIP | 0.1 | 1 | Our SAPS | 0.892 | 4.51 | 0.891 | 0.898 | 0.877 |
| CLIP | 0.1 | 1 | SAPS | 0.893 | 4.56 | 0.893 | 0.910 | 0.893 |
| CLIP | 0.1 | 10 | Our SAPS | 0.887 | 4.30 | 0.892 | 0.892 | 0.898 |
| CLIP | 0.1 | 10 | SAPS | 0.886 | 4.28 | 0.891 | 0.866 | 0.896 |
| CLIP | 0.1 | 100 | Our SAPS | 0.882 | 4.09 | 0.890 | 0.883 | 0.892 |
| CLIP | 0.1 | 100 | SAPS | 0.884 | 4.20 | 0.890 | 0.891 | 0.891 |
| CLIP | 0.05 | 1 | Our SAPS | 0.944 | 9.20 | 0.944 | 0.954 | 0.936 |
| CLIP | 0.05 | 1 | SAPS | 0.946 | 8.53 | 0.946 | 0.957 | 0.934 |
| CLIP | 0.05 | 10 | Our SAPS | 0.942 | 8.48 | 0.944 | 0.945 | 0.951 |
| CLIP | 0.05 | 10 | SAPS | 0.942 | 8.46 | 0.945 | 0.941 | 0.947 |
| CLIP | 0.05 | 100 | Our SAPS | 0.939 | 7.97 | 0.945 | 0.943 | 0.952 |
| CLIP | 0.05 | 100 | SAPS | 0.937 | 8.35 | 0.944 | 0.933 | 0.955 |
