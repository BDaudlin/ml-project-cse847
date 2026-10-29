import torch


def get_device():
    """NVIDIA GPU if there is one, else the Mac GPU (MPS), else the CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
