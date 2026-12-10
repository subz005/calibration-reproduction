"""The only module that decides which images are train, validation and test."""
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

CLASSES = {"cifar10": 10, "cifar100": 100, "synthetic": 100}


@dataclass
class Data:
    x_train: torch.Tensor  # uint8, (N, 3, 32, 32)
    y_train: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor
    val_idx: np.ndarray  # positions of the validation images in the original training file
    num_classes: int


def split_indices(n, n_val, seed):
    order = np.random.default_rng(seed).permutation(n)
    return np.sort(order[n_val:]), np.sort(order[:n_val])


def _cifar(name, root):
    import torchvision

    cls = {"cifar10": torchvision.datasets.CIFAR10, "cifar100": torchvision.datasets.CIFAR100}[name]
    return [(d.data, np.array(d.targets)) for d in (cls(root, train=t, download=True) for t in (True, False))]


def _synthetic(n_val):
    """Random colour patterns plus noise. Only for checking that the pipeline runs."""
    rng = np.random.default_rng(0)
    patterns = rng.integers(0, 256, (100, 4, 4, 3)).repeat(8, 1).repeat(8, 2)

    def make(n):
        y = rng.integers(0, 100, n)
        x = patterns[y] + rng.normal(0, 60, (n, 32, 32, 3))
        return x.clip(0, 255).astype(np.uint8), y

    return make(2 * n_val), make(n_val)


def load_dataset(name, n_val, seed, root="data"):
    if name not in CLASSES:
        raise ValueError(f"unknown dataset {name!r}, expected one of {sorted(CLASSES)}")
    (x, y), (x_test, y_test) = _synthetic(n_val) if name == "synthetic" else _cifar(name, root)
    train, val = split_indices(len(x), n_val, seed)

    def images(a):
        return torch.from_numpy(np.ascontiguousarray(a.transpose(0, 3, 1, 2)))

    def labels(a):
        return torch.from_numpy(a.astype(np.int64))

    return Data(
        images(x[train]), labels(y[train]), images(x[val]), labels(y[val]), images(x_test), labels(y_test),
        val_idx=val, num_classes=CLASSES[name],
    )


def channel_stats(x_train):
    """Per-channel mean and standard deviation, from the training split only."""
    x = x_train.float() / 255
    return x.mean((0, 2, 3)).view(1, 3, 1, 1), x.std((0, 2, 3)).view(1, 3, 1, 1)


def augment(x, generator):
    """Zero-pad by 4, take a random 32x32 crop, flip half of the images. Works on the GPU."""
    n, _, h, w = x.shape
    dev = x.device
    top, left = torch.randint(0, 9, (2, n, 1), generator=generator, device=dev)
    flip = torch.rand(n, 1, generator=generator, device=dev) < 0.5
    rows = top + torch.arange(h, device=dev)
    cols = torch.arange(w, device=dev).expand(n, w)
    cols = left + torch.where(flip, w - 1 - cols, cols)
    x = F.pad(x, (4, 4, 4, 4))
    batch = torch.arange(n, device=dev).view(n, 1, 1)
    # Indexing with a slice in the middle moves the channel axis last, so move it back.
    return x[batch, :, rows[:, :, None], cols[:, None, :]].permute(0, 3, 1, 2)


if __name__ == "__main__":  # download both datasets before starting parallel jobs
    for dataset in ("cifar100", "cifar10"):
        d = load_dataset(dataset, 5_000, 0)
        print(dataset, len(d.x_train), len(d.x_val), len(d.x_test))
